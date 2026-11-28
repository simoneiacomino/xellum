/* Included by xenolith.c after the shared GPU and Mellum RoPE helpers. */

extern const unsigned char _binary_mellum_spv_start[], _binary_mellum_spv_end[];
extern const unsigned char _binary_mellum_simd_spv_start[], _binary_mellum_simd_spv_end[];

enum { XE_MELLUM_GPU_MAX_ROWS = 1024 };

#define XE_MELLUM_KERNELS(X) \
    X(embed, 128, 0) \
    X(rms, 128, 1) \
    X(dense, 64, 1) \
    X(qkv, 128, 1) \
    X(attention, 128, 1) \
    X(kv_commit, 128, 0) \
    X(residual, 128, 0) \
    X(router, 128, 0) \
    X(top8, 128, 1) \
    X(route_reset, 64, 0) \
    X(route_count, 128, 0) \
    X(route_tiles, 1, 0) \
    X(route_scatter, 128, 0) \
    X(route_pack, 128, 0) \
    X(gate_up, 64, 1) \
    X(down, 64, 1) \
    X(moe_residual, 128, 0)

struct xe_mellum_gpu {
    ze_module_handle_t module;
    ze_kernel_handle_t quantize, attention_pack, attention_packed;
    int xmx;
    uint64_t batches, rows, dense_calls, gate_up_calls, down_calls;
#define XE_MELLUM_KERNEL_FIELD(name, width, sg16) ze_kernel_handle_t name;
    XE_MELLUM_KERNELS(XE_MELLUM_KERNEL_FIELD)
#undef XE_MELLUM_KERNEL_FIELD
};

static void xe_mellum_gpu_init(xe_engine *e, int xmx) {
    struct xe_mellum_gpu *g = xe_alloc(e, sizeof *g, XE_MEM_HOST);
    *g = (struct xe_mellum_gpu){ .xmx = xmx };
    g->module = xe_gpu_load_module(e, "zeModuleCreate Mellum",
                                   xmx ? _binary_mellum_spv_start : _binary_mellum_simd_spv_start,
                                   xmx ? _binary_mellum_spv_end : _binary_mellum_simd_spv_end, "", 0);
#define XE_MELLUM_KERNEL_LOAD(name, width, sg16) \
    g->name = sg16 ? xe_gpu_load_sg16_kernel(g->module, "mellum_" #name, width) \
                   : xe_gpu_load_kernel(g->module, "mellum_" #name, width);
    XE_MELLUM_KERNELS(XE_MELLUM_KERNEL_LOAD)
#undef XE_MELLUM_KERNEL_LOAD
    if (!xmx) {
        g->quantize = xe_gpu_load_sg16_kernel(g->module, "mellum_quantize", 128);
        g->attention_pack = xe_gpu_load_sg16_kernel(g->module, "mellum_attention_pack", 128);
        g->attention_packed = xe_gpu_load_sg16_kernel(g->module, "mellum_attention_packed", 64);
    }
    e->mellum->prepacked = !xmx;
    e->mellum->gpu = g;
}


static void xe_mellum_gpu_free(xe_engine *e) {
    struct xe_mellum_gpu *g = e->mellum->gpu;
    xe_gpu_wait(e);
    fprintf(stderr, "XE_QUALITY_DISPATCH mellum_%s batches=%llu rows=%llu dense=%llu "
                    "routed_gate_up=%llu routed_down=%llu\n",
            g->xmx ? "xmx" : "simd", (unsigned long long)g->batches, (unsigned long long)g->rows,
            (unsigned long long)g->dense_calls, (unsigned long long)g->gate_up_calls,
            (unsigned long long)g->down_calls);
#define XE_MELLUM_KERNEL_FREE(name, width, sg16) \
    xe_ze_check("zeKernelDestroy mellum_" #name, zeKernelDestroy(g->name));
    XE_MELLUM_KERNELS(XE_MELLUM_KERNEL_FREE)
#undef XE_MELLUM_KERNEL_FREE
    if (g->quantize) {
        xe_ze_check("zeKernelDestroy mellum_quantize", zeKernelDestroy(g->quantize));
        xe_ze_check("zeKernelDestroy mellum_attention_pack", zeKernelDestroy(g->attention_pack));
        xe_ze_check("zeKernelDestroy mellum_attention_packed", zeKernelDestroy(g->attention_packed));
    }
    xe_ze_check("zeModuleDestroy Mellum", zeModuleDestroy(g->module));
    xe_free(e, g, XE_MEM_HOST);
    e->mellum->gpu = NULL;
}
#undef XE_MELLUM_KERNELS

typedef struct {
    int32_t *tokens;
    float *rope[2], *hidden, *q, *k, *v, *projection, *router_input, *logits;
    float *route_weights, *expert_output;
    _Float16 *norm, *k_new, *v_new, *attention, *packed, *expert_input;
    int *experts, *counts, *offsets, *cursor, *packed_to_route, *route_to_packed;
    int (*tiles)[2];
    xe_expert_grids *grids;
    size_t packed_elements;
} xe_mellum_gpu_workspace;

static size_t xe_mellum_gpu_layout(xe_mellum_gpu_workspace *w, void *base,
                                   int rows, size_t attention_elements) {
    xe_workspace_arena a = { .base = base };
    size_t routes = (size_t)rows * XE_MELLUM_TOP;
#define XE_MELLUM_TAKE(field, count) \
    w->field = xe_workspace_take(&a, (count) * sizeof *w->field)
    XE_MELLUM_TAKE(tokens, rows);
    XE_MELLUM_TAKE(rope[0], (size_t)rows * XE_MELLUM_HEAD_DIM);
    XE_MELLUM_TAKE(rope[1], (size_t)rows * XE_MELLUM_HEAD_DIM);
    XE_MELLUM_TAKE(hidden, (size_t)rows * XE_MELLUM_EMBD);
    XE_MELLUM_TAKE(norm, (size_t)rows * XE_MELLUM_EMBD);
    XE_MELLUM_TAKE(q, (size_t)rows * XE_MELLUM_QUERY);
    XE_MELLUM_TAKE(k, (size_t)rows * XE_MELLUM_KV);
    XE_MELLUM_TAKE(v, (size_t)rows * XE_MELLUM_KV);
    XE_MELLUM_TAKE(k_new, (size_t)rows * XE_MELLUM_KV);
    XE_MELLUM_TAKE(v_new, (size_t)rows * XE_MELLUM_KV);
    XE_MELLUM_TAKE(attention, (size_t)rows * XE_MELLUM_QUERY);
    XE_MELLUM_TAKE(projection, (size_t)rows * XE_MELLUM_EMBD);
    XE_MELLUM_TAKE(router_input, (size_t)rows * XE_MELLUM_EMBD);
    XE_MELLUM_TAKE(logits, (size_t)rows * XE_MELLUM_EXPERTS);
    XE_MELLUM_TAKE(experts, routes);
    XE_MELLUM_TAKE(route_weights, routes);
    XE_MELLUM_TAKE(counts, XE_MELLUM_EXPERTS);
    XE_MELLUM_TAKE(offsets, XE_MELLUM_EXPERTS + 1);
    XE_MELLUM_TAKE(cursor, XE_MELLUM_EXPERTS);
    XE_MELLUM_TAKE(tiles, (routes + 31) / 32 + XE_MELLUM_EXPERTS);
    XE_MELLUM_TAKE(grids, 1);
    XE_MELLUM_TAKE(packed_to_route, routes);
    XE_MELLUM_TAKE(route_to_packed, routes);
    w->packed_elements = routes * XE_MELLUM_EMBD;
    if (w->packed_elements < attention_elements) w->packed_elements = attention_elements;
    XE_MELLUM_TAKE(packed, w->packed_elements);
    XE_MELLUM_TAKE(expert_input, routes * XE_MELLUM_FFN);
    XE_MELLUM_TAKE(expert_output, routes * XE_MELLUM_EMBD);
#undef XE_MELLUM_TAKE
    return a.pos;
}

static void xe_mellum_launch(xe_engine *e, ze_kernel_handle_t k, int x, int y) {
    const ze_group_count_t groups = { (uint32_t)x, (uint32_t)y, 1 };
    xe_ze_check("zeCommandListAppendLaunchKernel Mellum",
                zeCommandListAppendLaunchKernel(e->gpu.commands, k, &groups, NULL, 0, NULL));
}

static void xe_mellum_launch_indirect(xe_engine *e, ze_kernel_handle_t k,
                                     const ze_group_count_t *groups) {
    xe_ze_check("zeCommandListAppendLaunchKernelIndirect Mellum",
                zeCommandListAppendLaunchKernelIndirect(e->gpu.commands, k, groups, NULL, 0, NULL));
}

static void xe_mellum_gpu_norm(xe_engine *e, const float *src, const float *weight,
                               _Float16 *out, float *router_input, int rows) {
    ze_kernel_handle_t k = e->mellum->gpu->rms;
    xe_gpu_pointer_arg(k, 0, src);
    xe_gpu_pointer_arg(k, 1, weight);
    xe_gpu_pointer_arg(k, 2, out);
    xe_gpu_pointer_arg(k, 3, router_input);
    xe_mellum_launch(e, k, rows, 1);
}

/* Match the existing FP16 ABI on XMX. SIMD stores each K32 in 36 bytes.
 * Route pack scratch is dead during attention and after gate/up. */
static const _Float16 *xe_mellum_gpu_quantize(xe_engine *e, const _Float16 *input,
                                             _Float16 *scratch, int rows, int width) {
    ze_kernel_handle_t k = e->mellum->gpu->quantize;
    if (!k) return input;
    int blocks = width / 32;
    xe_gpu_pointer_arg(k, 0, input);
    xe_gpu_pointer_arg(k, 1, scratch);
    xe_gpu_int_arg(k, 2, rows);
    xe_gpu_int_arg(k, 3, blocks);
    xe_mellum_launch(e, k, (rows * blocks + 7) / 8, 1);
    return scratch;
}

static void xe_mellum_gpu_dense(xe_engine *e, const uint8_t *weight, const _Float16 *input,
                                float *out, int rows, int columns, int width) {
    ze_kernel_handle_t k = e->mellum->gpu->dense;
    xe_gpu_pointer_arg(k, 0, weight);
    xe_gpu_pointer_arg(k, 1, input);
    xe_gpu_pointer_arg(k, 2, out);
    xe_gpu_int_arg(k, 3, rows);
    xe_gpu_int_arg(k, 4, columns);
    xe_gpu_int_arg(k, 5, width / 32);
    xe_mellum_launch(e, k, (rows + 31) / 32, columns / 64);
    e->mellum->gpu->dense_calls++;
}

static int xe_mellum_attention_packed_pitch(int count) {
    return (count + 15) & ~15;
}

static size_t xe_mellum_attention_packed_elements(int pitch) {
    return (size_t)pitch * XE_MELLUM_KV * 2;
}

static void xe_mellum_attention_heads(xe_engine *e, const float *q,
                                     const _Float16 *kc, const _Float16 *vc,
                                     const _Float16 *kn, const _Float16 *vn,
                                     _Float16 *out, _Float16 *packed,
                                     size_t packed_elements, int rows, int pos,
                                     int capacity, int window) {
    struct xe_mellum_gpu *g = e->mellum->gpu;
    int origin = window && pos + 1 > window ? pos + 1 - window : 0;
    int count = pos + rows - origin;
    int pitch = xe_mellum_attention_packed_pitch(count);
    if (!g->attention_pack || rows == 1 || packed_elements < xe_mellum_attention_packed_elements(pitch)) {
        ze_kernel_handle_t k = g->attention;
        xe_gpu_pointer_arg(k, 0, q);
        xe_gpu_pointer_arg(k, 1, kc);
        xe_gpu_pointer_arg(k, 2, vc);
        xe_gpu_pointer_arg(k, 3, kn);
        xe_gpu_pointer_arg(k, 4, vn);
        xe_gpu_pointer_arg(k, 5, out);
        xe_gpu_int_arg(k, 6, pos);
        xe_gpu_int_arg(k, 7, capacity);
        xe_gpu_int_arg(k, 8, window);
        xe_mellum_launch(e, k, rows, XE_MELLUM_KV_HEADS);
        return;
    }
    ze_kernel_handle_t k = g->attention_pack;
    xe_gpu_pointer_arg(k, 0, kc);
    xe_gpu_pointer_arg(k, 1, vc);
    xe_gpu_pointer_arg(k, 2, kn);
    xe_gpu_pointer_arg(k, 3, vn);
    xe_gpu_pointer_arg(k, 4, packed);
    xe_gpu_int_arg(k, 5, origin);
    xe_gpu_int_arg(k, 6, count);
    xe_gpu_int_arg(k, 7, pitch);
    xe_gpu_int_arg(k, 8, pos);
    xe_gpu_int_arg(k, 9, capacity);
    xe_mellum_launch(e, k, pitch / 16, XE_MELLUM_KV_HEADS);

    k = g->attention_packed;
    xe_gpu_pointer_arg(k, 0, q);
    xe_gpu_pointer_arg(k, 1, packed);
    xe_gpu_pointer_arg(k, 2, out);
    xe_gpu_int_arg(k, 3, origin);
    xe_gpu_int_arg(k, 4, pitch);
    xe_gpu_int_arg(k, 5, pos);
    xe_gpu_int_arg(k, 6, window);
    xe_mellum_launch(e, k, rows, XE_MELLUM_KV_HEADS);
}

static void xe_mellum_gpu_attention(xe_session *s, const xe_mellum_gpu_workspace *w,
                                    int layer, int rows, int pos) {
    xe_engine *e = s->engine;
    const xe_mellum_layer *l = &e->mellum->layers[layer];
    const struct xe_mellum_gpu *g = e->mellum->gpu;
    int global = layer % XE_MELLUM_GLOBAL_STRIDE == XE_MELLUM_GLOBAL_STRIDE - 1;
    int window = global ? 0 : XE_MELLUM_WINDOW;
    int capacity = !global && window < e->context ? window : e->context;
    int full_before = layer / XE_MELLUM_GLOBAL_STRIDE;
    int local = global ? full_before : layer - full_before;
    size_t offset = (size_t)local * capacity * XE_MELLUM_KV;
    _Float16 *k_cache = (global ? s->global_k : s->swa_k) + offset;
    _Float16 *v_cache = (global ? s->global_v : s->swa_v) + offset;

    xe_mellum_gpu_norm(e, w->hidden, l->attn_norm, w->norm, NULL, rows);
    const _Float16 *qkv_input = xe_mellum_gpu_quantize(e, w->norm, w->packed,
                                                       rows, XE_MELLUM_EMBD);
    xe_mellum_gpu_dense(e, l->q, qkv_input, w->q, rows, XE_MELLUM_QUERY, XE_MELLUM_EMBD);
    xe_mellum_gpu_dense(e, l->k, qkv_input, w->k, rows, XE_MELLUM_KV, XE_MELLUM_EMBD);
    xe_mellum_gpu_dense(e, l->v, qkv_input, w->v, rows, XE_MELLUM_KV, XE_MELLUM_EMBD);

    ze_kernel_handle_t k = g->qkv;
    xe_gpu_pointer_arg(k, 0, w->q);
    xe_gpu_pointer_arg(k, 1, w->k);
    xe_gpu_pointer_arg(k, 2, w->v);
    xe_gpu_pointer_arg(k, 3, l->q_norm);
    xe_gpu_pointer_arg(k, 4, l->k_norm);
    xe_gpu_pointer_arg(k, 5, w->rope[global]);
    xe_gpu_pointer_arg(k, 6, w->k_new);
    xe_gpu_pointer_arg(k, 7, w->v_new);
    xe_mellum_launch(e, k, (XE_MELLUM_HEADS + 2 * XE_MELLUM_KV_HEADS) / 8, rows);

    xe_mellum_attention_heads(e, w->q, k_cache, v_cache, w->k_new, w->v_new,
                              w->attention, w->packed, w->packed_elements,
                              rows, pos, capacity, window);

    k = g->kv_commit;
    xe_gpu_pointer_arg(k, 0, w->k_new);
    xe_gpu_pointer_arg(k, 1, w->v_new);
    xe_gpu_pointer_arg(k, 2, k_cache);
    xe_gpu_pointer_arg(k, 3, v_cache);
    xe_gpu_int_arg(k, 4, pos);
    xe_gpu_int_arg(k, 5, capacity);
    xe_mellum_launch(e, k, rows, 1);

    const _Float16 *o_input = xe_mellum_gpu_quantize(e, w->attention, w->packed,
                                                     rows, XE_MELLUM_QUERY);
    xe_mellum_gpu_dense(e, l->o, o_input, w->projection, rows, XE_MELLUM_EMBD, XE_MELLUM_QUERY);
    k = g->residual;
    xe_gpu_pointer_arg(k, 0, w->hidden);
    xe_gpu_pointer_arg(k, 1, w->projection);
    xe_mellum_launch(e, k, rows, 1);
}

static void xe_mellum_gpu_moe(xe_engine *e, const xe_mellum_gpu_workspace *w, int layer, int rows) {
    const xe_mellum_layer *l = &e->mellum->layers[layer];
    const struct xe_mellum_gpu *g = e->mellum->gpu;
    int routes = rows * XE_MELLUM_TOP;
    int groups = (routes + 127) / 128;
    xe_mellum_gpu_norm(e, w->hidden, l->ffn_norm, w->norm, w->router_input, rows);

    ze_kernel_handle_t k = g->router;
    xe_gpu_pointer_arg(k, 0, w->router_input);
    xe_gpu_pointer_arg(k, 1, l->router);
    xe_gpu_pointer_arg(k, 2, w->logits);
    xe_gpu_int_arg(k, 3, rows);
    xe_mellum_launch(e, k, (rows + 15) / 16, XE_MELLUM_EXPERTS / 16);

    k = g->top8;
    xe_gpu_pointer_arg(k, 0, w->logits);
    xe_gpu_pointer_arg(k, 1, w->experts);
    xe_gpu_pointer_arg(k, 2, w->route_weights);
    xe_gpu_int_arg(k, 3, rows);
    xe_mellum_launch(e, k, (rows + 7) / 8, 1);

    k = g->route_reset;
    xe_gpu_pointer_arg(k, 0, w->counts);
    xe_mellum_launch(e, k, 1, 1);

    k = g->route_count;
    xe_gpu_pointer_arg(k, 0, w->experts);
    xe_gpu_pointer_arg(k, 1, w->counts);
    xe_gpu_int_arg(k, 2, routes);
    xe_mellum_launch(e, k, groups, 1);

    k = g->route_tiles;
    xe_gpu_pointer_arg(k, 0, w->counts);
    xe_gpu_pointer_arg(k, 1, w->offsets);
    xe_gpu_pointer_arg(k, 2, w->cursor);
    xe_gpu_pointer_arg(k, 3, w->tiles);
    xe_gpu_pointer_arg(k, 4, w->grids);
    xe_mellum_launch(e, k, 1, 1);
    xe_ze_check("zeCommandListAppendBarrier Mellum indirect grids",
                zeCommandListAppendBarrier(e->gpu.commands, NULL, 0, NULL));

    k = g->route_scatter;
    xe_gpu_pointer_arg(k, 0, w->experts);
    xe_gpu_pointer_arg(k, 1, w->cursor);
    xe_gpu_pointer_arg(k, 2, w->packed_to_route);
    xe_gpu_pointer_arg(k, 3, w->route_to_packed);
    xe_gpu_int_arg(k, 4, routes);
    xe_mellum_launch(e, k, groups, 1);

    const _Float16 *route_input = xe_mellum_gpu_quantize(e, w->norm, w->expert_input,
                                                        rows, XE_MELLUM_EMBD);
    k = g->route_pack;
    xe_gpu_pointer_arg(k, 0, route_input);
    xe_gpu_pointer_arg(k, 1, w->packed);
    xe_gpu_pointer_arg(k, 2, w->packed_to_route);
    xe_mellum_launch(e, k, routes, 1);

    k = g->gate_up;
    xe_gpu_pointer_arg(k, 0, l->gate);
    xe_gpu_pointer_arg(k, 1, l->up);
    xe_gpu_pointer_arg(k, 2, w->packed);
    xe_gpu_pointer_arg(k, 3, w->expert_input);
    xe_gpu_pointer_arg(k, 4, w->tiles);
    xe_gpu_pointer_arg(k, 5, w->offsets);
    xe_mellum_launch_indirect(e, k, &w->grids->gate_up);
    e->mellum->gpu->gate_up_calls++;

    const _Float16 *down_input = xe_mellum_gpu_quantize(e, w->expert_input, w->packed,
                                                        routes, XE_MELLUM_FFN);
    k = g->down;
    xe_gpu_pointer_arg(k, 0, l->down);
    xe_gpu_pointer_arg(k, 1, down_input);
    xe_gpu_pointer_arg(k, 2, w->expert_output);
    xe_gpu_pointer_arg(k, 3, w->tiles);
    xe_gpu_pointer_arg(k, 4, w->offsets);
    xe_mellum_launch_indirect(e, k, &w->grids->down);
    e->mellum->gpu->down_calls++;

    k = g->moe_residual;
    xe_gpu_pointer_arg(k, 0, w->hidden);
    xe_gpu_pointer_arg(k, 1, w->expert_output);
    xe_gpu_pointer_arg(k, 2, w->route_weights);
    xe_gpu_pointer_arg(k, 3, w->route_to_packed);
    xe_mellum_launch(e, k, rows, 1);
}

static void xe_mellum_gpu_workspace_prepare(xe_session *s, xe_mellum_gpu_workspace *w,
                                            int rows, int pos) {
    xe_engine *e = s->engine;
    size_t bytes = xe_mellum_gpu_layout(w, NULL, rows, 0);
    size_t attention_elements = 0;
    void *next = NULL;
    int end = pos + rows;

    if (e->mellum->gpu->attention_pack && rows > 1 &&
        xe_mellum_attention_packed_elements(xe_mellum_attention_packed_pitch(end)) > w->packed_elements) {
        /* Reserve larger buckets only when the routed activation buffer is too small. */
        int bucket = 16;
        while (bucket < end) bucket *= 2;
        if (bucket > e->context) bucket = e->context;
        attention_elements = xe_mellum_attention_packed_elements(xe_mellum_attention_packed_pitch(bucket));
        size_t expanded_bytes = xe_mellum_gpu_layout(w, NULL, rows, attention_elements);
        if (expanded_bytes > s->prefill_workspace_size)
            next = xe_alloc_impl(e, expanded_bytes, XE_MEM_SHARED, true);
        if (next || expanded_bytes <= s->prefill_workspace_size)
            bytes = expanded_bytes;
        else
            attention_elements = 0;
    }
    if (!next && bytes > s->prefill_workspace_size)
        next = xe_alloc(e, bytes, XE_MEM_SHARED);
    if (next) {
        xe_free(e, s->prefill_workspace, XE_MEM_SHARED);
        s->prefill_workspace = next;
        s->prefill_workspace_size = bytes;
    }
    xe_mellum_gpu_layout(w, s->prefill_workspace, rows, attention_elements);
}

static void xe_mellum_gpu_prefill(xe_session *s, const int32_t *tokens,
                                  int rows, int pos, int want_logits) {
    xe_engine *e = s->engine;
    xe_mellum_gpu_workspace w;
    if (rows <= 0 || rows > XE_MELLUM_GPU_MAX_ROWS || pos < 0 || rows > e->context - pos)
        xe_fatal("invalid Mellum GPU batch of %d rows at %d", rows, pos);
    xe_mellum_gpu_workspace_prepare(s, &w, rows, pos);
    memcpy(w.tokens, tokens, (size_t)rows * sizeof *tokens);

    for (int global = 0; global < 2; ++global) {
        for (int d = 0; d < XE_MELLUM_HEAD_DIM / 2; ++d) {
            float frequency = xe_mellum_rope_freq(global, d);
            for (int row = 0; row < rows; ++row) {
                float *rope = w.rope[global] + (size_t)row * XE_MELLUM_HEAD_DIM;
                xe_mellum_rope_sincos(global, pos + row, frequency,
                                     rope + d, rope + d + XE_MELLUM_HEAD_DIM / 2);
            }
        }
    }

    ze_kernel_handle_t k = e->mellum->gpu->embed;
    xe_gpu_pointer_arg(k, 0, e->mellum->embedding);
    xe_gpu_pointer_arg(k, 1, w.tokens);
    xe_gpu_pointer_arg(k, 2, w.hidden);
    xe_mellum_launch(e, k, rows, 1);
    for (int layer = 0; layer < XE_MELLUM_LAYERS; ++layer) {
        xe_mellum_gpu_attention(s, &w, layer, rows, pos);
        xe_mellum_gpu_moe(e, &w, layer, rows);
        if (s->layer_observer) {
            xe_gpu_wait(e);
            for (int row = 0; row < rows; ++row)
                s->layer_observer(s->layer_observer_user, layer, pos + row,
                                  w.hidden + (size_t)row * XE_MELLUM_EMBD, XE_MELLUM_EMBD);
        }
    }

    const float *last = w.hidden + (size_t)(rows - 1) * XE_MELLUM_EMBD;
    if (want_logits) {
        xe_mellum_gpu_norm(e, last, e->mellum->out_norm, w.norm, NULL, 1);
        const _Float16 *out_input = xe_mellum_gpu_quantize(e, w.norm, w.packed, 1,
                                                            XE_MELLUM_EMBD);
        xe_mellum_gpu_dense(e, e->mellum->output, out_input, s->logits, 1,
                            XE_MELLUM_VOCAB, XE_MELLUM_EMBD);
    }
    xe_gpu_wait(e);
    e->mellum->gpu->batches++;
    e->mellum->gpu->rows += rows;
}
