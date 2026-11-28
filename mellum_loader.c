/* Included by xenolith.c with the common GGUF reader and Level Zero allocator. */
static void xe_mellum_metadata(xe_engine *e, xe_cur *c, const char *path) {
    static const struct {
        const char *key;
        uint32_t type;
        double number;
        const char *string;
    } rules[] = {
        {"general.architecture", XE_T_STRING, 0, "mellum"},
        {"mellum.block_count", XE_T_U32, XE_MELLUM_LAYERS, NULL},
        {"mellum.context_length", XE_T_U32, XE_MELLUM_CONTEXT, NULL},
        {"mellum.embedding_length", XE_T_U32, XE_MELLUM_EMBD, NULL},
        {"mellum.attention.head_count", XE_T_U32, XE_MELLUM_HEADS, NULL},
        {"mellum.attention.head_count_kv", XE_T_U32, XE_MELLUM_KV_HEADS, NULL},
        {"mellum.attention.key_length", XE_T_U32, XE_MELLUM_HEAD_DIM, NULL},
        {"mellum.attention.value_length", XE_T_U32, XE_MELLUM_HEAD_DIM, NULL},
        {"mellum.attention.layer_norm_rms_epsilon", XE_T_F32, XE_MELLUM_EPSILON, NULL},
        {"mellum.attention.sliding_window", XE_T_U32, XE_MELLUM_WINDOW, NULL},
        {"mellum.rope.freq_base", XE_T_F32, 500000, NULL},
        {"mellum.rope.freq_base_swa", XE_T_F32, 500000, NULL},
        {"mellum.rope.scaling.type", XE_T_STRING, 0, "yarn"},
        {"mellum.rope.scaling.factor", XE_T_F32, 16, NULL},
        {"mellum.rope.scaling.original_context_length", XE_T_U32, 8192, NULL},
        {"mellum.rope.scaling.yarn_attn_factor", XE_T_F32, 1.2772588729858398f, NULL},
        {"mellum.rope.scaling.yarn_beta_fast", XE_T_F32, 32, NULL},
        {"mellum.rope.scaling.yarn_beta_slow", XE_T_F32, 1, NULL},
        {"mellum.expert_count", XE_T_U32, XE_MELLUM_EXPERTS, NULL},
        {"mellum.expert_used_count", XE_T_U32, XE_MELLUM_TOP, NULL},
        {"mellum.expert_feed_forward_length", XE_T_U32, XE_MELLUM_FFN, NULL},
        {"mellum.expert_weights_norm", XE_T_BOOL, 1, NULL},
        {"tokenizer.ggml.model", XE_T_STRING, 0, "gpt2"},
        {"tokenizer.ggml.pre", XE_T_STRING, 0, "mellum2"},
        {"tokenizer.ggml.bos_token_id", XE_T_U32, 0, NULL},
        {"tokenizer.ggml.eos_token_id", XE_T_U32, 28, NULL},
        {"tokenizer.ggml.unknown_token_id", XE_T_U32, 0, NULL},
        {"tokenizer.ggml.padding_token_id", XE_T_U32, 0, NULL},
        {"tokenizer.ggml.add_bos_token", XE_T_BOOL, 0, NULL},
        {"tokenizer.ggml.add_eos_token", XE_T_BOOL, 0, NULL},
    };
    bool seen[sizeof rules / sizeof *rules] = {0};
    bool pattern = false;
    e->alignment = 32;
    for (uint64_t i = 0; i < e->n_kv; i++) {
        xe_str key = xe_read_str(c);
        uint32_t type = xe_u32(c);
        size_t j = 0;
        while (j < sizeof rules / sizeof *rules && !xe_str_eq(key, rules[j].key)) j++;
        if (j < sizeof rules / sizeof *rules) {
            const char *k = rules[j].key;
            if (seen[j] || type != rules[j].type)
                xe_fatal("%s: duplicate or invalid GGUF key %s", path, k);
            if (type == XE_T_STRING) {
                xe_str value = xe_read_str(c);
                if (!xe_str_eq(value, rules[j].string))
                    xe_fatal("%s: unsupported value for %s", path, k);
            } else {
                double v;
                if (type == XE_T_F32) v = xe_f32(c);
                else if (type == XE_T_BOOL) v = xe_u8(c);
                else v = xe_u32(c);
                if (v != rules[j].number) xe_fatal("%s: unsupported %s=%g", path, k, v);
            }
            seen[j] = true;
        } else if (XE_KEY("mellum.attention.sliding_window_pattern")) {
            xe_expect_array_header(c, type, XE_T_BOOL, XE_MELLUM_LAYERS, "sliding_window_pattern");
            if (pattern) xe_fatal("%s: duplicate attention pattern", path);
            for (int l = 0; l < XE_MELLUM_LAYERS; l++)
                if (xe_u8(c) != (l % XE_MELLUM_GLOBAL_STRIDE != XE_MELLUM_GLOBAL_STRIDE - 1)) xe_fatal("%s: invalid attention pattern", path);
            pattern = true;
        } else if (XE_KEY("general.name")) {
            xe_str v = xe_expect_string(c, type, "general.name");
            if (e->name || !(e->name = strndup(v.p, v.len))) xe_fatal("%s: invalid name", path);
        } else if (XE_KEY("general.alignment")) {
            e->alignment = xe_expect_u32(c, type, "general.alignment");
            if (!e->alignment || (e->alignment & (e->alignment - 1)))
                xe_fatal("%s: invalid alignment", path);
        } else if (XE_KEY("tokenizer.chat_template")) {
            e->chat_template = xe_expect_string(c, type, "tokenizer.chat_template");
        } else if (XE_KEY("tokenizer.ggml.tokens") || XE_KEY("tokenizer.ggml.merges") ||
                   XE_KEY("tokenizer.ggml.token_type")) {
            bool merges = XE_KEY("tokenizer.ggml.merges");
            bool types = XE_KEY("tokenizer.ggml.token_type");
            xe_cur header = *c;
            xe_expect_array_header(&header, type, types ? XE_T_I32 : XE_T_STRING,
                                   merges ? 98013 : XE_MELLUM_VOCAB, "Mellum tokenizer array");
            const void **v = types ? &e->tok_token_type : merges ? &e->tok_merges : &e->tok_tokens;
            uint64_t *n = types ? &e->tok_token_type_count : merges ? &e->tok_merges_count : &e->tok_tokens_count;
            if (*v) xe_fatal("%s: duplicate tokenizer array", path);
            xe_capture_array(c, type, "Mellum tokenizer", v, n);
        } else {
            xe_skip_value(c, type);
        }
    }
    for (size_t i = 0; i < sizeof rules / sizeof *rules; i++)
        if (!seen[i]) xe_fatal("%s: missing %s", path, rules[i].key);
    if (!pattern || !e->tok_tokens || !e->tok_merges || !e->tok_token_type || !e->chat_template.len)
        xe_fatal("%s: incomplete Mellum metadata", path);
    e->eos_id = e->eot_id = 28;
    e->bos_id = e->unk_id = e->pad_id = 0;
}

typedef struct {
    void *target;
    uint64_t offset;
    size_t size;
    int blocks, columns, experts;
    int packed_bytes;
} xe_mellum_bind_rec;

static inline __m256i xe_mellum_expand_mx(__m128i packed);

/* Each byte in the sign plane describes one position in char4. */
static inline uint32_t xe_mellum_mx_sign_plane(uint32_t signs) {
    uint32_t plane = 0;
    for (unsigned j = 0; j < 4; ++j) {
        uint32_t x = (signs >> j) & 0x11111111u;
        x = (x | (x >> 3)) & 0x03030303u;
        x = (x | (x >> 6)) & 0x000f000fu;
        x = (x | (x >> 12)) & 0xffu;
        plane |= x << (8 * j);
    }
    return plane;
}

static void xe_mellum_pack_weights(uint8_t *dst, const uint8_t *src,
                                   int columns, int blocks, int experts, int packed_bytes) {
    const int bytes = packed_bytes == 34 ? 34 : 17;
    const __m128i mask = _mm_set1_epi8(15);
    /* Down uses signed nibbles with three spare codes for 8, 12 and -12. */
    const __m128i codes = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 5, 7,
                                        0, 15, 14, 13, 12, 10, 8, 11);
    for (int e = 0; e < experts; ++e) {
        for (int col = 0; col < columns; col += 64) {
            for (int b = 0; b < blocks; ++b) {
                for (int lane = 0; lane < 64; ++lane) {
                    const uint8_t *block = src +
                        (((size_t)e * columns + col + lane) * blocks + b) * bytes;
                    if (packed_bytes == XE_MELLUM_MX_DOWN_BYTES) {
                        __m128i packed = _mm_loadu_si128((const __m128i *)(block + 1));
                        __m128i lo = _mm_shuffle_epi8(codes, _mm_and_si128(packed, mask));
                        __m128i hi = _mm_shuffle_epi8(codes, _mm_and_si128(_mm_srli_epi16(packed, 4), mask));
                        uint32_t words[4];
                        _mm_storeu_si128((__m128i *)words, _mm_or_si128(lo, _mm_slli_epi16(hi, 4)));
                        for (int k = 0; k < 4; ++k)
                            memcpy(dst + (k * 64 + lane) * 4, words + k, 4);
                        dst[16 * 64 + lane] = block[0];
                    } else if (packed_bytes == XE_MELLUM_MX_GATE_BYTES) {
                        __m256i decoded = xe_mellum_expand_mx(_mm_loadu_si128((const __m128i *)(block + 1)));
                        __m128i lo = _mm_and_si128(_mm256_castsi256_si128(decoded), mask);
                        __m128i hi = _mm_and_si128(_mm256_extracti128_si256(decoded, 1), mask);
                        __m128i nibbles = _mm_or_si128(lo, _mm_slli_epi16(hi, 4));
                        uint32_t words[4];
                        _mm_storeu_si128((__m128i *)words, nibbles);
                        for (int k = 0; k < 4; ++k)
                            memcpy(dst + (k * 64 + lane) * 4, words + k, 4);
                        uint32_t signs = xe_mellum_mx_sign_plane((uint32_t)_mm256_movemask_epi8(decoded));
                        memcpy(dst + (4 * 64 + lane) * 4, &signs, 4);
                        dst[20 * 64 + lane] = block[0];
                    } else {
                        memcpy(dst + 32 * 64 + 2 * lane, block, 2);
                        for (int k = 0; k < 8; ++k)
                            memcpy(dst + (k * 64 + lane) * 4, block + 2 + 4 * k, 4);
                    }
                }
                dst += 64 * packed_bytes;
            }
        }
    }
}

static int xe_mellum_offset_order(const void *a, const void *b) {
    const xe_mellum_bind_rec *x = a, *y = b;
    return (x->offset > y->offset) - (x->offset < y->offset);
}

static void xe_mellum_directory(xe_engine *e, xe_cur *c, const char *path,
                                xe_mellum_bind_rec recs[XE_MELLUM_TENSORS]) {
    enum { F32 = 0, Q8 = 8, MX = 39 };
    static const struct {
        const char *name;
        unsigned type, dims[3];
        size_t field;
        int packed_bytes;
    } specs[] = {
#define MODEL(k,t,a,b,f) {k, t, {a,b,1}, offsetof(xe_mellum_model, f), 0}
#define LAYER(k,t,a,b,n,f) {k, t, {a,b,n}, offsetof(xe_mellum_layer, f), 0}
#define PACKED_LAYER(k,t,a,b,n,f,p) {k, t, {a,b,n}, offsetof(xe_mellum_layer, f), p}
        MODEL("token_embd.weight", Q8, XE_MELLUM_EMBD, XE_MELLUM_VOCAB, embedding),
        {"output.weight", Q8, {XE_MELLUM_EMBD, XE_MELLUM_VOCAB, 1},
         offsetof(xe_mellum_model, output), 34},
        MODEL("output_norm.weight", F32, XE_MELLUM_EMBD, 1, out_norm),
        LAYER("attn_norm.weight", F32, XE_MELLUM_EMBD, 1, 1, attn_norm),
        LAYER("attn_q_norm.weight", F32, XE_MELLUM_HEAD_DIM, 1, 1, q_norm),
        LAYER("attn_k_norm.weight", F32, XE_MELLUM_HEAD_DIM, 1, 1, k_norm),
        LAYER("ffn_norm.weight", F32, XE_MELLUM_EMBD, 1, 1, ffn_norm),
        LAYER("ffn_gate_inp.weight", F32, XE_MELLUM_EMBD, XE_MELLUM_EXPERTS, 1, router),
        PACKED_LAYER("attn_q.weight", Q8, XE_MELLUM_EMBD, XE_MELLUM_QUERY, 1, q, 34),
        PACKED_LAYER("attn_k.weight", Q8, XE_MELLUM_EMBD, XE_MELLUM_KV, 1, k, 34),
        PACKED_LAYER("attn_v.weight", Q8, XE_MELLUM_EMBD, XE_MELLUM_KV, 1, v, 34),
        PACKED_LAYER("attn_output.weight", Q8, XE_MELLUM_QUERY, XE_MELLUM_EMBD, 1, o, 34),
        PACKED_LAYER("ffn_gate_exps.weight", MX, XE_MELLUM_EMBD, XE_MELLUM_FFN, XE_MELLUM_EXPERTS, gate, XE_MELLUM_MX_GATE_BYTES),
        PACKED_LAYER("ffn_up_exps.weight", MX, XE_MELLUM_EMBD, XE_MELLUM_FFN, XE_MELLUM_EXPERTS, up, XE_MELLUM_MX_GATE_BYTES),
        PACKED_LAYER("ffn_down_exps.weight", MX, XE_MELLUM_FFN, XE_MELLUM_EMBD, XE_MELLUM_EXPERTS, down, XE_MELLUM_MX_DOWN_BYTES)
#undef MODEL
#undef LAYER
#undef PACKED_LAYER
    };
    bool seen[XE_MELLUM_TENSORS] = {0};
    for (int i = 0; i < XE_MELLUM_TENSORS; i++) {
        xe_str name = xe_read_str(c);
        char buf[96];
        if (name.len >= sizeof buf || memchr(name.p, 0, name.len))
            xe_fatal("%s: invalid tensor name", path);
        memcpy(buf, name.p, name.len);
        buf[name.len] = 0;
        char *suffix = buf;
        int layer = -1;
        if (!strncmp(buf, "blk.", 4)) {
            char *end;
            long index = strtol(buf + 4, &end, 10);
            if (index < 0 || index >= XE_MELLUM_LAYERS || end == buf + 4 || *end != '.')
                xe_fatal("%s: invalid block name %s", path, buf);
            layer = (int)index;
            suffix = end + 1;
        }
        int j = layer < 0 ? 0 : 3;
        int limit = layer < 0 ? 3 : (int)(sizeof specs / sizeof *specs);
        while (j < limit && strcmp(suffix, specs[j].name)) j++;
        if (j == limit) xe_fatal("%s: unknown Mellum tensor %s", path, buf);
        int slot = j + (layer < 0 ? 0 : layer * 12);
        if (seen[slot]) xe_fatal("%s: duplicate %s", path, buf);
        seen[slot] = true;
        unsigned rank = specs[j].dims[2] > 1 ? 3 : specs[j].dims[1] > 1 ? 2 : 1;
        if (xe_u32(c) != rank) xe_fatal("%s: invalid rank for %s", path, buf);
        size_t elements = 1;
        for (unsigned d = 0; d < rank; d++) {
            if (xe_u64(c) != specs[j].dims[d]) xe_fatal("%s: invalid shape for %s", path, buf);
            elements *= specs[j].dims[d];
        }
        unsigned type = xe_u32(c);
        if (type != specs[j].type) xe_fatal("%s: %s requires GGML type %u for MXFP4_MOE", path, buf, specs[j].type);
        char *base = layer < 0 ? (char *)e->mellum : (char *)&e->mellum->layers[layer];
        size_t bytes = type == F32 ? elements * 4 : elements / 32 * (type == Q8 ? 34 : 17);
        recs[i] = (xe_mellum_bind_rec){
            .target = base + specs[j].field,
            .offset = xe_u64(c), .size = bytes,
            .blocks = specs[j].dims[0] / 32, .columns = specs[j].dims[1],
            .experts = specs[j].dims[2], .packed_bytes = specs[j].packed_bytes,
        };
    }
    e->header_len = xe_align_up(c->pos, e->alignment);
    if (e->header_len > e->map_len) xe_fatal("%s: truncated GGUF", path);
    e->data = (const char *)e->map + e->header_len;
    size_t available = e->map_len - e->header_len;
    qsort(recs, XE_MELLUM_TENSORS, sizeof *recs, xe_mellum_offset_order);
    uint64_t end = 0;
    for (int i = 0; i < XE_MELLUM_TENSORS; i++) {
        xe_mellum_bind_rec r = recs[i];
        if (r.offset < end || r.offset % e->alignment || r.offset > available ||
            r.size > available - r.offset) xe_fatal("%s: invalid Mellum tensor extent", path);
        end = r.offset + r.size;
    }
}

static void xe_mellum_load(xe_engine *e, xe_cur *c, const char *path) {
    xe_mellum_bind_rec recs[XE_MELLUM_TENSORS];
    xe_mellum_directory(e, c, path, recs);
    xe_gpu_init(e);
    uint64_t released = e->header_len & ~UINT64_C(4095);
    for (int i = 0; i < XE_MELLUM_TENSORS; i++) {
        xe_mellum_bind_rec r = recs[i];
        int packed_bytes = e->mellum->prepacked ? r.packed_bytes : 0;
        size_t bytes = packed_bytes ? (size_t)r.columns * r.blocks * r.experts * packed_bytes : r.size;
        void *w = xe_alloc(e, bytes, XE_MEM_SHARED);
        const uint8_t *source = (const uint8_t *)e->data + r.offset;
        if (packed_bytes) {
            xe_mellum_pack_weights(w, source, r.columns, r.blocks, r.experts, packed_bytes);
        } else {
            memcpy(w, source, r.size);
        }
        e->mellum->storage[i] = w;
        memcpy(r.target, &w, sizeof w);
        xe_repack_release(e, &released, e->header_len + r.offset + r.size, path);
    }
    close(e->map_fd);
    e->map_fd = -1;
}
