#include "xenolith.c"

typedef struct { const char *name; double max_error; size_t failures; } result;

static uint32_t next_value(uint32_t *s) {
    *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s;
}

static void fill_f32(float *p, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i)
        p[i] = ((int)(next_value(&seed) % 127) - 63) * 0x1p-6f;
}

static void fill_f16(_Float16 *p, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i)
        p[i] = (_Float16)(((int)(next_value(&seed) % 127) - 63) * 0x1p-5f);
}

static void fail_value(result *r, int row, int column, double got, double want) {
    const double error = fabs(got - want);
    if (error > r->max_error) r->max_error = error;
    /* The reference is rounded to half below; allow about two half ulps. */
    const double tolerance = fmax(1e-3, 2e-3 * fabs(want));
    if ((!isfinite(got) || error > tolerance) && r->failures++ < 4)
        fprintf(stderr, "%s[%d,%d] got %.9g want %.9g (tol %.9g)\n",
                r->name, row, column, got, want, tolerance);
}

static void reference(float *out, const float *q, const _Float16 *kc,
                      const _Float16 *vc, const _Float16 *kn,
                      const _Float16 *vn, int rows, int pos, int capacity,
                      int window) {
    for (int row = 0; row < rows; ++row) {
        const int end = pos + row + 1;
        const int first = window ? (end > window ? end - window : 0) : 0;
        for (int head = 0; head < XE_MELLUM_HEADS; ++head) {
            const int kv_head = head / (XE_MELLUM_HEADS / XE_MELLUM_KV_HEADS);
            const float *query = q + (size_t)row * XE_MELLUM_QUERY +
                                 head * XE_MELLUM_HEAD_DIM;
            const int key_count = end - first;
            double scores[key_count];
            double peak = -INFINITY;
            for (int index = 0; index < key_count; ++index) {
                const int key = first + index;
                const _Float16 *k = key < pos
                    ? kc + (size_t)(key % capacity) * XE_MELLUM_KV + kv_head * XE_MELLUM_HEAD_DIM
                    : kn + (size_t)(key - pos) * XE_MELLUM_KV + kv_head * XE_MELLUM_HEAD_DIM;
                scores[index] = 0;
                for (int d = 0; d < XE_MELLUM_HEAD_DIM; ++d)
                    scores[index] += (double)query[d] * (double)k[d];
                if (scores[index] > peak) peak = scores[index];
            }
            double denom = 0;
            for (int index = 0; index < key_count; ++index)
                denom += exp(scores[index] - peak);
            for (int d = 0; d < XE_MELLUM_HEAD_DIM; ++d) {
                double sum = 0;
                for (int index = 0; index < key_count; ++index) {
                    const int key = first + index;
                    const _Float16 *v = key < pos
                        ? vc + (size_t)(key % capacity) * XE_MELLUM_KV + kv_head * XE_MELLUM_HEAD_DIM
                        : vn + (size_t)(key - pos) * XE_MELLUM_KV + kv_head * XE_MELLUM_HEAD_DIM;
                    sum += exp(scores[index] - peak) * (double)v[d];
                }
                out[(size_t)row * XE_MELLUM_QUERY + head * XE_MELLUM_HEAD_DIM + d] =
                    (float)(_Float16)(sum / denom);
            }
        }
    }
}

static int run_case(xe_engine *e, const char *name, int rows, int pos,
                    int capacity, int window, uint32_t seed, int packed_path) {
    const size_t qn = (size_t)rows * XE_MELLUM_QUERY;
    const size_t kn = (size_t)capacity * XE_MELLUM_KV;
    const size_t nn = (size_t)rows * XE_MELLUM_KV;
    const size_t guard_rows = (size_t)rows + 2;
    float *q = xe_alloc(e, qn * sizeof(*q), XE_MEM_SHARED);
    _Float16 *kc = xe_alloc(e, kn * sizeof(*kc), XE_MEM_SHARED);
    _Float16 *vc = xe_alloc(e, kn * sizeof(*vc), XE_MEM_SHARED);
    _Float16 *knew = xe_alloc(e, nn * sizeof(*knew), XE_MEM_SHARED);
    _Float16 *vnew = xe_alloc(e, nn * sizeof(*vnew), XE_MEM_SHARED);
    _Float16 *out = xe_alloc(e, guard_rows * XE_MELLUM_QUERY * sizeof(*out), XE_MEM_SHARED);
    float *ref = calloc(qn, sizeof(*ref));
    if (!q || !kc || !vc || !knew || !vnew || !out || !ref) xe_fatal("out of memory in Mellum attention test");
    fill_f32(q, qn, seed); fill_f16(kc, kn, seed + 1); fill_f16(vc, kn, seed + 2);
    fill_f16(knew, nn, seed + 3); fill_f16(vnew, nn, seed + 4);
    for (size_t i = 0; i < guard_rows * XE_MELLUM_QUERY; ++i) out[i] = (_Float16)NAN;
    reference(ref, q, kc, vc, knew, vnew, rows, pos, capacity, window);

    size_t packed_elements = 0;
    _Float16 *packed = NULL;
    if (packed_path) {
        int origin = window && pos + 1 > window ? pos + 1 - window : 0;
        int pitch = xe_mellum_attention_packed_pitch(pos + rows - origin);
        packed_elements = xe_mellum_attention_packed_elements(pitch);
        packed = xe_alloc(e, packed_elements * sizeof(*packed), XE_MEM_SHARED);
    }
    xe_mellum_attention_heads(e, q, kc, vc, knew, vnew, out, packed, packed_elements,
                              rows, pos, capacity, window);
    xe_gpu_wait(e);

    result r = {.name = name};
    for (int row = 0; row < rows; ++row)
        for (int i = 0; i < XE_MELLUM_QUERY; ++i)
            fail_value(&r, row, i, (double)out[(size_t)row * XE_MELLUM_QUERY + i], ref[(size_t)row * XE_MELLUM_QUERY + i]);
    for (size_t i = qn; i < guard_rows * XE_MELLUM_QUERY; ++i)
        if (!isnan((float)out[i]) && r.failures++ < 4)
            fprintf(stderr, "%s wrote output guard at %zu\n", name, i);
    printf("%s max_abs_error=%.9g failures=%zu\n", name, r.max_error, r.failures);
    free(ref); xe_free(e, packed, XE_MEM_SHARED); xe_free(e, out, XE_MEM_SHARED); xe_free(e, vnew, XE_MEM_SHARED);
    xe_free(e, knew, XE_MEM_SHARED); xe_free(e, vc, XE_MEM_SHARED);
    xe_free(e, kc, XE_MEM_SHARED); xe_free(e, q, XE_MEM_SHARED);
    return r.failures != 0;
}

static int test_attention_workspace(xe_engine *e) {
    if (!e->mellum->gpu->attention_pack) return 0;

    const int rows = 16;
    xe_session s = {.engine = e};
    xe_mellum_gpu_workspace w;
    const int saved_context = e->context;
    e->context = 4096;
    xe_mellum_gpu_workspace_prepare(&s, &w, rows, 0);
    size_t base_bytes = s.prefill_workspace_size;
    size_t route_elements = w.packed_elements;

    xe_mellum_gpu_workspace_prepare(&s, &w, rows, 480);
    size_t first_bytes = s.prefill_workspace_size;
    size_t needed = xe_mellum_attention_packed_elements(
        xe_mellum_attention_packed_pitch(480 + rows));
    int failed = first_bytes <= base_bytes || w.packed_elements < needed;

    xe_mellum_gpu_workspace_prepare(&s, &w, rows, 550);
    size_t grown_bytes = s.prefill_workspace_size;
    xe_mellum_gpu_workspace_prepare(&s, &w, rows, 566);
    needed = xe_mellum_attention_packed_elements(xe_mellum_attention_packed_pitch(566 + rows));
    failed |= grown_bytes <= first_bytes || s.prefill_workspace_size != grown_bytes ||
              w.packed_elements < needed;

    uint64_t saved_limit = e->gpu.max_mem_alloc_size;
    xe_relaxed_limits saved_relaxed = e->gpu.relaxed_limits;
    e->gpu.max_mem_alloc_size = grown_bytes;
    e->gpu.relaxed_limits = XE_RELAXED_NONE;
    xe_mellum_gpu_workspace_prepare(&s, &w, rows, 4096 - rows);
    e->gpu.max_mem_alloc_size = saved_limit;
    e->gpu.relaxed_limits = saved_relaxed;
    e->context = saved_context;
    needed = xe_mellum_attention_packed_elements(4096);
    failed |= s.prefill_workspace_size != grown_bytes || w.packed_elements >= needed ||
              w.packed_elements < route_elements;
    xe_free(e, s.prefill_workspace, XE_MEM_SHARED);
    printf("attention scratch growth and allocation limit %s\n", failed ? "failed" : "passed");
    return failed;
}

int main(void) {
    xe_engine *e = calloc(1, sizeof(*e));
    xe_mellum_model *model = calloc(1, sizeof(*model));
    if (!e || !model) xe_fatal("out of memory initializing Mellum attention test");
    e->mellum = model; xe_gpu_init(e);
    printf("Mellum attention backend %s\n", model->gpu->xmx ? "XMX" : "SIMD16");
    int failed = test_attention_workspace(e);
    failed |= run_case(e, "causal-no-prefix", 2, 0, 32, 0, 7, 1);
    failed |= run_case(e, "causal-boundary-15-16-17", 3, 14, 32, 0, 11, 1);
    failed |= run_case(e, "causal-multi-tile-tail", 2, 31, 64, 0, 17, 1);
    failed |= run_case(e, "swa-before-wrap", 3, 5, 8, 4, 23, 1);
    failed |= run_case(e, "swa-wrap-next-batch-gqa", 5, 13, 8, 4, 37, 1);
    failed |= run_case(e, "swa-window-33-multi-tile", 3, 97, 64, 33, 53, 1);
    failed |= run_case(e, "swa-over-window-tail", 23, 255, 16, 11, 67, 1);
    failed |= run_case(e, "swa-1024-wrap", 5, 2048, 1024, 1024, 71, 1);
    failed |= run_case(e, "causal-long-offset", 5, 7001, 8192, 0, 59, 1);
    failed |= run_case(e, "causal-direct-fallback", 3, 31, 64, 0, 17, 0);
    failed |= run_case(e, "swa-direct-fallback", 5, 13, 8, 4, 37, 0);
    failed |= run_case(e, "single-query-direct", 1, 13, 8, 4, 37, 1);
    xe_mellum_gpu_free(e); xe_gpu_destroy(e); free(model); free(e);
    return failed;
}
