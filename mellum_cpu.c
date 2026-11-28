/* Included by xenolith.c after the CPU worker and numerical helpers. */

typedef struct {
    int8_t values[XE_MELLUM_FFN];
    _Float16 scales[XE_MELLUM_FFN / 32];
    int16_t sums[XE_MELLUM_FFN / 32];
} xe_mellum_expert_input;

struct xe_mellum_cpu {
    float hidden[XE_MELLUM_EMBD];
    float norm[XE_MELLUM_EMBD];
    float q[XE_MELLUM_QUERY];
    float k[XE_MELLUM_KV];
    float v[XE_MELLUM_KV];
    float attention[XE_MELLUM_QUERY];
    float projected[XE_MELLUM_EMBD];
    float routes[XE_MELLUM_EXPERTS];
    int experts[XE_MELLUM_TOP];
    float weights[XE_MELLUM_TOP];
    int8_t values[XE_MELLUM_QUERY];
    _Float16 scales[XE_MELLUM_QUERY / 32];
    int16_t sums[XE_MELLUM_QUERY / 32];
    xe_mellum_expert_input expert_input[XE_MELLUM_TOP];
    float rope_freq[2][XE_MELLUM_HEAD_DIM / 2];
    float rope_cos[2][XE_MELLUM_HEAD_DIM / 2];
    float rope_sin[2][XE_MELLUM_HEAD_DIM / 2];
    float scores[];
};

static float xe_mellum_rope_freq(int global, int frequency) {
    const float base = 500000.0f;
    const float rotations = 8192.0f / 6.283185307179586f;
    const float correction = XE_MELLUM_HEAD_DIM / (2.0f * logf(base));
    float inv = powf(base, -2.0f * frequency / XE_MELLUM_HEAD_DIM);
    if (global) {
        float low = floorf(correction * logf(rotations / 32.0f));
        float high = ceilf(correction * logf(rotations));
        float interpolation = fminf(1.0f, fmaxf(0.0f, (frequency - low) / (high - low)));
        inv *= 1.0f - interpolation * (15.0f / 16.0f);
    }
    return inv;
}

static void xe_mellum_rope_sincos(int global, int pos, float frequency,
                                   float *cosine, float *sine) {
    float angle = pos * frequency;
    float scale = global ? 1.2772588729858398f : 1.0f;
    *cosine = cosf(angle) * scale;
    *sine = sinf(angle) * scale;
}

static void __attribute__((unused)) xe_mellum_rope_pair(int global, int pos, int frequency,
                                                        float *cosine, float *sine) {
    xe_mellum_rope_sincos(global, pos, xe_mellum_rope_freq(global, frequency), cosine, sine);
}

static void xe_mellum_cpu_session_init(xe_session *s) {
    size_t scores = (size_t)s->engine->context * XE_MELLUM_HEADS;
    s->mellum_cpu = xe_alloc(s->engine, sizeof(*s->mellum_cpu) + scores * sizeof(float),
                              XE_MEM_HOST);
    for (int global = 0; global < 2; global++)
        for (int i = 0; i < XE_MELLUM_HEAD_DIM / 2; i++)
            s->mellum_cpu->rope_freq[global][i] = xe_mellum_rope_freq(global, i);
}

static void xe_mellum_cpu_session_free(xe_session *s) {
    xe_free(s->engine, s->mellum_cpu, XE_MEM_HOST);
}

static xe_q8 xe_mellum_cpu_main_input(struct xe_mellum_cpu *cpu) {
    return (xe_q8){ .qs = cpu->values, .d = cpu->scales, .sigma = cpu->sums,
                    .n = XE_MELLUM_QUERY };
}

static xe_q8 xe_mellum_cpu_expert_input(xe_mellum_expert_input *input) {
    return (xe_q8){ .qs = input->values, .d = input->scales, .sigma = input->sums,
                    .n = XE_MELLUM_FFN };
}

static inline float xe_mellum_half_scale(const uint8_t *block) {
    uint16_t bits;
    memcpy(&bits, block, sizeof(bits));
    return _cvtsh_ss(bits);
}

static inline float xe_mellum_mx_scale(uint8_t exponent) {
    /* The E2M1 lookup doubles each value so the block scale is halved. */
    uint32_t bits = exponent < 2 ? 0x00200000u << exponent :
                                   (uint32_t)(exponent - 1) << 23;
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    return scale;
}

static inline int xe_mellum_dot_bytes(__m256i weight, const int8_t *input) {
    __m256i q = _mm256_loadu_si256((const __m256i *)input);
    /* VNNI uses an unsigned first operand. Q8 activations fit in [-127, 127]. */
    __m256i value = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                                       _mm256_abs_epi8(weight), _mm256_sign_epi8(q, weight));
    return xe_hsum8_i32(value);
}

static float xe_mellum_q8_dot(const uint8_t *row, const xe_q8 *input, int blocks) {
    float sum = 0.0f;
    for (int b = 0; b < blocks; b++, row += 34) {
        __m256i weight = _mm256_loadu_si256((const __m256i *)(row + 2));
        int dot = xe_mellum_dot_bytes(weight, input->qs + 32 * b);
        sum += (xe_mellum_half_scale(row) * (float)input->d[b]) * dot;
    }
    return sum;
}

static inline __m256i xe_mellum_expand_mx(__m128i packed) {
    const __m128i values = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(15);
    __m128i lo = _mm_shuffle_epi8(values, _mm_and_si128(packed, mask));
    __m128i hi = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(packed, 4), mask));
    return _mm256_set_m128i(hi, lo);
}

static float xe_mellum_mx_dot(const uint8_t *row, const xe_q8 *input, int blocks) {
    float sum = 0.0f;
    for (int b = 0; b < blocks; b++, row += 17) {
        __m128i packed = _mm_loadu_si128((const __m128i *)(row + 1));
        int dot = xe_mellum_dot_bytes(xe_mellum_expand_mx(packed), input->qs + 32 * b);
        sum += (xe_mellum_mx_scale(row[0]) * (float)input->d[b]) * dot;
    }
    return sum;
}

/* The prepacked Q8 layout puts adjacent output rows in adjacent dwords. */
static void xe_mellum_prepacked_q8_dot8(const uint8_t *weights, size_t row,
                                        const xe_q8 *input, int blocks, float *out) {
    const int lane = row % 64;
    const uint8_t *block = weights + (row - lane) * blocks * 34;
    const __m256i sign = _mm256_set1_epi8((char)0x80);
    __m256 sum = _mm256_setzero_ps();
    for (int b = 0; b < blocks; b++, block += 64 * 34) {
        /* VNNI consumes unsigned weights, so correct for the bias of 128. */
        __m256i dot = _mm256_set1_epi32(-128 * (int)input->sigma[b]);
        for (int k = 0; k < 8; ++k) {
            int32_t activation = (int32_t)xe_load_u32(input->qs + b * 32 + k * 4);
            const __m256i weight = _mm256_loadu_si256(
                (const __m256i *)(block + (k * 64 + lane) * 4));
            dot = _mm256_dpbusd_epi32(dot, _mm256_xor_si256(weight, sign),
                                      _mm256_set1_epi32(activation));
        }
        const __m128i half = _mm_loadu_si128((const __m128i *)(block + 32 * 64 + 2 * lane));
        const __m256 scale = _mm256_mul_ps(_mm256_cvtph_ps(half),
                                            _mm256_set1_ps((float)input->d[b]));
        sum = _mm256_add_ps(sum, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(dot)));
    }
    _mm256_storeu_ps(out, sum);
}

/* The SIMD64 layout stores adjacent outputs contiguously in each word plane.
 * Accumulate eight independent output rows in order across the K32 blocks. */
static inline __attribute__((always_inline)) __m256 xe_mellum_prepacked_mx_dot8(
        const uint8_t *weights, size_t row, const xe_q8 *input, int blocks, int packed_bytes) {
    const bool compact = packed_bytes == XE_MELLUM_MX_DOWN_BYTES;
    const int lane = row & 63;
    const uint8_t *block = weights + (row - lane) * blocks * packed_bytes;
    const __m256i nibble = _mm256_set1_epi32(0x0f0f0f0f);
    const __m256i bias_bit = _mm256_set1_epi32(0x10101010);
    const __m128i values = _mm_setr_epi8(16, 17, 18, 19, 20, 24, 22, 28,
                                           8,  0, 10,  4, 12, 13, 14, 15);
    const __m256i lut = _mm256_broadcastsi128_si256(values);
    const __m256i one = _mm256_set1_epi32(1);
    __m256 sum = _mm256_setzero_ps();

    /* Two eight-row dots share each cache line of a gate or up weight plane. */
    enum { PREFETCH_BLOCKS = 4, PLANE_BYTES = 64 * 4 };
    const int prefetch_end = !compact && lane % 16 == 0 ? blocks - PREFETCH_BLOCKS : 0;
    for (int b = 0; b < blocks; ++b, block += 64 * packed_bytes) {
        if (b < prefetch_end) {
            const uint8_t *future = block + PREFETCH_BLOCKS * 64 * packed_bytes;
            #pragma GCC unroll 5
            for (int plane = 0; plane < 5; ++plane)
                __builtin_prefetch(future + lane * 4 + plane * PLANE_BYTES, 0, 3);
            if (lane == 0) __builtin_prefetch(future + 5 * PLANE_BYTES, 0, 3);
        }
        const uint8_t *words = block + lane * 4;
        __m256i signs = compact ? _mm256_setzero_si256()
                                : _mm256_loadu_si256((const __m256i *)(words + 4 * 64 * 4));
        __m256i positive = _mm256_xor_si256(signs, _mm256_set1_epi32(-1));
        __m256i lo_signs = _mm256_slli_epi32(positive, 4);
        __m256i integer = _mm256_set1_epi32(-16 * (int)input->sigma[b]);
        const int8_t *q = input->qs + b * 32;
        #pragma GCC unroll 4
        for (int chunk = 0; chunk < 4; ++chunk) {
            __m256i packed = _mm256_loadu_si256((const __m256i *)(words + chunk * 64 * 4));
            __m256i lo = _mm256_and_si256(packed, nibble);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble);
            if (compact) {
                lo = _mm256_shuffle_epi8(lut, lo);
                hi = _mm256_shuffle_epi8(lut, hi);
            } else {
                /* Adding 16 sets bit 4 only for nonnegative weights. */
                lo = _mm256_or_si256(lo, _mm256_and_si256(_mm256_srli_epi32(lo_signs, chunk), bias_bit));
                hi = _mm256_or_si256(hi, _mm256_and_si256(_mm256_srli_epi32(positive, chunk), bias_bit));
            }
            __m256i qlo = _mm256_set1_epi32((int)xe_load_u32(q + chunk * 4));
            __m256i qhi = _mm256_set1_epi32((int)xe_load_u32(q + chunk * 4 + 16));
            integer = _mm256_dpbusd_epi32(integer, lo, qlo);
            integer = _mm256_dpbusd_epi32(integer, hi, qhi);
        }
        const uint8_t *exp = block + (packed_bytes - 1) * 64 + lane;
        __m256i exponents = _mm256_cvtepu8_epi32(_mm_loadu_si64(exp));
        __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(exponents, one), 23);
        __m256i subnormal = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), exponents);
        __m256 block_scale = _mm256_castsi256_ps(_mm256_blendv_epi8(normal, subnormal,
            _mm256_cmpgt_epi32(_mm256_set1_epi32(2), exponents)));
        __m256 scale = _mm256_mul_ps(block_scale, _mm256_set1_ps((float)input->d[b]));
        sum = _mm256_add_ps(sum, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(integer)));
    }
    return sum;
}

static void xe_mellum_embedding(const xe_mellum_model *model, int32_t token, float *hidden) {
    const uint8_t *row = model->embedding + (size_t)token * (XE_MELLUM_EMBD / 32) * 34;
    for (int b = 0; b < XE_MELLUM_EMBD / 32; b++, row += 34) {
        float scale = xe_mellum_half_scale(row);
        for (int j = 0; j < 32; j++)
            hidden[32 * b + j] = scale * (int8_t)row[2 + j];
    }
}

typedef struct {
    const uint8_t *weight;
    float *out;
    int rows;
} xe_mellum_projection;

typedef struct {
    xe_mellum_projection projections[3];
    int count;
    int blocks;
} xe_mellum_project_args;

static void xe_mellum_project_phase(xe_session *s, const void *opaque, int worker, int workers) {
    const xe_mellum_project_args *args = opaque;
    xe_q8 input = xe_mellum_cpu_main_input(s->mellum_cpu);
    int total = 0;
    for (int i = 0; i < args->count; i++)
        total += args->projections[i].rows;
    bool prepacked = s->engine->mellum->prepacked;
    /* All prepacked projections consist of complete 64-row tiles. */
    int step = prepacked ? 8 : 1;
    int begin = (total / step * worker / workers) * step;
    int end = (total / step * (worker + 1) / workers) * step;
    int row_bytes = args->blocks * 34;
    for (int i = 0; i < args->count; i++) {
        const xe_mellum_projection *op = &args->projections[i];
        int lo = begin > 0 ? begin : 0;
        int hi = end < op->rows ? end : op->rows;
        if (prepacked) {
            for (int row = lo; row < hi; row += 8)
                xe_mellum_prepacked_q8_dot8(op->weight, row, &input, args->blocks, op->out + row);
        } else {
            for (int row = lo; row < hi; row++)
                op->out[row] = xe_mellum_q8_dot(op->weight + (size_t)row * row_bytes, &input, args->blocks);
        }
        begin -= op->rows;
        end -= op->rows;
    }
}

static void xe_mellum_project(xe_session *s, const uint8_t *weight, const float *input,
                               int columns, int rows, float *out) {
    xe_q8 q = xe_mellum_cpu_main_input(s->mellum_cpu);
    xe_quantize_q8(input, columns, &q);
    xe_mellum_project_args args = { .projections = {{ weight, out, rows }},
                                   .count = 1, .blocks = columns / 32 };
    xe_dispatch(s->engine, s, xe_mellum_project_phase, &args, 1);
}

typedef struct {
    const _Float16 *k;
    const _Float16 *v;
    int first;
    int count;
    int capacity;
} xe_mellum_attention_args;

static void xe_mellum_attention_phase(xe_session *s, const void *opaque, int worker, int workers) {
    const xe_mellum_attention_args *args = opaque;
    struct xe_mellum_cpu *cpu = s->mellum_cpu;
    int begin = XE_MELLUM_HEADS * worker / workers;
    int end = XE_MELLUM_HEADS * (worker + 1) / workers;
    const float scale = 0.08838834764831845f;  /* 1/sqrt(128) */
    for (int h = begin; h < end; h++) {
        int kv_head = h / (XE_MELLUM_HEADS / XE_MELLUM_KV_HEADS);
        const float *q = cpu->q + h * XE_MELLUM_HEAD_DIM;
        float *scores = cpu->scores + (size_t)h * args->count;
        int slot = args->first;
        for (int t = 0; t < args->count; t++) {
            const _Float16 *k = args->k + (size_t)slot * XE_MELLUM_KV +
                                kv_head * XE_MELLUM_HEAD_DIM;
            __m256 lo = _mm256_setzero_ps();
            __m256 hi = _mm256_setzero_ps();
            for (int d = 0; d < XE_MELLUM_HEAD_DIM; d += 16) {
                lo = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), xe_load_f16x8(k + d), lo);
                hi = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8), xe_load_f16x8(k + d + 8), hi);
            }
            scores[t] = scale * xe_sum_f32x8(_mm256_add_ps(lo, hi));
            if (++slot == args->capacity) slot = 0;
        }
        xe_softmax_f32(scores, args->count);
        float *out = cpu->attention + h * XE_MELLUM_HEAD_DIM;
        __m256 accum[XE_MELLUM_HEAD_DIM / 8];
        for (int d = 0; d < XE_MELLUM_HEAD_DIM / 8; d++)
            accum[d] = _mm256_setzero_ps();
        slot = args->first;
        for (int t = 0; t < args->count; t++) {
            const _Float16 *v = args->v + (size_t)slot * XE_MELLUM_KV +
                                kv_head * XE_MELLUM_HEAD_DIM;
            __m256 probability = _mm256_set1_ps(scores[t]);
            for (int d = 0; d < XE_MELLUM_HEAD_DIM / 8; d++)
                accum[d] = _mm256_fmadd_ps(probability, xe_load_f16x8(v + 8 * d), accum[d]);
            if (++slot == args->capacity) slot = 0;
        }
        for (int d = 0; d < XE_MELLUM_HEAD_DIM / 8; d++)
            _mm256_storeu_ps(out + 8 * d, accum[d]);
    }
}

static void xe_mellum_attention(xe_session *s, int layer, int pos, int global, int compute) {
    struct xe_mellum_cpu *cpu = s->mellum_cpu;
    int capacity = s->engine->context;
    if (!global && capacity > XE_MELLUM_WINDOW) capacity = XE_MELLUM_WINDOW;
    int local_layer = layer / XE_MELLUM_GLOBAL_STRIDE;
    if (!global) local_layer = layer - local_layer;
    size_t offset = (size_t)local_layer * capacity * XE_MELLUM_KV;
    _Float16 *k = (global ? s->global_k : s->swa_k) + offset;
    _Float16 *v = (global ? s->global_v : s->swa_v) + offset;
    int slot = pos % capacity;
    xe_kv_append_f16(k + (size_t)slot * XE_MELLUM_KV, v + (size_t)slot * XE_MELLUM_KV,
                      1, XE_MELLUM_KV, 1, 0, cpu->k, cpu->v);
    if (!compute) return;
    int count = pos + 1 < capacity ? pos + 1 : capacity;
    xe_mellum_attention_args args = { k, v, (pos + 1 - count) % capacity, count, capacity };
    xe_dispatch(s->engine, s, xe_mellum_attention_phase, &args, 1);
}

static void xe_mellum_router_phase(xe_session *s, const void *opaque, int worker, int workers) {
    const xe_mellum_layer *layer = opaque;
    struct xe_mellum_cpu *cpu = s->mellum_cpu;
    int begin = XE_MELLUM_EXPERTS * worker / workers;
    int end = XE_MELLUM_EXPERTS * (worker + 1) / workers;
    for (int i = begin; i < end; i++)
        cpu->routes[i] = xe_dot_f32_avx(layer->router + (size_t)i * XE_MELLUM_EMBD,
                                       cpu->norm, XE_MELLUM_EMBD);
}

static void xe_mellum_expert_gate_phase(xe_session *s, const void *opaque, int worker, int workers) {
    const xe_mellum_layer *layer = opaque;
    struct xe_mellum_cpu *cpu = s->mellum_cpu;
    xe_q8 input = xe_mellum_cpu_main_input(cpu);
    const int units = XE_MELLUM_FFN / 32;
    const int blocks = XE_MELLUM_EMBD / 32;
    bool prepacked = s->engine->mellum->prepacked;
    int begin = XE_MELLUM_TOP * units * worker / workers;
    int end = XE_MELLUM_TOP * units * (worker + 1) / workers;
    for (int i = begin; i < end; i++) {
        int route = i / units;
        int block = i % units;
        size_t row = (size_t)cpu->experts[route] * XE_MELLUM_FFN + 32 * block;
        float activated[32];
        if (prepacked) {
            for (int j = 0; j < 32; j += 8) {
                float gate[8], up[8];
                _mm256_storeu_ps(gate, xe_mellum_prepacked_mx_dot8(
                    layer->gate, row + j, &input, blocks, XE_MELLUM_MX_GATE_BYTES));
                _mm256_storeu_ps(up, xe_mellum_prepacked_mx_dot8(
                    layer->up, row + j, &input, blocks, XE_MELLUM_MX_GATE_BYTES));
                for (int k = 0; k < 8; ++k)
                    activated[j + k] = (gate[k] / (1.0f + expf(-gate[k]))) * up[k];
            }
        } else {
            for (int j = 0; j < 32; j++) {
                size_t offset = (row + j) * blocks * 17;
                float g = xe_mellum_mx_dot(layer->gate + offset, &input, blocks);
                float u = xe_mellum_mx_dot(layer->up + offset, &input, blocks);
                activated[j] = (g / (1.0f + expf(-g))) * u;
            }
        }
        xe_q8 out = xe_mellum_cpu_expert_input(&cpu->expert_input[route]);
        xe_quantize_q8_block_at(activated, &out, block);
    }
}

static void xe_mellum_expert_down_phase(xe_session *s, const void *opaque, int worker, int workers) {
    const xe_mellum_layer *layer = opaque;
    struct xe_mellum_cpu *cpu = s->mellum_cpu;
    const int blocks = XE_MELLUM_FFN / 32;
    bool prepacked = s->engine->mellum->prepacked;
    int step = prepacked ? 8 : 1;
    int begin = (XE_MELLUM_EMBD / step * worker / workers) * step;
    int end = (XE_MELLUM_EMBD / step * (worker + 1) / workers) * step;
    xe_q8 inputs[XE_MELLUM_TOP];
    const uint8_t *weights[XE_MELLUM_TOP];
    for (int j = 0; j < XE_MELLUM_TOP; j++) {
        inputs[j] = xe_mellum_cpu_expert_input(&cpu->expert_input[j]);
        size_t row = (size_t)cpu->experts[j] * XE_MELLUM_EMBD;
        weights[j] = layer->down + row * blocks * 17;
    }
    for (int i = begin; i < end; i += step) {
        if (prepacked) {
            __m256 sum = _mm256_setzero_ps();
            for (int j = 0; j < XE_MELLUM_TOP; ++j) {
                __m256 down = xe_mellum_prepacked_mx_dot8(weights[j], i, &inputs[j], blocks, XE_MELLUM_MX_DOWN_BYTES);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_set1_ps(cpu->weights[j]), down));
            }
            __m256 hidden = _mm256_loadu_ps(cpu->hidden + i);
            _mm256_storeu_ps(cpu->hidden + i, _mm256_add_ps(hidden, sum));
            continue;
        }
        float sum = 0.0f;
        for (int j = 0; j < XE_MELLUM_TOP; j++) {
            float down = xe_mellum_mx_dot(weights[j] + (size_t)i * blocks * 17, &inputs[j], blocks);
            sum += cpu->weights[j] * down;
        }
        cpu->hidden[i] += sum;
    }
}

static void xe_mellum_moe(xe_session *s, const xe_mellum_layer *layer) {
    struct xe_mellum_cpu *cpu = s->mellum_cpu;
    xe_rmsnorm_engine(s->engine, cpu->hidden, layer->ffn_norm, XE_MELLUM_EMBD, cpu->norm);
    xe_dispatch(s->engine, s, xe_mellum_router_phase, layer, 1);
    /* Softmax on the selected logits is equivalent to renormalizing top-k probabilities. */
    for (int i = 0; i < XE_MELLUM_TOP; i++) {
        int best = 0;
        for (int j = 1; j < XE_MELLUM_EXPERTS; j++)
            if (cpu->routes[j] > cpu->routes[best]) best = j;
        cpu->experts[i] = best;
        cpu->weights[i] = cpu->routes[best];
        cpu->routes[best] = -INFINITY;
    }
    xe_softmax_f32(cpu->weights, XE_MELLUM_TOP);
    xe_q8 q = xe_mellum_cpu_main_input(cpu);
    xe_quantize_q8(cpu->norm, XE_MELLUM_EMBD, &q);
    xe_dispatch(s->engine, s, xe_mellum_expert_gate_phase, layer, 1);
    xe_dispatch(s->engine, s, xe_mellum_expert_down_phase, layer, 1);
}

static void xe_mellum_cpu_token(xe_session *s, int32_t token, int pos, int want_logits) {
    xe_engine *e = s->engine;
    const xe_mellum_model *model = e->mellum;
    struct xe_mellum_cpu *cpu = s->mellum_cpu;
    xe_mellum_embedding(model, token, cpu->hidden);
    for (int global = 0; global < 2; global++)
        for (int i = 0; i < XE_MELLUM_HEAD_DIM / 2; i++)
            xe_mellum_rope_sincos(global, pos, cpu->rope_freq[global][i],
                                   &cpu->rope_cos[global][i], &cpu->rope_sin[global][i]);
    xe_workers_begin(e);
    for (int l = 0; l < XE_MELLUM_LAYERS; l++) {
        const xe_mellum_layer *layer = &model->layers[l];
        const int global = (l + 1) % XE_MELLUM_GLOBAL_STRIDE == 0;
        xe_rmsnorm_engine(e, cpu->hidden, layer->attn_norm, XE_MELLUM_EMBD, cpu->norm);
        xe_q8 input = xe_mellum_cpu_main_input(cpu);
        xe_quantize_q8(cpu->norm, XE_MELLUM_EMBD, &input);
        xe_mellum_project_args qkv = {
            .projections = {
                { layer->q, cpu->q, XE_MELLUM_QUERY },
                { layer->k, cpu->k, XE_MELLUM_KV },
                { layer->v, cpu->v, XE_MELLUM_KV },
            },
            .count = 3,
            .blocks = XE_MELLUM_EMBD / 32,
        };
        xe_dispatch(e, s, xe_mellum_project_phase, &qkv, 1);
        for (int h = 0; h < XE_MELLUM_HEADS; h++) {
            float *head = cpu->q + h * XE_MELLUM_HEAD_DIM;
            xe_rmsnorm_engine(e, head, layer->q_norm, XE_MELLUM_HEAD_DIM, head);
        }
        for (int h = 0; h < XE_MELLUM_KV_HEADS; h++) {
            float *head = cpu->k + h * XE_MELLUM_HEAD_DIM;
            xe_rmsnorm_engine(e, head, layer->k_norm, XE_MELLUM_HEAD_DIM, head);
        }
        xe_rope_apply(cpu->q, XE_MELLUM_HEADS, XE_MELLUM_HEAD_DIM,
                       cpu->rope_cos[global], cpu->rope_sin[global]);
        xe_rope_apply(cpu->k, XE_MELLUM_KV_HEADS, XE_MELLUM_HEAD_DIM,
                       cpu->rope_cos[global], cpu->rope_sin[global]);
        /* Later tokens need this layer's KV even if this token has no logits. */
        int compute = want_logits || s->layer_observer || l < XE_MELLUM_LAYERS - 1;
        xe_mellum_attention(s, l, pos, global, compute);
        if (!compute) break;
        xe_mellum_project(s, layer->o, cpu->attention, XE_MELLUM_QUERY, XE_MELLUM_EMBD,
                           cpu->projected);
        for (int i = 0; i < XE_MELLUM_EMBD; i++) cpu->hidden[i] += cpu->projected[i];
        xe_mellum_moe(s, layer);
        if (s->layer_observer)
            s->layer_observer(s->layer_observer_user, l, pos, cpu->hidden, XE_MELLUM_EMBD);
    }
    if (want_logits) {
        xe_rmsnorm_engine(e, cpu->hidden, model->out_norm, XE_MELLUM_EMBD, cpu->norm);
        xe_mellum_project(s, model->output, cpu->norm, XE_MELLUM_EMBD,
                           XE_MELLUM_VOCAB, s->logits);
    }
    xe_workers_end(e);
}
