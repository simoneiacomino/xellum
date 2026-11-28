#include "mellum_dims.h"
#ifdef XE_F16_BLOCK_READ_2D
#include "xenolith_f16_ops.h"
#else
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define MELLUM_GEMM __attribute__((intel_reqd_sub_group_size(16))) \
                   __attribute__((reqd_work_group_size(64,1,1)))

static inline half mellum_q8_scale(__global const uchar *block) {
    return as_half(*((__global const ushort *)block));
}

static inline float mellum_mxfp4_scale(uchar exponent) {
    /* Exponent zero is 2^-127, a float subnormal. */
    return as_float(exponent ? min((uint)exponent, 254u) << 23 : 0x00400000u);
}

static inline float mellum_swiglu(float gate, float up) {
    return (gate / (1.0f + exp(-gate))) * up;
}

#ifdef XE_F16_BLOCK_READ_2D
static inline int8 mellum_q8_weights(__global const uchar *block, int side) {
    char16 bytes = vload16(0, (__global const char *)(block + 2 + 16 * side));
    return as_int8(convert_half16(bytes) * mellum_q8_scale(block));
}

static inline int8 mellum_mxfp4_weights(uchar16 packed, uchar exponent, int side) {
    uchar16 nibble = side ? packed >> 4 : packed & (uchar16)15;
    ushort16 magnitude = convert_ushort16(nibble & (uchar16)7);
    /* E2M1 half bits: zero, 1/2, 1, 3/2, 2, 3, 4, 6. */
    ushort16 normal = (ushort16)0x3800 + (magnitude << 9);
    normal = select(normal, (ushort16)0x3800, magnitude == (ushort16)1);
    ushort16 bits = select(normal, (ushort16)0, magnitude == (ushort16)0);
    half16 values = as_half16(bits | (convert_ushort16(nibble & (uchar16)8) << 12));
    /* Do not round an E8M0 scale before applying it to E2M1. The scale can
     * lie outside the half range even when the decoded value fits. */
    return as_int8(convert_half16_rte(convert_float16(values) * mellum_mxfp4_scale(exponent)));
}
#endif

__kernel void mellum_embed(__global const uchar *weight, __global const int *tokens,
                           __global float *hidden) {
    int row = get_group_id(0);
    int column = get_local_id(0);
    __global const uchar *base = weight + (size_t)tokens[row] * (XE_MELLUM_EMBD / 32) * 34;
    for (; column < XE_MELLUM_EMBD; column += get_local_size(0)) {
        __global const uchar *block = base + column / 32 * 34;
        hidden[(size_t)row * XE_MELLUM_EMBD + column] =
            (float)mellum_q8_scale(block) * (float)((__global const char *)block)[2 + column % 32];
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mellum_rms(__global const float *src, __global const float *weight,
                         __global half *out, __global float *router_input) {
    __local float partial[8];
    int row = get_group_id(0);
    int tid = get_local_id(0);
    int sg = get_sub_group_id();
    int lane = get_sub_group_local_id();
    src += (size_t)row * XE_MELLUM_EMBD;
    out += (size_t)row * XE_MELLUM_EMBD;
    float sum = 0.0f;
    for (int j = tid; j < XE_MELLUM_EMBD; j += 128) sum += src[j] * src[j];
    sum = sub_group_reduce_add(sum);
    if (!lane) partial[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = 0.0f;
    for (int i = 0; i < 8; ++i) total += partial[i];
    float scale = rsqrt(total / XE_MELLUM_EMBD + XE_MELLUM_EPSILON);
    for (int j = tid; j < XE_MELLUM_EMBD; j += 128) {
        float value = (src[j] * scale) * weight[j];
        out[j] = convert_half_rte(value);
        if (router_input) router_input[(size_t)row * XE_MELLUM_EMBD + j] = value;
    }
}

#ifdef XE_F16_BLOCK_READ_2D
/* Four SG16s cover M32xN64. The second M8 band is skipped for short tails. */
static inline __attribute__((always_inline)) void mellum_gemm_tile(
        __global const uchar *weight, __global const half *input, __global float *out,
        int row, int limit, int column, int columns, int blocks,
        int mx, int row_blocks) {
    float8 acc[2][2] = {{0}};
    for (int b = 0; b < blocks; ++b) {
        uchar16 packed[2];
        uchar scales[2];
        __global const uchar *bp[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            size_t index = (size_t)(column + j * 16) * blocks + b;
            bp[j] = weight + index * (mx ? 17 : 34);
            if (mx) {
                packed[j] = vload16(0, bp[j] + 1);
                scales[j] = bp[j][0];
            }
        }
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            short8 a[2];
            #pragma unroll
            for (int i = 0; i < row_blocks; ++i)
                a[i] = xe_f16_read_8x16(input, blocks * 64, limit, b * 32 + side * 16, row + i * 8);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int8 w = mx ? mellum_mxfp4_weights(packed[j], scales[j], side)
                            : mellum_q8_weights(bp[j], side);
                #pragma unroll
                for (int i = 0; i < row_blocks; ++i)
                    acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[i], w, acc[i][j]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < row_blocks * 8; ++r) {
        if (row + r < limit) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                out[(size_t)(row + r) * columns + column + j * 16] = acc[r / 8][j][r % 8];
        }
    }
}

#else
/* Eight packed int8 dot operands followed by an FP32 scale. */
#define MELLUM_Q8_WORDS 9
#define MELLUM_I8_ROWS 8
#define MELLUM_DOWN_ROWS 16

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mellum_quantize(__global const half *input, __global uint *packed,
                              int rows, int blocks) {
    int lane = get_sub_group_local_id();
    int task = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    if (task >= rows * blocks) return;
    float2 v = convert_float2(vload2(lane, input + (size_t)task * 32));
    float2 absolute = fabs(v);
    float peak = sub_group_reduce_max(fmax(absolute.s0, absolute.s1));
    float inverse = peak > 0.0f ? 127.0f * native_recip(peak) : 0.0f;
    int2 q = convert_int2_rte(v * inverse);
    /* Test the rounding boundary in input units. For half inputs the products
     * by these small integers are exact in float, even at a half-integer tie. */
    float2 residual = fma(-convert_float2(q), (float2)peak, v * 127.0f);
    float2 distance = fabs(residual);
    float half_step = peak * 0.5f;
    int2 move = (distance > half_step) | ((distance == half_step) & ((q & 1) != 0));
    int2 direction = select((int2)-1, (int2)1, residual > 0.0f);
    q += move & direction;
    __global uint *dst = packed + (size_t)task * MELLUM_Q8_WORDS;
    vstore2(convert_char2_sat(q), lane, (__global char *)dst);
    if (lane == 0)
        dst[8] = as_uint(peak * (1.0f / 127.0f));
}

static inline char4 mellum_i8_weights(uint low_bits, uint sign, int group) {
    uint sign_bytes = ((sign >> group) & 0x01010101u) * 0xf0u;
    return as_char4((low_bits & 0x0f0f0f0fu) | sign_bytes);
}

/* Codes 5, 7 and 11 encode 8, 12 and -12. Other used codes are
 * signed four-bit integers. Each operation stays within its byte. */
static inline char4 mellum_i8_compact_weights(uint codes) {
    uint nibbles = codes & 0x0f0f0f0fu;
    uint tag = ((codes >> 2) ^ (codes >> 3)) & codes & 0x01010101u;
    uint value = nibbles + (nibbles & (tag * 255u)) - (tag << 1);
    return as_char4(value | ((codes & 0x08080808u) * 30u));
}

static inline __attribute__((always_inline)) void mellum_load_q8_band(
        __global const uint *q, __local uint *tile, int blocks,
        int row, int limit, int block, int lane, int band_rows) {
    #pragma unroll
    for (int i = lane; i < band_rows * MELLUM_Q8_WORDS; i += 64) {
        int m = i / MELLUM_Q8_WORDS;
        int k = i % MELLUM_Q8_WORDS;
        tile[i] = row + m < limit
                ? q[((size_t)(row + m) * blocks + block) * MELLUM_Q8_WORDS + k] : 0;
    }
}

static inline __attribute__((always_inline)) void mellum_dp4a_tile(
        __global const uchar *weight, __global const uchar *up,
        __global const half *input, __global float *out, __global half *activated,
        __local uint *activation, int row, int limit, int columns, int blocks,
        int packed_bytes, int fused, int band_rows) {
    const int mx = packed_bytes != 34;
    const int compact = packed_bytes == XE_MELLUM_MX_DOWN_BYTES;
    int lane = get_local_id(0);
    int column = get_group_id(1) * 64 + lane;
    int row_limit = min(row + 32, limit);
    const int block_bytes = 64 * packed_bytes;
    weight += (size_t)get_group_id(1) * blocks * block_bytes;
    if (fused) up += (size_t)get_group_id(1) * blocks * block_bytes;
    __global const uint *q = (__global const uint *)input;

    for (; row < row_limit; row += band_rows) {
        float acc[MELLUM_DOWN_ROWS] = {0.0f}, up_acc[MELLUM_I8_ROWS] = {0.0f};
        mellum_load_q8_band(q, activation, blocks, row, row_limit, 0, lane, band_rows);
        for (int b = 0; b < blocks; ++b) {
            barrier(CLK_LOCAL_MEM_FENCE);
            __local uint *current = activation + (b & 1) * band_rows * MELLUM_Q8_WORDS;
            if (b + 1 < blocks)
                mellum_load_q8_band(q, activation + ((b + 1) & 1) * band_rows * MELLUM_Q8_WORDS,
                                   blocks, row, row_limit, b + 1, lane, band_rows);

            __global const uchar *wb = weight + b * block_bytes;
            __global const uchar *ub = fused ? up + b * block_bytes : wb;
            float scale = mx ? mellum_mxfp4_scale(wb[(packed_bytes - 1) * 64 + lane]) * 0.5f
                             : (float)mellum_q8_scale(wb + 32 * 64 + 2 * lane);
            float us = fused ? mellum_mxfp4_scale(ub[20 * 64 + lane]) * 0.5f : 0.0f;
            uint ws = mx && !compact ? ((__global const uint *)wb)[4 * 64 + lane] : 0u;
            uint ups = fused ? ((__global const uint *)ub)[4 * 64 + lane] : 0u;
            int value[MELLUM_DOWN_ROWS] = {0}, ui[MELLUM_I8_ROWS] = {0};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                __global const uint *words = (__global const uint *)wb + k * 64 + lane;
                uint packed = words[0];
                char4 wlo, whi;
                if (compact) {
                    wlo = mellum_i8_compact_weights(packed);
                    whi = mellum_i8_compact_weights(packed >> 4);
                } else if (mx) {
                    wlo = mellum_i8_weights(packed, ws, k);
                    whi = mellum_i8_weights(packed >> 4, ws, k + 4);
                } else {
                    wlo = as_char4(packed);
                    whi = as_char4(words[4 * 64]);
                }
                uint up_packed = fused ? ((__global const uint *)ub)[k * 64 + lane] : 0;
                char4 ulo = mellum_i8_weights(up_packed, ups, k);
                char4 uhi = mellum_i8_weights(up_packed >> 4, ups, k + 4);
                #pragma unroll
                for (int m = 0; m < band_rows; ++m) {
                    char4 alo = as_char4(current[m * MELLUM_Q8_WORDS + k]);
                    char4 ahi = as_char4(current[m * MELLUM_Q8_WORDS + k + 4]);
                    value[m] += dot(wlo, alo) + dot(whi, ahi);
                    if (fused) ui[m] += dot(ulo, alo) + dot(uhi, ahi);
                }
            }
            #pragma unroll
            for (int m = 0; m < band_rows; ++m) {
                float d = as_float(current[m * MELLUM_Q8_WORDS + 8]);
                acc[m] = fma((float)value[m], scale * d, acc[m]);
                if (fused) up_acc[m] = fma((float)ui[m], us * d, up_acc[m]);
            }
        }
        /* The next band starts by overwriting the first buffer. */
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int m = 0; m < band_rows; ++m)
            if (row + m < row_limit) {
                size_t index = (size_t)(row + m) * columns + column;
                if (fused)
                    activated[index] = convert_half_rte(mellum_swiglu(acc[m], up_acc[m]));
                else
                    out[index] = acc[m];
            }
    }
}

#endif

MELLUM_GEMM __kernel void mellum_dense(__global const uchar *weight,
                                      __global const half *input, __global float *out,
                                      int rows, int columns, int blocks) {
#ifdef XE_F16_BLOCK_READ_2D
    int sg = get_sub_group_id();
    int row = get_group_id(0) * 32 + (sg / 2) * 16;
    int column = get_group_id(1) * 64 + (sg % 2) * 32 + get_sub_group_local_id();
    if (row >= rows) return;
    if (rows - row <= 8)
        mellum_gemm_tile(weight, input, out, row, rows, column, columns, blocks, 0, 1);
    else
        mellum_gemm_tile(weight, input, out, row, rows, column, columns, blocks, 0, 2);
#else
    __local uint activation[2 * MELLUM_I8_ROWS * MELLUM_Q8_WORDS];
    int row = get_group_id(0) * 32;
    if (rows - row <= 4)
        mellum_dp4a_tile(weight, 0, input, out, 0, activation,
                         row, rows, columns, blocks, 34, 0, 4);
    else
        mellum_dp4a_tile(weight, 0, input, out, 0, activation,
                         row, rows, columns, blocks, 34, 0, MELLUM_I8_ROWS);
#endif
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mellum_qkv(__global float *q, __global const float *k,
                         __global const float *v, __global const float *q_weight,
                         __global const float *k_weight, __global const float *rope,
                         __global half *k_new, __global half *v_new) {
    int head_kind = get_group_id(0) * 8 + get_sub_group_id();
    int lane = get_sub_group_local_id();
    int row = get_group_id(1);
    int head = head_kind - XE_MELLUM_HEADS;
    if (head >= 2 * XE_MELLUM_KV_HEADS) return;
    if (head >= XE_MELLUM_KV_HEADS) {
        int base = row * XE_MELLUM_KV + (head - XE_MELLUM_KV_HEADS) * XE_MELLUM_HEAD_DIM;
        for (int d = lane; d < XE_MELLUM_HEAD_DIM; d += 16)
            v_new[base + d] = convert_half_rte(v[base + d]);
        return;
    }
    int query = head < 0;
    int base = query ? row * XE_MELLUM_QUERY + head_kind * XE_MELLUM_HEAD_DIM
                     : row * XE_MELLUM_KV + head * XE_MELLUM_HEAD_DIM;
    __global const float *src = query ? q + base : k + base;
    __global const float *weight = query ? q_weight : k_weight;
    float sum = 0.0f;
    for (int d = lane; d < XE_MELLUM_HEAD_DIM; d += 16) sum += src[d] * src[d];
    float scale = rsqrt(sub_group_reduce_add(sum) / XE_MELLUM_HEAD_DIM + XE_MELLUM_EPSILON);
    for (int d = lane; d < XE_MELLUM_HEAD_DIM / 2; d += 16) {
        int hi = d + XE_MELLUM_HEAD_DIM / 2;
        float low = src[d] * scale * weight[d];
        float high = src[hi] * scale * weight[hi];
        float cosine = rope[row * XE_MELLUM_HEAD_DIM + d];
        float sine = rope[row * XE_MELLUM_HEAD_DIM + hi];
        float a = low * cosine - high * sine;
        float b = low * sine + high * cosine;
        if (query) {
            q[base + d] = a * 0.0883883476f;
            q[base + hi] = b * 0.0883883476f;
        } else {
            k_new[base + d] = convert_half_rte(a);
            k_new[base + hi] = convert_half_rte(b);
        }
    }
}

/* Read the prior prefix and newly staged KV separately until every query has
 * finished. A wrapped sliding-window slot can still be live for early queries. */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mellum_attention(__global const float *q, __global const half *k_cache,
                               __global const half *v_cache, __global const half *k_new,
                               __global const half *v_new, __global half *out,
                               int pos, int capacity, int window) {
#ifdef XE_F16_BLOCK_READ_2D
    int row = get_group_id(0);
    int head = get_group_id(1) * 8 + get_sub_group_id();
    int lane = get_sub_group_local_id();
    int kv_column = (head / (XE_MELLUM_HEADS / XE_MELLUM_KV_HEADS)) * XE_MELLUM_HEAD_DIM + lane;
    size_t base = (size_t)row * XE_MELLUM_QUERY + head * XE_MELLUM_HEAD_DIM;
    float8 query;
    #pragma unroll
    for (int d = 0; d < 8; ++d) query[d] = q[base + lane + d * 16];
    int end = pos + row + 1;
    int first = window ? max(0, end - window) : 0;
    float peak = -INFINITY;
    float denom = 0.0f;
    float8 acc = (float8)0.0f;
    for (int key0 = first; key0 < end; key0 += 8) {
        int count = min(8, end - key0);
        float score[8];
        float block_peak = -INFINITY;
        for (int i = 0; i < count; ++i) {
            int key = key0 + i;
            __global const half *k = key < pos ? k_cache + (size_t)(key % capacity) * XE_MELLUM_KV
                                               : k_new + (size_t)(key - pos) * XE_MELLUM_KV;
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) dot += query[d] * (float)k[kv_column + d * 16];
            score[i] = sub_group_reduce_add(dot);
            block_peak = fmax(block_peak, score[i]);
        }
        float next_peak = fmax(peak, block_peak);
        float alpha = exp(peak - next_peak);
        denom *= alpha;
        acc *= alpha;
        for (int i = 0; i < count; ++i) {
            int key = key0 + i;
            __global const half *v = key < pos ? v_cache + (size_t)(key % capacity) * XE_MELLUM_KV
                                               : v_new + (size_t)(key - pos) * XE_MELLUM_KV;
            float beta = exp(score[i] - next_peak);
            denom += beta;
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc[d] += beta * (float)v[kv_column + d * 16];
        }
        peak = next_peak;
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d)
        out[base + lane + d * 16] = convert_half_rte(acc[d] / denom);
#else
    enum { KEYS = 16, DIM = XE_MELLUM_HEAD_DIM };
    const int tid = get_local_id(0), lane = get_sub_group_local_id();
    const int row = get_group_id(0), kv = get_group_id(1);
    const int head = kv * 8 + get_sub_group_id();
    const size_t base = (size_t)row * XE_MELLUM_QUERY + head * DIM;
    const int end = pos + row + 1, first = window ? max(0,end-window) : 0;
    __local half tk[DIM * KEYS];
    __local half tv[KEYS * DIM];
    __local float query[8 * DIM];
    __local float *qr = query + get_sub_group_id() * DIM;
    for (int d = lane; d < DIM; d += 16) qr[d] = q[base + d];
    float peak = -INFINITY, denom = 0;
    float8 acc = (float8)0;
    for (int start = first; start < end; start += KEYS) {
        int count = min(KEYS, end - start);
        /* Tid groups of sixteen collectively copy a complete 128-element head. */
        #pragma unroll
        for (int half_tile = 0; half_tile < 2; ++half_tile) {
            int key = tid / 16 + half_tile * 8;
            if (key < count) {
                int p = start + key;
                int cache = p < pos;
                size_t off = (size_t)(cache ? p % capacity : p - pos) * XE_MELLUM_KV + kv * DIM;
                half8 a = vload8(tid % 16, (cache ? k_cache : k_new) + off);
                half8 v = vload8(tid % 16, (cache ? v_cache : v_new) + off);
                vstore8(v, key * 16 + tid % 16, tv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) tk[((tid % 16) * 8 + i) * KEYS + key] = a[i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float score = 0;
        if (lane < count) {
            #pragma unroll 8
            for (int d = 0; d < DIM; ++d)
                score = fma(qr[d], (float)tk[d * KEYS + lane], score);
        } else score = -INFINITY;
        float next = fmax(peak, sub_group_reduce_max(score));
        float alpha = native_exp(peak - next);
        float beta = native_exp(score - next);
        denom = fma(alpha, denom, sub_group_reduce_add(beta));
        acc *= alpha;
        for (int i = 0; i < count; ++i) {
            float p = sub_group_broadcast(beta, i);
            #pragma unroll
            for (int d = 0; d < 8; ++d)
                acc[d] = fma(p, (float)tv[i * DIM + lane + d * 16], acc[d]);
        }
        peak = next;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) out[base + lane + d * 16] = convert_half_rte(acc[d] / denom);
#endif
}

__kernel void mellum_kv_commit(__global const half *k_new, __global const half *v_new,
                               __global half *k, __global half *v, int pos, int capacity) {
    int row = get_group_id(0);
    int dst = (pos + row) % capacity;
    for (int d = get_local_id(0); d < XE_MELLUM_KV; d += 128) {
        k[(size_t)dst * XE_MELLUM_KV + d] = k_new[(size_t)row * XE_MELLUM_KV + d];
        v[(size_t)dst * XE_MELLUM_KV + d] = v_new[(size_t)row * XE_MELLUM_KV + d];
    }
}

__kernel void mellum_residual(__global float *hidden, __global const float *projection) {
    int row = get_group_id(0);
    for (int d = get_local_id(0); d < XE_MELLUM_EMBD; d += 128) {
        size_t i = (size_t)row * XE_MELLUM_EMBD + d;
        hidden[i] += projection[i];
    }
}

/* The router uses the original FP32 RMS-normalized input. */
__kernel void mellum_router(__global const float *input, __global const float *weight,
                            __global float *logits, int rows) {
    __local float a[16][32];
    __local float b[16][32];
    int tid = get_local_id(0);
    int m = get_group_id(0) * 16;
    int n = get_group_id(1) * 16;
    int row = tid / 8;
    int column = (tid % 8) * 2;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int k0 = 0; k0 < XE_MELLUM_EMBD; k0 += 32) {
        for (int i = tid; i < 16 * 32; i += 128) {
            int r = i / 32;
            int k = k0 + i % 32;
            a[r][i % 32] = m + r < rows ? input[(size_t)(m + r) * XE_MELLUM_EMBD + k] : 0.0f;
            b[r][i % 32] = weight[(size_t)(n + r) * XE_MELLUM_EMBD + k];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            sum0 += a[row][i] * b[column][i];
            sum1 += a[row][i] * b[column + 1][i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (m + row < rows) {
        size_t i = (size_t)(m + row) * XE_MELLUM_EXPERTS + n + column;
        logits[i] = sum0;
        logits[i + 1] = sum1;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mellum_top8(__global const float *logits, __global int *experts,
                          __global float *weights, int rows) {
    int row = get_group_id(0) * 8 + get_sub_group_id();
    int lane = get_sub_group_local_id();
    if (row >= rows) return;
    float4 scores = vload4(lane, logits + (size_t)row * XE_MELLUM_EXPERTS);
    float chosen[XE_MELLUM_TOP];
    int selected[XE_MELLUM_TOP];
    #pragma unroll
    for (int i = 0; i < XE_MELLUM_TOP; ++i) {
        float local_best = max(max(scores.s0, scores.s1), max(scores.s2, scores.s3));
        float best = sub_group_reduce_max(local_best);
        int candidate = INT_MAX;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (scores[j] == best) candidate = min(candidate, 4 * lane + j);
        int winner = sub_group_reduce_min(candidate);
        if (winner / 4 == lane) scores[winner % 4] = -INFINITY;
        chosen[i] = best;
        selected[i] = winner;
    }
    if (!lane) {
        float sum = 0.0f;
        float local_weight[XE_MELLUM_TOP];
        #pragma unroll
        for (int i = 0; i < XE_MELLUM_TOP; ++i) {
            local_weight[i] = exp(chosen[i] - chosen[0]);
            sum += local_weight[i];
        }
        #pragma unroll
        for (int i = 0; i < XE_MELLUM_TOP; ++i) {
            experts[row * XE_MELLUM_TOP + i] = selected[i];
            weights[row * XE_MELLUM_TOP + i] = local_weight[i] / sum;
        }
    }
}

__kernel void mellum_route_reset(__global int *counts) {
    counts[get_local_id(0)] = 0;
}

__kernel void mellum_route_count(__global const int *experts, __global int *counts, int routes) {
    int i = get_global_id(0);
    if (i < routes) atomic_inc(counts + experts[i]);
}

__kernel void mellum_route_tiles(__global const int *counts, __global int *offsets,
                                 __global int *cursor, __global int2 *tiles,
                                 __global uint4 *grid) {
    int offset = 0;
    int n = 0;
    for (int e = 0; e < XE_MELLUM_EXPERTS; ++e) {
        offsets[e] = offset;
        cursor[e] = offset;
        for (int i = 0; i < counts[e]; i += 32)
            tiles[n++] = (int2)(e, offset + i);
        offset += counts[e];
    }
    offsets[XE_MELLUM_EXPERTS] = offset;
    grid[0] = (uint4)(n, XE_MELLUM_FFN / 64, 1, 0);
    grid[1] = (uint4)(n, XE_MELLUM_EMBD / 64, 1, 0);
}

__kernel void mellum_route_scatter(__global const int *experts, __global int *cursor,
                                   __global int *packed_to_route, __global int *route_to_packed,
                                   int routes) {
    int i = get_global_id(0);
    if (i < routes) {
        int packed = atomic_inc(cursor + experts[i]);
        packed_to_route[packed] = i;
        route_to_packed[i] = packed;
    }
}

__kernel void mellum_route_pack(__global const half *input, __global half *packed,
                                __global const int *packed_to_route) {
    int index = get_group_id(0);
    int row = packed_to_route[index] / XE_MELLUM_TOP;
#ifdef XE_F16_BLOCK_READ_2D
    for (int i = get_local_id(0); i < XE_MELLUM_EMBD / 8; i += 128)
        vstore8(vload8(i, input + (size_t)row * XE_MELLUM_EMBD), i,
                packed + (size_t)index * XE_MELLUM_EMBD);
#else
    const int vectors = (XE_MELLUM_EMBD / 32 * MELLUM_Q8_WORDS) / 4;
    __global const uint *src = (__global const uint *)input + (size_t)row * vectors * 4;
    __global uint *dst = (__global uint *)packed + (size_t)index * vectors * 4;
    for (int i = get_local_id(0); i < vectors; i += get_local_size(0))
        vstore4(vload4(i, src), i, dst);
#endif
}

#ifdef XE_F16_BLOCK_READ_2D
static inline __attribute__((always_inline)) void mellum_gate_up_tile(
        __global const uchar *gate, __global const uchar *up, __global const half *input,
        __global half *output, int row, int limit, int column, int row_blocks) {
    float8 gate_acc[2][2] = {{0}}, up_acc[2][2] = {{0}};
    const int blocks = XE_MELLUM_EMBD / 32;
    for (int b = 0; b < blocks; ++b) {
        uchar16 packed_gate[2], packed_up[2];
        uchar gate_scale[2], up_scale[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            size_t index = ((size_t)(column + j * 16) * blocks + b) * 17;
            packed_gate[j] = vload16(0, gate + index + 1);
            packed_up[j] = vload16(0, up + index + 1);
            gate_scale[j] = gate[index];
            up_scale[j] = up[index];
        }
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            short8 a[2];
            #pragma unroll
            for (int i = 0; i < row_blocks; ++i)
                a[i] = xe_f16_read_8x16(input, XE_MELLUM_EMBD * 2, limit, b * 32 + side * 16, row + i * 8);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int8 wg = mellum_mxfp4_weights(packed_gate[j], gate_scale[j], side);
                int8 wu = mellum_mxfp4_weights(packed_up[j], up_scale[j], side);
                #pragma unroll
                for (int i = 0; i < row_blocks; ++i) {
                    gate_acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[i], wg, gate_acc[i][j]);
                    up_acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[i], wu, up_acc[i][j]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < row_blocks * 8; ++r) {
        if (row + r >= limit) continue;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float g = gate_acc[r / 8][j][r % 8];
            float u = up_acc[r / 8][j][r % 8];
            output[(size_t)(row + r) * XE_MELLUM_FFN + column + j * 16] =
                convert_half_rte(mellum_swiglu(g, u));
        }
    }
}

#endif

MELLUM_GEMM __kernel void mellum_gate_up(
        __global const uchar *gate, __global const uchar *up, __global const half *input,
        __global half *output, __global const int2 *tiles, __global const int *offsets) {
    int2 tile = tiles[get_group_id(0)];
    size_t weight_offset = (size_t)tile.x * XE_MELLUM_FFN * (XE_MELLUM_EMBD / 32) *
#ifdef XE_F16_BLOCK_READ_2D
        17;
#else
        XE_MELLUM_MX_GATE_BYTES;
#endif
    int limit = offsets[tile.x + 1];
#ifdef XE_F16_BLOCK_READ_2D
    int sg = get_sub_group_id();
    int row = tile.y + (sg / 2) * 16;
    int column = get_group_id(1) * 64 + (sg % 2) * 32 + get_sub_group_local_id();
    if (row >= limit) return;
    if (limit - row <= 8)
        mellum_gate_up_tile(gate + weight_offset, up + weight_offset, input, output, row, limit, column, 1);
    else
        mellum_gate_up_tile(gate + weight_offset, up + weight_offset, input, output, row, limit, column, 2);
#else
    __local uint activation[2 * MELLUM_I8_ROWS * MELLUM_Q8_WORDS];
    if (limit - tile.y <= 4)
        mellum_dp4a_tile(gate + weight_offset, up + weight_offset, input, 0, output, activation,
                         tile.y, limit, XE_MELLUM_FFN, XE_MELLUM_EMBD / 32, XE_MELLUM_MX_GATE_BYTES, 1, 4);
    else
        mellum_dp4a_tile(gate + weight_offset, up + weight_offset, input, 0, output, activation,
                         tile.y, limit, XE_MELLUM_FFN, XE_MELLUM_EMBD / 32, XE_MELLUM_MX_GATE_BYTES, 1, MELLUM_I8_ROWS);
#endif
}

MELLUM_GEMM __kernel void mellum_down(
        __global const uchar *weight, __global const half *input, __global float *output,
        __global const int2 *tiles, __global const int *offsets) {
    int2 tile = tiles[get_group_id(0)];
    size_t weight_offset = (size_t)tile.x * XE_MELLUM_EMBD * (XE_MELLUM_FFN / 32) *
#ifdef XE_F16_BLOCK_READ_2D
        17;
#else
        XE_MELLUM_MX_DOWN_BYTES;
#endif
    int limit = offsets[tile.x + 1];
#ifdef XE_F16_BLOCK_READ_2D
    int sg = get_sub_group_id();
    int row = tile.y + (sg / 2) * 16;
    int column = get_group_id(1) * 64 + (sg % 2) * 32 + get_sub_group_local_id();
    if (row >= limit) return;
    if (limit - row <= 8)
        mellum_gemm_tile(weight + weight_offset, input, output, row, limit, column,
                         XE_MELLUM_EMBD, XE_MELLUM_FFN / 32, 1, 1);
    else
        mellum_gemm_tile(weight + weight_offset, input, output, row, limit, column,
                         XE_MELLUM_EMBD, XE_MELLUM_FFN / 32, 1, 2);
#else
    __local uint activation[2 * MELLUM_DOWN_ROWS * MELLUM_Q8_WORDS];
    int row = tile.y;
    if (limit - row <= 4)
        mellum_dp4a_tile(weight + weight_offset, 0, input, output, 0, activation,
                         row, limit, XE_MELLUM_EMBD, XE_MELLUM_FFN / 32, XE_MELLUM_MX_DOWN_BYTES, 0, 4);
    else
        mellum_dp4a_tile(weight + weight_offset, 0, input, output, 0, activation,
                         row, limit, XE_MELLUM_EMBD, XE_MELLUM_FFN / 32, XE_MELLUM_MX_DOWN_BYTES, 0, MELLUM_DOWN_ROWS);
#endif
}

__kernel void mellum_moe_residual(__global float *hidden, __global const float *expert_outputs,
                                  __global const float *weights, __global const int *route_to_packed) {
    int row = get_group_id(0);
    float weights_row[XE_MELLUM_TOP];
    int offset[XE_MELLUM_TOP];
    #pragma unroll
    for (int i = 0; i < XE_MELLUM_TOP; ++i) {
        weights_row[i] = weights[row * XE_MELLUM_TOP + i];
        offset[i] = route_to_packed[row * XE_MELLUM_TOP + i] * XE_MELLUM_EMBD;
    }
    for (int d = get_local_id(0); d < XE_MELLUM_EMBD; d += 128) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < XE_MELLUM_TOP; ++i)
            sum += weights_row[i] * expert_outputs[offset[i] + d];
        hidden[(size_t)row * XE_MELLUM_EMBD + d] += sum;
    }
}

#ifndef XE_F16_BLOCK_READ_2D
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

/* One workgroup packs 16 logical keys of one KV head.
 * Packed K has order [tile][feature%16][feature/16][key%16].
 * Packed V has order [key][feature]. Both have a head-major outer axis. */
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
__kernel void mellum_attention_pack(__global const half *k_cache, __global const half *v_cache,
                                    __global const half *k_new, __global const half *v_new,
                                    __global ushort *packed, int origin, int valid_count,
                                    int pitch, int pos, int capacity) {
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int kv = get_group_id(1);
    const int key0 = get_group_id(0) * 16;
    const size_t head_base = (size_t)kv * pitch * XE_MELLUM_HEAD_DIM;
    __global ushort *dst_k = packed + head_base + (size_t)key0 * XE_MELLUM_HEAD_DIM;
    __global ushort *dst_v = dst_k + (size_t)XE_MELLUM_KV * pitch;
    __local uint transpose[16][4][16];

    for (int key = sg; key < 16; key += 8) {
        ushort8 k = (ushort8)0, v = (ushort8)0;
        if (key0 + key < valid_count) {
            const int logical = origin + key0 + key;
            const int cached = logical < pos;
            const int physical = cached ? logical % capacity : logical - pos;
            const size_t off = (size_t)physical * XE_MELLUM_KV + kv * XE_MELLUM_HEAD_DIM;
            k = intel_sub_group_block_read_us8((__global const ushort *)
                                               ((cached ? k_cache : k_new) + off));
            v = intel_sub_group_block_read_us8((__global const ushort *)
                                               ((cached ? v_cache : v_new) + off));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            transpose[lane][i][key ^ lane] = as_uint((ushort2)(k[2 * i], k[2 * i + 1]));
        intel_sub_group_block_write_us8(dst_v + key * XE_MELLUM_HEAD_DIM, v);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int feature = sg; feature < 16; feature += 8) {
        ushort8 k;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ushort2 pair = as_ushort2(transpose[feature][i][lane ^ feature]);
            k[2 * i] = pair.s0;
            k[2 * i + 1] = pair.s1;
        }
        intel_sub_group_block_write_us8(dst_k + feature * XE_MELLUM_HEAD_DIM, k);
    }
}

static inline void mellum_attention_dot8(float8 q, float8 k, float4 *dot, int feature) {
    (*dot).s0 = fma(sub_group_broadcast(q.s0, feature), k.s0, (*dot).s0);
    (*dot).s1 = fma(sub_group_broadcast(q.s1, feature), k.s1, (*dot).s1);
    (*dot).s2 = fma(sub_group_broadcast(q.s2, feature), k.s2, (*dot).s2);
    (*dot).s3 = fma(sub_group_broadcast(q.s3, feature), k.s3, (*dot).s3);
    (*dot).s0 = fma(sub_group_broadcast(q.s4, feature), k.s4, (*dot).s0);
    (*dot).s1 = fma(sub_group_broadcast(q.s5, feature), k.s5, (*dot).s1);
    (*dot).s2 = fma(sub_group_broadcast(q.s6, feature), k.s6, (*dot).s2);
    (*dot).s3 = fma(sub_group_broadcast(q.s7, feature), k.s7, (*dot).s3);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void mellum_attention_packed(__global const float *q, __global const ushort *packed,
                                      __global ushort *out, int origin, int pitch,
                                      int pos, int window) {
    enum { HEADS = 2, DIM = XE_MELLUM_HEAD_DIM, KEYS = 16 };
    const int row = get_group_id(0), kv = get_group_id(1);
    const int head = kv * 8 + get_sub_group_id() * HEADS;
    const int lane = get_sub_group_local_id();
    const size_t base = (size_t)row * XE_MELLUM_QUERY + head * DIM;
    const int end = pos + row + 1;
    const int first = (window ? max(0, end - window) : 0) - origin;
    const int last = end - origin;
    const __global ushort *kb = packed + (size_t)kv * pitch * DIM;
    const __global ushort *vb = kb + (size_t)XE_MELLUM_KV * pitch;

    float8 query[HEADS];
    float8 acc[HEADS];
    float peak[HEADS], denom[HEADS];
    #pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        float8 qval = as_float8(intel_sub_group_block_read8((__global const uint *)(q + base + h * DIM)));
        query[h] = qval;
        acc[h] = (float8)0.0f;
        peak[h] = -INFINITY;
        denom[h] = 0.0f;
    }

    for (int key0 = first & ~(KEYS - 1); key0 < last; key0 += KEYS) {
        const __global ushort *keys = kb + (size_t)key0 * DIM;
        float4 dot[HEADS] = {(float4)0.0f, (float4)0.0f};
        #pragma unroll
        for (int feature = 0; feature < KEYS; ++feature) {
            ushort8 bits = intel_sub_group_block_read_us8(keys + feature * DIM);
            float8 k = convert_float8(as_half8(bits));
            #pragma unroll
            for (int h = 0; h < HEADS; ++h)
                mellum_attention_dot8(query[h], k, &dot[h], feature);
        }

        float beta[HEADS];
        const int key = key0 + lane;
        #pragma unroll
        for (int h = 0; h < HEADS; ++h) {
            float4 d = dot[h];
            float score = key >= first && key < last ? (d.s0 + d.s1) + (d.s2 + d.s3) : -INFINITY;
            float next = fmax(peak[h], sub_group_reduce_max(score));
            float alpha = native_exp(peak[h] - next);
            beta[h] = native_exp(score - next);
            denom[h] = fma(alpha, denom[h], sub_group_reduce_add(beta[h]));
            acc[h] *= alpha;
            peak[h] = next;
        }

        int begin = max(0, first - key0), stop = min(KEYS, last - key0);
        #pragma unroll 1
        for (int i = begin; i < stop; ++i) {
            ushort8 bits = intel_sub_group_block_read_us8(vb + (size_t)(key0 + i) * DIM);
            float8 v = convert_float8(as_half8(bits));
            #pragma unroll
            for (int h = 0; h < HEADS; ++h)
                acc[h] = fma((float8)sub_group_broadcast(beta[h], i), v, acc[h]);
        }
    }

    #pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        half8 normalized = convert_half8_rte(acc[h] / denom[h]);
        intel_sub_group_block_write_us8(out + base + h * DIM, as_ushort8(normalized));
    }
}
#endif
