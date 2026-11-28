#include "xenolith.c"

typedef struct {
    const char *name;
    double max_error;
    size_t failures;
} check_result;

static void check_value(check_result *r, int row, int column, double actual,
                        double expected, double tolerance) {
    const double error = fabs(actual - expected);
    if (error > r->max_error) r->max_error = error;
    if (!isfinite(actual) || error > tolerance) {
        if (r->failures++ < 4)
            fprintf(stderr, "%s[%d,%d] actual=%.9g expected=%.9g tolerance=%.9g\n",
                    r->name, row, column, actual, expected, tolerance);
    }
}

static void check_guard(check_result *r, int row, int column, float actual) {
    if (!isnan(actual) && r->failures++ < 4)
        fprintf(stderr, "%s wrote outside its tile at [%d,%d]: %.9g\n",
                r->name, row, column, actual);
}

static int report(check_result r) {
    printf("%s max_abs_error=%.9g failures=%zu\n", r.name, r.max_error, r.failures);
    return r.failures != 0;
}

static uint32_t next_value(uint32_t *state) {
    uint32_t value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    return *state = value;
}

static void fill_activation(_Float16 *input, size_t count, uint32_t seed) {
    for (size_t i = 0; i < count; ++i)
        input[i] = (_Float16)(((int)(next_value(&seed) % 63) - 31) * 0x1p-8f);
}

static void fill_weights(uint8_t *weight, size_t blocks, int mx, uint32_t seed) {
    for (size_t b = 0; b < blocks; ++b) {
        if (mx) {
            weight[0] = 119 + next_value(&seed) % 5;
            for (int i = 1; i < 17; ++i) weight[i] = next_value(&seed) >> 24;
        } else {
            const _Float16 scale = (_Float16)ldexpf(1, -11 + (int)(next_value(&seed) % 5));
            memcpy(weight, &scale, sizeof scale);
            for (int i = 2; i < 34; ++i) weight[i] = next_value(&seed) >> 24;
        }
        weight += mx ? 17 : 34;
    }
}

static void decode_row(float *decoded, const uint8_t *weight, int width, int mx) {
    static const float e2m1[] = {0, .5, 1, 1.5, 2, 3, 4, 6,
                                -0.0f, -.5, -1, -1.5, -2, -3, -4, -6};
    for (int b = 0; b < width / 32; ++b) {
        if (mx) {
            const float scale = ldexpf(1, (int)weight[0] - 127);
            for (int i = 0; i < 16; ++i) {
                decoded[i] = e2m1[weight[1 + i] % 16] * scale;
                decoded[i + 16] = e2m1[weight[1 + i] / 16] * scale;
            }
        } else {
            _Float16 scale;
            memcpy(&scale, weight, sizeof scale);
            for (int i = 0; i < 32; ++i) decoded[i] = (int8_t)weight[2 + i] * (float)scale;
        }
        decoded += 32;
        weight += mx ? 17 : 34;
    }
}

static double dot(const float *weight, const _Float16 *input, int width) {
    double sum = 0;
    for (int i = 0; i < width; ++i) sum += (double)weight[i] * (double)input[i];
    return sum;
}

static double dot_q8(const float *weight, const _Float16 *input, int width) {
    double sum = 0;
    for (int b = 0; b < width; b += 32) {
        float peak = 0;
        for (int j = b; j < b + 32; ++j)
            peak = fmaxf(peak, fabsf((float)input[j]));
        if (peak == 0) continue;
        float scale = peak * (1.0f / 127.0f);
        for (int j = b; j < b + 32; ++j) {
            double q = nearbyint((double)input[j] * 127.0 / peak);
            sum += (double)weight[j] * q * scale;
        }
    }
    return sum;
}

static uint8_t *test_pack_weight(xe_engine *e, uint8_t *original, int columns,
                                  int width, int experts, int packed_bytes) {
    if (!e->mellum->prepacked) return original;
    size_t bytes = (size_t)columns * (width / 32) * experts * packed_bytes;
    uint8_t *packed = xe_alloc(e, bytes, XE_MEM_SHARED);
    xe_mellum_pack_weights(packed, original, columns, width / 32, experts, packed_bytes);
    return packed;
}

static int check_cpu_packed_projection(int packed_bytes) {
    const bool mx = packed_bytes != 34;
    enum { ROWS = 128, BLOCKS = 3 };
    uint8_t weights[ROWS * BLOCKS * 34], packed[sizeof weights];
    int8_t quantized[BLOCKS * 32];
    _Float16 scales[BLOCKS] = {0.5f, 0.25f, 0.75f};
    int16_t sigma[BLOCKS] = {0};
    const xe_q8 input = {.qs = quantized, .d = scales, .sigma = sigma, .n = BLOCKS * 32};
    const int block_bytes = mx ? 17 : 34;
    check_result result = {.name = packed_bytes == XE_MELLUM_MX_DOWN_BYTES ? "CPU compact MXFP4"
                         : mx ? "CPU packed MXFP4" : "CPU packed Q8_0"};

    for (int b = 0; b < BLOCKS; ++b)
        for (int i = 0; i < 32; ++i) {
            int value = 3 * i - 50 + 7 * b;
            quantized[32 * b + i] = (int8_t)value;
            sigma[b] += value;
        }
    fill_weights(weights, ROWS * BLOCKS, mx, 1234);
    for (int row = 0; row < ROWS; ++row)
        for (int b = 0; b < BLOCKS; ++b) {
            uint8_t *block = weights + (row * BLOCKS + b) * block_bytes;
            if (mx) {
                /* Keep these rows entirely in the low exponent range so that
                 * a normal-sized block cannot hide a subnormal contribution. */
                if (row % 4 < 2) block[0] = row % 2;
                block[1] = 0xf7;
            } else {
                block[2] = 0x80;
                block[3] = 0x7f;
            }
        }
    xe_mellum_pack_weights(packed, weights, ROWS, BLOCKS, 1, packed_bytes);

    for (int row = 0; row < ROWS; row += 8) {
        float actual[8];
        if (mx)
            _mm256_storeu_ps(actual, xe_mellum_prepacked_mx_dot8(packed, row, &input, BLOCKS, packed_bytes));
        else
            xe_mellum_prepacked_q8_dot8(packed, row, &input, BLOCKS, actual);
        for (int lane = 0; lane < 8; ++lane) {
            const uint8_t *weight = weights + (row + lane) * BLOCKS * block_bytes;
            const float expected = mx ? xe_mellum_mx_dot(weight, &input, BLOCKS)
                                      : xe_mellum_q8_dot(weight, &input, BLOCKS);
            if (memcmp(&actual[lane], &expected, sizeof expected) && result.failures++ < 4)
                fprintf(stderr, "%s row %d actual=%a expected=%a\n",
                        result.name, row + lane, actual[lane], expected);
        }
    }
    return report(result);
}

static int check_dense(xe_engine *e) {
    enum { WIDTH = 96, COLUMNS = 128, CAP = 97 };
    static const int sizes[] = {1, 4, 7, 8, 15, 16, 17, 31, 32, 33, 47, 65};
    check_result check = {.name = "dense q8_0"};
    uint8_t *weight = xe_alloc(e, COLUMNS * WIDTH / 32 * 34, XE_MEM_SHARED);
    _Float16 *input = xe_alloc(e, CAP * WIDTH * sizeof(*input), XE_MEM_SHARED);
    float *out = xe_alloc(e, CAP * COLUMNS * sizeof(*out), XE_MEM_SHARED);
    _Float16 *scratch = xe_alloc(e, CAP * WIDTH * sizeof(*scratch), XE_MEM_SHARED);
    fill_weights(weight, COLUMNS * WIDTH / 32, 0, 123);
    fill_activation(input, CAP * WIDTH, 81);
    uint8_t *packed_weight = test_pack_weight(e, weight, COLUMNS, WIDTH, 1, 34);
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; ++s) {
        const int rows = sizes[s];
        for (size_t i = 0; i < CAP * COLUMNS; ++i) out[i] = NAN;
        const _Float16 *dense_input = xe_mellum_gpu_quantize(e, input, scratch, rows, WIDTH);
        xe_mellum_gpu_dense(e, packed_weight, dense_input, out, rows, COLUMNS, WIDTH);
        xe_gpu_wait(e);
        for (int column = 0; column < COLUMNS; ++column) {
            float decoded[WIDTH];
            decode_row(decoded, weight + column * WIDTH / 32 * 34, WIDTH, 0);
            for (int row = 0; row < rows; ++row) {
                const double reference = e->mellum->gpu->xmx
                    ? dot(decoded, input + row * WIDTH, WIDTH)
                    : dot_q8(decoded, input + row * WIDTH, WIDTH);
                check_value(&check, row, column, out[row * COLUMNS + column], reference, 1e-6);
            }
            for (int row = rows; row < CAP; ++row)
                check_guard(&check, row, column, out[row * COLUMNS + column]);
        }
    }
    xe_free(e, scratch, XE_MEM_SHARED);
    xe_free(e, out, XE_MEM_SHARED);
    xe_free(e, input, XE_MEM_SHARED);
    if (packed_weight != weight) xe_free(e, packed_weight, XE_MEM_SHARED);
    xe_free(e, weight, XE_MEM_SHARED);
    return report(check);
}

static int check_routed(xe_engine *e) {
    enum { INPUT = XE_MELLUM_EMBD, MID = XE_MELLUM_FFN, EXPERTS = 6,
           LAST = 68, CAP = 83, STRIDE = INPUT * MID / 32 * 17 };
    /* Leave expert 0's two rows as a leading guard. Expert 1 spans two tiles,
       expert 2 has no routes, and the other experts end at different tails. */
    const int ranges[] = {0, 2, 37, 37, 48, 51, LAST};
    const int tile_data[][2] = {{1, 2}, {1, 34}, {3, 37}, {4, 48}, {5, 51}};
    const uint32_t tile_count = sizeof tile_data / sizeof tile_data[0];
    check_result gate_check = {.name = "routed mxfp4 gate/up"};
    check_result down_check = {.name = "routed mxfp4 down"};

    uint8_t *gate = xe_alloc(e, EXPERTS * STRIDE, XE_MEM_SHARED);
    uint8_t *up = xe_alloc(e, EXPERTS * STRIDE, XE_MEM_SHARED);
    uint8_t *down = xe_alloc(e, EXPERTS * STRIDE, XE_MEM_SHARED);
    _Float16 *input = xe_alloc(e, CAP * INPUT * sizeof(*input), XE_MEM_SHARED);
    _Float16 *mid = xe_alloc(e, CAP * MID * sizeof(*mid), XE_MEM_SHARED);
    float *out = xe_alloc(e, CAP * INPUT * sizeof(*out), XE_MEM_SHARED);
    int *offsets = xe_alloc(e, sizeof ranges, XE_MEM_SHARED);
    int (*tiles)[2] = xe_alloc(e, sizeof tile_data, XE_MEM_SHARED);
    xe_expert_grids *grids = xe_alloc(e, sizeof(*grids), XE_MEM_SHARED);
    memcpy(offsets, ranges, sizeof ranges);
    memcpy(tiles, tile_data, sizeof tile_data);
    grids->gate_up = (ze_group_count_t){tile_count, MID / 64, 1};
    grids->down = (ze_group_count_t){tile_count, INPUT / 64, 1};

    fill_weights(gate, EXPERTS * STRIDE / 17, 1, 1234);
    fill_weights(up, EXPERTS * STRIDE / 17, 1, 3456);
    fill_weights(down, EXPERTS * STRIDE / 17, 1, 5678);
    fill_activation(input, CAP * INPUT, 8765);
    for (size_t i = 0; i < CAP * MID; ++i) mid[i] = (_Float16)NAN;
    for (size_t i = 0; i < CAP * INPUT; ++i) out[i] = NAN;

    uint8_t *packed_gate = test_pack_weight(e, gate, MID, INPUT, EXPERTS, XE_MELLUM_MX_GATE_BYTES);
    uint8_t *packed_up = test_pack_weight(e, up, MID, INPUT, EXPERTS, XE_MELLUM_MX_GATE_BYTES);
    uint8_t *packed_down = test_pack_weight(e, down, INPUT, MID, EXPERTS, XE_MELLUM_MX_DOWN_BYTES);
    _Float16 *scratch = xe_alloc(e, CAP * INPUT * sizeof(*scratch), XE_MEM_SHARED);
    _Float16 *packed_input = xe_alloc(e, CAP * INPUT * sizeof(*packed_input), XE_MEM_SHARED);
    int *packed_to_route = xe_alloc(e, CAP * sizeof(*packed_to_route), XE_MEM_SHARED);
    for (int row = 0; row < CAP; ++row) packed_to_route[row] = row * XE_MELLUM_TOP;
    const _Float16 *route_input = xe_mellum_gpu_quantize(e, input, scratch, CAP, INPUT);
    ze_kernel_handle_t pack = e->mellum->gpu->route_pack;
    xe_gpu_pointer_arg(pack, 0, route_input);
    xe_gpu_pointer_arg(pack, 1, packed_input);
    xe_gpu_pointer_arg(pack, 2, packed_to_route);
    xe_mellum_launch(e, pack, CAP, 1);

    ze_kernel_handle_t k = e->mellum->gpu->gate_up;
    xe_gpu_pointer_arg(k, 0, packed_gate);
    xe_gpu_pointer_arg(k, 1, packed_up);
    xe_gpu_pointer_arg(k, 2, packed_input);
    xe_gpu_pointer_arg(k, 3, mid);
    xe_gpu_pointer_arg(k, 4, tiles);
    xe_gpu_pointer_arg(k, 5, offsets);
    xe_mellum_launch_indirect(e, k, &grids->gate_up);
    xe_gpu_wait(e);

    for (int expert = 1; expert < EXPERTS; ++expert)
        for (int column = 0; column < MID; ++column) {
            float g[INPUT], u[INPUT];
            size_t start = expert * STRIDE + column * INPUT / 32 * 17;
            decode_row(g, gate + start, INPUT, 1);
            decode_row(u, up + start, INPUT, 1);
            for (int row = ranges[expert]; row < ranges[expert + 1]; ++row) {
                const _Float16 *a = input + row * INPUT;
                const double gate_dot = e->mellum->gpu->xmx ? dot(g, a, INPUT) : dot_q8(g, a, INPUT);
                const double up_dot = e->mellum->gpu->xmx ? dot(u, a, INPUT) : dot_q8(u, a, INPUT);
                const double ref = (double)(_Float16)(gate_dot * up_dot / (1 + exp(-gate_dot)));
                check_value(&gate_check, row, column, mid[row * MID + column],
                            ref, fmax(0x1p-24, 0x1p-10 * fabs(ref)));
            }
        }
    for (int row = 0; row < CAP; ++row)
        if (row < ranges[1] || row >= LAST)
            for (int c = 0; c < MID; ++c)
                check_guard(&gate_check, row, c, mid[row * MID + c]);

    /* Check down with its own deterministic activations. */
    fill_activation(mid, CAP * MID, 41321);
    const _Float16 *down_input = xe_mellum_gpu_quantize(e, mid, scratch, CAP, MID);
    k = e->mellum->gpu->down;
    xe_gpu_pointer_arg(k, 0, packed_down);
    xe_gpu_pointer_arg(k, 1, down_input);
    xe_gpu_pointer_arg(k, 2, out);
    xe_gpu_pointer_arg(k, 3, tiles);
    xe_gpu_pointer_arg(k, 4, offsets);
    xe_mellum_launch_indirect(e, k, &grids->down);
    xe_gpu_wait(e);

    for (int expert = 1; expert < EXPERTS; ++expert)
        for (int column = 0; column < INPUT; ++column) {
            float w[MID];
            size_t start = expert * STRIDE + column * MID / 32 * 17;
            decode_row(w, down + start, MID, 1);
            for (int row = ranges[expert]; row < ranges[expert + 1]; ++row) {
                const double ref = e->mellum->gpu->xmx
                    ? dot(w, mid + row * MID, MID)
                    : dot_q8(w, mid + row * MID, MID);
                check_value(&down_check, row, column, out[row * INPUT + column], ref, 1e-6);
            }
        }
    for (int row = 0; row < CAP; ++row)
        if (row < ranges[1] || row >= LAST)
            for (int c = 0; c < INPUT; ++c)
                check_guard(&down_check, row, c, out[row * INPUT + c]);

    if (packed_gate != gate) xe_free(e, packed_gate, XE_MEM_SHARED);
    if (packed_up != up) xe_free(e, packed_up, XE_MEM_SHARED);
    if (packed_down != down) xe_free(e, packed_down, XE_MEM_SHARED);
    xe_free(e, packed_to_route, XE_MEM_SHARED);
    xe_free(e, packed_input, XE_MEM_SHARED);
    xe_free(e, grids, XE_MEM_SHARED);
    xe_free(e, tiles, XE_MEM_SHARED);
    xe_free(e, offsets, XE_MEM_SHARED);
    xe_free(e, out, XE_MEM_SHARED);
    xe_free(e, scratch, XE_MEM_SHARED);
    xe_free(e, mid, XE_MEM_SHARED);
    xe_free(e, input, XE_MEM_SHARED);
    xe_free(e, down, XE_MEM_SHARED);
    xe_free(e, up, XE_MEM_SHARED);
    xe_free(e, gate, XE_MEM_SHARED);
    const int gate_failed = report(gate_check);
    const int down_failed = report(down_check);
    return gate_failed || down_failed;
}

int main(void) {
    const int cpu_dense_failed = check_cpu_packed_projection(34);
    const int cpu_expert_failed = check_cpu_packed_projection(XE_MELLUM_MX_GATE_BYTES);
    const int cpu_down_failed = check_cpu_packed_projection(XE_MELLUM_MX_DOWN_BYTES);
    xe_engine *e = calloc(1, sizeof(*e));
    xe_mellum_model *model = calloc(1, sizeof(*model));
    if (!e || !model) xe_fatal("out of memory initializing Mellum projection test");
    e->mellum = model;
    xe_gpu_init(e);
    printf("Mellum projection backend %s\n", model->gpu->xmx ? "XMX" : "SIMD16");

    const int dense_failed = check_dense(e);
    const int routed_failed = check_routed(e);
    xe_mellum_gpu_free(e);
    xe_gpu_destroy(e);
    free(model);
    free(e);
    return cpu_dense_failed || cpu_expert_failed || cpu_down_failed || dense_failed || routed_failed;
}
