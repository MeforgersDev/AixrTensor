/* Independent pinned GGML CPU graph fixture, no AixrTensor dependency. */
#include <ggml.h>
#include <ggml-cpu.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng = 0x6d21a4c9;

static uint32_t next_word(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static float value(void) {
    return (float)((int32_t)(next_word() % 200001) - 100000) / 1024.0f;
}

static void write_word(FILE *file, uint32_t x) {
    const unsigned char bytes[4] = {
        (unsigned char)x, (unsigned char)(x >> 8),
        (unsigned char)(x >> 16), (unsigned char)(x >> 24)
    };
    if (fwrite(bytes, 1, sizeof(bytes), file) != sizeof(bytes)) {
        exit(6);
    }
}

static void write_float(FILE *file, float x) {
    _Static_assert(sizeof(float) == 4, "binary32 required");
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    write_word(file, bits);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    FILE *file = fopen(argv[1], "wb");
    if (!file) {
        return 3;
    }
    const int widths[] = {1, 3, 7, 16, 31, 32, 63, 64, 65, 127, 128, 288, 576, 1024};
    const float eps[] = {1.0e-6f, 1.0e-5f, 0.01f};
    write_word(file, (uint32_t)(sizeof(widths) / sizeof(widths[0]) * 3 * 4));
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); ++i) {
        for (size_t e = 0; e < 3; ++e) {
            for (int k = 0; k < 4; ++k) {
                const int n = widths[i];
                struct ggml_context *ctx = ggml_init(
                    (struct ggml_init_params){16u * 1024u * 1024u, NULL, false});
                if (!ctx) {
                    return 4;
                }
                struct ggml_tensor *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
                struct ggml_tensor *w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
                for (int j = 0; j < n; ++j) {
                    float xv = value() * (k == 0 ? 0.001f : k == 1 ? 1.0f : k == 2 ? 100.0f : 0.1f);
                    if (k == 3 && j % 17 == 0) {
                        xv = 10000.0f;
                    }
                    ggml_set_f32_1d(x, j, xv);
                    ggml_set_f32_1d(w, j, value() * 0.01f);
                }
                struct ggml_tensor *out = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps[e]), w);
                struct ggml_cgraph *graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, out);
                if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) {
                    return 5;
                }
                write_word(file, (uint32_t)n);
                write_float(file, eps[e]);
                struct ggml_tensor *tensors[] = {x, w, out};
                for (size_t q = 0; q < 3; ++q) {
                    for (int j = 0; j < n; ++j) {
                        write_float(file, ggml_get_f32_1d(tensors[q], j));
                    }
                }
                ggml_free(ctx);
            }
        }
    }
    return fclose(file) != 0;
}
