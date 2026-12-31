/* Original test harness; actual pinned GGML encodes and decodes unchanged. */
#include <ggml.h>
#include <ggml-quants.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) return 1;
    FILE *f = fopen(argv[1], "wb");
    if (!f) return 2;
    const size_t rows = 7, cols = 768, n = rows * cols;
    float *src = malloc(n * sizeof(float)), *ref = malloc(n * sizeof(float));
    if (!src || !ref) return 3;
    for (size_t i = 0; i < n; ++i) {
        float a = ((float)((i * 47 + i / 11 * 31) % 509) - 254.0f) / 37.0f;
        src[i] = a * (float)(1 + i / 256 % 7) * (argc==3 ? 0.001f : 1.0f);
    }
    for (int id = 10; id <= 15; id++) {
        const struct ggml_type_traits *t = ggml_get_type_traits((enum ggml_type)id);
        if (!t || t->blck_size != 256 || (id != 15 && (!t->from_float_ref || !t->to_float))) return 4;
        const size_t bytes = n / 256 * t->type_size;
        void *packed = calloc(1, bytes);
        if (!packed) return 5;
        if (id == 15) {
            quantize_row_q8_K_ref(src, (block_q8_K *)packed, (int64_t)n);
            dequantize_row_q8_K((const block_q8_K *)packed, ref, (int64_t)n);
        } else {
            t->from_float_ref(src, packed, (int64_t)n);
            t->to_float(packed, ref, (int64_t)n);
        }
        if (fwrite(packed, 1, bytes, f) != bytes || fwrite(ref, sizeof(float), n, f) != n)
            return 6;
        printf("actual GGML type=%s packed=%zu decoded=%zu\n", t->type_name, bytes, n);
        free(packed);
    }
    free(src); free(ref);
    return fclose(f) == 0 ? 0 : 7;
}
