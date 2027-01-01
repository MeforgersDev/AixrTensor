#!/bin/sh
# Run with glslangValidator and spirv-val available (or set GLSLANG / SPIRV_VAL).
set -eu
cd "$(dirname "$0")"
mkdir -p spv
for source in binary.comp unary.comp matmul.comp bias_relu.comp reduce_rows.comp softmax_rows.comp norm_rows.comp batched_matmul.comp attention.comp quantized_matmul.comp check_finite.comp compact_matmul.comp check_indices.comp indexing.comp scatter_add.comp conv2d.comp pool2d.comp norm_rows_affine.comp typed_words.comp typed_reduce.comp typed_i64.comp typed_scatter.comp typed_parallel_reduce.comp typed_parallel_reduce64.comp typed_tiled_matmul64.comp sparse_matmul.comp address_xor.comp ggml_packed.comp; do
    "${GLSLANG:-glslangValidator}" -V --target-env vulkan1.1 -o "spv/$source.spv" "$source"
    "${SPIRV_VAL:-spirv-val}" --target-env vulkan1.1 "spv/$source.spv"
done
sha256sum *.comp *.glsl spv/*.spv > SHA256SUMS
