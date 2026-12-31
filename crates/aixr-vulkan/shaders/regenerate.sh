#!/bin/sh
# Run with glslangValidator and spirv-val available (or set GLSLANG / SPIRV_VAL).
set -eu
cd "$(dirname "$0")"
mkdir -p spv
for source in binary.comp unary.comp matmul.comp bias_relu.comp; do
    "${GLSLANG:-glslangValidator}" -V --target-env vulkan1.1 -o "spv/$source.spv" "$source"
    "${SPIRV_VAL:-spirv-val}" --target-env vulkan1.1 "spv/$source.spv"
done
sha256sum *.comp spv/*.spv > SHA256SUMS
