#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
: "${LLAMA_CPP_HOME:?Set pinned llama.cpp source checkout}"
: "${LLAMA_CPP_LIB:?Set directory containing built libllama/libmtmd/libggml libraries}"
: "${AIXR_SMOL_TEXT:?Set actual pinned SmolVLM Q8 text GGUF}"
: "${AIXR_SMOL_VISION:?Set actual pinned SmolVLM Q8 mmproj GGUF}"
: "${CARGO_TARGET_DIR:=$root/../../target}"
mkdir -p "$CARGO_TARGET_DIR/mtmd-reference"
work=$(CDPATH= cd -- "$CARGO_TARGET_DIR/mtmd-reference" && pwd -P)
export CARGO_TARGET_DIR
(cd "$LLAMA_CPP_HOME"; printf "%s\n" "736d6df48355ba47750acb0a9613066fdae8e22a94218c40c883869aa2c631aa  tools/mtmd/mtmd.cpp" "be9b314ecc18641a8d4d552f87ab0dda401829c0a2402db734c888dea8b08f3b  tools/mtmd/mtmd-image.cpp" "5709e3079e193accfc386c84cd7b0955aab0aa24278c50ef276efc4c33172191  include/llama.h" "63a128f49db876604ddad2ddf74dcbba260635a0d4fe9fb45e9d65ee83014e24  tools/mtmd/mtmd.h" | sha256sum -c)
test "$(sha256sum "$AIXR_SMOL_TEXT" | cut -d ' ' -f1)" = 2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65
test "$(sha256sum "$AIXR_SMOL_VISION" | cut -d ' ' -f1)" = 7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -I"$LLAMA_CPP_HOME/include" -I"$LLAMA_CPP_HOME/ggml/include" -I"$LLAMA_CPP_HOME/tools/mtmd" "$here/mtmd_reference.cpp" -L"$LLAMA_CPP_LIB" -Wl,-rpath,"$LLAMA_CPP_LIB" -lmtmd -lllama -lggml -o "$work/mtmd-reference"
"$work/mtmd-reference" --fixture "$work/original.ppm"
"$work/mtmd-reference" "$AIXR_SMOL_TEXT" "$AIXR_SMOL_VISION" "$work/original.ppm" "$work/actual.bin"
cargo run --release --locked --manifest-path "$root/Cargo.toml" --example mtmd_reference -- "$AIXR_SMOL_TEXT" "$AIXR_SMOL_VISION" "$work/original.ppm" "$work/actual.bin" "$@"
