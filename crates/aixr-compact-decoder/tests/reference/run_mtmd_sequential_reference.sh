#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
: "${LLAMA_CPP_HOME:?Set pinned llama.cpp checkout}"
: "${LLAMA_CPP_LIB:?Set built libllama/libmtmd/libggml directory}"
: "${AIXR_SMOL_TEXT:?Set pinned Q8 text GGUF}"
: "${AIXR_SMOL_VISION:?Set pinned Q8 mmproj GGUF}"
test "$(git -C "$LLAMA_CPP_HOME" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test "$(sha256sum "$AIXR_SMOL_TEXT" | cut -d ' ' -f1)" = 2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65
test "$(sha256sum "$AIXR_SMOL_VISION" | cut -d ' ' -f1)" = 7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd
: "${CARGO_TARGET_DIR:=$root/../../target}"
mkdir -p "$CARGO_TARGET_DIR/mtmd-sequential-reference"
work=$(CDPATH= cd -- "$CARGO_TARGET_DIR/mtmd-sequential-reference" && pwd -P)
export CARGO_TARGET_DIR
export LD_LIBRARY_PATH="$LLAMA_CPP_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I"$LLAMA_CPP_HOME/include" -I"$LLAMA_CPP_HOME/ggml/include" -I"$LLAMA_CPP_HOME/tools/mtmd" \
    "$here/mtmd_reference.cpp" -L"$LLAMA_CPP_LIB" -Wl,-rpath,"$LLAMA_CPP_LIB" \
    -lmtmd -lllama -lggml -lggml-base -lggml-cpu -o "$work/original-reference"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I"$LLAMA_CPP_HOME/include" -I"$LLAMA_CPP_HOME/ggml/include" "$here/mtmd_sequential_reference.cpp" \
    -L"$LLAMA_CPP_LIB" -Wl,-rpath,"$LLAMA_CPP_LIB" -lllama -lggml -lggml-base -lggml-cpu \
    -o "$work/sequential-reference"
"$work/original-reference" --fixture "$work/original.ppm"
"$work/original-reference" "$AIXR_SMOL_TEXT" "$AIXR_SMOL_VISION" "$work/original.ppm" "$work/batched.bin"
"$work/sequential-reference" "$AIXR_SMOL_TEXT" "$work/batched.bin" "$work/sequential.bin"
cargo run --release --locked --manifest-path "$root/Cargo.toml" --example mtmd_reference -- \
    "$AIXR_SMOL_TEXT" "$AIXR_SMOL_VISION" "$work/original.ppm" "$work/sequential.bin" \
    --layer-major-reference-math-exact
