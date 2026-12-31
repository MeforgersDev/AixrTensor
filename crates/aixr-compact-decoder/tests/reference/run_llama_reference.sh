#!/usr/bin/env sh
# Optional actual Linux CPU comparison, never required by AixrTensor.
# Build pinned llama.cpp independently:
# cmake -S "$LLAMA_SOURCE" -B /path/to/build -DGGML_NATIVE=ON \
#   -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_VULKAN=OFF \
#   -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
#   -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF \
#   -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
# cmake --build /path/to/build --target llama
# export LLAMA_LIB_DIR=/path/to/build/bin
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set LLAMA_SOURCE to the pinned llama.cpp checkout}"
: "${LLAMA_LIB_DIR:?Set LLAMA_LIB_DIR to the release CPU build bin directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
  -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" \
  "$here/llama_token_ids.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" \
  -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/llama-token-ids"
cd "$root"
cargo run --locked --release -p aixr-model-loader --example create_llama_fixture -- "$tmp/untied.gguf"
cargo run --locked --release -p aixr-model-loader --example create_llama_fixture -- "$tmp/tied.gguf" tied
for file in "$tmp/untied.gguf" "$tmp/tied.gguf"; do
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" "$file" 1 3 4 3 5 7
done
cargo run --locked --release -p aixr-model-loader --example create_qwen2_fixture -- "$tmp/qwen2-untied.gguf"
cargo run --locked --release -p aixr-model-loader --example create_qwen2_fixture -- "$tmp/qwen2-tied.gguf" tied
for file in "$tmp/qwen2-untied.gguf" "$tmp/qwen2-tied.gguf"; do
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --qwen2 "$file" 1 3 4 3 5 7
    cargo run --locked --release -p aixr-compact-decoder -- --qwen2-token-ids "$file" 1 3 4 3 5 7
done
for family_mode in "qwen3 tied" "qwen3 untied" "gemma tied"; do
    set -- $family_mode
    family=$1
    mode=$2
    file="$tmp/$family-$mode.gguf"
    cargo run --locked --release -p aixr-model-loader --example create_explicit_family_fixture -- "$file" "$family" "$mode"
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" "--$family" "$file" 1 3 4 3 5 7
    cargo run --locked --release -p aixr-compact-decoder -- "--$family-token-ids" "$file" 1 3 4 3 5 7
done
