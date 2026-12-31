#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LLAMA_SOURCE:?Pinned llama.cpp source}"
: "${LLAMA_LIB_DIR:?Pinned native CPU build bin}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
cargo build --locked --release
target=${CARGO_TARGET_DIR:-../../target}/release
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cargo run --locked --release -p aixr-model-loader --example create_spm_fixture -- "$tmp/standard.gguf"
cc -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -DAIXR_REFERENCE_LLAMA \
   -Iinclude -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" \
   tests/harness_llama.c -L"$target" -L"$LLAMA_LIB_DIR" \
   -Wl,-rpath,"$(realpath "$target")" -Wl,-rpath,"$LLAMA_LIB_DIR" \
   -laixr_text_capi -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/harness"
"$tmp/harness" "$tmp/standard.gguf"
cargo run --locked --release -p aixr-model-loader --example create_bpe_fixture -- "$tmp/llama-bpe.gguf" llama3
cargo run --locked --release -p aixr-model-loader --example create_bpe_fixture -- "$tmp/qwen-bpe.gguf" qwen2
"$tmp/harness" "$tmp/llama-bpe.gguf" 2
"$tmp/harness" "$tmp/qwen-bpe.gguf" 3
cargo run --locked --release -p aixr-model-loader --example create_explicit_family_fixture -- "$tmp/qwen3.gguf" qwen3 tied text
cargo run --locked --release -p aixr-model-loader --example create_explicit_family_fixture -- "$tmp/gemma.gguf" gemma tied text
"$tmp/harness" "$tmp/qwen3.gguf" 4
"$tmp/harness" "$tmp/gemma.gguf" 6
