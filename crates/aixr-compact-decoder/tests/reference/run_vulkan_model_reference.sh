#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set independently built pinned llama.cpp source}"
: "${LLAMA_LIB_DIR:?Set actual native CPU reference library directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
 -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" \
 "$here/llama_token_ids.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" \
 -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/llama-token-ids"
cd "$root"
for family in llama qwen2 qwen3; do
 for mode in tied untied; do
  file="$tmp/$family-$mode.gguf"
  if [ "$family" = qwen3 ]; then
   cargo run --locked --release -p aixr-model-loader --example create_explicit_family_fixture -- "$file" "$family" "$mode"
  elif [ "$mode" = tied ]; then
   cargo run --locked --release -p aixr-model-loader --example "create_${family}_fixture" -- "$file" tied
  else
   cargo run --locked --release -p aixr-model-loader --example "create_${family}_fixture" -- "$file"
  fi
  cargo run --locked --release -p aixr-compact-decoder --features vulkan-model --example compare_vulkan_llama -- "$tmp/llama-token-ids" "$family" "$file" 1 3 4 3 5 7
 done
done
# Actual pinned GGML encodes the K blocks; use existing native model fixture
# builder. GPU reads ORIGINAL compact file, CPU upstream decoded logical
# F32 file provides strict reference independently of activation rounding.
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
 -isystem "$LLAMA_SOURCE/ggml/include" -isystem "$LLAMA_SOURCE/ggml/src" \
 "$root/crates/aixr-gguf-matmul/tests/reference/ggml_k_reference.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lggml-base -lm -o "$tmp/ggml-reference"
"$tmp/ggml-reference" "$tmp/k-reference" small
cargo run --locked --release -p aixr-compact-decoder --example create_k_model_fixtures -- "$tmp/k-reference" "$tmp/k-models"
for family in q2k q3k q4k q5k q6k q8k; do
 cargo run --locked --release -p aixr-compact-decoder --features vulkan-model --example compare_vulkan_llama -- "$tmp/llama-token-ids" llama-packed-dense "$tmp/k-models/$family.gguf" "$tmp/k-models/$family-dense.gguf" 1 3 4 3 5 7
done
# GGML Q8_K is an activation intermediate and not claimed as an upstream
# packed model format. These five same-file comparisons allow the explicitly
# distinct Q8_K activation arithmetic, separately labelled.
for family in q2k q3k q4k q5k q6k; do
 cargo run --locked --release -p aixr-compact-decoder --features vulkan-model --example compare_vulkan_llama -- "$tmp/llama-token-ids" llama-packed-same "$tmp/k-models/$family.gguf" 1 3 4 3 5 7
done
