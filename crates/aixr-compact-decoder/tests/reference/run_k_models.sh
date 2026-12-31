#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set pinned llama.cpp source directory}"
: "${LLAMA_LIB_DIR:?Set release CPU library bin directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/ggml/include" -isystem "$LLAMA_SOURCE/ggml/src" \
  "$repo/crates/aixr-gguf-matmul/tests/reference/ggml_k_reference.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lggml-base -lm -o "$tmp/ggml-reference"
"$tmp/ggml-reference" "$tmp/reference" small
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" \
   "$here/llama_token_ids.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/llama-token-ids"
cd "$repo"
cargo run --locked --release -p aixr-compact-decoder --example create_k_model_fixtures -- "$tmp/reference" "$tmp/models"
# Compare the exact logical F32 decoding reference through actual external
# llama.cpp CPU. Same-file native quantized vs native dense is checked above.
for family in q2k q3k q4k q5k q6k q8k; do
  cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" "$tmp/models/$family-dense.gguf" 1 3 4 3 5 7
done

# Q8_K is an activation/dot intermediate in upstream GGML, not claimed as
# an upstream model weight path. Native exact K8 is tested above.
for family in q2k q3k q4k q5k q6k; do
  cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --k-packed "$tmp/models/$family.gguf" 1 3 4 3 5 7
done
