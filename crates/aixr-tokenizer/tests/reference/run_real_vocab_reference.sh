#!/usr/bin/env sh
# Compare actual vocab-only files committed to the pinned llama.cpp source.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set pinned llama.cpp source}"
: "${LLAMA_LIB_DIR:?Set release CPU library bin directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
  -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" \
  "$here/llama_spm.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" \
  -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/reference"
cd "$root"
for file in llama-spm gpt-2 llama-bpe qwen2; do
    sha256sum "$LLAMA_SOURCE/models/ggml-vocab-$file.gguf"
    cargo run --locked --release -p aixr-tokenizer --example compare_llama_spm -- "$tmp/reference" "$LLAMA_SOURCE/models/ggml-vocab-$file.gguf"
done
