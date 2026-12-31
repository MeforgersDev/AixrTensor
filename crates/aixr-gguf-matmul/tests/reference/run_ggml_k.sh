#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set pinned llama.cpp source directory}"
: "${LLAMA_LIB_DIR:?Set shared library directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/ggml/include" -isystem "$LLAMA_SOURCE/ggml/src" \
   "$here/ggml_k_reference.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lggml-base -lm -o "$tmp/ggml-reference"
"$tmp/ggml-reference" "$tmp/reference"
cd "$repo"
cargo run --locked --release -p aixr-gguf-matmul --example compare_ggml_k -- "$tmp/reference"
