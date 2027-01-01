#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Pinned llama.cpp source}"
: "${LLAMA_LIB_DIR:?Independent actual GGML CPU reference build}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/ggml/include" -isystem "$LLAMA_SOURCE/ggml/src" "$here/ggml_packed_reference.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lggml-base -lm -o "$tmp/ggml"
"$tmp/ggml" "$tmp/reference"
cd "$root"
cargo run --locked --release -p aixr-vulkan --example compare_ggml_packed -- "$tmp/reference"
