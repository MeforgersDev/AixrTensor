#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set pinned llama.cpp source}"
: "${LLAMA_LIB_DIR:?Set native CPU library directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
  -isystem "$LLAMA_SOURCE/ggml/include" "$here/hybrid_ssm_reference.c" \
  -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lggml-cpu -lggml-base -lggml -lm -o "$tmp/ref"
cd "$root"
cargo run --locked --release -p aixr-compact-decoder --example hybrid_ssm_reference -- "$tmp/ref" "$tmp/fixture"
