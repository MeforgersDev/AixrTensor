#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set exact pinned llama source}"
: "${LLAMA_LIB_DIR:?Set actual built CPU lib directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/ggml/include" \
 "$here/decode_native_wire.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lggml-base -o "$tmp/decode"
cd "$root"
cargo run --locked --release -p aixr-gguf --example reference_encoder -- "$tmp/decode" "$tmp/blocks"
