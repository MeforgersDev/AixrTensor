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
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" \
 "$here/llama_token_ids.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/llama-token-ids"
cd "$root"
cargo run --locked --release -p aixr-compact-decoder --example native_conversion_models -- "$tmp/models" --iq-grid
for f in iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq1_s iq1_m; do
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" "$tmp/models/tied-$f-decoded.gguf" 1 3 4 3 5 7
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --packed-activation "$tmp/models/tied-$f.gguf" 1 3 4 3 5 7
done
