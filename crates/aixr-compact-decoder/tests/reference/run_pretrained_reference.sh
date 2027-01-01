#!/usr/bin/env sh
# Optional actual pretrained comparison, pinned public artifacts, no Python.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set pinned source}"
: "${LLAMA_LIB_DIR:?Set native CPU library directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
assets=${AIXR_PRETRAINED_ASSETS:-"$tmp"}
mkdir -p "$assets"
fetch() {
    file=$1
    expected=$2
    if [ ! -f "$assets/$file" ]; then
        curl -fLsS "https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/$file" -o "$assets/$file"
    fi
    printf '%s  %s\n' "$expected" "$assets/$file" | sha256sum -c -
}
fetch stories260K.gguf 270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d
fetch stories15M.gguf 61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
    -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" \
    "$here/llama_token_ids.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" \
    -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/llama-token-ids"
cd "$root"
for file in stories260K.gguf stories15M.gguf; do
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --pretrained "$assets/$file" 1 3 4 3 5 7
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --pretrained "$assets/$file" 1 298 301 141 255 89 1 2
done
