#!/usr/bin/env sh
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
file="$assets/stories260K.gguf"
if [ ! -f "$file" ]; then
    curl -fLsS 'https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories260K.gguf' -o "$file"
fi
printf '%s  %s\n' '270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d' "$file" | sha256sum -c -
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" "$here/native_prompt_reference.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/reference"
cd "$root"
cargo run --locked --release -p aixr-compact-decoder --example native_prompt_reference -- "$tmp/reference" "$file" "$tmp"
cargo run --locked --release -p aixr-compact-decoder --example actual_shared_kv_reference -- "$file"
