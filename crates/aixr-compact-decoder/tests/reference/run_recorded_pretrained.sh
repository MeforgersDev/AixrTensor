#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set pinned actual reference source}"
: "${LLAMA_LIB_DIR:?Set actual native CPU library directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
assets=${AIXR_PRETRAINED_ASSETS:-"$tmp"}
mkdir -p "$assets"
model="$assets/stories260K.gguf"
if [ ! -f "$model" ]; then
  curl -fLsS https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories260K.gguf -o "$model"
fi
printf '270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d  %s\n' "$model" | sha256sum -c -
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" "$here/llama_token_ids.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/ref"
compiler=${AIXR_GLSLANG:-$(command -v glslangValidator)}
cd "$root"
cargo run --locked --release -p aixr-compact-decoder --features vulkan-model --example recorded_pretrained -- "$tmp/ref" "$model" "$compiler" "$tmp/cache" 1 3 4 3 5 7
