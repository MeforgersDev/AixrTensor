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
assets=${AIXR_VISION_ASSETS:-"$tmp"}
mkdir -p "$assets"
file="$assets/smol-mmproj-q8.gguf"
if [ ! -f "$file" ]; then
    curl -fLsS 'https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/b9e4379657e1450d04d02eec8e345667265b0a00/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf' -o "$file"
fi
printf '%s  %s\n' '7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd' "$file" | sha256sum -c -
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/ggml/include" "$here/siglip_crop_reference.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lggml-base -lggml-cpu -lm -o "$tmp/reference"
language="$assets/smol-language-q8.gguf"
if [ ! -f "$language" ]; then
    curl -fLsS 'https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/b9e4379657e1450d04d02eec8e345667265b0a00/SmolVLM-256M-Instruct-Q8_0.gguf' -o "$language"
fi
printf '%s  %s\n' '2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65' "$language" | sha256sum -c -
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" "$here/native_prompt_reference.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/llama-reference"
cd "$root"
cargo run --locked --release -p aixr-compact-decoder --example siglip_crop_reference -- "$tmp/reference" "$file" "$tmp" "$tmp/llama-reference" "$language"
