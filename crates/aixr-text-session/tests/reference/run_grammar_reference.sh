#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../../../.." && pwd)
: "${LLAMA_SOURCE:?Set pinned llama.cpp source checkout or tarball}"
# SHA-256 pin of exact upstream grammar translation unit; no local patch.
test "$(sha256sum "$LLAMA_SOURCE/src/llama-grammar.cpp" | cut -d' ' -f1)" = f34521c32270f435d4c67ffad88b410ea6211738b40e77f5d4de0ff52de38217
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CXX:-c++}" -O1 -std=c++17 -ffunction-sections -fdata-sections -Wl,--gc-sections \
 -I"$LLAMA_SOURCE/src" -I"$LLAMA_SOURCE/include" -I"$LLAMA_SOURCE/ggml/include" \
 "$here/grammar_reference.cpp" "$LLAMA_SOURCE/src/llama-grammar.cpp" -o "$tmp/ref"
cd "$root"
AIXR_GRAMMAR_REFERENCE="$tmp/ref" cargo test --locked -p aixr-text-session --test grammar_reference -- --ignored --nocapture
