#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${LLAMA_SOURCE:?Set exact pinned llama source}"
: "${LLAMA_LIB_DIR:?Set native CPU library bin directory}"
test "$(git -C "$LLAMA_SOURCE" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
test -z "$(git -C "$LLAMA_SOURCE" status --porcelain)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$LLAMA_SOURCE/include" -isystem "$LLAMA_SOURCE/ggml/include" "$here/llama_token_ids.c" -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lllama -lggml -lggml-base -lggml-cpu -lm -o "$tmp/ref"
cd "$root"
AIXR_LORA_REFERENCE="$tmp/ref" cargo test --locked -p aixr-compact-decoder --features vulkan-adapter-training --test vulkan_model native_request_adapters_all_projections_import_lru_and_oracle -- --ignored --test-threads=1 --nocapture
