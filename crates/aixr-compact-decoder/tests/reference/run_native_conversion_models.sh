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
cargo run --locked --release -p aixr-compact-decoder --example native_conversion_models -- "$tmp/models"
for f in source f16; do
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" "$tmp/models/tied-$f.gguf" 1 3 4 3 5 7
done
# Packed external CPU dots may quantize activations, unlike native strict F32
# activation policy. The existing compare tool declares separate 5e-3 mixed
# tolerance and independently checks Aixr native packed/dense parity.
for f in q2k q3k q4k q5k q6k; do
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --k-packed "$tmp/models/tied-$f.gguf" 1 3 4 3 5 7
done
cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --packed-activation "$tmp/models/untied-mixed.gguf" 1 3 4 3 5 7
for f in q4_0 q8_0; do
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --packed-activation "$tmp/models/tied-$f.gguf" 1 3 4 3 5 7
done
# GGML CPU BF16 uses BF16 activation vec_dot_type (ggml-cpu.c), while
# native preserves activation F32. Preserve strict F32-decoded comparison
# separately; use the pre-existing explicit mixed-policy tolerance here.
cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" --bf16-activation "$tmp/models/tied-bf16.gguf" 1 3 4 3 5 7
for f in q2k q3k q4k q5k q6k q4_0 q8_0 f16 bf16; do
    cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" "$tmp/models/tied-$f-decoded.gguf" 1 3 4 3 5 7
done
cargo run --locked --release -p aixr-compact-decoder --example compare_llama_reference -- "$tmp/llama-token-ids" "$tmp/models/untied-mixed-decoded.gguf" 1 3 4 3 5 7
