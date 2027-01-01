#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
: "${LLAMA_CPP_HOME:?Set pinned llama.cpp checkout}"
: "${LLAMA_CPP_LIB:?Set compiled GGML library directory}"
test "$(git -C "$LLAMA_CPP_HOME" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
: "${CARGO_TARGET_DIR:=$root/../../target}"
mkdir -p "$CARGO_TARGET_DIR/fma32-reference"
work=$(CDPATH= cd -- "$CARGO_TARGET_DIR/fma32-reference" && pwd -P)
export CARGO_TARGET_DIR
export LD_LIBRARY_PATH="$LLAMA_CPP_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for name in fma32 rope; do
    "${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror \
        -I"$LLAMA_CPP_HOME/ggml/include" "$here/${name}_reference.c" \
        -L"$LLAMA_CPP_LIB" -Wl,-rpath,"$LLAMA_CPP_LIB" -lggml-cpu -lggml-base -lggml -lm \
        -o "$work/$name-reference"
    "$work/$name-reference" "$work/$name.bin"
done
AIXR_FMA32_REFERENCE="$work/fma32.bin" AIXR_ROPE_REFERENCE="$work/rope.bin" cargo test \
    --locked --manifest-path "$root/Cargo.toml" --test reference_math -- --include-ignored --nocapture
