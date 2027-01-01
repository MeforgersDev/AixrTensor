#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
: "${LLAMA_CPP_HOME:?Set pinned llama.cpp checkout}"
: "${LLAMA_CPP_LIB:?Set directory containing compiled GGML CPU and base libraries}"
test "$(git -C "$LLAMA_CPP_HOME" rev-parse HEAD)" = 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1
: "${CARGO_TARGET_DIR:=$root/../../target}"
mkdir -p "$CARGO_TARGET_DIR/rms-reference"
work=$(CDPATH= cd -- "$CARGO_TARGET_DIR/rms-reference" && pwd -P)
export CARGO_TARGET_DIR
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
    -I"$LLAMA_CPP_HOME/ggml/include" "$here/rms_reference.c" \
    -L"$LLAMA_CPP_LIB" -Wl,-rpath,"$LLAMA_CPP_LIB" -lggml-cpu -lggml-base -lggml -lm \
    -o "$work/ggml-rms-reference"
LD_LIBRARY_PATH="$LLAMA_CPP_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$work/ggml-rms-reference" "$work/rms-reference.bin"
AIXR_RMS_REFERENCE="$work/rms-reference.bin" cargo test --locked --manifest-path "$root/Cargo.toml" \
    --test rms_reduction rounded_squares_wide_sum_matches_actual_ggml -- --ignored --nocapture
