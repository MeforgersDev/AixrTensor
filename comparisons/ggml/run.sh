#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
: "${GGML_INCLUDE:?Set GGML_INCLUDE to the pinned ggml include directory}"
: "${GGML_LIB:?Set GGML_LIB to the native ggml build library directory}"
test "$(git -C "$GGML_INCLUDE" rev-parse HEAD)" = f60c9ab38a8d62bbc237960727709361c9bbb0fe
test -z "$(git -C "$GGML_INCLUDE" status --porcelain)"
: "${CARGO_TARGET_DIR:=$root/target}"
mkdir -p "$CARGO_TARGET_DIR"
CARGO_TARGET_DIR=$(CDPATH= cd -- "$CARGO_TARGET_DIR" && pwd -P)
export CARGO_TARGET_DIR
cargo build --locked --manifest-path "$root/Cargo.toml" --release -p aixr-capi
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
 -I"$root/crates/aixr-capi/include" -isystem "$GGML_INCLUDE" "$here/matmul.c" \
 -L"$GGML_LIB" -L"$CARGO_TARGET_DIR/release" -Wl,-rpath,"$GGML_LIB" -Wl,-rpath,"$CARGO_TARGET_DIR/release" \
 -lggml -lggml-cpu -lggml-base -laixr_capi -lm -o "$CARGO_TARGET_DIR/aixr-ggml-matmul"
"$CARGO_TARGET_DIR/aixr-ggml-matmul" "$@"
