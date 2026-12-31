#!/usr/bin/env sh
# Optional independent C comparisons. Reference libraries must already be built/
# installed by the caller. They are not runtime dependencies or vendored source.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
: "${CARGO_TARGET_DIR:=$root/target}"
mkdir -p "$CARGO_TARGET_DIR"
CARGO_TARGET_DIR=$(CDPATH= cd -- "$CARGO_TARGET_DIR" && pwd)
export CARGO_TARGET_DIR
cargo build --manifest-path "$root/Cargo.toml" --release
ran=0
if [ -n "${ORT_HOME:-}" ]; then
    "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" \
      -isystem "$ORT_HOME/include" "$root/tests/reference_ort.c" \
      -L"$ORT_HOME/lib" -L"$CARGO_TARGET_DIR/release" \
      -Wl,-rpath,"$ORT_HOME/lib" -Wl,-rpath,"$CARGO_TARGET_DIR/release" \
      -lonnxruntime -laixr_capi -lm -o "$CARGO_TARGET_DIR/reference-ort"
    "$CARGO_TARGET_DIR/reference-ort";ran=1
fi
if [ -n "${GGML_INCLUDE:-}" ] && [ -n "${GGML_LIB:-}" ]; then
    "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" \
      -isystem "$GGML_INCLUDE" "$root/tests/reference_ggml.c" \
      -L"$GGML_LIB" -L"$CARGO_TARGET_DIR/release" \
      -Wl,-rpath,"$GGML_LIB" -Wl,-rpath,"$CARGO_TARGET_DIR/release" \
      -lggml -lggml-cpu -lggml-base -laixr_capi -lm -o "$CARGO_TARGET_DIR/reference-ggml"
    "$CARGO_TARGET_DIR/reference-ggml";ran=1
fi
if [ "$ran" = 0 ]; then echo "Set ORT_HOME or both GGML_INCLUDE/GGML_LIB to run a reference fixture." >&2; exit 2; fi
