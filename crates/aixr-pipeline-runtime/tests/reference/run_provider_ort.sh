#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
: "${ORT_HOME:?Set ORT_HOME to actual pinned CPU ORT 1.22.0}"
test "$(cat "$ORT_HOME/VERSION_NUMBER")" = 1.22.0
test "$(cat "$ORT_HOME/GIT_COMMIT_ID")" = f217402897f40ebba457e2421bc0a4702771968e
: "${CARGO_TARGET_DIR:=$root/target}"
mkdir -p "$CARGO_TARGET_DIR"
CARGO_TARGET_DIR=$(CDPATH= cd -- "$CARGO_TARGET_DIR" && pwd -P)
export CARGO_TARGET_DIR
# Reuse the independent repository C transport, linked only against ORT.
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$ORT_HOME/include" "$root/../aixr-onnx/tests/reference/typed_dynamic_ort.c" -L"$ORT_HOME/lib" -Wl,-rpath,"$ORT_HOME/lib" -lonnxruntime -o "$CARGO_TARGET_DIR/aixr-provider-ort"
AIXR_PROVIDER_ORT="$CARGO_TARGET_DIR/aixr-provider-ort" cargo test --locked --manifest-path "$root/Cargo.toml" --features vulkan --test owned_provider actual_provider_ort_same_model -- --ignored --nocapture
