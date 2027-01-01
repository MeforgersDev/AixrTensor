#!/usr/bin/env sh
# Independent same-file comparison. The Rust coverage test explicitly
# selects a SoftwareCpu Vulkan adapter and refuses absent shader support.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
: "${ORT_HOME:?Set ORT_HOME to official ORT 1.22.0 CPU distribution}"
test "$(cat "$ORT_HOME/VERSION_NUMBER")" = 1.22.0
test "$(cat "$ORT_HOME/GIT_COMMIT_ID")" = f217402897f40ebba457e2421bc0a4702771968e
: "${CARGO_TARGET_DIR:=$root/target}"
mkdir -p "$CARGO_TARGET_DIR"
CARGO_TARGET_DIR=$(CDPATH= cd -- "$CARGO_TARGET_DIR" && pwd -P)
export CARGO_TARGET_DIR
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
    -isystem "$ORT_HOME/include" "$here/typed_dynamic_ort.c" \
    -L"$ORT_HOME/lib" -Wl,-rpath,"$ORT_HOME/lib" -lonnxruntime \
    -o "$CARGO_TARGET_DIR/aixr-typed-dynamic-ort"
AIXR_TYPED_DYNAMIC_ORT="$CARGO_TARGET_DIR/aixr-typed-dynamic-ort" \
    cargo test --locked --manifest-path "$root/Cargo.toml" --features vulkan-coverage \
    --test typed_dynamic systematic_same_file_typed_gpu_cpu_ort_coverage -- \
    --ignored --nocapture
