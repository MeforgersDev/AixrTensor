#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
: "${ORT_HOME:?Set ORT_HOME to official ORT 1.22.0 CPU distribution}"
test "$(cat "$ORT_HOME/VERSION_NUMBER")" = 1.22.0
test "$(cat "$ORT_HOME/GIT_COMMIT_ID")" = f217402897f40ebba457e2421bc0a4702771968e
runner=$(mktemp -d)
trap 'rm -rf "$runner"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$ORT_HOME/include" "$root/../aixr-onnx/tests/reference/typed_dynamic_ort.c" -L"$ORT_HOME/lib" -Wl,-rpath,"$ORT_HOME/lib" -lonnxruntime -o "$runner/ort"
AIXR_TILE_ORT="$runner/ort" cargo test --locked --manifest-path "$root/Cargo.toml" --test vulkan_structured_tile actual_onnxruntime_same_model_cpu_and_tiled_gpu -- --ignored --nocapture
