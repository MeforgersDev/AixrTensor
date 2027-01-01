#!/bin/sh
set -eu
cd "$(dirname "$0")/../../../.."
: "${ORT_HOME:?set official ORT 1.22.0 distribution root}"
test "$(cat "$ORT_HOME/VERSION_NUMBER")" = 1.22.0
test "$(cat "$ORT_HOME/GIT_COMMIT_ID")" = f217402897f40ebba457e2421bc0a4702771968e
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
"${CC:-cc}" -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
  -I"$ORT_HOME/include" crates/aixr-pipeline-runtime/tests/reference/custom_onnx_ort.c \
  -L"$ORT_HOME/lib" -Wl,-rpath,"$ORT_HOME/lib" -lonnxruntime -o "$tmp/reference"
AIXR_CUSTOM_ONNX_ORT="$tmp/reference" cargo test --locked -p aixr-pipeline-runtime --test custom_onnx_provider -- --ignored --nocapture
