#!/usr/bin/env sh
# Actual native ORT C reference and native Aixr importer, same serialized
# graph and binary inputs. No Python or external runtime in the project.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../.." && pwd -P)
: "${ORT_HOME:?Set pinned actual ORT 1.22.0}"
test "$(cat "$ORT_HOME/VERSION_NUMBER")" = 1.22.0
test "$(cat "$ORT_HOME/GIT_COMMIT_ID")" = f217402897f40ebba457e2421bc0a4702771968e
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -isystem "$ORT_HOME/include" "$root/aixr-onnx/tests/reference/typed_dynamic_ort.c" -L"$ORT_HOME/lib" -Wl,-rpath,"$ORT_HOME/lib" -lonnxruntime -o "$tmp/ort"
cd "$root/.."
: "${CARGO_TARGET_DIR:=$PWD/target}"
mkdir -p "$CARGO_TARGET_DIR"
CARGO_TARGET_DIR=$(CDPATH= cd -- "$CARGO_TARGET_DIR" && pwd -P)
export CARGO_TARGET_DIR
cargo build --locked --release -p aixr-onnx --bin aixr-onnx
cargo run --locked --release -p aixr-pipeline-runtime --example masked_ort -- "$tmp/ort" "$CARGO_TARGET_DIR/release/aixr-onnx" "$tmp/data"
