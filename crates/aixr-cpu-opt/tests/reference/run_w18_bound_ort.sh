#!/usr/bin/env sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
workspace=$(CDPATH= cd -- "$root/../.." && pwd)
: "${ORT_HOME:?Set to official ONNX Runtime 1.22.0 Linux CPU unpacked artifact}"
target=${CARGO_TARGET_DIR:-"$workspace/target"}
mkdir -p "$target";target=$(CDPATH= cd -- "$target" && pwd);export CARGO_TARGET_DIR="$target"
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -isystem "$ORT_HOME/include" "$root/tests/reference/bound_ort.c" \
 -L"$ORT_HOME/lib" -Wl,-rpath,"$ORT_HOME/lib" -lonnxruntime -o "$target/w18_bound_ort_ref"
"$target/w18_bound_ort_ref" "$target/w18_bound_ort.bin"
cargo run --locked --release --manifest-path "$workspace/Cargo.toml" -p aixr-runtime --example w18_bound_reference -- "$target/w18_bound_ort.bin"
