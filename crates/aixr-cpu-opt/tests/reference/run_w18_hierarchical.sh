#!/usr/bin/env sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
: "${ORT_HOME:?Set to official ONNX Runtime 1.22.0 Linux CPU unpacked artifact}"
target=${CARGO_TARGET_DIR:-"$root/target"}
mkdir -p "$target"
target=$(CDPATH= cd -- "$target" && pwd);export CARGO_TARGET_DIR="$target"
"${CC:-cc}" -shared -fPIC -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -isystem "$ORT_HOME/include" "$root/tests/reference/mixed_ort.c" \
 -L"$ORT_HOME/lib" -Wl,-rpath,"$ORT_HOME/lib" -lonnxruntime -o "$target/w18_hierarchical_ort_ref.so"
cargo run --locked --release --manifest-path "$root/Cargo.toml" --example w18_hierarchical_reference -- "$target/w18_hierarchical_ort_ref.so"
