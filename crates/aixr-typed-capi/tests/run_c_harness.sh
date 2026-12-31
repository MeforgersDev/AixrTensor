#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:-debug}
args=()
case "$profile" in debug);; release) args+=(--release);; *) exit 2;; esac
cargo build --locked --offline "${args[@]}"
target=${CARGO_TARGET_DIR:-../../target}/"$profile"
cc -std=c11 -Wall -Wextra -Wpedantic -Werror -Iinclude tests/c_harness.c -L"$target" -laixr_typed_capi -Wl,-rpath,"$(realpath "$target")" -o "$target/typed-c-harness"
"$target/typed-c-harness"
comm -3 <(grep -oE 'aixr_typed_[a-z_]+\(' include/aixr_typed.h | tr -d '(' | sort -u) <(nm -D --defined-only "$target/libaixr_typed_capi.so" | awk '$3~/^aixr_typed_/{print $3}' |sort -u) | tee "$target/typed-symbol-diff.txt"
test ! -s "$target/typed-symbol-diff.txt"
if [[ -n "${ORT_HOME:-}" ]]; then
    cc -std=c11 -Wall -Wextra -Wpedantic -Werror -Iinclude -I"$ORT_HOME/include" tests/reference_ort.c -L"$target" -L"$ORT_HOME/lib" -laixr_typed_capi -lonnxruntime -Wl,-rpath,"$(realpath "$target")" -Wl,-rpath,"$(realpath "$ORT_HOME/lib")" -o "$target/typed-ort-reference"
    "$target/typed-ort-reference"
fi
