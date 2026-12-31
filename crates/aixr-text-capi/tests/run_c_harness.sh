#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:-debug}
args=()
case "$profile" in debug);; release) args+=(--release);; *) exit 2;; esac
cargo build --locked --offline "${args[@]}"
target=${CARGO_TARGET_DIR:-../../target}/"$profile"
cc -std=c11 -Wall -Wextra -Wpedantic -Werror -Iinclude tests/harness.c -L"$target" -laixr_text_capi -Wl,-rpath,"$(realpath "$target")" -o "$target/aixr-text-harness"
"$target/aixr-text-harness" tests/tiny-text.gguf
comm -3 <(grep -oE 'aixr_text_[a-z_]+\(' include/* | sed 's/.*\(aixr_text_[a-z_]*\)(/\1/' | sort -u) <(nm -D --defined-only "$target/libaixr_text_capi.so" | awk '$3~/^aixr_text_/{print $3}' | sort -u) | tee "$target/text-symbol-diff.txt"
test ! -s "$target/text-symbol-diff.txt"
