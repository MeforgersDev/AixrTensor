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
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cargo run --locked --offline "${args[@]}" -p aixr-model-loader --example create_spm_fixture -- "$tmp/standard.gguf"
cc -std=c11 -Wall -Wextra -Wpedantic -Werror -Iinclude tests/harness_llama.c -L"$target" -laixr_text_capi -Wl,-rpath,"$(realpath "$target")" -o "$target/aixr-text-harness-llama"
"$target/aixr-text-harness-llama" "$tmp/standard.gguf"
cargo run --locked --offline "${args[@]}" -p aixr-model-loader --example create_bpe_fixture -- "$tmp/llama-bpe.gguf" llama3
cargo run --locked --offline "${args[@]}" -p aixr-model-loader --example create_bpe_fixture -- "$tmp/qwen-bpe.gguf" qwen2
"$target/aixr-text-harness-llama" "$tmp/llama-bpe.gguf" 2
"$target/aixr-text-harness-llama" "$tmp/qwen-bpe.gguf" 3
cargo run --locked --offline "${args[@]}" -p aixr-model-loader --example create_explicit_family_fixture -- "$tmp/qwen3.gguf" qwen3 tied text
cargo run --locked --offline "${args[@]}" -p aixr-model-loader --example create_explicit_family_fixture -- "$tmp/gemma.gguf" gemma tied text
"$target/aixr-text-harness-llama" "$tmp/qwen3.gguf" 4
"$target/aixr-text-harness-llama" "$tmp/gemma.gguf" 5
"$target/aixr-text-harness-llama" "$tmp/gemma.gguf" 6
comm -3 <(grep -oE 'aixr_text_[a-z_]+\(' include/* | sed 's/.*\(aixr_text_[a-z_]*\)(/\1/' | sort -u) <(nm -D --defined-only "$target/libaixr_text_capi.so" | awk '$3~/^aixr_text_/{print $3}' | sort -u) | tee "$target/text-symbol-diff.txt"
test ! -s "$target/text-symbol-diff.txt"
