#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:-debug}
args=()
case "$profile" in debug);; release) args+=(--release);; *) exit 2;; esac
cargo build --locked --offline "${args[@]}"
target=${CARGO_TARGET_DIR:-../../target}/"$profile"
cc -std=c11 -Wall -Wextra -Wpedantic -Werror -Iinclude tests/c_harness.c -L"$target" -laixr_typed_graph_capi -Wl,-rpath,"$(realpath "$target")" -o "$target/typed-graph-c"
"$target/typed-graph-c"
cc -std=c11 -Wall -Wextra -Wpedantic -Werror -Iinclude tests/c_binary.c -L"$target" -laixr_typed_graph_capi -Wl,-rpath,"$(realpath "$target")" -o "$target/typed-graph-binary-c"
"$target/typed-graph-binary-c"
cc -std=c11 -Wall -Wextra -Wpedantic -Werror -pthread -Iinclude tests/c_concurrent.c -L"$target" -laixr_typed_graph_capi -Wl,-rpath,"$(realpath "$target")" -o "$target/typed-graph-concurrent-c"
"$target/typed-graph-concurrent-c"
comm -3 <(grep -oE 'aixr_tgraph_[a-z_]+\(' include/aixr_tgraph.h | tr -d '(' | sort -u) <(nm -D --defined-only "$target/libaixr_typed_graph_capi.so" | awk '$3~/^aixr_tgraph_/{print $3}' |sort -u) | tee "$target/tgraph-symbol-diff.txt"
test ! -s "$target/tgraph-symbol-diff.txt"
if [[ -n "${ORT_HOME:-}" ]]; then
    cc -std=c11 -Wall -Wextra -Wpedantic -Werror -Iinclude -I"$ORT_HOME/include" tests/reference_ort.c -L"$target" -L"$ORT_HOME/lib" -laixr_typed_graph_capi -lonnxruntime -Wl,-rpath,"$(realpath "$target")" -Wl,-rpath,"$(realpath "$ORT_HOME/lib")" -o "$target/tgraph-ort-reference"
    "$target/tgraph-ort-reference"
fi
