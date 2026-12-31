#!/usr/bin/env sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
profile=${1:-debug}
case "$profile" in debug|release) ;; *) echo "usage: $0 [debug|release]" >&2; exit 2;; esac
target=${CARGO_TARGET_DIR:-"$root/target"}
mkdir -p "$target";target=$(CDPATH= cd -- "$target" && pwd);export CARGO_TARGET_DIR="$target"
if [ "$profile" = release ]; then
 cargo build --locked --manifest-path "$root/Cargo.toml" --release
else
 cargo build --locked --manifest-path "$root/Cargo.toml"
fi
"${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -I"$root/include" "$root/tests/prepared_cpu_c.c" \
 -L"$target/$profile" -Wl,-rpath,"$target/$profile" -laixr_runtime_capi -lm -o "$target/prepared-cpu-c-$profile"
"$target/prepared-cpu-c-$profile"
if [ -n "${ORT_HOME:-}" ]; then
 "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -DAIXR_COMPARE_ORT -I"$root/include" -isystem "$ORT_HOME/include" "$root/tests/prepared_cpu_c.c" \
 -L"$target/$profile" -L"$ORT_HOME/lib" -Wl,-rpath,"$target/$profile" -Wl,-rpath,"$ORT_HOME/lib" -laixr_runtime_capi -lonnxruntime -lm -o "$target/prepared-cpu-ort-$profile"
 "$target/prepared-cpu-ort-$profile"
fi
