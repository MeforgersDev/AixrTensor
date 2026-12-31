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
"${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" "$root/tests/c_harness.c" \
    -L"$target/$profile" -Wl,-rpath,"$target/$profile" -laixr_runtime_capi -lm -o "$target/async-c-harness-$profile"
"$target/async-c-harness-$profile"
"${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" "$root/tests/typed_async_c.c" \
    -L"$target/$profile" -Wl,-rpath,"$target/$profile" -laixr_runtime_capi -lm -pthread -o "$target/typed-async-c-harness-$profile"
"$target/typed-async-c-harness-$profile"
if [ -n "${ORT_HOME:-}" ]; then
    "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" -isystem "$ORT_HOME/include" \
      "$root/tests/reference_ort.c" -L"$ORT_HOME/lib" -L"$target/$profile" \
      -Wl,-rpath,"$ORT_HOME/lib" -Wl,-rpath,"$target/$profile" -lonnxruntime -laixr_runtime_capi -lm -pthread -o "$target/async-ort-$profile"
    "$target/async-ort-$profile"
    "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" -isystem "$ORT_HOME/include" \
      "$root/tests/typed_async_ort.c" -L"$ORT_HOME/lib" -L"$target/$profile" \
      -Wl,-rpath,"$ORT_HOME/lib" -Wl,-rpath,"$target/$profile" -lonnxruntime -laixr_runtime_capi -lm -pthread -o "$target/typed-async-ort-$profile"
    "$target/typed-async-ort-$profile"
fi
