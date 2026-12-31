#!/usr/bin/env sh
# Linux C compiler/linker harness. No third-party runtime needed.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
profile=debug
case "${1:-debug}" in
  debug) ;;
  release) profile=release ;;
  *) echo "usage: $0 [debug|release]" >&2; exit 2 ;;
esac
target=${CARGO_TARGET_DIR:-"$root/target"}
mkdir -p "$target"
target=$(CDPATH= cd -- "$target" && pwd)
export CARGO_TARGET_DIR="$target"
if [ "$profile" = release ]; then
    cargo build --locked --manifest-path "$root/Cargo.toml" --release
else
    cargo build --locked --manifest-path "$root/Cargo.toml"
fi
"${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" \
    "$root/tests/c_harness.c" -L"$target/$profile" -Wl,-rpath,"$target/$profile" \
    -laixr_capi -lm -pthread -o "$target/c-harness-$profile"
"$target/c-harness-$profile"
