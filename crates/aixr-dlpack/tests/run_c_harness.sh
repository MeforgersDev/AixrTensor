#!/usr/bin/env sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
: "${DLPACK_INCLUDE:?Set DLPACK_INCLUDE to the pinned official DLPack include directory}"
profile=${1:-debug}
case "$profile" in debug|release) ;; *) echo "usage: $0 [debug|release]" >&2; exit 2;; esac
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
    -isystem "$DLPACK_INCLUDE" "$root/tests/dlpack_harness.c" \
    -L"$target/$profile" -Wl,-rpath,"$target/$profile" -laixr_dlpack \
    -o "$target/dlpack-harness-$profile"
"$target/dlpack-harness-$profile"
