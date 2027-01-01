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
for source in dlpack_harness w18_harness w19_exchange_harness w20_retained_harness w21_batch_harness; do
    # CFLAGS/LDFLAGS are optional native test instrumentation controls.
    "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror ${CFLAGS:-} -I"$root/include" \
        -isystem "$DLPACK_INCLUDE" "$root/tests/$source.c" \
        -L"$target/$profile" -Wl,-rpath,"$target/$profile" -laixr_dlpack ${LDFLAGS:-} \
        -o "$target/$source-$profile"
    "$target/$source-$profile"
done
if [ "$(uname -s)" = Linux ]; then
    "${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror ${CFLAGS:-} -I"$root/include" \
        -isystem "$DLPACK_INCLUDE" "$root/tests/w20_loader.c" -ldl -pthread ${LDFLAGS:-} -o "$target/w20-loader-$profile"
    "$target/w20-loader-$profile" "$target/$profile/libaixr_dlpack.so"
fi
