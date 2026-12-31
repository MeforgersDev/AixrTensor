#!/usr/bin/env sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
: "${AIXR_TYPED_VULKAN_TEST_UUID:?supply exact software Vulkan adapter UUID}"
profile=${1:-debug}
case "$profile" in debug|release) ;; *) echo "usage: $0 [debug|release]" >&2;exit 2;; esac
target=${CARGO_TARGET_DIR:-"$root/target"}
mkdir -p "$target";target=$(CDPATH= cd -- "$target" && pwd);export CARGO_TARGET_DIR="$target"
if [ "$profile" = release ]; then
    cargo build --locked --manifest-path "$root/Cargo.toml" --release --features vulkan
else
    cargo build --locked --manifest-path "$root/Cargo.toml" --features vulkan
fi
"${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" "$root/tests/typed_vulkan_c.c" \
    -L"$target/$profile" -Wl,-rpath,"$target/$profile" -laixr_runtime_capi -o "$target/typed-vulkan-c-$profile"
"$target/typed-vulkan-c-$profile"
