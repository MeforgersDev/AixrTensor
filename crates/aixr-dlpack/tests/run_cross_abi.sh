#!/usr/bin/env bash
# Native C audit linking all 8 independently built shared libraries.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
: "${DLPACK_INCLUDE:?set DLPACK_INCLUDE to pinned official include directory}"
profile=${1:-debug}
case "$profile" in release) flags=(--release);; debug) flags=();; *) exit 2;; esac
target=${CARGO_TARGET_DIR:-"$root/target"}
mkdir -p "$target"
target="$(cd "$target" && pwd)"
export CARGO_TARGET_DIR="$target"
packages=(aixr-capi aixr-typed-capi aixr-graph-capi aixr-typed-graph-capi aixr-runtime-capi aixr-pipeline-capi aixr-text-capi aixr-dlpack)
build=(); includes=(); libs=()
for name in "${packages[@]}";do
    build+=(-p "$name")
    includes+=("-I$root/crates/$name/include")
    libs+=("-l${name//-/_}")
done
cargo build --locked --manifest-path "$root/Cargo.toml" "${flags[@]}" "${build[@]}"
"${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror ${CFLAGS:-} "${includes[@]}" -isystem "$DLPACK_INCLUDE" \
    "$root/crates/aixr-dlpack/tests/w19_cross_abi.c" -L"$target/$profile" -Wl,-rpath,"$target/$profile" \
    "${libs[@]}" ${LDFLAGS:-} -o "$target/w19-cross-abi-$profile"
"$target/w19-cross-abi-$profile" "$root/crates/aixr-text-capi/tests/tiny-text.gguf" \
    "$root/crates/aixr-pipeline-capi/fixtures/cpu.pipeline.json" "$root/crates/aixr-pipeline-capi/fixtures/inputs.json"
# Compare public function declarations and actual native ELF exports across
# every participating shared library. A symbol alias or missing export fails.
if [ "$(uname -s)" = Linux ]; then
    manifest="$(mktemp -d)"
    trap 'rm -rf "$manifest"' EXIT
    total=0
    for name in "${packages[@]}"; do
        grep -hoE 'aixr_[a-z_0-9]+\(' "$root/crates/$name/include/"*.h | sed 's/(//' | sort -u > "$manifest/header"
        nm -D --defined-only "$target/$profile/lib${name//-/_}.so" | awk '$3~/^aixr_/{print $3}' | sort -u > "$manifest/exports"
        diff -u "$manifest/header" "$manifest/exports"
        count=$(wc -l < "$manifest/exports")
        total=$((total+count))
    done
    printf 'W19 exact C header/shared library symbol audit: %s declared and exported functions\n' "$total"
fi
