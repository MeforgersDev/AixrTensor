#!/bin/sh
set -eu
# Requires Git, C compiler and zlib headers. No Python.
# Exact public libpng release commit and its freely licensed PngSuite.
base=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH='' cd -- "$base/../../../.." && pwd)
assets=${AIXR_PNG_REFERENCE_DIR:-"$repo/target/png-reference"}
mkdir -p "$assets"
if [ ! -d "$assets/libpng/.git" ]; then
    git clone --depth 1 --branch v1.6.50 https://github.com/pnggroup/libpng.git "$assets/libpng"
fi
test "$(git -C "$assets/libpng" rev-parse HEAD)" = 2b978915d82377df13fcbb1fb56660195ded868a
lib="$assets/libpng"
cp "$lib/scripts/pnglibconf.h.prebuilt" "$lib/pnglibconf.h"
# Build actual pinned libpng source plus oracle; no upstream code in product.
srcs=''
for name in png pngerror pngget pngmem pngpread pngread pngrio pngrtran pngrutil pngset pngtrans pngwio pngwrite pngwtran pngwutil; do
    srcs="$srcs $lib/$name.c"
done
# shellcheck disable=SC2086
${CC:-cc} -std=c11 -O2 -DPNG_ARM_NEON_OPT=0 -I"$lib" "$base/png_oracle.c" $srcs -lz -lm -o "$assets/png_oracle"
mkdir -p "$assets/fixtures"
manifest="$assets/fixtures/manifest.tsv"
: > "$manifest"
for f in "$lib"/contrib/pngsuite/*.png; do
    name=$(basename "$f")
    cp "$f" "$assets/fixtures/$name"
    dims=$("$assets/png_oracle" "$f" "$assets/fixtures/$name.rgb")
    printf '%s\t%s\t%s\n' "$name" "$name.rgb" "$dims" >> "$manifest"
done
cd "$repo"
AIXR_PNG_FIXTURES="$assets/fixtures" cargo test --locked -p aixr-compact-decoder --test png -- external_png_pixel_oracle --ignored --nocapture
