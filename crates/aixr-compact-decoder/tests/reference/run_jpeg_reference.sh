#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Source pixels generated, not copied from a model/photograph.
# ImageMagick's independent libjpeg delegate encodes and decodes the file.
convert -version
convert -size 19x13 gradient:'#103040-#e0c0a0' -colorspace sRGB "$tmp/source.ppm"
convert "$tmp/source.ppm" -colorspace Gray -quality 92 "$tmp/gray.jpg"
convert "$tmp/source.ppm" -sampling-factor 4:4:4 -quality 92 "$tmp/rgb444.jpg"
convert "$tmp/source.ppm" -sampling-factor 4:2:0 -quality 92 "$tmp/rgb420.jpg"
convert "$tmp/source.ppm" -sampling-factor 4:2:0 -interlace Plane -quality 92 "$tmp/progressive.jpg"
convert -size 1x7 gradient:'#102030-#e0c0a0' -sampling-factor 4:4:4 -quality 92 "$tmp/odd.jpg"
for n in gray rgb444 rgb420 progressive odd; do
  convert "$tmp/$n.jpg" -colorspace sRGB -depth 8 "rgb:$tmp/$n.rgb"
done
cd "$root"
AIXR_JPEG_FIXTURES="$tmp" cargo test --locked -p aixr-compact-decoder --test jpeg -- --include-ignored --nocapture
