# Bounded JPEG input for native vision

The image dispatcher now recognizes JPEG SOI separately from PNG and P6,
then admits only 8-bit grayscale or three-component sequential/progressive
JPEG. The first frame header is parsed before entropy decoding: checked
lengths, SOI/EOI, sampling factors, unique component identifiers, quantizer
selectors, MCU padded coefficient geometry and checked pixel/output caps.
The conservative padded-stage admission estimate (8 bytes per padded sample
plus 6 bytes per pixel) limits geometry, not measured peak RSS. Grayscale
expands to RGB and RGB24 is retained with exact dimensions. CMYK, lossless,
arithmetic, 16-bit, EXIF orientation transforms and ICC conversion are
not claimed. Metadata is not used to select a backend.

Explicit native Rust dependency: jpeg-decoder 0.3.2, MIT/Apache-2.0,
[decoder implementation](https://github.com/image-rs/jpeg-decoder/tree/v0.3.2);
default features disabled to avoid Rayon dependency. Entropy, IDCT,
upsampling and color conversion are provided by this dependency, not
claimed as first-party Aixr algorithms. It receives an output-buffer cap;
computed padded memory admission is separate. No Python runtime.

Reference: independent ImageMagick 7.1.1-43 with JPEG delegate, generated
19x13 grayscale, RGB 4:4:4, 4:2:0, progressive 4:2:0 and 1x7 narrow
fixtures. Both scoped tests passed; 2,985 RGB channel comparisons,
maximum absolute channel difference 2/255, mean 0.073032, grayscale and
4:4:4 exactly equal. Malformed markers/sampling, truncated data, and
input/pixel/stage caps reject. Test:
`crates/aixr-compact-decoder/tests/reference/run_jpeg_reference.sh`.
This qualifies native JPEG input only, not complete pretrained vision to
language-logit upstream model parity.
