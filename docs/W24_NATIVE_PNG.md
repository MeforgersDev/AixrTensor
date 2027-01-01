# W24 bounded native PNG (MODEL-X07)

Original safe Rust decoder guided by [PNG Third Edition](https://www.w3.org/TR/png-3/),
[RFC 1950](https://www.rfc-editor.org/rfc/rfc1950) and the existing original
Rust RFC 1951 implementation. Runtime has no external image or compression
library and no Python. The only new crate relationship is the local
`aixr-compact-decoder -> aixr-memory` dependency and corresponding lock change.

* Strict signature, IHDR, reserved/type bits, chunk CRC, ordering, lengths
  and exact IEND; contiguous IDAT; unknown critical chunks rejected.
* All legal color/depth pairs for grayscale, truecolor, palette, grayscale
  alpha and RGBA (1/2/4/8/16-bit where legal); palette entry and transparent
  sample validation. Alpha is explicitly composited into caller-selected RGB8
  background in encoded sample space with widened integer round-to-nearest.
  Color-management metadata (gamma, ICC, sRGB) is not applied.
* All five scanline filters, independent Adam7 pass geometry, packed-bit
  row unpack, exact inflated scanline length, CRC32 and Adler32. RFC1950
  wrapper validates method, FCHECK, declared window, no preset dictionary,
  exact one-stream consumption and output cap.
* Input/chunk/pixel/stage caps, aggregate scanline/row/output/descriptor and
  compressed copy budgets, checked arithmetic and fallible allocations.
  Allocator metadata/implementation overhead not included.
* `native_prompt::png::decode_image` recognizes P6 or PNG and hands native
  RGB8 to the existing image resize/overview/tiling and vision encoder path.
  JPEG or unsupported containers reject; no fallback to raw bytes.

## Focused gates

```sh
cargo test --locked -p aixr-compact-decoder --test png -- --nocapture
cargo test --locked -p aixr-memory zlib_declared_window_and_exact_stream --lib
cargo test --locked -p aixr-memory --test zarr3_native
crates/aixr-compact-decoder/tests/reference/run_png_reference.sh
```

Native synthetic tests: 200 RGB flat/Adam7 filter configurations and 25,500
exact RGB values, plus packed grayscale, palette alpha, grayscale alpha,
16-bit RGB/RGBA/gray, invalid CRC, missing PLTE, transparency, bad filter,
truncated/oversized scanline, noncontiguous IDAT, exact file length and
resource guards. RFC1950 fixture explicitly uses distance 300: 32 KiB
window decodes 303 exact bytes, declared 256-byte window correctly rejects;
short output cap, checksum/trailing stream/header reject.

Independent external C oracle: actual libpng v1.6.50 source compiled from
exact commit [2b978915d82377df13fcbb1fb56660195ded868a](https://github.com/pnggroup/libpng/tree/2b978915d82377df13fcbb1fb56660195ded868a).
All 51 PNGs in [contrib/pngsuite](https://github.com/pnggroup/libpng/tree/2b978915d82377df13fcbb1fb56660195ded868a/contrib/pngsuite),
including original packed, 16-bit, alpha and interlaced fixtures, produce
156,672 bit-exact RGB8 channels. The C oracle uses libpng's native decode,
gray/palette expansion and a separately evaluated explicit white background
formula. No external source or image payload is stored in product. PngSuite
images copyright Willem van Schaik (1999, 2011, 2012), with two images by
Glenn Randers-Pehrson (2012), distributed with permission to use, copy,
modify and distribute for any purpose without fee as documented in the
pinned suite README. Libpng uses the libpng license. The reference script
downloads the exact source, checks SHA commit and builds an independent C
decoder; never links it into Rust runtime.

## Optional actual pretrained image crop

Use the same PngSuite fixture manifest and the actual pinned SmolVLM Q8
projector from the W21 reference:
```sh
curl -fsSL https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/b9e4379657e1450d04d02eec8e345667265b0a00/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf -o smol-mmproj-q8.gguf
echo '7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd  smol-mmproj-q8.gguf' | sha256sum -c
AIXR_PNG_FIXTURES="$PWD/target/png-reference/fixtures" AIXR_PNG_PRETRAINED="$PWD/smol-mmproj-q8.gguf" cargo test --release --locked -p aixr-compact-decoder --test png -- actual_png_to_pretrained_vision_crop --ignored --nocapture
```

This gate checks original PNG against independent libpng RGB, exact
preprocessed 64×64 crop, and actual 12-layer pretrained projector forward.
It deliberately does not assert full-size 512×512 native tile or
end-to-end language model logits because these require separate high-cost
qualification.

MODEL-X07 remains PARTIAL: JPEG, exact upstream crop/resize/tokenizer marker
policy, full-size pretrained multi-tile encoding and complete image-to-text
same-file external logits remain distinct open gates.

Observed release gate: PASS on pinned projector (SHA verified). Original
`basn2c08.png` decoded to bit-exact libpng RGB; the 64×64 overview raster
matched the independent-input resize exactly. Actual 12-layer vision
geometry: 32-position grid, patch 16, width 768, 12 heads, FFN 3072,
merge 4, projection width 576. Forward produced 12,288 finite features
and 576 finite nonzero projected values, 16 patches/1 projected patch,
103,756,800 encoded weight bytes, 93,510,912 weight elements,
1,375,469,568 counted multiply-adds, 36,864 attention scores and 74 linear
calls. Test wall time 5.30 seconds in this release run (not a benchmark).
The embedding itself was not compared against a second vision runtime in
this gate. Strict Clippy for the three focused model/image tests passed.
