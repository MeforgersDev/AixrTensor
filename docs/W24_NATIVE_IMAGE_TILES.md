# W24 bounded native image tiling and encoder integration

MODEL-X07 development slice, inspired by
[llama.cpp mtmd-image.cpp at 7b4e98e (MIT)](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/tools/mtmd/mtmd-image.cpp),
`mtmd_image_preprocessor_idefics3::preprocess` (fixed longest-edge branch):
first aspect-preserving resize (short edge even), second resize to a
tile-size multiple, global overview and row-major local tiles. This does
not implement that upstream's full pixel/token budget or interpolation
variants. For extreme thin inputs the short edge is clamped to at least
two pixels rather than creating a zero-sized image. Explicit deterministic
bilinear interpolation is a defined native profile, not upstream PIL,
stb, or other resizer identity.

`native_prompt::image_tiles` strictly decodes portable binary P6 RGB,
checks header/source/dimensions/payload and exact file extent, computes
clamped pixel-center bilinear coordinates and round-half-up bytes with
widened integer arithmetic (no floating point tie discrepancies), and
returns explicit overview/tile row/col slots. It caps all stage bytes
and tile counts. The end-to-end encode entry invokes the existing real
SigLIP patch convolution, learned positions, transformer and projection
for each complete tile with cancellation and aggregate output scalar cap.
Markers are typed positional slots, not guessed language tokenizer IDs.

Focused command:
```sh
cargo test --locked -p aixr-compact-decoder --test image_tiles -- --nocapture
```
The independent scalar rational oracle spans 56 source shapes and 20
destination shapes per source, 71,400 RGB values (all exact, no tie discrepancies). Six source aspect
geometries reconstruct exactly 1,728 refined payload bytes from local tiles;
overview and slot order checked, malformed P6, tile count/memory caps checked.
A generated strict GGUF one-layer SigLIP fixture executes the full three-tile
overview/local path and matches direct per-tile native encoder output exactly
(57 feature/embedding scalars); cancellation and output caps checked.

MODEL-X07 stays PARTIAL: PNG/JPEG decode, exact upstream resize policy,
complete marker/token insertion and actual SmolVLM image-to-language same-file
external comparison remain. This fixture tests actual native model execution
but is synthetic; no pretrained image quality or external runtime claim.
