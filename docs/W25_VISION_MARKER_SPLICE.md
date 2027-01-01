# Native image marker to resident language decoder integration

The bounded standard sequential decoder path now supports explicit
token-placeholder replacement, rather than requiring callers to manually
assemble positioned media entries. The exact maximal marker runs must map
one-to-one to caller-provided media groups and one placeholder per projected
embedding, in encoder order. Unbound/excess/short/empty/nonfinite/wrong-width
vectors, invalid token IDs and geometry/work/item/embedding caps are errors
before execution; the marker is never read from the text embedding matrix.
Adjacent runs must be separated or explicitly coalesced by the caller.
Sequential rotary positions advance once per projected vector, not the
existing independent multi-axis image span profile.

`collect_tile_embeddings` validates overview-first rectangular row-major
tiles and each projected local embedding grid, consumes the vectors without
copying and drops feature backing. `Session::append_marked` uses the actual
native resident decoder transaction, so invalid metadata or cancellation
publishes neither cache nor position. New synthetic actual two-layer text
GGUF and single-layer SigLIP GGUF tests run original P6 pixel raster through
decode, tiling, real encoder, projection, placeholder replacement, decoder
and next-token continuation. The independent full F64 transformer
oracle receives separately constructed positional embeddings. Eight paired
image fixtures (MHA/GQA), 576 logits, max absolute error 1.29074e-7.
Fork and split prefill continuation match bit-exactly; marker lookup produces
different logits, and malformed/cancelled execution leaves cache unchanged.

Upstream source reference: Transformers Apache-2.0
[modeling_smolvlm.py](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/smolvlm/modeling_smolvlm.py),
`SmolVLMModel.inputs_merger` lines 537–577, image-token mask and actual
hidden-state replacement. Fetched source SHA256
a1ba6cfa366d4b4f385b5aa8d6962fa4b4bd94775f9775deee554c1ba27043d0.
Native implementation uses explicit maximal runs, no inferred chat template.
This synthetic fixture is not pretrained end-to-end parity with
Transformers. The real matching SmolVLM 256M crop test is gated and
requires pinned assets; full image size and upstream runtime parity are
separate.

## Actual pretrained matching checkpoint crop gate

The pinned Apache-2.0-tagged ggml-org/SmolVLM-256M-Instruct-GGUF revision
`b9e4379657e1450d04d02eec8e345667265b0a00` text Q8_0 and paired Q8_0
vision projector were downloaded separately. Verified SHA256:

- `SmolVLM-256M-Instruct-Q8_0.gguf`:
  `2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65`
- `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`:
  `7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd`

Native text loader admitted actual matching 30-layer Llama, width 576, 9
query/3 KV heads, 49,280 vocabulary entries. The actual GGUF vocabulary
looked up `<image>` at token 49,190; no guessed ID. Native P6 RGB source
64x64 crop through pretrained 12-layer SigLIP/projector produced one
576-wide image vector. Native marker splice passed actual text decoder
prefill and one greedy continuation. Manually constructed native explicit
embedding positions with identical weights/input independently of the
marker-splice implementation gave **197,120 bit-exact logits** (four
49,280-vocabulary positions). All continuation logits finite; greedy token
49,189. Actual release gate passed in 16.40s (not a benchmark).
This is actual matching pretrained crop-to-text native execution, not full
512x512 upstream image preprocessing/token template or external-runtime
pretrained logit parity. MODEL-X07 remains partial at those boundaries.

Reproduction:
```sh
base=https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/b9e4379657e1450d04d02eec8e345667265b0a00
curl -fL "$base/SmolVLM-256M-Instruct-Q8_0.gguf" -o smol-text.gguf
curl -fL "$base/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf" -o smol-mmproj.gguf
echo '2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65  smol-text.gguf' | sha256sum -c
echo '7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd  smol-mmproj.gguf' | sha256sum -c
AIXR_SMOL_TEXT="$PWD/smol-text.gguf" AIXR_SMOL_VISION="$PWD/smol-mmproj.gguf" \
 cargo test --release --locked -p aixr-compact-decoder --test native_prompt actual_smolvlm_crop_marker_text_decoder -- --ignored --nocapture
```

Final synthetic geometry-refactor test rerun, native image_tiles 3/3
regression and scoped strict Clippy on both test targets passed.
