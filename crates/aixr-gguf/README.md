# aixr-gguf

Borrowed complete-file reader for **little-endian GGUF v2 and v3**, implemented in
Rust. No Python runtime and no vendored GGML source. Metadata scalar tags 0–12
and homogeneous non-nested arrays are supported; strings must be UTF-8. Tensor
descriptors retain GGML fastest-axis-first order; row_major_shape reverses it.
Supported tensor codes: F32 (0), F16 (1), Q4_0 (2), Q8_0 (8), BF16 (30).

Checks include input/header bounds, user-controlled count/string/element
limits, checked integer operations, duplicate names/keys, NUL rejection in
names, power-of-two alignment, sequential padded data offsets, and quantized
row length divisible by 32. Entire padded data section must exist. Extra
trailing bytes are tolerated. Tensor payload is borrowed; only decode()
allocates F32 output. Numeric values may be nonfinite. Unknown formats are
rejected rather than interpreted as another type. Bounds are not a guarantee
of total process memory; caller owns input bytes and chooses limits.

The diagnostic example reads at most 512 MiB:
    cargo run -p aixr-gguf --example inspect -- FILE

## Reference validation

Source repository: https://github.com/ggml-org/llama.cpp
Pinned commit: 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1 (MIT, repository LICENSE).

| Upstream source/function | Observed behavior | Native implementation |
|---|---|---|
| ggml/src/gguf.cpp, gguf_init_from_reader (442 onward) | magic, v2–v3, counts, metadata tags, unique names, alignment, checked descriptor sizes | parse + Reader, explicit limits |
| ggml/src/gguf.cpp, gguf_init_from_reader (777–815) | align data start only with tensor descriptors; require sequential padded offsets | pad, accumulated checked expected offset |
| ggml/include/ggml.h, ggml_type enum (219 onward) | F32/F16/Q4_0/Q8_0/BF16 integer codes | Type::parse and Type::block |
| ggml/src/ggml-quants.c, dequantize_row_q4_0 (462) | 32 values per block with F16 scale; low nibbles first, high nibbles second, offset 8 | TensorData::decode Q4_0 |
| ggml/src/ggml-quants.c, dequantize_row_q8_0 (556) | F16 scale times signed i8 values | TensorData::decode Q8_0 |

### Executed comparisons

- Built unmodified upstream gguf.cpp, ggml.c, ggml-quants.c, ggml-threading.cpp
  as local object files (GCC/G++, function/data sections, linker GC;
  generated ggml-version.h from upstream template). No upstream implementation
  was copied into this crate. A small host probe invoked upstream
  gguf_init_from_file and the version/count/alignment/offset accessors.
- Real upstream fixture models/ggml-vocab-bert-bge.gguf:
  SHA256 fbcbe22278fb302694d5f4a41bfe48c5f90e8e3554eab1c0435387dff654a854.
  Both the native example and upstream probe actually returned:
  version=3 metadata=20 tensors=0 alignment=32 data_offset=627549.
  This is metadata-only, not evidence for model inference or weight parity.
- Built upstream ggml-quants.c and linked an independent probe calling
  dequantize_row_q4_0 and dequantize_row_q8_0. Q4_0 scale bits 0x3800 and 16
  packed bytes i | ((15-i)<<4); Q8_0 scale bits 0xbc00 and signed bytes -16..15.
  Native decoded 64 F32 bit patterns match actual upstream output exactly,
  including signed zero. Captured numeric output is in
  tests/upstream-quant-bits.txt; unit test compares it, not a reimplemented C
  function.
- Separate synthetic vectors cover F32/F16/BF16, scalar expected quantized
  values, descriptors and offset checks. All prefixes of the five-tensor
  fixture are rejected when truncated. 3,000 seeded single-byte mutations
  exercise parser/decoder without a panic.

### Remaining gaps

No full-model inference, full GGML type coverage, big-endian format, v1,
streaming/mmap API, lazy remote loading, zero-dimensional or zero-extent
tensor descriptors (upstream allows some of these), non-UTF8 strings, nested
metadata arrays, or all upstream error policies. F32/F16/BF16 have independent
scalar fixtures but weren't differentially executed against GGML conversion
routines in this pass. Real fixture validates only five reported parser
fields; metadata value-by-value parity and real model tensor decoding remain
to be tested. No performance or complete format parity claim.

Native K format reader: Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K with exact 256-value
wire blocks, independent scalar access and actual borrowed compact matrix
execution. Q8_K validates cached sums for nonzero blocks; the upstream
zero-scale path leaves sum metadata unspecified. The Q8_K model-weight
route is native only (pinned GGML uses it as intermediate).
Numbered shard sets borrow each file's original tensor bytes, reject
duplicate/missing/misordered tensors, bound aggregate metadata/file sizes
and strip split bookkeeping from model metadata. Read-only mmap input is
an explicitly unsafe immutable-file contract, not automatic file locking.
