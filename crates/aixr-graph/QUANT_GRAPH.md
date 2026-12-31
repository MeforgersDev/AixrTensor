# Packed graph execution

`aixr-quant-graph` is a separate, versioned JSON dialect. Existing dense graph
and optimizer schemas are unchanged. A graph declares inline floating activations
and typed canonical packed constants; packed weights are not ordinary tensor IDs.
Constants store `shape: [N,K]`, `format: q4|q8`, optional positive
`block_size` (null/omitted means per row), F32 scales, and byte payload.
The native packed constructor validates shape, counts, scales, reserved codes
and padding. No external paths are accepted in the schema.

Nodes are listed in topological order. Supported operations are `packed_matmul`
(input [..,K], weight [N,K], output [..,N]), `relu`, and same-shape/same-dtype
`add`. No implicit dtype conversion. CPU supports F32/F64 accumulators matching
activation dtype. Vulkan requires rank-2 F32 activations; it uploads each packed
constant once and retains resident buffers across nodes, with no CPU fallback.
Explicit software opt-in is required for software Vulkan. Packed storage bytes
are reported separately; Vulkan packed upload bytes are included in
tensor_upload_bytes. Scalar status readbacks for native finite checks are
included in download_bytes and counted separately as validation_download_bytes.
Timing is synchronous host wall, not hardware timestamp.

```sh
cargo run -p aixr-graph --bin aixr-quant-graph -- run crates/aixr-graph/fixtures/packed_graph.axtq.json
cargo run -p aixr-graph --bin aixr-quant-graph -- verify crates/aixr-graph/fixtures/packed_graph.axtq.json
cargo run -p aixr-graph --features vulkan --bin aixr-quant-graph -- verify crates/aixr-graph/fixtures/packed_graph.axtq.json vulkan:0 --allow-software-vulkan
```

Verify compares actual output to independent scalar F64 code/scale reads,
not a dense decoded weight tensor. Exit 2 means invalid or unsupported
execution; exit 3 means numeric mismatch.

## Reference comparison (source-level)

Pinned [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license (top-level LICENSE), checkout commit
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`, inspected locally.

- `ggml/src/ggml.c`: `ggml_mul_mat` constructs a graph matrix-product node.
- `ggml/src/ggml-cpu/ggml-cpu.c`: `ggml_compute_forward_mul_mat` selects
  typed dot-product dispatch, including activation conversion into the
  selected dot type; `ggml_compute_forward_mul_mat_one_chunk` implements
  tiled scheduling of the native dot calls.
- `ggml/src/ggml-common.h`: `block_q4_0` uses 32 weights per block, one
  half-precision scale and 16 packed bytes.
- `ggml/src/ggml-cpu/quants.c`: `ggml_vec_dot_q4_0_q8_0_generic`
  multiplies integer Q4/Q8 codes and applies the block scales after summing;
  its Q4_0 offset encoding groups halves of the 32-wide block in each byte.

AixrTensor instead has arbitrary positive block widths with short final
blocks and per-row scales, uses an F32 scale, adjacent two's-complement
nibbles, and native floating activation inputs rather than mandatory Q8
activation conversion. Neither format nor numerical accumulation policy
is byte-compatible. Both avoid a dense dequantized weight matrix for the
packed product, but ggml's integer-dot path can change precision and speed.
This graph implementation does not copy ggml code or claim equivalent
SIMD throughput. Same-input packed-dot parity was measured on one exactly representable 32-element
case by compiling the upstream generic dot function directly, not the full ggml
graph runtime. Q4 values are encoded separately in each format and Q8 activation
values are exactly representable as native float activations. Both results are
-4.375. This only establishes agreement on that supplied fixture, not parity
for arbitrary quantized values or whole ggml graph execution. Companion
integration for GGUF formats is distinct.

Reproduce the direct upstream kernel comparison with a checkout at the pinned
commit (set `GGML_REF` to its path):

```sh
cc -std=gnu11 -O2 -ffunction-sections -fdata-sections \
  -I"$GGML_REF/ggml/include" -I"$GGML_REF/ggml/src" -I"$GGML_REF/ggml/src/ggml-cpu" \
  -c "$GGML_REF/ggml/src/ggml-cpu/quants.c" -o /tmp/aixr-ggml-dot.o
cc -std=gnu11 -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -I"$GGML_REF/ggml/include" -I"$GGML_REF/ggml/src" -I"$GGML_REF/ggml/src/ggml-cpu" \
  crates/aixr-graph/tests/reference/ggml_dot.c /tmp/aixr-ggml-dot.o -lm -o /tmp/aixr-ggml-dot
/tmp/aixr-ggml-dot
cargo test -p aixr-graph --test quant_graph exact_block32_dot_cross_format_fixture
```

The companion original harness initializes only the two FP16 lookup entries
used by this fixed case on platforms lacking hardware half conversion. No
upstream source is included in AixrTensor, and no external code is invoked
by the production graph runtime.
