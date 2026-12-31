# aixr-gguf-matmul

Native direct matrix/vector and batched matrix products for borrowed GGUF
weight payloads. Weight matrix shape is [rows,cols] in row-major order, i.e.
GGUF descriptor dimensions [cols,rows]. Input F32 activations are [batch,cols];
output is [batch,rows], equivalent to activation times weight transpose.
Supported weights: Q4_0, Q8_0, F16, BF16 and F32.

No full dense weight decode, no activation quantization, no block-expanded
temporary buffer. Matrix construction checks exact byte length, shape, block
divisibility and finite scales/float elements. Each matrix row visits decoded
weight scalars directly from bytes in strictly increasing inner dimension.
For Q4_0 the packed low nibbles are visited first, then high nibbles within each
block; subtract 8 and multiply by F16 scale. Q8_0 multiplies signed byte by
F16 scale. Each scalar is reused in a caller-controlled activation tile (default
8) and accumulated directly in the output; no dense weight allocation.
All F32 activation products and sums use native F32 in the same inner order
regardless of tiling. Nonfinite activations or results return errors.

Limits bound logical weight/input/output elements and multiply-add count;
weights are finite-validated on construction and immutable borrowed thereafter.
Zero batch is supported; matrix rows and columns must be positive. Empty
input for nonempty batch, incompatible shapes, overflowing sizes, invalid tile,
and excess work reject. The result reports logical payload bytes, scalar
decode and multiply-add counts. Hypothetical dense F32 payload is reported
only for comparison; it is not allocated and is not measured RSS or latency.
No performance claim, SIMD, GPU, quantized activation, graph fusion, context
cache integration, or full quantized decoder integration.

## Example

    cargo run -p aixr-gguf-matmul --example matvec -- FILE TENSOR X0 X1 ...

Actual example run using the generated native tiny decoder fixture and its
F16 identity tensor blk.0.attn_v.weight with activations [2,-3] returned
[2,-3], with 8 bytes of borrowed weight versus 16 hypothetical dense F32,
8 activation bytes, 8 output bytes, 4 scalar decodes and 4 multiply-adds.

The Q4_0 container conformance test borrows the exact parsed payload pointer
for a 2x64 matrix: 72 bytes weight versus 512 dense F32 equivalent bytes,
256 input bytes, 8 output bytes. Results also equal dense-decoded reference.

## Source-level reference and executed differential

Actual upstream checkout https://github.com/ggml-org/llama.cpp, pinned
7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1 (MIT, repository LICENSE).
No source reused/copied.

| Upstream file/function | Observed behavior | This module |
|---|---|---|
| ggml/src/ggml-quants.c, dequantize_row_q4_0 (462) | FP16 scale, groups of 16 low and high nibbles, offset 8 | visit_row Q4_0 |
| ggml/src/ggml-quants.c, dequantize_row_q8_0 (556) | FP16 scale times signed bytes | visit_row Q8_0 |
| ggml/src/ggml-cpu/quants.c, ggml_vec_dot_q4_0_q8_0_generic (234) | integer dot with quantized Q8 activation, then multiply by both scales and add per block | different activation representation; this crate multiplies F32 activation by each decoded weight |
| ggml/src/ggml-cpu/quants.c, ggml_vec_dot_q8_0_q8_0_generic (494) | signed byte dot, scale product, then block sum | different rounding/order as above |
| ggml/src/ggml-quants.c, quantize_row_q8_0_ref | converts F32 activations to Q8 blocks using per-block scale | not used by native runtime |

Built upstream CPU quants.c unchanged via GCC, with function/data sections
and linker section GC, along with original ggml-quants.c and ggml.c.
A host probe supplied the CPU half lookup table initialized via upstream
ggml_fp16_to_fp32 (table normally initialized in ggml-cpu.c). It directly
called both upstream generic dots. For 2 rows, 2 blocks, 3 activation vectors
on an exactly representable Q8 grid (scales 0.5 and 2, signed integer
coefficients), the F32 activation values were identical to the represented
Q8 values. All 12 resulting F32 bit patterns match our native kernel exactly.
Captured output in tests/upstream-dot-bits.txt and asserted in tests.

The probe also used deliberately off-grid activation (j-11)/13, upstream
dequantized F32-weight scalar dot and actual upstream quantize_row_q8_0_ref
plus Q4/Q8 integer dot. Native matched the first scalar F32 dot bit-exact
0xc0313b1c; upstream Q8-quantized dot differs (0xc0357100). This is expected
from activation rounding and block scale aggregation, not a failure or a
claim of generic GGML output parity. Exact-grid agreement is fixture-only.

Independent F64 arithmetic reference tests 180 dtype/shape/batch cases
across five formats, including signed scale, subnormals, signed zero,
different block boundaries and 1/2/3/8/oversized activation tilings.
Native F32 results satisfy the conventional gamma rounding bound plus
small absolute subnormal allowance; tiling yields identical F32 results.
Malformed shape, finite policies, checked bounds, and actual borrowed
container products also tested. No external tensors or Python runtime.
