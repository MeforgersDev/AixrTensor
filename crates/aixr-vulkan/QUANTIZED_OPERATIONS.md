# Native compact Vulkan quantized linear products

The packed weight API consumes the canonical validated `aixr_quant::PackedWeights`
object. Use that crate's strict wire parser for untrusted AIXRQ01 input before
upload. This backend does not define a duplicate serialization format, perform
quantization, or materialize the full dense dequantized weight tensor.

## Shapes and storage

- `upload_quantized_weights(&PackedWeights)` accepts rank-2 [N,K] weights.
- `quantized_matmul_buffers(&GpuBuffer,&GpuQuantizedWeights,M)` accepts
  contiguous activation [M,K] and returns contiguous [M,N].
- `quantized_matvec_buffer` is the M=1 specialization. Equal contiguous
  leading activation dimensions may be flattened to M at the caller.
- Weights retain canonical symmetric Q4 (-7..=7) or Q8 (-127..=127) codes.
  Each per-row or per-block byte-aligned code range follows the original
  byte sequence, including high-zero nibble padding on odd Q4 blocks.
  Only the *entire payload's* final word is zero-padded to a 4-byte boundary.
  The shader decodes little-endian u32 words by byte and nibble shifts.
- Scale storage is separate contiguous F32 with one scale per block, no
  dense weight allocation. Larger-than-K block sizes are represented with
  an equivalent effective block size of K (or 1 for K=0).
- Handle cloning is allocation sharing, not re-upload. Context ownership is
  checked before any dispatch. The handle reports logical payload bytes,
  padded transferred word bytes, scale bytes, their combined storage size,
  and actual Vulkan allocation bytes (including alignment/sentinels).

The shader uses 8x8 groups with one shared activation tile and one shared
decoded weight tile (512 bytes total). Each output accumulates F32 products
in K order using precise multiply/add operations (no intended contraction).
It reads only the corresponding weight block codes/scales. No full dense
weight tensor, quantized tensor host readback, or host arithmetic fallback
participates in the matrix product. Five storage descriptors are required,
so Vulkan stage/set descriptor limits and all buffer/index/product/dispatch
limits are checked.

## Finite/error contract

Canonical zero scales must have zero codes (enforced by aixr-quant).
The upload verifies each decoded F32 weight is finite without building a
dense tensor; subnormal scales are explicitly unsupported. Host-side shape
and storage checks are made before dispatch. Activations and eventual output
are validated by native raw-bit finite scans. Each nonempty validation scan
returns only one F32 flag; a nonfinite flag causes a typed error. The
Vulkan implementation therefore has no silent NaN/Inf result from this API.
This is strict *finiteness*, not a cross-driver subnormal/IEEE rounding
guarantee; subnormal activations/products and underflow may vary by driver.

For nonempty ordinary products, accounting includes three dispatches
(input finite check, matrix multiply, output finite check), 64 bytes of
parameters, and 8 bytes of intermediate flag readback. Flags count in
`download_bytes` and its `validation_download_bytes` subset; payload
padding and scales count in `tensor_upload_bytes`. Resident input/weights
are never transferred again by the matrix multiply. The single-workgroup
finite scan is a correctness-first implementation, not a performance claim.

K=0 yields +0 for all output elements and dispatches no reads of empty
sentinels. M=0 or N=0 yields an empty output with no product dispatch.
For N=0, a nonempty activation still undergoes the finite check. Native
Vulkan does not imply physical GPU qualification: the actual integration
tests require a selected ICD and identify software adapters explicitly.

## Verification

`cargo test --test vulkan_quantized -- --ignored --test-threads=1 --nocapture`
requires an actual Vulkan driver, not just a loader. Tests compare rectangular,
odd-block, odd-row and short-tail cases against an independently decoded F64
oracle and aixr-quant's native F32 CPU path; exact signed endpoint and zero
scale fixtures, zero extents, nonfinite and foreign-context rejection, and
persistent compact transfer counts are included. See shader regeneration
instructions in `shaders/README.md`. Software Vulkan is correctness
evidence only, not a claim of physical adapter acceleration.
