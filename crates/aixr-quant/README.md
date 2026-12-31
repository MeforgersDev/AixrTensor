# Aixr packed tensor quantization

This crate implements an independent Rust CPU path for symmetric integer
weight storage, not a wrapper around an external numerical runtime.

## Supported storage

- Q8: signed two's-complement byte, codes -127..127.
- Q4: signed two's-complement nibble, codes -7..7; low nibble first, high
  nibble second. The unused high nibble of an odd-length block is zero.
- Rows are the final axis of a rank >=1 tensor. PerRow stores one F32 scale
  per nonempty row; PerBlock uses a positive block length and never crosses
  rows. Each block begins on a byte boundary; short final blocks contain
  only actual values (plus one Q4 padding nibble if needed).
- Zero blocks have +0 scale and all-zero codes. A positive scale with
  all-zero codes is permitted because tiny finite inputs can round to zero.
- Nonfinite inputs, noncanonical codes, invalid scales, malformed lengths,
  and incomplete or corrupted wire encodings are errors.

For nonzero blocks, scale is the smallest positive F32 value whose
multiplication by the maximum code covers the original maximum absolute
value. Codes are round-to-nearest, ties away from zero, with bounded range.
For nearest-code quantization the absolute reconstruction error is bounded
by approximately half one scale unit, subject to floating-point rounding.
An arbitrary imported packed buffer is not asserted to correspond to a
particular original tensor. F64 originals requiring a scale larger than
finite F32 range are rejected.

## Fused matmul

Weights [N,K] multiply an input [...,K] to produce [...,N]. The rank-one
variant is matvec. Codes are decoded inside the dot-product loop; no dense
dequantized weight tensor is created. F32 mode explicitly casts activations,
decodes into F32 and accumulates F32; F64 mode uses F64 throughout. Native
precision is explicit; nonfinite activations, unrepresentable decoded F32
weights and nonfinite sums are errors. The reference dequantizer is separate.

## Native verification

The quant_audit example reports deterministic actual packed payload,
scale storage, serialization bytes, error relative to original weights,
and the result of fused matmul against an independent dense F64 oracle.
It is a correctness/size audit, not a performance benchmark. Quantization
matmul error bounds describe reconstruction error only, not arithmetic
rounding or casting; this is neither a model-quality guarantee nor GPU
qualification. The wire CRC32 detects accidental corruption, not tampering.

API example:

~~~rust
use aixr_core::{DType, Tensor};
use aixr_quant::{Accumulation, Granularity, PackedWeights, QuantFormat};

let weights = Tensor::from_f32(vec![1., 2., -1., -2.], &[2, 2])?;
let packed = PackedWeights::quantize(
    &weights, QuantFormat::Q4, Granularity::PerBlock { block_size: 2 },
)?;
let input = Tensor::from_f32(vec![1., 0.5], &[2])?;
let output = packed.matvec(&input, Accumulation::F32)?;
let storage = packed.storage_report(DType::F32)?;
# let _ = (output, storage);
# Ok::<(), Box<dyn std::error::Error>>(())
~~~
