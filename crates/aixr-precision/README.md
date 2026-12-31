# Aixr native compact floating-point execution

A Rust-only F16/BF16 codec and compact CPU execution path. Both formats
store exactly one 16-bit word per logical element. No external numerical
framework or full weight/activation conversion is used by compact matmul.

## Bit semantics

- Binary32 and binary64 are rounded **directly** to F16/BF16 with
  round-to-nearest ties-to-even; F64 is not rounded through F32.
- Signed zero, normal/subnormal values and infinities follow the format's
  IEEE binary encoding.
- Raw from_bits preserves any word, including signaling NaN payloads.
  Numeric encode/decode canonicalizes every NaN to a signed quiet NaN.
  Exhaustive target roundtrips are exact for all non-NaN encodings;
  NaNs roundtrip to the explicitly documented canonical sign/category.
- F16/Bf16 wrapper equality is raw bit equality, not numerical equality.

## Native execution

~~~rust
use aixr_precision::{CompactTensor, FloatFormat, MatmulConfig, matmul_compact};

fn example() -> aixr_precision::Result<()> {
    let a = CompactTensor::from_f32(FloatFormat::F16, &[2, 3],
        &[1., 2., 3., -1., 0., 2.])?;
    let b = CompactTensor::from_f32(FloatFormat::Bf16, &[3, 2],
        &[2., -1., 0., 3., -2., 1.])?;
    let result = matmul_compact(&a, &b, MatmulConfig::default())?;
    assert_eq!(result.tensor.to_vec_f32()?, vec![-4., 8., -6., 3.]);
    assert_eq!(result.report.input_output_backing_payload_bytes, 40);
    assert_eq!(result.report.whole_operand_dense_conversion_bytes, 0);
    Ok(())
}
~~~

Rank-two compact+compact and mixed dense F32+compact paths are supported.
The kernel tiles row/column/contraction loops, decodes compact words as
they are consumed, and accumulates products in FP32 in increasing
contraction order. Decode/matmul fusion does not imply a hardware FMA
instruction; products and sums are ordinary FP32 operations.
Explicit conversion to dense tensors is a separate interop/reference API
and is not invoked by these kernels.

The report counts exact logical operand/output backing payload, including
shared-input deduplication, and exact compact word reads for the tiled
loop schedule. Metadata, allocator capacity/overhead, stack usage,
reference/calibration buffers and observed RSS/peak memory are excluded.
No GPU path, performance ranking or measured memory claim is made.

## Local calibration and fallback

Callers supply candidate mode order, absolute/relative error tolerance,
optional relative L2 limit, explicit nonfinite category policy and fallback
policy. Calibration compares actual candidate results against independent
scalar F64 arithmetic on the original F32 operands. The first passing mode
is selected; a dense F32 fallback is attempted only if explicitly requested
and must still pass the same tolerance. Rejected calibration returns no
output. Allocation and execution errors surface directly.

Pointwise acceptance is abs(error) <= atol + rtol*abs(reference).
Finite error metrics are reported separately from nonfinite matches and
mismatches. NaN-to-NaN and same-sign infinity matching are opt-in;
signed-zero sign preservation is another caller option. A required L2
constraint cannot pass solely on nonfinite observations. Errors and norms
which overflow are explicitly reported, not serialized as fake zeros.

These guarantees apply only to the supplied local calibration operands:
there is no promise of accuracy on future data, downstream operations or
whole models. Reports are deterministic and omit invented timing claims.

## Validation

~~~sh
cargo test -p aixr-precision
~~~

Tests exhaust all compact bit patterns in both formats, all adjacent
positive finite halfway boundaries and their negative counterparts,
against independent arithmetic decoding and direct conversion paths.
An independent nearest-representable search checks randomized binary32
and binary64 source bit patterns. Mixed-format randomized matrix products
are compared bit-for-bit against independent scalar FP32 accumulation.
The tests also cover raw-byte roundtrips, strided inputs, invalid/empty
shapes, nonfinite arithmetic, exact payload accounting, calibration rules
and deterministic report serialization.
