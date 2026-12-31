use aixr_core::{DType, Tensor};
use aixr_quant::{Accumulation, Granularity, PackedWeights, QuantError, QuantFormat, WireLimits};
fn t(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(values.to_vec(), shape).unwrap()
}
fn q(
    values: &[f64],
    shape: &[usize],
    format: QuantFormat,
    granularity: Granularity,
) -> PackedWeights {
    PackedWeights::quantize_f64(values, shape, format, granularity).unwrap()
}
fn assert_values(actual: &Tensor, shape: &[usize], expected: &[f64], tol: f64) {
    assert_eq!(actual.shape(), shape);
    let values = actual.to_vec_f64().unwrap();
    assert_eq!(values.len(), expected.len());
    for (i, (&x, &y)) in values.iter().zip(expected).enumerate() {
        assert!(
            (x - y).abs() <= tol + tol * y.abs(),
            "index {i}: {x} != {y}"
        );
    }
}
fn codes(w: &PackedWeights, row: usize) -> Vec<i8> {
    (0..w.columns()).map(|c| w.code(row, c).unwrap()).collect()
}

#[test]
fn q4_golden_nibbles_rounding_and_padding() {
    let p = q(
        &[0., 1., -1., 7., -7., 0.5, -0.5],
        &[7],
        QuantFormat::Q4,
        Granularity::PerRow,
    );
    assert_eq!(p.scales(), &[1.]);
    assert_eq!(codes(&p, 0), vec![0, 1, -1, 7, -7, 1, -1]);
    assert_eq!(p.packed_bytes(), &[0x10, 0x7f, 0x19, 0x0f]);
    assert_values(
        &p.dequantize(DType::F64).unwrap(),
        &[7],
        &[0., 1., -1., 7., -7., 1., -1.],
        0.,
    );
    assert_eq!(p.block(0, 0).unwrap().value_f64(6).unwrap(), -1.);
    assert!(p.block(0, 0).unwrap().code(7).is_err());
}
#[test]
fn q8_golden_signed_bytes_and_rounding() {
    let p = q(
        &[127., -127., 0.5, -0.5, 2.49, -2.49, 0.],
        &[1, 7],
        QuantFormat::Q8,
        Granularity::PerRow,
    );
    assert_eq!(p.scales(), &[1.]);
    assert_eq!(codes(&p, 0), vec![127, -127, 1, -1, 2, -2, 0]);
    assert_eq!(
        p.packed_bytes(),
        &[0x7f, 0x81, 0x01, 0xff, 0x02, 0xfe, 0x00]
    );
    assert_values(
        &p.dequantize(DType::F32).unwrap(),
        &[1, 7],
        &[127., -127., 1., -1., 2., -2., 0.],
        0.,
    );
}
#[test]
fn odd_blocks_and_rows_are_byte_aligned() {
    let p = q(
        &[
            1., 2., 7., -7., -2., -1., 14., -1., -2., -7., 7., 2., 1., -14.,
        ],
        &[2, 7],
        QuantFormat::Q4,
        Granularity::PerBlock { block_size: 3 },
    );
    assert_eq!(p.blocks_per_row(), 3);
    assert_eq!(p.scales(), &[1., 1., 2., 1., 1., 2.]);
    assert_eq!(
        p.packed_bytes(),
        &[0x21, 0x07, 0xe9, 0x0f, 0x07, 0xef, 0x09, 0x27, 0x01, 0x09]
    );
    assert_eq!(p.block(1, 2).unwrap().len(), 1);
    assert_eq!(p.block(1, 2).unwrap().packed_bytes(), &[0x09]);
    assert_values(
        &p.dequantize(DType::F64).unwrap(),
        &[2, 7],
        &[
            1., 2., 7., -7., -2., -1., 14., -1., -2., -7., 7., 2., 1., -14.,
        ],
        0.,
    );
}
#[test]
fn zero_block_as_canonical_positive_zero() {
    for f in [QuantFormat::Q4, QuantFormat::Q8] {
        let p = q(
            &[0., -0., 0., 7., -7., 0.],
            &[2, 3],
            f,
            Granularity::PerBlock { block_size: 3 },
        );
        assert_eq!(p.scales()[0].to_bits(), 0);
        assert_eq!(codes(&p, 0), vec![0, 0, 0]);
        assert!(p
            .block(0, 0)
            .unwrap()
            .packed_bytes()
            .iter()
            .all(|&b| b == 0));
        assert!(p.dequantize(DType::F64).unwrap().to_vec_f64().unwrap()[..3]
            .iter()
            .all(|x| x.to_bits() == 0));
    }
}
#[test]
fn invalid_metadata_checked_before_access() {
    let f = QuantFormat::Q4;
    let g = Granularity::PerRow;
    assert!(matches!(
        PackedWeights::from_packed(&[3], f, g, vec![], vec![0, 0]),
        Err(QuantError::CountMismatch {
            field: "scales",
            ..
        })
    ));
    assert!(matches!(
        PackedWeights::from_packed(&[3], f, g, vec![1.], vec![0]),
        Err(QuantError::CountMismatch {
            field: "packed payload",
            ..
        })
    ));
    assert!(matches!(
        PackedWeights::from_packed(&[3], f, g, vec![1.], vec![0, 0xa0]),
        Err(QuantError::NonzeroPadding { .. })
    ));
    assert!(matches!(
        PackedWeights::from_packed(&[1], f, g, vec![1.], vec![0x08]),
        Err(QuantError::InvalidCode { code: -8, .. })
    ));
    assert!(matches!(
        PackedWeights::from_packed(&[1], QuantFormat::Q8, g, vec![1.], vec![0x80]),
        Err(QuantError::InvalidCode { code: -128, .. })
    ));
    for s in [-1., -0., f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(matches!(
            PackedWeights::from_packed(&[1], f, g, vec![s], vec![0]),
            Err(QuantError::InvalidScale { .. })
        ));
    }
    assert!(matches!(
        PackedWeights::from_packed(&[1], f, g, vec![0.], vec![1]),
        Err(QuantError::NonzeroCodeInZeroBlock { .. })
    ));
    assert!(matches!(
        PackedWeights::quantize_f64(&[1.], &[1], f, Granularity::PerBlock { block_size: 0 }),
        Err(QuantError::InvalidGranularity)
    ));
    assert!(matches!(
        PackedWeights::quantize_f64(&[1.], &[], f, g),
        Err(QuantError::InvalidShape(_))
    ));
    assert!(matches!(
        PackedWeights::quantize_f64(&[], &[usize::MAX, 2], f, g),
        Err(QuantError::Overflow)
    ));
    assert!(matches!(
        PackedWeights::quantize_f64(&[], &[usize::MAX, usize::MAX, 0], f, g),
        Err(QuantError::Overflow)
    ));
}
#[test]
fn finite_domain_and_scale_range() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            PackedWeights::quantize_f64(&[1., x], &[2], QuantFormat::Q4, Granularity::PerRow),
            Err(QuantError::NonFiniteInput { index: 1 })
        ));
    }
    assert!(matches!(
        PackedWeights::quantize_f64(&[f64::MAX], &[1], QuantFormat::Q8, Granularity::PerRow),
        Err(QuantError::ScaleOutOfRange { .. })
    ));
    let p = q(
        &[f64::from_bits(1), -f64::from_bits(1)],
        &[2],
        QuantFormat::Q8,
        Granularity::PerRow,
    );
    assert_eq!(p.scales()[0].to_bits(), 1);
    assert_eq!(codes(&p, 0), vec![0, 0]);
    let large = q(
        &[f64::from(f32::MAX) * 2.],
        &[1],
        QuantFormat::Q8,
        Granularity::PerRow,
    );
    assert!(large.dequantize(DType::F64).is_ok());
    assert!(matches!(
        large.dequantize(DType::F32),
        Err(QuantError::UnsupportedPrecision(_))
    ));
}
#[test]
fn scale_rounded_up_never_covers_less_than_max() {
    // 1/7 rounds upward in F32; nearby F64 values exercise both sides.
    for f in [QuantFormat::Q4, QuantFormat::Q8] {
        for x in [1.0, 0.1, 1.23456789, 1e-30, 1e30, 0.000_123_456_789] {
            let p = q(&[x, -x], &[2], f, Granularity::PerRow);
            let scale = f64::from(p.scales()[0]);
            let max = f64::from(f.max_code());
            assert!(scale * max >= x, "{scale}*{max} < {x}");
            let previous = p.scales()[0].to_bits() - 1;
            assert!(f64::from(f32::from_bits(previous)) * max < x);
            assert_eq!(codes(&p, 0), vec![f.max_code(), f.min_code()]);
        }
    }
}
#[test]
fn scalar_rank_and_zero_shapes() {
    for shape in [&[0][..], &[2, 0], &[0, 7], &[2, 0, 3]] {
        let p = q(&[], shape, QuantFormat::Q4, Granularity::PerRow);
        assert!(p.is_empty());
        assert!(p.scales().is_empty());
        assert!(p.packed_bytes().is_empty());
        assert_values(&p.dequantize(DType::F64).unwrap(), shape, &[], 0.);
        assert_eq!(
            PackedWeights::from_bytes(&p.to_bytes().unwrap()).unwrap(),
            p
        );
        assert!(p.code(0, 0).is_err());
    }
}
#[test]
fn noncontiguous_view_quantizes_logical_order() {
    let a = t(&[1., 2., 7., -1., -2., -7.], &[2, 3]);
    let view = a.transpose(0, 1).unwrap();
    let p = PackedWeights::quantize(&view, QuantFormat::Q4, Granularity::PerRow).unwrap();
    assert_eq!(p.shape(), &[3, 2]);
    let error = p.measure_error(&view).unwrap();
    assert_eq!(error.half_scale_bound_violations, 0);
    for row in 0..3 {
        assert_eq!(codes(&p, row), vec![7, -7]);
    }
    assert!(p.measure_error(&a).is_err());
}
#[test]
fn deterministic_randomized_quant_error_and_independent_codes() {
    let mut state = 0x209bc12adeu64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 32) % 4097) as f64 / 31. - 66.
    };
    for (rows, cols) in [(1, 1), (1, 17), (4, 3), (3, 33), (5, 64), (7, 65)] {
        let mut values: Vec<f64> = (0..rows * cols).map(|_| next()).collect();
        // Independently exercise an all-zero row and outlier scales.
        if rows > 1 {
            values[..cols].fill(0.0);
        }
        for format in [QuantFormat::Q4, QuantFormat::Q8] {
            for granularity in [
                Granularity::PerRow,
                Granularity::PerBlock { block_size: 1 },
                Granularity::PerBlock { block_size: 3 },
                Granularity::PerBlock { block_size: 32 },
                Granularity::PerBlock { block_size: 127 },
            ] {
                let p = q(&values, &[rows, cols], format, granularity);
                let decoded = p.dequantize(DType::F64).unwrap().to_vec_f64().unwrap();
                let mut mse = 0.;
                let mut maximum = 0f64;
                for row in 0..rows {
                    for col in 0..cols {
                        let index = row * cols + col;
                        let block = col / p.block_size();
                        let scale = f64::from(p.scales()[row * p.blocks_per_row() + block]);
                        let independently_rounded = if scale == 0.0 {
                            0
                        } else {
                            (values[index] / scale)
                                .round()
                                .clamp(-f64::from(format.max_code()), f64::from(format.max_code()))
                                as i8
                        };
                        assert_eq!(p.code(row, col).unwrap(), independently_rounded);
                        assert_eq!(decoded[index], f64::from(independently_rounded) * scale);
                        let abs = (values[index] - decoded[index]).abs();
                        assert!(abs <= scale * 0.5 + scale * 2e-13);
                        maximum = maximum.max(abs);
                        mse += abs * abs;
                    }
                }
                let report = p.measure_error(&t(&values, &[rows, cols])).unwrap();
                assert_eq!(report.half_scale_bound_violations, 0);
                assert_eq!(report.max_abs, maximum);
                assert!((report.rmse - (mse / (rows * cols) as f64).sqrt()).abs() < 1e-11);
                assert_eq!(
                    PackedWeights::from_bytes(&p.to_bytes().unwrap()).unwrap(),
                    p
                );
            }
        }
    }
}
#[test]
fn actual_storage_accounting_includes_scales_and_odd_nibbles() {
    let p = q(
        &[0.; 14],
        &[2, 7],
        QuantFormat::Q4,
        Granularity::PerBlock { block_size: 3 },
    );
    let s = p.storage_report(DType::F32).unwrap();
    assert_eq!(s.logical_elements, 14);
    assert_eq!(s.payload_bytes, 10);
    assert_eq!(s.scales_bytes, 24);
    assert_eq!(s.packed_storage_bytes, 34);
    assert_eq!(s.dense_reference_bytes, 56);
    assert_eq!(s.serialized_bytes, p.to_bytes().unwrap().len());
    assert_eq!(s.dense_to_packed_ratio, Some(56. / 34.));
    let p = q(&[0.; 64], &[2, 32], QuantFormat::Q8, Granularity::PerRow);
    assert_eq!(
        p.storage_report(DType::F64).unwrap().packed_storage_bytes,
        72
    );
    let tiny = q(&[1.], &[1], QuantFormat::Q4, Granularity::PerRow);
    assert!(
        tiny.storage_report(DType::F32)
            .unwrap()
            .dense_to_packed_ratio
            .unwrap()
            < 1.
    );
}
#[test]
fn imported_noncorresponding_reference_reports_bound_violation() {
    let p = PackedWeights::from_packed(
        &[2],
        QuantFormat::Q4,
        Granularity::PerRow,
        vec![1.],
        vec![0],
    )
    .unwrap();
    let e = p.measure_error(&t(&[3., -2.], &[2])).unwrap();
    assert_eq!(e.half_scale_bound_violations, 2);
    assert_eq!(e.max_abs, 3.);
    assert_eq!(e.mean_abs, 2.5);
    assert_eq!(e.zero_code_count, 2);
}
#[test]
fn fused_packed_golden_without_dequantization() {
    let w = PackedWeights::from_packed(
        &[2, 3],
        QuantFormat::Q4,
        Granularity::PerRow,
        vec![0.5, 2.0],
        vec![0x21, 0x03, 0xef, 0x0d],
    )
    .unwrap();
    let x = t(&[2., 3., 4.], &[3]);
    for acc in [Accumulation::F32, Accumulation::F64] {
        let y = w.matvec(&x, acc).unwrap();
        assert_eq!(y.dtype(), acc.dtype());
        assert_values(&y, &[2], &[10., -40.], 0.);
        let m = t(&[2., 3., 4., 1., 0., -1.], &[2, 3]);
        assert_values(
            &w.matmul(&m, acc).unwrap(),
            &[2, 2],
            &[10., -40., -1., 4.],
            0.,
        );
    }
}
#[test]
fn fused_native_f32_differs_from_f64_accumulation() {
    let w = PackedWeights::from_packed(
        &[1, 2],
        QuantFormat::Q8,
        Granularity::PerRow,
        vec![1.],
        vec![1, 1],
    )
    .unwrap();
    let x = t(&[16_777_216., 1.], &[2]);
    assert_values(
        &w.matvec(&x, Accumulation::F32).unwrap(),
        &[1],
        &[16_777_216.],
        0.,
    );
    assert_values(
        &w.matvec(&x, Accumulation::F64).unwrap(),
        &[1],
        &[16_777_217.],
        0.,
    );
}
#[test]
fn fused_randomized_matmul_against_decoded_and_original_weight_oracles() {
    let (n, k, batches) = (5, 37, 6);
    let weights: Vec<f64> = (0..n * k)
        .map(|x| ((x * 17 % 103) as f64 - 51.) / 19.)
        .collect();
    let activations: Vec<f64> = (0..batches * k)
        .map(|x| ((x * 13 % 67) as f64 - 33.) / 11.)
        .collect();
    let input = t(&activations, &[2, 3, k]);
    for format in [QuantFormat::Q4, QuantFormat::Q8] {
        for granularity in [
            Granularity::PerRow,
            Granularity::PerBlock { block_size: 7 },
            Granularity::PerBlock { block_size: 16 },
        ] {
            let p = q(&weights, &[n, k], format, granularity);
            let decoded = p.dequantize(DType::F64).unwrap().to_vec_f64().unwrap();
            let y = p.matmul(&input, Accumulation::F64).unwrap();
            let yf = p.matmul(&input, Accumulation::F32).unwrap();
            let mut reference = Vec::new();
            let mut original = Vec::new();
            for b in 0..batches {
                for out in 0..n {
                    reference.push(
                        (0..k)
                            .map(|i| activations[b * k + i] * decoded[out * k + i])
                            .sum::<f64>(),
                    );
                    original.push(
                        (0..k)
                            .map(|i| activations[b * k + i] * weights[out * k + i])
                            .sum::<f64>(),
                    );
                }
            }
            assert_values(&y, &[2, 3, n], &reference, 1e-13);
            assert_values(&yf, &[2, 3, n], &reference, 2e-5);
            let bound = p
                .quantization_matmul_error_bound(&input)
                .unwrap()
                .to_vec_f64()
                .unwrap();
            let got = y.to_vec_f64().unwrap();
            for i in 0..got.len() {
                assert!((got[i] - original[i]).abs() <= bound[i] + 1e-11);
            }
            assert!(bound.iter().all(|&x| x >= 0.0));
        }
    }
}
#[test]
fn fused_respects_input_transpose_and_rank_validation() {
    let p = q(
        &[7., 14., 21., -7., -14., -21.],
        &[2, 3],
        QuantFormat::Q4,
        Granularity::PerRow,
    );
    let a = t(&[1., 4., 2., 5., 3., 6.], &[3, 2])
        .transpose(0, 1)
        .unwrap();
    assert_values(
        &p.matmul(&a, Accumulation::F64).unwrap(),
        &[2, 2],
        &[99., -99., 225., -225.],
        0.,
    );
    assert!(p.matmul(&t(&[1., 2.], &[2]), Accumulation::F64).is_err());
    assert!(p.matvec(&a, Accumulation::F64).is_err());
    assert!(q(&[1.], &[1], QuantFormat::Q4, Granularity::PerRow)
        .matmul(&a, Accumulation::F64)
        .is_err());
}
#[test]
fn fused_zero_dimensions_and_invalid_arithmetic() {
    let p = q(&[], &[3, 0], QuantFormat::Q8, Granularity::PerRow);
    assert_values(
        &p.matmul(&t(&[], &[2, 0]), Accumulation::F32).unwrap(),
        &[2, 3],
        &[0.; 6],
        0.,
    );
    let p = q(&[], &[0, 2], QuantFormat::Q8, Granularity::PerRow);
    assert_values(
        &p.matmul(&t(&[1., 2.], &[2]), Accumulation::F64).unwrap(),
        &[0],
        &[],
        0.,
    );
    let p = PackedWeights::from_packed(
        &[1, 1],
        QuantFormat::Q8,
        Granularity::PerRow,
        vec![2.],
        vec![1],
    )
    .unwrap();
    assert_values(
        &p.matmul(&t(&[], &[0, 1]), Accumulation::F32).unwrap(),
        &[0, 1],
        &[],
        0.,
    );
    assert!(matches!(
        p.matvec(&t(&[f64::MAX], &[1]), Accumulation::F64),
        Err(QuantError::ArithmeticOverflow { .. })
    ));
    assert!(matches!(
        p.matvec(&t(&[f64::MAX], &[1]), Accumulation::F32),
        Err(QuantError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        p.matvec(&t(&[f64::NAN], &[1]), Accumulation::F64),
        Err(QuantError::NonFiniteInput { .. })
    ));
    let unsafe_f32 = PackedWeights::from_packed(
        &[1, 1],
        QuantFormat::Q8,
        Granularity::PerRow,
        vec![f32::MAX],
        vec![2],
    )
    .unwrap();
    assert!(matches!(
        unsafe_f32.matvec(&t(&[0.], &[1]), Accumulation::F32),
        Err(QuantError::UnsupportedPrecision(_))
    ));
}
#[test]
fn wire_header_and_round_trip() {
    let p = q(
        &[7., -7., 0.],
        &[1, 3],
        QuantFormat::Q4,
        Granularity::PerBlock { block_size: 3 },
    );
    let bytes = p.to_bytes().unwrap();
    assert_eq!(&bytes[..8], b"AIXRQ01\0");
    assert_eq!(bytes[8], 2);
    assert_eq!(bytes[9], 1);
    assert_eq!(u16::from_le_bytes(bytes[10..12].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 3);
    assert_eq!(u64::from_le_bytes(bytes[24..32].try_into().unwrap()), 1);
    assert_eq!(u64::from_le_bytes(bytes[32..40].try_into().unwrap()), 2);
    assert_eq!(p.encoded_len().unwrap(), bytes.len());
    assert_eq!(&bytes[40..48], &1u64.to_le_bytes());
    assert_eq!(&bytes[48..56], &3u64.to_le_bytes());
    assert_eq!(&bytes[56..60], &1.0f32.to_le_bytes());
    assert_eq!(&bytes[60..62], &[0x97, 0x00]);
    assert_eq!(PackedWeights::from_bytes(&bytes).unwrap(), p);
}
fn independent_crc32(bytes: &[u8]) -> u32 {
    // Independent table-free polynomial implementation, identical polynomial.
    let polynomial = 0xedb8_8320u32;
    let mut state = u32::MAX;
    for &byte in bytes {
        state ^= u32::from(byte);
        for _ in 0..8 {
            state = if state & 1 != 0 {
                (state >> 1) ^ polynomial
            } else {
                state >> 1
            };
        }
    }
    state ^ u32::MAX
}
fn repair_crc(bytes: &mut [u8]) {
    let i = bytes.len() - 4;
    let c = independent_crc32(&bytes[..i]);
    bytes[i..].copy_from_slice(&c.to_le_bytes());
}
#[test]
fn wire_corruption_caps_and_malicious_metadata() {
    let p = q(&[0., 7., -7.], &[3], QuantFormat::Q4, Granularity::PerRow);
    let bytes = p.to_bytes().unwrap();
    for length in 0..bytes.len() {
        assert!(PackedWeights::from_bytes(&bytes[..length]).is_err());
    }
    for offset in [0, 8, 20, 40, 50, bytes.len() - 1] {
        let mut changed = bytes.clone();
        changed[offset] ^= 1;
        assert!(PackedWeights::from_bytes(&changed).is_err());
    }
    assert!(PackedWeights::from_bytes_with_limits(
        &bytes,
        WireLimits {
            max_encoded_bytes: bytes.len() - 1,
            max_elements: usize::MAX
        }
    )
    .is_err());
    assert!(PackedWeights::from_bytes_with_limits(
        &bytes,
        WireLimits {
            max_encoded_bytes: bytes.len(),
            max_elements: 2
        }
    )
    .is_err());
    let mut changed = bytes.clone();
    changed[8] = 99;
    repair_crc(&mut changed);
    assert!(PackedWeights::from_bytes(&changed).is_err());
    let mut changed = bytes.clone();
    changed[12] = 1;
    repair_crc(&mut changed);
    assert!(PackedWeights::from_bytes(&changed).is_err());
    let mut changed = bytes.clone();
    changed[10..12].copy_from_slice(&u16::MAX.to_le_bytes());
    repair_crc(&mut changed);
    assert!(PackedWeights::from_bytes(&changed).is_err());
    let mut changed = bytes.clone();
    changed[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    repair_crc(&mut changed);
    assert!(PackedWeights::from_bytes(&changed).is_err());
    let mut changed = bytes.clone();
    changed[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
    repair_crc(&mut changed);
    assert!(PackedWeights::from_bytes(&changed).is_err());
    // Corrupt the unused high nibble, repair checksum, and observe the
    // independent semantic validator rejecting it.
    let mut changed = bytes.clone();
    let end = changed.len() - 4;
    changed[end - 1] |= 0x80;
    repair_crc(&mut changed);
    assert!(matches!(
        PackedWeights::from_bytes(&changed),
        Err(QuantError::NonzeroPadding { .. })
    ));
}

#[test]
fn scale_endpoint_rounded_against_actual_maximum() {
    for format in [QuantFormat::Q4, QuantFormat::Q8] {
        for encoded_scale in [1.0f32, 0.12345678, 1e-20, 1e20] {
            let endpoint = f64::from(encoded_scale) * f64::from(format.max_code());
            let slightly_larger = f64::from_bits(endpoint.to_bits() + 1);
            let p = q(&[slightly_larger], &[1], format, Granularity::PerRow);
            assert_eq!(p.scales()[0].to_bits(), encoded_scale.to_bits() + 1);
            assert!(f64::from(p.scales()[0]) * f64::from(format.max_code()) >= slightly_larger);
            let exact = q(&[endpoint], &[1], format, Granularity::PerRow);
            assert_eq!(exact.scales()[0].to_bits(), encoded_scale.to_bits());
        }
    }
}
