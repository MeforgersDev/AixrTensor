use aixr_core::{DType, Tensor};
use aixr_precision::{
    matmul, matmul_activation_only, matmul_compact, matmul_weight_only, reference_matmul_f32,
    CompactTensor, FloatClass, FloatFormat, MatmulConfig, MatmulOperand, PrecisionError,
};

fn equal_float_bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        if a.is_nan() {
            assert!(b.is_nan(), "index {i}: {a} vs {b}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "index {i}: {a} vs {b}");
        }
    }
}

fn decoded(t: &CompactTensor) -> Vec<f32> {
    t.to_tensor(DType::F32).unwrap().to_vec_f32().unwrap()
}

#[test]
fn raw_storage_little_endian_scalar_empty_and_nan_payloads() {
    let words = [0x3c00, 0x8000, 0x7c01, 0x0001];
    let t = CompactTensor::from_bits(FloatFormat::F16, &[2, 2], words.to_vec()).unwrap();
    assert_eq!(t.shape(), &[2, 2]);
    assert_eq!(t.bits(), &words);
    assert_eq!(t.storage().payload_bytes, 8);
    assert_eq!(
        t.storage().shape_entries_payload_bytes,
        2 * std::mem::size_of::<usize>()
    );
    assert_eq!(t.class_at(2).unwrap(), FloatClass::SignalingNan);
    assert_eq!(t.get_f32(1).unwrap().to_bits(), (-0.0f32).to_bits());
    assert!(t.get_f64(2).unwrap().is_nan());
    let bytes = t.to_le_bytes().unwrap();
    assert_eq!(bytes, vec![0x00, 0x3c, 0x00, 0x80, 0x01, 0x7c, 0x01, 0x00]);
    let restored = CompactTensor::from_le_bytes(FloatFormat::F16, &[2, 2], &bytes).unwrap();
    assert_eq!(restored.bits(), t.bits());
    assert_eq!(
        CompactTensor::from_f64(FloatFormat::Bf16, &[], &[1.5])
            .unwrap()
            .numel(),
        1
    );
    let empty =
        CompactTensor::from_bits(FloatFormat::Bf16, &[0, usize::MAX, usize::MAX], vec![]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.payload_bytes(), 0);
    assert!(empty.to_tensor(DType::F32).unwrap().is_empty());
    assert!(matches!(t.get_bits(4), Err(PrecisionError::Bounds(_))));
    assert!(CompactTensor::from_bits(FloatFormat::F16, &[2], vec![0]).is_err());
    assert!(CompactTensor::from_le_bytes(FloatFormat::F16, &[1], &[1]).is_err());
    assert!(CompactTensor::from_le_bytes(FloatFormat::F16, &[1], &[1, 2, 3]).is_err());
    assert!(CompactTensor::from_bits(FloatFormat::F16, &[usize::MAX, 2], vec![]).is_err());
}

#[test]
fn pack_strided_views_and_direct_binary64_rounding() {
    let source = Tensor::from_f64(vec![1., 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let view = source.transpose(0, 1).unwrap();
    let compact = CompactTensor::from_tensor(FloatFormat::Bf16, &view).unwrap();
    assert_eq!(compact.shape(), &[3, 2]);
    assert_eq!(decoded(&compact), vec![1., 4., 2., 5., 3., 6.]);
    let midpoint = 1.0 + 2.0_f64.powi(-11);
    let above = f64::from_bits(midpoint.to_bits() + 1);
    let precise = Tensor::from_f64(vec![above], &[1]).unwrap();
    let direct = CompactTensor::from_tensor(FloatFormat::F16, &precise).unwrap();
    assert_eq!(direct.bits(), &[0x3c01]);
    let rounded =
        CompactTensor::from_tensor(FloatFormat::F16, &precise.cast(DType::F32).unwrap()).unwrap();
    assert_eq!(rounded.bits(), &[0x3c00]);
}

#[test]
fn actual_fused_matrix_multiplication_known_math_and_exact_payload() {
    let a = CompactTensor::from_f32(FloatFormat::F16, &[2, 3], &[1., 2., 3., -1., 0., 2.]).unwrap();
    let b =
        CompactTensor::from_f32(FloatFormat::Bf16, &[3, 2], &[2., -1., 0., 3., -2., 1.]).unwrap();
    let config = MatmulConfig {
        tile_m: 1,
        tile_n: 1,
        tile_k: 2,
    };
    let output = matmul_compact(&a, &b, config).unwrap();
    assert_eq!(output.tensor.shape(), &[2, 2]);
    assert_eq!(output.tensor.dtype(), DType::F32);
    assert_eq!(output.tensor.to_vec_f32().unwrap(), vec![-4., 8., -6., 3.]);
    let r = output.report;
    assert_eq!(r.lhs_logical_bytes, 12);
    assert_eq!(r.rhs_logical_bytes, 12);
    assert_eq!(r.output_f32_payload_bytes, 16);
    assert_eq!(r.input_output_backing_payload_bytes, 40);
    assert_eq!(r.whole_operand_dense_conversion_bytes, 0);
    assert_eq!(r.multiply_accumulate_terms, 12);
    assert_eq!(r.lhs_compact_word_reads, 12);
    assert_eq!(r.rhs_compact_word_reads, 12);
    assert!(r.memory_note.contains("not measured peak"));
}

#[test]
fn dense_strided_activation_or_weight_path_no_materialization() {
    let lhs = Tensor::from_f32(vec![1., 4., 2., 5., 3., 6.], &[3, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let rhs = Tensor::from_f32(vec![2., 0., -2., -1., 3., 1.], &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert!(!lhs.is_contiguous());
    assert!(!rhs.is_contiguous());
    let packed_lhs = CompactTensor::from_tensor(FloatFormat::F16, &lhs).unwrap();
    let packed_rhs = CompactTensor::from_tensor(FloatFormat::Bf16, &rhs).unwrap();
    let config = MatmulConfig {
        tile_m: 2,
        tile_n: 3,
        tile_k: 1,
    };
    let weight_only = matmul_weight_only(&lhs, &packed_rhs, config).unwrap();
    let activation_only = matmul_activation_only(&packed_lhs, &rhs, config).unwrap();
    let reference = reference_matmul_f32(
        &lhs.to_vec_f32().unwrap(),
        &rhs.to_vec_f32().unwrap(),
        2,
        2,
        3,
    )
    .unwrap();
    equal_float_bits(&weight_only.tensor.to_vec_f32().unwrap(), &reference);
    equal_float_bits(&activation_only.tensor.to_vec_f32().unwrap(), &reference);
    assert_eq!(weight_only.report.lhs_compact_word_reads, 0);
    assert_eq!(weight_only.report.rhs_compact_word_reads, 12);
    assert_eq!(activation_only.report.lhs_compact_word_reads, 6);
    assert_eq!(activation_only.report.rhs_compact_word_reads, 0);
    assert_eq!(weight_only.report.whole_operand_dense_conversion_bytes, 0);
    assert_eq!(
        activation_only.report.whole_operand_dense_conversion_bytes,
        0
    );
}

#[test]
fn exact_backing_payload_deduplicates_shared_inputs() {
    let square = CompactTensor::from_f32(FloatFormat::F16, &[2, 2], &[1., 2., 3., 4.]).unwrap();
    let output = matmul_compact(&square, &square, MatmulConfig::default()).unwrap();
    assert_eq!(output.tensor.to_vec_f32().unwrap(), vec![7., 10., 15., 22.]);
    assert_eq!(output.report.lhs_backing_payload_bytes, 8);
    assert_eq!(output.report.rhs_backing_payload_bytes, 8);
    assert_eq!(output.report.unique_input_backing_payload_bytes, 8);
    assert_eq!(output.report.input_output_backing_payload_bytes, 24);

    let dense = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2]).unwrap();
    let transposed = dense.transpose(0, 1).unwrap();
    let output = matmul(
        MatmulOperand::DenseF32(&dense),
        MatmulOperand::DenseF32(&transposed),
        MatmulConfig::default(),
    )
    .unwrap();
    assert_eq!(output.tensor.to_vec_f32().unwrap(), vec![5., 11., 11., 25.]);
    assert_eq!(output.report.unique_input_backing_payload_bytes, 16);
}

#[test]
fn mixed_format_randomized_rank_two_matmul_independent_reference() {
    let mut seed = 0x91a2_b427_9834_d1a9_u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    for case in 0..128 {
        let m = 1 + (next() % 7) as usize;
        let n = 1 + (next() % 9) as usize;
        let k = 1 + (next() % 11) as usize;
        let mut values = |len| {
            (0..len)
                .map(|_| ((next() >> 32) as i32) as f32 / (i32::MAX as f32))
                .collect::<Vec<_>>()
        };
        let a = values(m * k);
        let b = values(k * n);
        for lhs_fmt in [FloatFormat::F16, FloatFormat::Bf16] {
            for rhs_fmt in [FloatFormat::F16, FloatFormat::Bf16] {
                let lhs = CompactTensor::from_f32(lhs_fmt, &[m, k], &a).unwrap();
                let rhs = CompactTensor::from_f32(rhs_fmt, &[k, n], &b).unwrap();
                let reference =
                    reference_matmul_f32(&decoded(&lhs), &decoded(&rhs), m, n, k).unwrap();
                for config in [
                    MatmulConfig::default(),
                    MatmulConfig {
                        tile_m: 2,
                        tile_n: 3,
                        tile_k: 4,
                    },
                ] {
                    let result = matmul_compact(&lhs, &rhs, config).unwrap();
                    equal_float_bits(&result.tensor.to_vec_f32().unwrap(), &reference);
                    assert_eq!(
                        result.report.multiply_accumulate_terms,
                        m * n * k,
                        "case {case}"
                    );
                    assert_eq!(result.report.whole_operand_dense_conversion_bytes, 0);
                    assert_eq!(
                        result.report.lhs_compact_word_reads,
                        m * k * n.div_ceil(config.tile_n)
                    );
                }
            }
        }
    }
}

#[test]
fn empty_contractions_invalid_shapes_and_nonfinite_arithmetic() {
    let a = CompactTensor::from_bits(FloatFormat::F16, &[2, 0], vec![]).unwrap();
    let b = CompactTensor::from_bits(FloatFormat::Bf16, &[0, 3], vec![]).unwrap();
    let result = matmul_compact(&a, &b, MatmulConfig::default()).unwrap();
    assert_eq!(result.tensor.shape(), &[2, 3]);
    assert_eq!(result.tensor.to_vec_f32().unwrap(), vec![0.; 6]);
    assert_eq!(result.report.multiply_accumulate_terms, 0);
    assert_eq!(result.report.lhs_compact_word_reads, 0);
    let empty = CompactTensor::from_bits(FloatFormat::F16, &[0, 0], vec![]).unwrap();
    assert!(matmul_compact(&empty, &b, MatmulConfig::default())
        .unwrap()
        .tensor
        .is_empty());
    let rank = CompactTensor::from_f32(FloatFormat::F16, &[1], &[1.]).unwrap();
    assert!(matches!(
        matmul_compact(&rank, &b, MatmulConfig::default()),
        Err(PrecisionError::Shape(_))
    ));
    assert!(matmul_compact(&a, &rank, MatmulConfig::default()).is_err());
    assert!(matmul_compact(
        &a,
        &b,
        MatmulConfig {
            tile_m: 0,
            ..MatmulConfig::default()
        }
    )
    .is_err());
    let invalid_dense = Tensor::ones(&[2, 0], DType::F64).unwrap();
    assert!(matches!(
        matmul_weight_only(&invalid_dense, &b, MatmulConfig::default()),
        Err(PrecisionError::DType(_))
    ));

    let a = CompactTensor::from_f32(FloatFormat::F16, &[1, 2], &[f32::INFINITY, 1.]).unwrap();
    let b = CompactTensor::from_f32(FloatFormat::Bf16, &[2, 2], &[0., -1., 1., 2.]).unwrap();
    let output = matmul_compact(&a, &b, MatmulConfig::default()).unwrap();
    let vals = output.tensor.to_vec_f32().unwrap();
    assert!(vals[0].is_nan());
    assert_eq!(vals[1], f32::NEG_INFINITY);
    equal_float_bits(
        &vals,
        &reference_matmul_f32(&decoded(&a), &decoded(&b), 1, 2, 2).unwrap(),
    );
}
