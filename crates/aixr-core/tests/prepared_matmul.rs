// SPDX-License-Identifier: AGPL-3.0-only
use aixr_core::{
    ops::{matmul_with_execution, MatmulExecution, PreparedMatmul},
    DType, Tensor,
};
#[test]
fn prepared_weights_share_panels_and_match_strict_native() {
    for dt in [DType::F32, DType::F64] {
        let data = |n: usize, s: usize| {
            (0..n)
                .map(|i| ((i * 31 + s) % 97) as f32 / 23. - 2.)
                .collect()
        };
        let right = Tensor::from_f32(data(131 * 37, 1), &[37, 131])
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .cast(dt)
            .unwrap();
        let packed = PreparedMatmul::new(&right, 1 << 20).unwrap();
        assert!(packed.packed_bytes() > 0);
        assert!(packed.shares_panels(&packed.clone()));
        assert!(PreparedMatmul::new(&right, 1).is_err());
        for m in [1, 5, 33, 64] {
            let left = Tensor::from_f32(data(2 * m * 131, 3), &[2, m, 131])
                .unwrap()
                .cast(dt)
                .unwrap();
            let reference = matmul_with_execution(&left, &right, MatmulExecution::Threads(1))
                .unwrap()
                .tensor
                .to_vec_f64()
                .unwrap();
            for threads in [1, 3] {
                let output = packed
                    .execute(&left, MatmulExecution::Threads(threads))
                    .unwrap();
                assert_eq!(output.tensor.shape(), &[2, m, 37]);
                assert_eq!(
                    output
                        .tensor
                        .to_vec_f64()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert!(!output.left_materialized);
            }
        }
    }
}
#[test]
fn prepared_empty_vector_and_dtype_admission() {
    let rhs = Tensor::zeros(&[0, 7], DType::F64).unwrap();
    let p = PreparedMatmul::new(&rhs, 0).unwrap();
    let left = Tensor::zeros(&[0], DType::F64).unwrap();
    assert_eq!(
        p.execute(&left, MatmulExecution::Auto)
            .unwrap()
            .tensor
            .to_vec_f64()
            .unwrap(),
        vec![0.; 7]
    );
    assert!(p
        .execute(
            &Tensor::zeros(&[0], DType::F32).unwrap(),
            MatmulExecution::Auto
        )
        .is_err());
    assert!(p
        .execute(
            &Tensor::zeros(&[1], DType::F64).unwrap(),
            MatmulExecution::Auto
        )
        .is_err());
}
