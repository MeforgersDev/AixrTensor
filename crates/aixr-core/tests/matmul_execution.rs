// SPDX-License-Identifier: AGPL-3.0-only
use aixr_core::{
    ops::{matmul, matmul_with_execution, MatmulExecution},
    DType, Tensor,
};

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i.wrapping_mul(73).wrapping_add(seed * 31) % 107) as f32 - 53.) / 19.)
        .collect()
}
fn exact(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    if a.dtype() == DType::F32 {
        let a = a.to_vec_f32().unwrap();
        let b = b.to_vec_f32().unwrap();
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    } else {
        let a = a.to_vec_f64().unwrap();
        let b = b.to_vec_f64().unwrap();
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}
#[test]
fn worker_partitions_match_ordered_matrices() {
    let mut scalars = 0;
    for dtype in [DType::F32, DType::F64] {
        for (m, k, n) in [
            (1, 9, 5),
            (7, 3, 11),
            (17, 37, 31),
            (65, 129, 33),
            (81, 65, 63),
        ] {
            let a = Tensor::from_f32(values(m * k, 1), &[m, k])
                .unwrap()
                .cast(dtype)
                .unwrap();
            let b = Tensor::from_f32(values(k * n, 2), &[k, n])
                .unwrap()
                .cast(dtype)
                .unwrap();
            let serial = matmul_with_execution(&a, &b, MatmulExecution::Threads(1)).unwrap();
            assert_eq!(serial.worker_partitions, 1);
            for workers in [2, 3, 4, 8] {
                let got = matmul_with_execution(&a, &b, MatmulExecution::Threads(workers)).unwrap();
                assert!(got.worker_partitions <= workers && got.worker_partitions >= 1);
                if m >= workers {
                    assert!(got.worker_partitions > 1);
                }
                exact(&got.tensor, &serial.tensor);
                scalars += m * n;
            }
            // Independent ascending K calculation, rather than a comparison
            // to a second call of the same implementation.
            if dtype == DType::F32 {
                let aa = a.to_vec_f32().unwrap();
                let bb = b.to_vec_f32().unwrap();
                let expected: Vec<_> = (0..m * n)
                    .map(|i| (0..k).fold(0f32, |s, p| s + aa[i / n * k + p] * bb[p * n + i % n]))
                    .collect();
                exact(
                    &serial.tensor,
                    &Tensor::from_f32(expected, &[m, n]).unwrap(),
                );
            } else {
                let aa = a.to_vec_f64().unwrap();
                let bb = b.to_vec_f64().unwrap();
                let expected: Vec<_> = (0..m * n)
                    .map(|i| (0..k).fold(0f64, |s, p| s + aa[i / n * k + p] * bb[p * n + i % n]))
                    .collect();
                exact(
                    &serial.tensor,
                    &Tensor::from_f64(expected, &[m, n]).unwrap(),
                );
            }
        }
    }
    println!("thread partitions: {scalars} exact output-bit comparisons");
}
#[test]
fn broadcast_batch_and_physical_view_routes() {
    let a = Tensor::from_f32(values(2 * 3 * 9 * 7, 5), &[2, 3, 9, 7]).unwrap();
    let b = Tensor::from_f32(values(7 * 11, 6), &[7, 11]).unwrap();
    let folded = matmul_with_execution(&a, &b, MatmulExecution::Threads(4)).unwrap();
    assert!(folded.folded_shared_rhs);
    assert!(folded.worker_partitions > 1);
    exact(
        &folded.tensor,
        &matmul_with_execution(&a, &b, MatmulExecution::Threads(1))
            .unwrap()
            .tensor,
    );
    let a0 = Tensor::from_f32(values(2 * 3 * 7 * 18, 7), &[2, 3, 7, 18]).unwrap();
    let a_view = a0.slice(3, 0, 18, 2).unwrap().transpose(2, 3).unwrap();
    let b0 = Tensor::from_f32(values(3 * 11 * 7, 8), &[1, 3, 11, 7]).unwrap();
    let b_view = b0.transpose(2, 3).unwrap();
    let got = matmul_with_execution(&a_view, &b_view, MatmulExecution::Threads(5)).unwrap();
    assert!(!got.folded_shared_rhs);
    assert_eq!(got.tensor.shape(), &[2, 3, 9, 11]);
    exact(
        &got.tensor,
        &matmul_with_execution(&a_view, &b_view, MatmulExecution::Threads(1))
            .unwrap()
            .tensor,
    );
    let mixed = b_view.cast(DType::F64).unwrap();
    exact(
        &matmul_with_execution(&a_view, &mixed, MatmulExecution::Threads(3))
            .unwrap()
            .tensor,
        &matmul_with_execution(&a_view, &mixed, MatmulExecution::Threads(1))
            .unwrap()
            .tensor,
    );
    // Both operands broadcast across distinct batch axes.
    let left = Tensor::from_f32(values(2 * 9 * 7, 9), &[2, 1, 9, 7]).unwrap();
    let right = Tensor::from_f32(values(3 * 7 * 11, 3), &[1, 3, 7, 11]).unwrap();
    exact(
        &matmul(&left, &right).unwrap(),
        &matmul_with_execution(&left, &right, MatmulExecution::Threads(7))
            .unwrap()
            .tensor,
    );
}
#[test]
fn zero_work_and_policy_admission() {
    let a = Tensor::zeros(&[3, 0], DType::F32).unwrap();
    let b = Tensor::zeros(&[0, 4], DType::F32).unwrap();
    let got = matmul_with_execution(&a, &b, MatmulExecution::Threads(4)).unwrap();
    assert_eq!(got.worker_partitions, 0);
    assert_eq!(got.tensor.to_vec_f32().unwrap(), vec![0.; 12]);
    assert!(matmul_with_execution(&a, &b, MatmulExecution::Threads(0)).is_err());
    assert!(matmul_with_execution(&a, &b, MatmulExecution::Threads(33)).is_err());
    let a = Tensor::zeros(&[0, 3], DType::F64).unwrap();
    let b = Tensor::zeros(&[3, 1], DType::F64).unwrap();
    assert_eq!(
        matmul_with_execution(&a, &b, MatmulExecution::Auto)
            .unwrap()
            .worker_partitions,
        0
    );
}
