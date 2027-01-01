use aixr_linalg::{
    pseudo_inverse, SvdOptions, SymmetricEigen, SymmetricEigenOptions, Tensor, Tolerance,
};

fn matrix(a: &[f64], m: usize, n: usize) -> Tensor {
    Tensor::from_f64(a.to_vec(), &[m, n]).unwrap()
}
fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|i| (0..k).map(|j| a[(i / n) * k + j] * b[j * n + i % n]).sum())
        .collect()
}
fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    (0..m * n).map(|i| a[(i % m) * n + i / m]).collect()
}
fn compare(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{x} != {y} at tolerance {tol}");
    }
}
fn identity(n: usize) -> Vec<f64> {
    (0..n * n).map(|i| f64::from(i / n == i % n)).collect()
}
fn verify_spectrum(a: &[f64], n: usize) {
    let e = SymmetricEigen::factor(&matrix(a, n, n), SymmetricEigenOptions::default()).unwrap();
    let scale = a
        .iter()
        .map(|x| x.abs())
        .fold(0., f64::max)
        .max(f64::MIN_POSITIVE);
    let a: Vec<_> = a.iter().map(|v| v / scale).collect();
    let vals: Vec<_> = e.eigenvalues().iter().map(|v| v / scale).collect();
    assert!(vals.windows(2).all(|v| v[0] <= v[1]));
    let q = e.eigenvectors().unwrap().to_vec_f64().unwrap();
    let qt = transpose(&q, n, n);
    compare(&matmul(&qt, &q, n, n, n), &identity(n), 4e-13);
    let aq = matmul(&a, &q, n, n, n);
    let ql: Vec<_> = q.iter().enumerate().map(|(i, v)| v * vals[i % n]).collect();
    compare(&aq, &ql, 1e-12);
    compare(&matmul(&ql, &qt, n, n, n), &a, 1e-12);
}
#[test]
fn analytic_indefinite_repeated_and_scaled() {
    let f = SymmetricEigen::factor(
        &matrix(&[2., 3., 3., 2.], 2, 2),
        SymmetricEigenOptions::default(),
    )
    .unwrap();
    compare(f.eigenvalues(), &[-1., 5.], 1e-14);
    for factor in [1., 1e-300, 1e300] {
        for a in [
            vec![1., 2., 3., 2., 1., 4., 3., 4., 1.],
            vec![2., 0., 0., 0., 2., 0., 0., 0., -2.],
            vec![1., 1., 1., 1., 1., 1., 1., 1., 1.],
        ] {
            verify_spectrum(&a.iter().map(|x| x * factor).collect::<Vec<_>>(), 3);
        }
    }
    verify_spectrum(&[], 0);
    verify_spectrum(&[0.], 1);
}
#[test]
fn independent_deterministic_dense_matrices() {
    let mut state = 91723_u64;
    for n in 2..=16 {
        for _ in 0..4 {
            let mut a = vec![0.; n * n];
            for i in 0..n {
                for j in 0..=i {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let v = (state >> 32) as i32 as f64 / i32::MAX as f64;
                    a[i * n + j] = v;
                    a[j * n + i] = v;
                }
            }
            verify_spectrum(&a, n);
        }
    }
}
#[test]
fn spectral_square_root_whitening_and_rejections() {
    let a = [4., 1., 1., 3.];
    let f = SymmetricEigen::factor(&matrix(&a, 2, 2), SymmetricEigenOptions::default()).unwrap();
    let root = f
        .psd_sqrt(Tolerance::default(), 100)
        .unwrap()
        .to_vec_f64()
        .unwrap();
    compare(&matmul(&root, &root, 2, 2, 2), &a, 1e-13);
    let whiten = f
        .spd_inverse_sqrt(Tolerance::default(), 100)
        .unwrap()
        .to_vec_f64()
        .unwrap();
    compare(
        &matmul(&matmul(&whiten, &a, 2, 2, 2), &whiten, 2, 2, 2),
        &identity(2),
        1e-13,
    );
    assert!(f.spectral_matrix(&[1., 2.], 7).is_err());
    assert!(f.spectral_matrix(&[f64::NAN, 1.], 100).is_err());
    let indefinite = SymmetricEigen::factor(
        &matrix(&[-1., 0., 0., 1.], 2, 2),
        SymmetricEigenOptions::default(),
    )
    .unwrap();
    assert!(indefinite.psd_sqrt(Tolerance::default(), 100).is_err());
    let singular = SymmetricEigen::factor(
        &matrix(&[1., 1., 1., 1.], 2, 2),
        SymmetricEigenOptions::default(),
    )
    .unwrap();
    assert!(singular
        .spd_inverse_sqrt(Tolerance::default(), 100)
        .is_err());
    let mut options = SymmetricEigenOptions {
        max_work: 4,
        ..Default::default()
    };
    assert!(SymmetricEigen::factor(&matrix(&a, 2, 2), options).is_err());
    options.max_work = 100;
    assert!(SymmetricEigen::factor(&matrix(&[1., 2., 0., 1.], 2, 2), options).is_err());
    assert!(SymmetricEigen::factor(&matrix(&[f64::NAN, 0., 0., 0.], 2, 2), options).is_err());
    assert!(SymmetricEigen::factor(&matrix(&[0.; 6], 2, 3), options).is_err());
}
#[test]
fn pseudoinverse_penrose_identities() {
    for (a, m, n) in [
        (vec![1., 2., 3., 2., 4., 6.], 2, 3),
        (vec![1., 2., 3., 4., 5., 6.], 3, 2),
        (vec![1., 0., 0., 2.], 2, 2),
        (vec![0.; 6], 2, 3),
        (vec![], 0, 2),
    ] {
        let p = pseudo_inverse(&matrix(&a, m, n), SvdOptions::default(), 1000).unwrap();
        assert_eq!(p.shape(), &[n, m]);
        let p = p.to_vec_f64().unwrap();
        let ap = matmul(&a, &p, m, n, m);
        let pa = matmul(&p, &a, n, m, n);
        compare(&matmul(&ap, &a, m, m, n), &a, 1e-12);
        compare(&matmul(&pa, &p, n, n, m), &p, 1e-12);
        compare(&ap, &transpose(&ap, m, m), 1e-12);
        compare(&pa, &transpose(&pa, n, n), 1e-12);
    }
    assert!(pseudo_inverse(&matrix(&[1., 0., 0., 1.], 2, 2), SvdOptions::default(), 1).is_err());
}

#[test]
fn batched_eigen_independent_geometry_and_budget() {
    use aixr_linalg::{batched_symmetric_eigen, BatchedEigenOptions};
    let input = Tensor::from_f64(
        vec![
            2., 1., 1., 2., 3., -2., -2., 3., 4., 0., 0., 2., -1., 0., 0., -3.,
        ],
        &[2, 2, 2, 2],
    )
    .unwrap();
    let batch = batched_symmetric_eigen(&input, BatchedEigenOptions::default()).unwrap();
    assert_eq!(batch.values.shape(), &[2, 2, 2]);
    assert_eq!(batch.vectors.shape(), input.shape());
    compare(
        &batch.values.to_vec_f64().unwrap(),
        &[1., 3., 1., 5., 2., 4., -3., -1.],
        1e-13,
    );
    assert!(batch.total_rotations >= 2);
    let options = BatchedEigenOptions {
        max_total_work: batch.estimated_work - 1,
        ..Default::default()
    };
    assert!(batched_symmetric_eigen(&input, options).is_err());
    let noncontiguous = input.permute(&[1, 0, 2, 3]).unwrap();
    let swapped = batched_symmetric_eigen(&noncontiguous, BatchedEigenOptions::default()).unwrap();
    compare(
        &swapped.values.to_vec_f64().unwrap(),
        &[1., 3., 2., 4., 1., 5., -3., -1.],
        1e-13,
    );
    let empty = Tensor::from_f64(vec![], &[3, 0, 0]).unwrap();
    let empty = batched_symmetric_eigen(&empty, BatchedEigenOptions::default()).unwrap();
    assert_eq!(empty.values.shape(), &[3, 0]);
    assert_eq!(empty.vectors.shape(), &[3, 0, 0]);
    let empty_batch = Tensor::from_f64(vec![], &[0, 2, 2]).unwrap();
    assert_eq!(
        batched_symmetric_eigen(&empty_batch, BatchedEigenOptions::default())
            .unwrap()
            .values
            .shape(),
        &[0, 2]
    );
}
