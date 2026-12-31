use aixr_linalg::{triangular_solve, Cholesky, DType, Lu, Qr, Tensor, Tolerance, Triangle};
const T: Tolerance = Tolerance {
    absolute: 0.,
    relative: 32. * f64::EPSILON,
};
fn matrix(v: &[f64], m: usize, n: usize) -> Tensor {
    Tensor::from_f64(v.to_vec(), &[m, n]).unwrap()
}
fn values(t: &Tensor) -> Vec<f64> {
    t.to_vec_f64().unwrap()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1. + y.abs()),
            "idx {i}: {x} vs {y}, tol {tol}"
        );
    }
}
fn mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).map(|l| a[i * k + l] * b[l * n + j]).sum();
        }
    }
    c
}
fn trans(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    (0..m * n).map(|i| a[(i % m) * n + i / m]).collect()
}
fn identity(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| if i / n == i % n { 1. } else { 0. })
        .collect()
}
fn det_expansion(a: &[f64], n: usize) -> f64 {
    if n == 0 {
        return 1.;
    }
    let mut det = 0.;
    for i in 0..n {
        let minor: Vec<_> = (1..n)
            .flat_map(|r| (0..n).filter(move |&c| c != i).map(move |c| a[r * n + c]))
            .collect();
        det += if i % 2 == 0 { 1. } else { -1. } * a[i] * det_expansion(&minor, n - 1);
    }
    det
}
#[test]
fn lu_pivot_analytic_multiple_rhs() {
    let a = [0., 2., 1., 1., -2., -3., 3., -1., 2.];
    let lu = Lu::factor(&matrix(&a, 3, 3), T).unwrap();
    assert_eq!(lu.permutation()[0], 2);
    let pa: Vec<_> = lu
        .permutation()
        .iter()
        .flat_map(|&i| a[i * 3..i * 3 + 3].iter().copied())
        .collect();
    close(
        &mul(
            &values(&lu.lower().unwrap()),
            &values(&lu.upper().unwrap()),
            3,
            3,
            3,
        ),
        &pa,
        1e-14,
    );
    let x = [1., 7., -2., 1., 3., -4.];
    let b = mul(&a, &x, 3, 3, 2);
    close(&values(&lu.solve(&matrix(&b, 3, 2)).unwrap()), &x, 1e-14);
    close(
        &[lu.log_determinant().value().unwrap()],
        &[det_expansion(&a, 3)],
        1e-14,
    );
    let rhs = Tensor::from_f64(vec![1., 2., 3.], &[3]).unwrap();
    let x = lu.solve(&rhs).unwrap();
    assert_eq!(x.shape(), &[3]);
    close(&mul(&a, &values(&x), 3, 3, 1), &[1., 2., 3.], 1e-14);
}
#[test]
fn lu_logdet_extremes_and_sign() {
    let huge = Lu::factor(&matrix(&[1e200, 0., 0., -1e200], 2, 2), T)
        .unwrap()
        .log_determinant();
    assert_eq!(huge.sign, -1);
    close(&[huge.ln_abs], &[400. * 10_f64.ln()], 1e-14);
    assert!(huge.value().is_err());
    let tiny = Lu::factor(&matrix(&[1e-200, 0., 0., -1e-200], 2, 2), T)
        .unwrap()
        .log_determinant();
    assert_eq!(tiny.sign, -1);
    assert_eq!(tiny.value().unwrap().to_bits(), (-0_f64).to_bits());
    close(&[tiny.ln_abs], &[-400. * 10_f64.ln()], 1e-14);
}
#[test]
fn lu_singular_tolerance() {
    assert!(Lu::factor(&matrix(&[1., 2., 2., 4.], 2, 2), Tolerance::EXACT).is_err());
    let a = matrix(&[1., 1., 1., 1. + f64::EPSILON], 2, 2);
    assert!(Lu::factor(&a, T).is_err());
    let lu = Lu::factor(&a, Tolerance::EXACT).unwrap();
    close(
        &values(
            &lu.solve(&Tensor::from_f64(vec![1., 1.], &[2]).unwrap())
                .unwrap(),
        ),
        &[1., 0.],
        1e-14,
    );
    assert!(Lu::factor(&matrix(&[1., 2., 3., 4., 5., 6.], 2, 3), T).is_err());
    assert!(Lu::factor(
        &matrix(&[1.], 1, 1),
        Tolerance {
            absolute: f64::NAN,
            relative: 0.
        }
    )
    .is_err());
}
#[test]
fn triangular_lower_upper_unit() {
    let a = [2., 0., 0., -1., 3., 0., 4., -2., -5.];
    let x = [1., 2., 3., 4., -5., 6.];
    let b = mul(&a, &x, 3, 3, 2);
    close(
        &values(
            &triangular_solve(
                &matrix(&a, 3, 3),
                &matrix(&b, 3, 2),
                Triangle::Lower,
                false,
                T,
            )
            .unwrap(),
        ),
        &x,
        1e-14,
    );
    let at = trans(&a, 3, 3);
    let b = mul(&at, &x, 3, 3, 2);
    close(
        &values(
            &triangular_solve(
                &matrix(&at, 3, 3),
                &matrix(&b, 3, 2),
                Triangle::Upper,
                false,
                T,
            )
            .unwrap(),
        ),
        &x,
        1e-14,
    );
    let a = matrix(&[88., 0., 2., 99.], 2, 2);
    let b = Tensor::from_f64(vec![3., 11.], &[2]).unwrap();
    close(
        &values(&triangular_solve(&a, &b, Triangle::Lower, true, T).unwrap()),
        &[3., 5.],
        1e-14,
    );
    assert!(triangular_solve(&a, &b, Triangle::Upper, true, T).is_err());
}
#[test]
fn cholesky_known_factor() {
    let a = [4., 12., -16., 12., 37., -43., -16., -43., 98.];
    let chol = Cholesky::factor(&matrix(&a, 3, 3), T, T).unwrap();
    close(
        &values(&chol.lower().unwrap()),
        &[2., 0., 0., 6., 1., 0., -8., 5., 3.],
        1e-14,
    );
    close(&[chol.log_determinant()], &[36_f64.ln()], 1e-14);
    let x = [2., -1., 4., 3., 5., 7.];
    close(
        &values(&chol.solve(&matrix(&mul(&a, &x, 3, 3, 2), 3, 2)).unwrap()),
        &x,
        1e-13,
    );
}
#[test]
fn cholesky_invalid_and_tolerance() {
    for a in [
        [1., 2., 2., 1.],
        [1., 1., 1., 1.],
        [1., 2., 0., 3.],
        [-1., 0., 0., 1.],
    ] {
        assert!(Cholesky::factor(&matrix(&a, 2, 2), T, T).is_err());
    }
    let a = matrix(&[1., 0., 0., 1e-20], 2, 2);
    assert!(Cholesky::factor(&a, T, T).is_err());
    assert!(Cholesky::factor(&a, Tolerance::EXACT, T).is_ok());
    let a = matrix(&[3., 1. + 1e-15, 1., 3.], 2, 2);
    let l = values(&Cholesky::factor(&a, T, T).unwrap().lower().unwrap());
    close(
        &mul(&l, &trans(&l, 2, 2), 2, 2, 2),
        &[3., 1., 1., 3.],
        1e-14,
    );
    assert!(Cholesky::factor(&a, T, Tolerance::EXACT).is_err());
}
fn verify_qr(a: &[f64], m: usize, n: usize) {
    let qr = Qr::factor(&matrix(a, m, n), T).unwrap();
    let p = m.min(n);
    let q = qr.thin_q().unwrap();
    let r = qr.r().unwrap();
    assert_eq!(q.shape(), &[m, p]);
    assert_eq!(r.shape(), &[p, n]);
    let q = values(&q);
    let r = values(&r);
    close(&mul(&q, &r, m, p, n), a, 1e-12);
    close(&mul(&trans(&q, m, p), &q, p, m, p), &identity(p), 1e-12);
    for i in 0..p {
        for j in 0..i {
            assert_eq!(r[i * n + j], 0.);
        }
    }
}
#[test]
fn qr_tall_wide_rank_deficient() {
    verify_qr(&[12., -51., 4., 6., 167., -68., -4., 24., -41.], 3, 3);
    verify_qr(&[1., 2., 3., 4., 5., 6.], 2, 3);
    verify_qr(&[1., 2., 3., 4., 5., 6.], 3, 2);
    verify_qr(&[0., 2., 0., 4., 0., 6.], 3, 2);
    verify_qr(&[0.; 12], 3, 4);
    let q = Qr::factor(&matrix(&[1., 2., 2., 4., 3., 6.], 3, 2), T).unwrap();
    assert!(!q.has_full_column_rank_at_tolerance());
    assert!(q
        .least_squares(&Tensor::ones(&[3], DType::F64).unwrap())
        .is_err());
    let q = Qr::factor(&matrix(&[0., 1., 0., 0.], 2, 2), T).unwrap();
    assert_eq!(q.accepted_diagonal_pivots(), 0); // actual rank 1: not rank revealing
}
#[test]
fn least_squares_analytical_residual_orthogonal() {
    // y = 1 + 2t plus a residual orthogonal to intercept and slope.
    let a = [1., -1., 1., 0., 1., 1.];
    let qr = Qr::factor(&matrix(&a, 3, 2), T).unwrap();
    let b = [0., 3., -3., 4., 4., 5.]; // independent multi-RHS tested below
    let x = qr.least_squares(&matrix(&b, 3, 2)).unwrap();
    let x = values(&x);
    let predicted = mul(&a, &x, 3, 2, 2);
    let residual: Vec<_> = predicted.iter().zip(b).map(|(p, y)| p - y).collect();
    close(&mul(&trans(&a, 3, 2), &residual, 2, 3, 2), &[0.; 4], 1e-13);
    let b = Tensor::from_f64(vec![0., -1., 4.], &[3]).unwrap();
    close(&values(&qr.least_squares(&b).unwrap()), &[1., 2.], 1e-13);
    let wide = Qr::factor(&matrix(&[1., 2., 3., 4., 5., 6.], 2, 3), T).unwrap();
    assert!(wide
        .least_squares(&Tensor::ones(&[2], DType::F64).unwrap())
        .is_err());
}
#[test]
fn qr_subnormal_and_scaled() {
    let a = matrix(&[f64::from_bits(3), f64::from_bits(4)], 2, 1);
    let q = Qr::factor(&a, Tolerance::EXACT).unwrap();
    let r = values(&q.r().unwrap())[0];
    assert_eq!(r.abs().to_bits(), 5);
    let v = values(&q.thin_q().unwrap());
    close(&[v.iter().map(|x| x * x).sum()], &[1.], 1e-14);
    let a = matrix(&[3e200, 4e200], 2, 1);
    let qr = Qr::factor(&a, T).unwrap();
    close(&[values(&qr.r().unwrap())[0] / 1e200], &[-5.], 1e-14);
}
#[test]
fn errors_types_empty_views() {
    for a in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let t = matrix(&[a], 1, 1);
        assert!(Lu::factor(&t, T).is_err());
        assert!(Cholesky::factor(&t, T, T).is_err());
        assert!(Qr::factor(&t, T).is_err());
    }
    let f32m = Tensor::ones(&[1, 1], DType::F32).unwrap();
    assert!(Lu::factor(&f32m, T).is_err());
    assert!(Lu::factor(&f32m.cast(DType::F64).unwrap(), T).is_ok());
    let empty = matrix(&[], 0, 0);
    let lu = Lu::factor(&empty, T).unwrap();
    let ch = Cholesky::factor(&empty, T, T).unwrap();
    assert_eq!(lu.log_determinant().value().unwrap(), 1.);
    assert_eq!(ch.log_determinant(), 0.);
    let b = matrix(&[], 0, 3);
    assert_eq!(lu.solve(&b).unwrap().shape(), &[0, 3]);
    assert_eq!(ch.solve(&b).unwrap().shape(), &[0, 3]);
    for (m, n) in [(0, 0), (0, 5), (7, 0)] {
        verify_qr(&[], m, n);
    }
    let q = Qr::factor(&matrix(&[], 4, 0), T).unwrap();
    assert_eq!(
        q.least_squares(&Tensor::ones(&[4], DType::F64).unwrap())
            .unwrap()
            .shape(),
        &[0]
    );
    let t = matrix(&[1., 2., 3., 4.], 2, 2).transpose(0, 1).unwrap();
    let lu = Lu::factor(&t, T).unwrap();
    close(
        &values(
            &lu.solve(&Tensor::from_f64(vec![7., 10.], &[2]).unwrap())
                .unwrap(),
        ),
        &[1., 2.],
        1e-13,
    );
    assert!(lu.solve(&Tensor::ones(&[3], DType::F64).unwrap()).is_err());
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 32) % 2049) as f64 / 1024. - 1.
    }
}
#[test]
fn random_conditioned_and_spd() {
    let mut rng = Rng(18229);
    for n in 1..15 {
        let mut a: Vec<_> = (0..n * n).map(|_| rng.next()).collect();
        for i in 0..n {
            a[i * n + i] += n as f64 + 1.;
        }
        let x: Vec<_> = (0..n * 3).map(|_| rng.next()).collect();
        let b = matrix(&mul(&a, &x, n, n, 3), n, 3);
        let lu = Lu::factor(&matrix(&a, n, n), T).unwrap();
        close(&values(&lu.solve(&b).unwrap()), &x, 1e-12);
        if n <= 6 {
            close(
                &[lu.log_determinant().value().unwrap()],
                &[det_expansion(&a, n)],
                1e-12,
            );
        }
        let mut spd = mul(&a, &trans(&a, n, n), n, n, n);
        for i in 0..n {
            spd[i * n + i] += 0.01;
        }
        let chol = Cholesky::factor(&matrix(&spd, n, n), T, T).unwrap();
        let l = values(&chol.lower().unwrap());
        close(&mul(&l, &trans(&l, n, n), n, n, n), &spd, 1e-12);
        close(
            &values(&chol.solve(&matrix(&mul(&spd, &x, n, n, 3), n, 3)).unwrap()),
            &x,
            1e-12,
        );
        for m in 1..12 {
            let a: Vec<_> = (0..m * n).map(|_| rng.next()).collect();
            verify_qr(&a, m, n);
        }
    }
}

#[test]
fn hilbert_residual_report() {
    let n = 8;
    let a: Vec<f64> = (0..n * n)
        .map(|i| 1. / ((i / n + i % n + 1) as f64))
        .collect();
    let t = matrix(&a, n, n);
    let expected: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1. } else { -1. }).collect();
    let b = mul(&a, &expected, n, n, 1);
    let bt = Tensor::from_f64(b.clone(), &[n]).unwrap();
    let lu = Lu::factor(&t, T).unwrap();
    let ch = Cholesky::factor(&t, T, T).unwrap();
    let qr = Qr::factor(&t, T).unwrap();
    let norm_inf = |x: &[f64]| x.iter().map(|v| v.abs()).fold(0., f64::max);
    let a_norm = (0..n)
        .map(|i| a[i * n..(i + 1) * n].iter().map(|x| x.abs()).sum::<f64>())
        .fold(0., f64::max);
    for (label, x) in [
        ("LU", lu.solve(&bt).unwrap()),
        ("Cholesky", ch.solve(&bt).unwrap()),
        ("QR", qr.least_squares(&bt).unwrap()),
    ] {
        let x = values(&x);
        let residual: Vec<_> = mul(&a, &x, n, n, 1)
            .iter()
            .zip(&b)
            .map(|(y, z)| y - z)
            .collect();
        let forward: Vec<_> = x.iter().zip(&expected).map(|(x, y)| x - y).collect();
        let backward = norm_inf(&residual) / (a_norm * norm_inf(&x) + norm_inf(&b));
        let error = norm_inf(&forward);
        println!("{label} Hilbert(8): normwise backward error {backward:.9e}; max forward error {error:.9e}");
        assert!(backward < 2e-15);
        assert!(error < 1e-5);
    }
}
#[test]
fn arithmetic_overflow_is_not_silent() {
    let t = matrix(&[f64::MAX, f64::MAX, -f64::MAX, f64::MAX], 2, 2);
    assert!(Lu::factor(&t, Tolerance::EXACT).is_err());
    assert!(Qr::factor(&t, Tolerance::EXACT).is_err());
    let tiny = matrix(&[f64::MIN_POSITIVE], 1, 1);
    let large = Tensor::from_f64(vec![f64::MAX], &[1]).unwrap();
    assert!(Lu::factor(&tiny, Tolerance::EXACT)
        .unwrap()
        .solve(&large)
        .is_err());
    assert!(Cholesky::factor(&tiny, Tolerance::EXACT, Tolerance::EXACT)
        .unwrap()
        .solve(&large)
        .is_err());
    assert!(triangular_solve(&tiny, &large, Triangle::Lower, false, Tolerance::EXACT).is_err());
}
