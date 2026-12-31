use aixr_linalg::{least_squares_min_norm, PivotedQr, Svd, SvdOptions, Tensor, Tolerance};

fn tensor(x: &[f64], m: usize, n: usize) -> Tensor {
    Tensor::from_f64(x.to_vec(), &[m, n]).unwrap()
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x} vs {y} ({t})");
}
fn ortho(q: &[f64], m: usize, p: usize) {
    for i in 0..p {
        for j in 0..p {
            close(
                (0..m).map(|k| q[k * p + i] * q[k * p + j]).sum(),
                f64::from(i == j),
                3e-13,
            );
        }
    }
}
fn check(a: &[f64], m: usize, n: usize) {
    let options = SvdOptions::default();
    let f = Svd::factor(&tensor(a, m, n), options).unwrap();
    let p = m.min(n);
    let u = f.left_vectors().unwrap().to_vec_f64().unwrap();
    let vt = f.right_vectors_transposed().unwrap().to_vec_f64().unwrap();
    let s = f.singular_values();
    assert_eq!(s.len(), p);
    assert!(s.windows(2).all(|x| x[0] >= x[1]));
    assert!(s.iter().all(|&x| x >= 0. && x.is_finite()));
    ortho(&u, m, p);
    let v: Vec<_> = (0..n)
        .flat_map(|i| {
            (0..p).map({
                let vt = &vt;
                move |j| vt[j * n + i]
            })
        })
        .collect();
    ortho(&v, n, p);
    let scale = a.iter().map(|x| x.abs()).fold(0., f64::max);
    if scale != 0. {
        for i in 0..m {
            for j in 0..n {
                let estimate = (0..p)
                    .map(|k| u[i * p + k] * (s[k] / scale) * vt[k * n + j])
                    .sum();
                close(estimate, a[i * n + j] / scale, 5e-13);
            }
        }
    }
    let qr = PivotedQr::factor(&tensor(a, m, n), Tolerance::default()).unwrap();
    let q = qr.thin_q().unwrap().to_vec_f64().unwrap();
    let r = qr.r().unwrap().to_vec_f64().unwrap();
    ortho(&q, m, p);
    let mut perm = qr.permutation().to_vec();
    perm.sort_unstable();
    assert_eq!(perm, (0..n).collect::<Vec<_>>());
    if scale != 0. {
        for i in 0..m {
            for j in 0..n {
                let estimate = (0..p).map(|k| q[i * p + k] * (r[k * n + j] / scale)).sum();
                close(estimate, a[i * n + qr.permutation()[j]] / scale, 5e-13);
            }
        }
    }
    let first = qr.permutation().first().copied();
    if let Some(first) = first.filter(|_| p > 0 && scale > 0.) {
        let norm = |j: usize| (0..m).map(|i| (a[i * n + j] / scale).powi(2)).sum::<f64>();
        assert!((0..n).all(|j| norm(first) >= norm(j) - 1e-14));
    }
}
#[test]
fn many_rectangular_scaled_decompositions() {
    let mut state = 1729_u64;
    for m in 1..=8 {
        for n in 1..=8 {
            let a: Vec<_> = (0..m * n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((state >> 32) as i32) as f64 / i32::MAX as f64
                })
                .collect();
            for factor in [1., 1e-300, 1e300] {
                check(&a.iter().map(|x| x * factor).collect::<Vec<_>>(), m, n);
            }
        }
    }
}
#[test]
fn zero_repeated_exact_dependent_and_empty_cases() {
    for (a, m, n) in [
        (vec![], 0, 3),
        (vec![], 3, 0),
        (vec![], 0, 0),
        (vec![0.; 12], 4, 3),
        (vec![1., 0., 0., 1., 0., 0.], 3, 2),
        (vec![1., 2., 3., 2., 4., 6., 3., 6., 9.], 3, 3),
        (vec![1., 2., 3., 4., 2., 4., 6., 8.], 2, 4),
        (vec![1e308, 0., 0., 1e308], 2, 2),
    ] {
        check(&a, m, n);
    }
    let f = Svd::factor(
        &tensor(&[1., 2., 3., 2., 4., 6., 3., 6., 9.], 3, 3),
        SvdOptions::default(),
    )
    .unwrap();
    assert_eq!(f.rank(), 1);
    let qr = PivotedQr::factor(
        &tensor(&[1., 2., 3., 2., 4., 6., 3., 6., 9.], 3, 3),
        Tolerance::default(),
    )
    .unwrap();
    assert_eq!(qr.rank(), 1);
    assert_eq!(qr.permutation()[0], 2);
    let tied = PivotedQr::factor(
        &tensor(&[0., 1., 1., 0., 0., 0.], 2, 3),
        Tolerance::default(),
    )
    .unwrap();
    assert_eq!(tied.permutation()[0], 1);
}
#[test]
fn exact_minimum_norm_and_residual_orthogonality() {
    // x1+2*x2+3*x3=4; minimum norm is 4[1,2,3]/14.
    let a = tensor(&[1., 2., 3., 2., 4., 6.], 2, 3);
    let b = Tensor::from_f64(vec![4., 8.], &[2]).unwrap();
    let x = least_squares_min_norm(&a, &b, SvdOptions::default())
        .unwrap()
        .to_vec_f64()
        .unwrap();
    for (&x, &y) in x.iter().zip(&[4. / 14., 8. / 14., 12. / 14.]) {
        close(x, y, 1e-13);
    }
    let b = tensor(&[4., 1., 8., 0.], 2, 2);
    let solved = least_squares_min_norm(&a, &b, SvdOptions::default()).unwrap();
    assert_eq!(solved.shape(), &[3, 2]);
    let x = solved.to_vec_f64().unwrap();
    for (i, &v) in [1., 2., 3.].iter().enumerate() {
        close(x[2 * i], 4. * v / 14., 1e-13);
        close(x[2 * i + 1], v / 70., 1e-13);
    }
    let empty = least_squares_min_norm(
        &tensor(&[], 0, 3),
        &Tensor::from_f64(vec![], &[0]).unwrap(),
        SvdOptions::default(),
    )
    .unwrap();
    assert_eq!(empty.to_vec_f64().unwrap(), vec![0.; 3]);
    let empty = least_squares_min_norm(
        &tensor(&[], 3, 0),
        &Tensor::from_f64(vec![1., 2., 3.], &[3]).unwrap(),
        SvdOptions::default(),
    )
    .unwrap();
    assert_eq!(empty.shape(), &[0]);
}
#[test]
fn rank_tolerance_and_rejections() {
    let a = tensor(&[1., 0., 0., 1e-13], 2, 2);
    let o = SvdOptions {
        rank_tolerance: Tolerance {
            absolute: 1e-12,
            relative: 0.,
        },
        ..Default::default()
    };
    assert_eq!(Svd::factor(&a, o).unwrap().rank(), 1);
    assert_eq!(
        Svd::factor(
            &a,
            SvdOptions {
                rank_tolerance: Tolerance::EXACT,
                ..Default::default()
            }
        )
        .unwrap()
        .rank(),
        2
    );
    let too_few = SvdOptions {
        max_sweeps: 1,
        ..Default::default()
    };
    assert!(Svd::factor(&tensor(&[1., 2., 3., 4.], 2, 2), too_few).is_err());
    assert!(Svd::factor(&tensor(&[1e308; 4], 2, 2), SvdOptions::default()).is_err());
    assert!(Svd::factor(&tensor(&[1e308, 1e-300], 2, 1), SvdOptions::default()).is_err());
    assert!(PivotedQr::factor(&tensor(&[1e308, 1e-300], 2, 1), Tolerance::default()).is_err());
    assert!(Svd::factor(&tensor(&[f64::NAN], 1, 1), SvdOptions::default()).is_err());
    assert!(Svd::factor(
        &Tensor::from_f32(vec![1.], &[1, 1]).unwrap(),
        SvdOptions::default()
    )
    .is_err());
}
