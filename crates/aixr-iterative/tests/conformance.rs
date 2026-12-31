use aixr_iterative::*;
use aixr_sparse::Csr;
fn m(a: &[f64], n: usize) -> Tensor {
    Tensor::from_f64(a.to_vec(), &[n, n]).unwrap()
}
fn v(a: &[f64]) -> Tensor {
    Tensor::from_f64(a.to_vec(), &[a.len()]).unwrap()
}
fn read(t: &Tensor) -> Vec<f64> {
    t.to_vec_f64().unwrap()
}
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol * (1. + y.abs()), "{x} != {y}");
}
fn verify(a: &[f64], n: usize, r: &EigenResult) {
    let ev = read(&r.eigenvalues);
    let q = read(&r.eigenvectors);
    assert!(ev.windows(2).all(|x| x[0] <= x[1]));
    let scale = a
        .iter()
        .map(|x| x.abs())
        .fold(0., f64::max)
        .max(f64::MIN_POSITIVE);
    for i in 0..n {
        for j in 0..n {
            let dot = (0..n).map(|k| q[k * n + i] * q[k * n + j]).sum::<f64>();
            near(dot, if i == j { 1. } else { 0. }, 2e-12);
            let product = (0..n)
                .map(|k| a[i * n + k] / scale * q[k * n + j])
                .sum::<f64>();
            near(product, ev[j] / scale * q[i * n + j], 2e-12);
        }
    }
}
#[test]
fn eigen_analytical() {
    let a = [2., 1., 1., 2.];
    let r = symmetric_eigen(&m(&a, 2), EigenConfig::default()).unwrap();
    verify(&a, 2, &r);
    let ev = read(&r.eigenvalues);
    near(ev[0], 1., 1e-14);
    near(ev[1], 3., 1e-14);
    let a = [7., 0., 0., 0., -2., 0., 0., 0., 7.];
    let r = symmetric_eigen(&m(&a, 3), EigenConfig::default()).unwrap();
    assert_eq!(read(&r.eigenvalues), [-2., 7., 7.]);
    verify(&a, 3, &r);
}
#[test]
fn eigen_zero_and_scale() {
    for a in [
        vec![],
        vec![0.],
        vec![0.; 25],
        vec![2e300, 1e300, 1e300, 2e300],
        vec![2e-300, 1e-300, 1e-300, 2e-300],
    ] {
        let n = (a.len() as f64).sqrt() as usize;
        let r = symmetric_eigen(&m(&a, n), EigenConfig::default()).unwrap();
        verify(&a, n, &r);
    }
    assert!(symmetric_eigen(
        &m(&[f64::MAX, f64::MAX, f64::MAX, f64::MAX], 2),
        EigenConfig::default()
    )
    .is_err());
}
#[test]
fn eigen_errors() {
    assert!(symmetric_eigen(&m(&[1., 2., 0., 1.], 2), EigenConfig::default()).is_err());
    assert!(symmetric_eigen(&m(&[f64::NAN], 1), EigenConfig::default()).is_err());
    assert!(symmetric_eigen(
        &m(&[2., 1., 1., 2.], 2),
        EigenConfig {
            max_sweeps: 0,
            ..Default::default()
        }
    )
    .is_err());
    assert!(symmetric_eigen(
        &m(&[1.], 1),
        EigenConfig {
            relative_tolerance: f64::NAN,
            ..Default::default()
        }
    )
    .is_err());
}
struct Rng(u64);
impl Rng {
    fn get(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 32) % 2049) as f64 / 1024. - 1.
    }
}
#[test]
fn eigen_random_known_spectrum() {
    let mut rng = Rng(9182);
    for n in 1..23 {
        let expected: Vec<_> = (0..n).map(|i| (i as f64 - n as f64 / 2.) / 3.).collect();
        let mut a = vec![0.; n * n];
        for i in 0..n {
            a[i * n + i] = expected[i];
        }
        // Similarity by independent known-length plane rotations.
        for _ in 0..3 {
            for p in 0..n {
                for q in p + 1..n {
                    let theta = rng.get();
                    let (c, s) = (theta.cos(), theta.sin());
                    for k in 0..n {
                        let (x, y) = (a[p * n + k], a[q * n + k]);
                        a[p * n + k] = c * x - s * y;
                        a[q * n + k] = s * x + c * y;
                    }
                    for k in 0..n {
                        let (x, y) = (a[k * n + p], a[k * n + q]);
                        a[k * n + p] = c * x - s * y;
                        a[k * n + q] = s * x + c * y;
                    }
                }
            }
        }
        let r = symmetric_eigen(&m(&a, n), EigenConfig::default()).unwrap();
        verify(&a, n, &r);
        for (x, y) in read(&r.eigenvalues).into_iter().zip(expected) {
            near(x, y, 2e-12);
        }
    }
}
#[test]
fn cg_dense_sparse_poisson() {
    for n in [1, 3, 19, 67] {
        let mut a = vec![0.; n * n];
        for i in 0..n {
            a[i * n + i] = 2.;
            if i + 1 < n {
                a[i * n + i + 1] = -1.;
                a[(i + 1) * n + i] = -1.;
            }
        }
        let x: Vec<_> = (0..n).map(|i| ((i * 13) % 17) as f64 - 8.).collect();
        let b: Vec<_> = (0..n)
            .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
            .collect();
        let a = m(&a, n);
        let csr = Csr::from_dense(&a).unwrap();
        for op in [&a as &dyn LinearOperator, &csr] {
            let r = conjugate_gradient(op, &v(&b), None, CgConfig::default()).unwrap();
            assert_eq!(r.status, CgStatus::Converged);
            for (y, x) in read(&r.solution).into_iter().zip(&x) {
                near(y, *x, 1e-8);
            }
        }
    }
}
#[test]
fn cg_preconditioned_diagonal() {
    let a = m(&[1e-6, 0., 0., 0., 1., 0., 0., 0., 1e6], 3);
    let b = v(&[1e-6, 2., 3e6]);
    let r = conjugate_gradient(
        &a,
        &b,
        None,
        CgConfig {
            preconditioner: Preconditioner::Jacobi,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r.iterations, 1);
    assert_eq!(r.status, CgStatus::Converged);
    for (x, y) in read(&r.solution).into_iter().zip([1., 2., 3.]) {
        near(x, y, 1e-14);
    }
}
#[test]
fn cg_status_and_validation() {
    let a = m(&[2., 0., 0., 3.], 2);
    let b = v(&[1., 1.]);
    let r = conjugate_gradient(
        &a,
        &b,
        None,
        CgConfig {
            max_iterations: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r.status, CgStatus::IterationLimit);
    near(r.residual_norm, 2_f64.sqrt(), 1e-14);
    let r = conjugate_gradient(&m(&[-1.], 1), &v(&[1.]), None, CgConfig::default()).unwrap();
    assert_eq!(r.status, CgStatus::NonPositiveCurvature);
    assert!(conjugate_gradient(
        &m(&[-1.], 1),
        &v(&[1.]),
        None,
        CgConfig {
            preconditioner: Preconditioner::Jacobi,
            ..Default::default()
        }
    )
    .is_err());
    let r = conjugate_gradient(&m(&[], 0), &v(&[]), None, CgConfig::default()).unwrap();
    assert_eq!(r.status, CgStatus::Converged);
    let r = conjugate_gradient(&a, &b, Some(&v(&[0.5, 1. / 3.])), CgConfig::default()).unwrap();
    assert_eq!(r.iterations, 0);
    assert!(conjugate_gradient(&a, &v(&[f64::INFINITY, 0.]), None, CgConfig::default()).is_err());
}
struct Bad;
impl LinearOperator for Bad {
    fn dimension(&self) -> Result<usize> {
        Ok(1)
    }
    fn apply(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        Ok(())
    }
    fn diagonal(&self) -> Result<Vec<f64>> {
        Ok(vec![1.])
    }
}
#[test]
fn cg_bad_operator() {
    assert!(conjugate_gradient(&Bad, &v(&[1.]), None, CgConfig::default()).is_err());
}
#[test]
fn cg_random_spd() {
    let mut rng = Rng(55129);
    for n in 1..19 {
        let b: Vec<_> = (0..n * n).map(|_| rng.get()).collect();
        let a: Vec<_> = (0..n * n)
            .map(|i| {
                let (r, c) = (i / n, i % n);
                (0..n).map(|k| b[k * n + r] * b[k * n + c]).sum::<f64>()
                    + if r == c { 1. } else { 0. }
            })
            .collect();
        let x: Vec<_> = (0..n).map(|_| rng.get()).collect();
        let b: Vec<_> = (0..n)
            .map(|r| (0..n).map(|c| a[r * n + c] * x[c]).sum())
            .collect();
        let r = conjugate_gradient(
            &m(&a, n),
            &v(&b),
            None,
            CgConfig {
                preconditioner: Preconditioner::Jacobi,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r.status, CgStatus::Converged);
        for (x, y) in read(&r.solution).into_iter().zip(x) {
            near(x, y, 1e-8);
        }
    }
}
