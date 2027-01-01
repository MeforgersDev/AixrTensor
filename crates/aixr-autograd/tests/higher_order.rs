use aixr_autograd::{GraphAdLimits, Tape, Var};
use aixr_core::{DType, Tensor};

fn scalar(t: &mut Tape, x: f64) -> Var {
    t.variable(Tensor::from_f64(vec![x], &[]).unwrap()).unwrap()
}
fn v(t: &Tape, x: &Var) -> Vec<f64> {
    t.value(x).unwrap().to_vec_f64().unwrap()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
}

#[test]
fn true_compositional_derivatives_through_fifth_order() {
    let l = GraphAdLimits::default();
    for xval in [-2., -0.125, 0., 0.75, 3.] {
        let mut t = Tape::new();
        let x = scalar(&mut t, xval);
        let x2 = t.square(&x).unwrap();
        let x3 = t.mul(&x2, &x).unwrap();
        let x4 = t.mul(&x3, &x).unwrap();
        let two = t
            .constant(Tensor::full(&[], DType::F64, 2.).unwrap())
            .unwrap();
        let twice = t.mul(&two, &x3).unwrap();
        let y = t.add(&x4, &twice).unwrap();
        let mut d = y;
        let expected = [
            4. * xval * xval * xval + 6. * xval * xval,
            12. * xval * xval + 12. * xval,
            24. * xval + 12.,
            24.,
            0.,
        ];
        for e in expected {
            d = t.differentiate(&d, &x, l).unwrap();
            close(&v(&t, &d), &[e], 1e-13);
        }
    }
}

#[test]
fn dense_hessian_symmetry_and_forward_over_reverse_hvp() {
    let l = GraphAdLimits::default();
    let xs = [-0.8_f64, 0.2, 1.1, 2.0];
    let direction = [0.5, -1.2, 0.7, 0.1];
    let mut t = Tape::new();
    let x = t
        .variable(Tensor::from_f64(xs.to_vec(), &[4]).unwrap())
        .unwrap();
    let exp = t.exp(&x).unwrap();
    let sq = t.square(&x).unwrap();
    let cube = t.mul(&sq, &x).unwrap();
    let a = t.add(&exp, &cube).unwrap();
    let term = t.sum_all(&a).unwrap();
    let sum = t.sum_all(&x).unwrap();
    let sum2 = t.square(&sum).unwrap();
    let y = t.add(&term, &sum2).unwrap();
    let start = t.len();
    let h = t.hessian(&y, &x, l).unwrap();
    assert_eq!(start, t.len());
    assert_eq!(h.shape(), &[4, 4]);
    let mut expected = Vec::new();
    for (i, &value) in xs.iter().enumerate() {
        for j in 0..4 {
            expected.push(if i == j {
                2. + value.exp() + 6. * value
            } else {
                2.
            });
        }
    }
    let actual = h.to_vec_f64().unwrap();
    close(&actual, &expected, 1e-12);
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(actual[i * 4 + j], actual[j * 4 + i]);
        }
    }
    let d = t.differentiate(&y, &x, l).unwrap();
    let d0 = t.backward(&y).unwrap();
    close(
        &v(&t, &d),
        &d0.get(&x).unwrap().unwrap().to_vec_f64().unwrap(),
        1e-12,
    );
    let dir = t
        .constant(Tensor::from_f64(direction.to_vec(), &[4]).unwrap())
        .unwrap();
    let hvp = t.jvp_graph(&d, &[(x.clone(), dir)], l).unwrap();
    let want = (0..4)
        .map(|i| (0..4).map(|j| expected[i * 4 + j] * direction[j]).sum())
        .collect::<Vec<f64>>();
    close(&v(&t, &hvp), &want, 1e-12);
    let scalar_grad = |point: &[f64]| {
        let sum = point.iter().sum::<f64>();
        point
            .iter()
            .map(|a| a.exp() + 3. * a * a + 2. * sum)
            .collect::<Vec<_>>()
    };
    let eps = 1e-5;
    let plus = (0..4)
        .map(|i| xs[i] + eps * direction[i])
        .collect::<Vec<_>>();
    let minus = (0..4)
        .map(|i| xs[i] - eps * direction[i])
        .collect::<Vec<_>>();
    let fd = scalar_grad(&plus)
        .iter()
        .zip(scalar_grad(&minus))
        .map(|(a, b)| (a - b) / (2. * eps))
        .collect::<Vec<_>>();
    close(&v(&t, &hvp), &fd, 1e-9);
}

#[test]
fn real_softmax_and_logsoftmax_jacobian_and_mixed_mode_seed_grad() {
    let l = GraphAdLimits::default();
    let values = [1.2_f64, -0.5, 0.3];
    let direction = [1.1, -0.2, 0.5];
    let upstream = [-0.4, 1.0, 0.3];
    let exps = values.map(f64::exp);
    let z = exps.iter().sum::<f64>();
    let probs = exps.map(|a| a / z);
    for log in [false, true] {
        let mut t = Tape::new();
        let x = t
            .variable(Tensor::from_f64(values.to_vec(), &[3]).unwrap())
            .unwrap();
        let y = if log {
            t.log_softmax(&x, 0)
        } else {
            t.softmax(&x, 0)
        }
        .unwrap();
        let mut j = Vec::new();
        for i in 0..3 {
            for k in 0..3 {
                let delta = if i == k { 1. } else { 0. };
                j.push(if log {
                    delta - probs[k]
                } else {
                    probs[i] * (delta - probs[k])
                });
            }
        }
        close(
            &t.jacobian(&y, &x, l).unwrap().to_vec_f64().unwrap(),
            &j,
            1e-12,
        );
        let dir = t
            .constant(Tensor::from_f64(direction.to_vec(), &[3]).unwrap())
            .unwrap();
        let jvp = t.jvp_graph(&y, &[(x.clone(), dir.clone())], l).unwrap();
        let expected = (0..3)
            .map(|i| (0..3).map(|k| j[i * 3 + k] * direction[k]).sum())
            .collect::<Vec<f64>>();
        close(&v(&t, &jvp), &expected, 1e-12);
        let seed = t
            .variable(Tensor::from_f64(upstream.to_vec(), &[3]).unwrap())
            .unwrap();
        let vjp = t.vjp_graph(&y, &seed, l).unwrap();
        let gx = vjp.get(&x).unwrap().unwrap().clone();
        let expected_reverse = (0..3)
            .map(|k| (0..3).map(|i| j[i * 3 + k] * upstream[i]).sum())
            .collect::<Vec<f64>>();
        close(&v(&t, &gx), &expected_reverse, 1e-12);
        // d/d(seed) [ direction dot J^T seed ] = J direction, verifying
        // the differentiable seed dependency rather than a detached numeric VJP.
        let weighted = t.mul(&gx, &dir).unwrap();
        let total = t.sum_all(&weighted).unwrap();
        let grad_seed = t.differentiate(&total, &seed, l).unwrap();
        close(&v(&t, &grad_seed), &expected, 1e-12);
    }
}

#[test]
fn rectangular_native_matmul_hessian_and_mixed_jvp() {
    let l = GraphAdLimits::default();
    let mut t = Tape::new();
    let x = t
        .variable(Tensor::from_f64(vec![1., 2., 3., 4., 5., 6.], &[2, 3]).unwrap())
        .unwrap();
    let wdata = [1., 2., 3., -1., 2., -2.];
    let w = t
        .variable(Tensor::from_f64(wdata.to_vec(), &[3, 2]).unwrap())
        .unwrap();
    let y = t.matmul(&x, &w).unwrap();
    let j = t.jacobian(&y, &x, l).unwrap();
    assert_eq!(j.shape(), &[2, 2, 2, 3]);
    let mut exact_j = Vec::new();
    for row in 0..2 {
        for col in 0..2 {
            for xrow in 0..2 {
                for k in 0..3 {
                    exact_j.push(if row == xrow { wdata[k * 2 + col] } else { 0. });
                }
            }
        }
    }
    close(&j.to_vec_f64().unwrap(), &exact_j, 0.);
    let sq = t.square(&y).unwrap();
    let loss = t.sum_all(&sq).unwrap();
    let h = t.hessian(&loss, &x, l).unwrap();
    let mut exact = Vec::new();
    for i in 0..6 {
        for j in 0..6 {
            exact.push(if i / 3 == j / 3 {
                2. * (0..2)
                    .map(|a| wdata[(i % 3) * 2 + a] * wdata[(j % 3) * 2 + a])
                    .sum::<f64>()
            } else {
                0.
            });
        }
    }
    assert_eq!(h.shape(), &[2, 3, 2, 3]);
    close(&h.to_vec_f64().unwrap(), &exact, 0.);
    let g = t.differentiate(&loss, &x, l).unwrap();
    let direction = [1., -1., 0., 2., 1., 3.];
    let dir = t
        .constant(Tensor::from_f64(direction.to_vec(), &[2, 3]).unwrap())
        .unwrap();
    let hv = t.jvp_graph(&g, &[(x, dir)], l).unwrap();
    let expect = (0..6)
        .map(|i| (0..6).map(|j| exact[i * 6 + j] * direction[j]).sum())
        .collect::<Vec<f64>>();
    close(&v(&t, &hv), &expect, 0.);
}

#[test]
fn repeated_index_and_scatter_view_second_derivatives() {
    let l = GraphAdLimits::default();
    let mut t = Tape::new();
    let x = t
        .variable(Tensor::from_f64(vec![1., 2., 3., 4.], &[2, 2]).unwrap())
        .unwrap();
    let p = t.permute(&x, &[1, 0]).unwrap();
    let first = t.index_select(&p, 0, &[1, 1, 0]).unwrap(); // weights col0=1,col1=2
    let slice = t.slice(&first, 0, 0, 2, 1).unwrap(); // duplicate col1
    let sum = t.concat(&[first, slice], 0).unwrap(); // col0=1,col1=4
    let sq = t.square(&sum).unwrap();
    let loss = t.sum_all(&sq).unwrap();
    let h = t.hessian(&loss, &x, l).unwrap().to_vec_f64().unwrap();
    let expected = (0..16)
        .map(|i| {
            if i / 4 == i % 4 {
                if i / 4 % 2 == 0 {
                    2.
                } else {
                    8.
                }
            } else {
                0.
            }
        })
        .collect::<Vec<_>>();
    close(&h, &expected, 0.);
    let grad = t.differentiate(&loss, &x, l).unwrap();
    let dir = t
        .constant(Tensor::ones(&[2, 2], DType::F64).unwrap())
        .unwrap();
    let jvp = t.jvp_graph(&grad, &[(x, dir)], l).unwrap();
    close(&v(&t, &jvp), &[2., 8., 2., 8.], 0.);
}

#[test]
fn broadcast_reduction_gradient_second_order_and_zero_disconnect() {
    let l = GraphAdLimits::default();
    let mut t = Tape::new();
    let x = scalar(&mut t, 1.2);
    let y = t.broadcast_to(&x, &[2, 3]).unwrap();
    let z = t.logsumexp(&y, &[0, 1], false).unwrap();
    let d = t.differentiate(&z, &x, l).unwrap();
    close(&v(&t, &d), &[1.], 1e-12);
    let d2 = t.differentiate(&d, &x, l).unwrap();
    close(&v(&t, &d2), &[0.], 1e-12);
    let c = scalar(&mut t, 42.);
    let zero = t.differentiate(&z, &c, l).unwrap();
    close(&v(&t, &zero), &[0.], 0.);
    let x2 = t.square(&x).unwrap();
    let zero_h = t.hessian(&x2, &c, l).unwrap();
    close(&zero_h.to_vec_f64().unwrap(), &[0.], 0.);
}

#[test]
fn transaction_limits_foreign_handles_and_normalization_budget() {
    let l = GraphAdLimits::default();
    let mut t = Tape::new();
    let x = scalar(&mut t, 1.2);
    let square = t.square(&x).unwrap();
    let before = t.len();
    for limits in [
        GraphAdLimits {
            max_new_nodes: 0,
            ..l
        },
        GraphAdLimits {
            max_new_elements: 1,
            ..l
        },
        GraphAdLimits {
            max_source_nodes: 1,
            ..l
        },
    ] {
        assert!(t.differentiate(&square, &x, limits).is_err());
        assert_eq!(t.len(), before);
    }
    let mut foreign = Tape::new();
    let other = scalar(&mut foreign, 2.);
    assert!(t.differentiate(&square, &other, l).is_err());
    assert_eq!(t.len(), before);
    let xs = t
        .variable(Tensor::from_f64(vec![1., 2.], &[2]).unwrap())
        .unwrap();
    let norm = t.rms_norm(&xs, 1, 1e-5, None).unwrap();
    let y = t.sum_all(&norm).unwrap();
    let before = t.len();
    assert!(t
        .backward_graph(
            &y,
            GraphAdLimits {
                max_new_nodes: 1,
                ..l
            }
        )
        .is_err());
    assert_eq!(t.len(), before);
    assert!(t.backward(&y).is_ok()); // existing optimized first order still available
    let d = t.differentiate(&square, &x, l).unwrap();
    close(&v(&t, &d), &[2.4], 1e-12);
}

#[test]
fn disconnected_normalization_branch_does_not_poison_forward_mode() {
    let l = GraphAdLimits::default();
    let mut t = Tape::new();
    let x = t
        .variable(Tensor::from_f64(vec![1., 2.], &[2]).unwrap())
        .unwrap();
    let _unrelated = t.rms_norm(&x, 1, 1e-5, None).unwrap();
    let y = t.square(&x).unwrap();
    let d = t.constant(Tensor::ones(&[2], DType::F64).unwrap()).unwrap();
    let j = t.jvp_graph(&y, &[(x, d)], l).unwrap();
    close(&v(&t, &j), &[2., 4.], 0.);
}

#[test]
fn randomized_broadcast_division_and_silu_hvp_against_central_difference() {
    let l = GraphAdLimits::default();
    // Deterministic small, asymmetric native fixtures. No randomness
    // dependency and no finite differencing inside the differentiation API.
    for case in 1..=32 {
        let xs = (0..6)
            .map(|i| f64::from((case * 17 + i * 11) % 29 - 14) / 9.)
            .collect::<Vec<_>>();
        let bs = (0..3)
            .map(|i| 1.5 + f64::from((case * 7 + i * 3) % 17) / 11.)
            .collect::<Vec<_>>();
        let direction = (0..6)
            .map(|i| f64::from((case * 3 + i * 13) % 19 - 9) / 7.)
            .collect::<Vec<_>>();
        let mut t = Tape::new();
        let x = t
            .variable(Tensor::from_f64(xs.clone(), &[2, 3]).unwrap())
            .unwrap();
        let b = t
            .variable(Tensor::from_f64(bs.clone(), &[3]).unwrap())
            .unwrap();
        let q = t.div(&x, &b).unwrap();
        let y = t.silu(&q).unwrap();
        let square = t.square(&y).unwrap();
        let loss = t.mean_all(&square).unwrap();
        let grad = t.differentiate(&loss, &x, l).unwrap();
        let dir = t
            .constant(Tensor::from_f64(direction.clone(), &[2, 3]).unwrap())
            .unwrap();
        let hv = t.jvp_graph(&grad, &[(x, dir)], l).unwrap();
        let exact_grad = |point: &[f64]| {
            point
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let b = bs[i % 3];
                    let q = x / b;
                    let s = 1. / (1. + (-q).exp());
                    let silu = q * s;
                    2. * silu * (s + q * s * (1. - s)) / (6. * b)
                })
                .collect::<Vec<_>>()
        };
        close(&v(&t, &grad), &exact_grad(&xs), 1e-12);
        let epsilon = 1e-5;
        let plus = xs
            .iter()
            .zip(&direction)
            .map(|(x, d)| x + epsilon * d)
            .collect::<Vec<_>>();
        let minus = xs
            .iter()
            .zip(&direction)
            .map(|(x, d)| x - epsilon * d)
            .collect::<Vec<_>>();
        let fd = exact_grad(&plus)
            .iter()
            .zip(exact_grad(&minus))
            .map(|(a, b)| (a - b) / (2. * epsilon))
            .collect::<Vec<_>>();
        close(&v(&t, &hv), &fd, 1e-9);
    }
}

fn affine_norm_loss(
    x: &[f64],
    s: &[f64],
    b: &[f64],
    width: usize,
    eps: f64,
    centered: bool,
) -> f64 {
    let mut loss = 0.;
    for (row, lane) in x.chunks_exact(width).enumerate() {
        let mean = if centered {
            lane.iter().sum::<f64>() / width as f64
        } else {
            0.
        };
        let var = lane.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / width as f64;
        let d = (var + eps).sqrt();
        for (i, &value) in lane.iter().enumerate() {
            let y = (value - mean) / d * s[i] + b[i];
            let w = ((row * width + i) % 5 + 1) as f64 / 5.;
            loss += w * (y * y + 0.3 * y);
        }
    }
    loss
}

fn affine_norm_case(x: &[f64], s: &[f64], b: &[f64], centered: bool) -> (Tape, Var, Var, Var, Var) {
    let mut t = Tape::new();
    let shape = &[2, 2, 2];
    let xv = t
        .variable(Tensor::from_f64(x.to_vec(), shape).unwrap())
        .unwrap();
    let sv = t
        .variable(Tensor::from_f64(s.to_vec(), &[2, 2]).unwrap())
        .unwrap();
    let bv = t
        .variable(Tensor::from_f64(b.to_vec(), &[2, 2]).unwrap())
        .unwrap();
    let y = if centered {
        t.layer_norm(&xv, 2, 0.17, Some(&sv), Some(&bv)).unwrap()
    } else {
        let norm = t.rms_norm(&xv, 2, 0.17, Some(&sv)).unwrap();
        t.add(&norm, &bv).unwrap()
    };
    let yy = t.square(&y).unwrap();
    let c = t
        .constant(Tensor::full(&[], DType::F64, 0.3).unwrap())
        .unwrap();
    let cy = t.mul(&c, &y).unwrap();
    let terms = t.add(&yy, &cy).unwrap();
    let weights = t
        .constant(
            Tensor::from_f64(
                (0..x.len()).map(|i| (i % 5 + 1) as f64 / 5.).collect(),
                shape,
            )
            .unwrap(),
        )
        .unwrap();
    let weighted = t.mul(&weights, &terms).unwrap();
    let loss = t.sum_all(&weighted).unwrap();
    (t, xv, sv, bv, loss)
}

#[test]
fn normalization_affine_multi_axis_vjp_jvp_cross_hessian() {
    let limits = GraphAdLimits::default();
    let eps = 1e-5;
    let mut components = 0;
    for centered in [false, true] {
        for case in 0..8 {
            let x = (0..8)
                .map(|i| ((i * 7 + case * 11) % 23) as f64 / 7. - 1.5)
                .collect::<Vec<_>>();
            let s = vec![0., 0.5, -1.3, 2.];
            let b = vec![0.4, -0.5, 0.2, 0.1];
            let direction = (0..16)
                .map(|i| ((i * 3 + case) % 13) as f64 / 7. - 0.8)
                .collect::<Vec<_>>();
            let (mut t, xv, sv, bv, loss) = affine_norm_case(&x, &s, &b, centered);
            close(
                &v(&t, &loss),
                &[affine_norm_loss(&x, &s, &b, 4, 0.17, centered)],
                1e-13,
            );
            let native = t.backward(&loss).unwrap();
            let ad = t.backward_graph(&loss, limits).unwrap();
            let grads = [
                ad.get(&xv).unwrap().unwrap().clone(),
                ad.get(&sv).unwrap().unwrap().clone(),
                ad.get(&bv).unwrap().unwrap().clone(),
            ];
            for (g, wrt) in grads.iter().zip([&xv, &sv, &bv]) {
                close(
                    &v(&t, g),
                    &native.get(wrt).unwrap().unwrap().to_vec_f64().unwrap(),
                    1e-11,
                );
            }
            let dirs = [
                t.constant(Tensor::from_f64(direction[..8].to_vec(), &[2, 2, 2]).unwrap())
                    .unwrap(),
                t.constant(Tensor::from_f64(direction[8..12].to_vec(), &[2, 2]).unwrap())
                    .unwrap(),
                t.constant(Tensor::from_f64(direction[12..].to_vec(), &[2, 2]).unwrap())
                    .unwrap(),
            ];
            let seed = [
                (xv.clone(), dirs[0].clone()),
                (sv.clone(), dirs[1].clone()),
                (bv.clone(), dirs[2].clone()),
            ];
            let jvp = t.jvp_graph(&loss, &seed, limits).unwrap();
            let expected_j = grads
                .iter()
                .flat_map(|g| v(&t, g))
                .zip(&direction)
                .map(|(g, d)| g * d)
                .sum::<f64>();
            close(&v(&t, &jvp), &[expected_j], 1e-11);
            let packed = x.iter().chain(&s).chain(&b).copied().collect::<Vec<_>>();
            let loss_at =
                |p: &[f64]| affine_norm_loss(&p[..8], &p[8..12], &p[12..], 4, 0.17, centered);
            // Independent scalar finite-difference gradient, then directional
            // difference of that oracle. No Tape calls in the oracle.
            let oracle_gradient = |p: &[f64]| {
                (0..16)
                    .map(|i| {
                        let mut a = p.to_vec();
                        let mut b = a.clone();
                        a[i] += eps;
                        b[i] -= eps;
                        (loss_at(&a) - loss_at(&b)) / (2. * eps)
                    })
                    .collect::<Vec<_>>()
            };
            let outer = 2e-4;
            let plus = packed
                .iter()
                .zip(&direction)
                .map(|(p, d)| p + outer * d)
                .collect::<Vec<_>>();
            let minus = packed
                .iter()
                .zip(&direction)
                .map(|(p, d)| p - outer * d)
                .collect::<Vec<_>>();
            let want = oracle_gradient(&plus)
                .iter()
                .zip(oracle_gradient(&minus))
                .map(|(a, b)| (a - b) / (2. * outer))
                .collect::<Vec<_>>();
            let mut actual = vec![];
            for g in &grads {
                let hv = t.jvp_graph(g, &seed, limits).unwrap();
                actual.extend(v(&t, &hv));
            }
            close(&actual, &want, 2e-5);
            components += actual.len();
        }
    }
    assert_eq!(components, 256);
    println!("affine normalization: {components} mixed input/gain/bias HVP components");
}

#[test]
fn scalar_rms_third_derivative_and_large_constant_layer() {
    let l = GraphAdLimits::default();
    // f(x)=x/(x²+e)^1/2. Scalar RMS is nonlinear even with width one.
    for p in [-1.5_f64, 0.0, 0.4, 2.0] {
        let mut t = Tape::new();
        let x = scalar(&mut t, p);
        let e = 0.7;
        let z = t.reshape(&x, &[1]).unwrap();
        let norm = t.rms_norm(&z, 1, e, None).unwrap();
        let y = t.sum_all(&norm).unwrap();
        let q = p * p + e;
        let d1 = t.differentiate(&y, &x, l).unwrap();
        let d2 = t.differentiate(&d1, &x, l).unwrap();
        let d3 = t.differentiate(&d2, &x, l).unwrap();
        close(&v(&t, &d1), &[e / q.powf(1.5)], 1e-11);
        close(&v(&t, &d2), &[-3. * e * p / q.powf(2.5)], 1e-11);
        close(
            &v(&t, &d3),
            &[-3. * e / q.powf(2.5) + 15. * e * p * p / q.powf(3.5)],
            1e-10,
        );
    }
    let mut t = Tape::new();
    let x = t
        .variable(Tensor::from_f64(vec![1e308; 3], &[3]).unwrap())
        .unwrap();
    let norm = t.layer_norm(&x, 1, 0.25, None, None).unwrap();
    let direction = t
        .constant(Tensor::from_f64(vec![1., -1., 3.], &[3]).unwrap())
        .unwrap();
    let j = t.jvp_graph(&norm, &[(x, direction)], l).unwrap();
    close(&v(&t, &j), &[0., -4., 4.], 1e-11);
}
