use aixr_core::{ops, DType, Tensor};

fn f64_tensor(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(values.to_vec(), shape).unwrap()
}
fn f32_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(values.to_vec(), shape).unwrap()
}
fn close(got: &Tensor, shape: &[usize], expected: &[f64], tol: f64) {
    assert_eq!(got.shape(), shape);
    let actual = got.to_vec_f64().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "index {i}: {a} is not NaN");
        } else if b.is_infinite() {
            assert_eq!(a, b, "index {i}");
        } else {
            assert!(
                (a - b).abs() <= tol + tol * b.abs(),
                "index {i}: {a} versus {b}"
            );
        }
    }
}

#[test]
fn broadcast_arithmetic_against_known_values() {
    let a = f64_tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let b = f64_tensor(&[10., 20., 30.], &[3]);
    close(
        &ops::add(&a, &b).unwrap(),
        &[2, 3],
        &[11., 22., 33., 14., 25., 36.],
        0.,
    );
    close(
        &ops::sub(&a, &b).unwrap(),
        &[2, 3],
        &[-9., -18., -27., -6., -15., -24.],
        0.,
    );
    close(
        &ops::mul(&a, &b).unwrap(),
        &[2, 3],
        &[10., 40., 90., 40., 100., 180.],
        0.,
    );
    close(
        &ops::div(&a, &b).unwrap(),
        &[2, 3],
        &[0.1, 0.1, 0.1, 0.4, 0.25, 0.2],
        1e-15,
    );
    let c = f64_tensor(&[-1., 1.], &[2, 1]);
    close(
        &ops::add(&a, &c).unwrap(),
        &[2, 3],
        &[0., 1., 2., 5., 6., 7.],
        0.,
    );
}
#[test]
fn broadcast_rank_three_and_scalar() {
    let a = f64_tensor(&[1., 2., 3., 4.], &[2, 1, 2]);
    let b = f64_tensor(&[10., 20., 30.], &[1, 3, 1]);
    let out = ops::add(&a, &b).unwrap();
    let mut expected = Vec::new();
    for chunk in [[1., 2.], [3., 4.]] {
        for x in [10., 20., 30.] {
            for y in chunk {
                expected.push(x + y);
            }
        }
    }
    close(&out, &[2, 3, 2], &expected, 0.);
    let scalar = f64_tensor(&[2.], &[]);
    close(&ops::mul(&scalar, &scalar).unwrap(), &[], &[4.], 0.);
    close(
        &ops::add(&scalar, &a).unwrap(),
        &[2, 1, 2],
        &[3., 4., 5., 6.],
        0.,
    );
}
#[test]
fn broadcast_zero_dim_and_invalid_pairs() {
    let a = f64_tensor(&[], &[2, 0, 3]);
    let b = f64_tensor(&[1., 2., 3.], &[1, 1, 3]);
    close(&ops::add(&a, &b).unwrap(), &[2, 0, 3], &[], 0.);
    assert!(ops::add(&a, &Tensor::ones(&[2, 2, 3], DType::F64).unwrap()).is_err());
    assert!(ops::add(
        &Tensor::ones(&[2, 3], DType::F64).unwrap(),
        &Tensor::ones(&[4], DType::F64).unwrap()
    )
    .is_err());
}
#[test]
fn dtype_promotion_and_native_f32_rounding() {
    let a = f32_tensor(&[16_777_216.], &[]);
    let b = f32_tensor(&[1.], &[]);
    let c = ops::add(&a, &b).unwrap();
    assert_eq!(c.dtype(), DType::F32);
    close(&c, &[], &[16_777_216.], 0.);
    let d = ops::add(&a, &f64_tensor(&[1.], &[])).unwrap();
    assert_eq!(d.dtype(), DType::F64);
    close(&d, &[], &[16_777_217.], 0.);
}
#[test]
fn noncontiguous_binary_and_unary() {
    let a = f64_tensor(&[0., 1., 2., 3., 4., 5.], &[2, 3]);
    let view = a.transpose(0, 1).unwrap();
    let b = f64_tensor(&[10., 20.], &[2]);
    close(
        &ops::add(&view, &b).unwrap(),
        &[3, 2],
        &[10., 23., 11., 24., 12., 25.],
        0.,
    );
    let slice = a.slice(1, 0, 3, 2).unwrap();
    close(
        &ops::neg(&slice).unwrap(),
        &[2, 2],
        &[0., -2., -3., -5.],
        0.,
    );
    let expanded = f64_tensor(&[7.], &[1]).broadcast_to(&[3]).unwrap();
    close(
        &ops::mul(&expanded, &f64_tensor(&[1., 2., 3.], &[3])).unwrap(),
        &[3],
        &[7., 14., 21.],
        0.,
    );
}
#[test]
fn unary_domain_values_and_stable_sigmoid() {
    let a = f64_tensor(
        &[
            f64::NEG_INFINITY,
            -1000.,
            -1.,
            -0.,
            0.,
            1.,
            1000.,
            f64::INFINITY,
            f64::NAN,
        ],
        &[9],
    );
    let s = ops::sigmoid(&a).unwrap();
    close(
        &s,
        &[9],
        &[
            0.,
            0.,
            1. / (1. + 1f64.exp()),
            0.5,
            0.5,
            1. / (1. + (-1f64).exp()),
            1.,
            1.,
            f64::NAN,
        ],
        1e-14,
    );
    let r = ops::relu(&a).unwrap().to_vec_f64().unwrap();
    assert!(!r[3].is_sign_negative());
    assert_eq!(r[0], 0.);
    assert!(r[8].is_nan());
    close(
        &ops::log(&f64_tensor(&[-1., 0., 1., f64::INFINITY], &[4])).unwrap(),
        &[4],
        &[f64::NAN, f64::NEG_INFINITY, 0., f64::INFINITY],
        0.,
    );
    close(
        &ops::sqrt(&f64_tensor(&[-1., 0., 4.], &[3])).unwrap(),
        &[3],
        &[f64::NAN, 0., 2.],
        0.,
    );
    close(
        &ops::silu(&f64_tensor(&[f64::NEG_INFINITY, 0., f64::INFINITY], &[3])).unwrap(),
        &[3],
        &[-0., 0., f64::INFINITY],
        0.,
    );
}
#[test]
fn comparison_and_clamp_semantics() {
    let a = f64_tensor(&[-2., 0., 2., f64::NAN], &[4]);
    let b = f64_tensor(&[0.], &[]);
    close(&ops::equal(&a, &b).unwrap(), &[4], &[0., 1., 0., 0.], 0.);
    close(&ops::greater(&a, &b).unwrap(), &[4], &[0., 0., 1., 0.], 0.);
    close(
        &ops::clamp(&a, -1., 1.).unwrap(),
        &[4],
        &[-1., 0., 1., f64::NAN],
        0.,
    );
    assert!(ops::clamp(&a, 2., 1.).is_err());
    assert!(ops::clamp(&a, f64::NAN, 1.).is_err());
    let neg = f64_tensor(&[-0.], &[]);
    let pos = f64_tensor(&[0.], &[]);
    assert!(!ops::maximum(&neg, &pos).unwrap().to_vec_f64().unwrap()[0].is_sign_negative());
    assert!(ops::minimum(&pos, &neg).unwrap().to_vec_f64().unwrap()[0].is_sign_negative());
}
#[test]
fn ieee_divide_by_zero() {
    let a = f64_tensor(&[1., -1., 0.], &[3]);
    let b = f64_tensor(&[0.], &[]);
    close(
        &ops::div(&a, &b).unwrap(),
        &[3],
        &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN],
        0.,
    );
}
#[test]
fn reduction_axes_and_keepdims() {
    let a = f64_tensor(&(0..24).map(|x| x as f64).collect::<Vec<_>>(), &[2, 3, 4]);
    close(
        &ops::sum(&a, &[0, 2], false).unwrap(),
        &[3],
        &[60., 92., 124.],
        0.,
    );
    close(
        &ops::mean(&a, &[2, 0], true).unwrap(),
        &[1, 3, 1],
        &[7.5, 11.5, 15.5],
        0.,
    );
    close(
        &ops::max(&a, &[1], false).unwrap(),
        &[2, 4],
        &[8., 9., 10., 11., 20., 21., 22., 23.],
        0.,
    );
    close(
        &ops::min(&a, &[1], false).unwrap(),
        &[2, 4],
        &[0., 1., 2., 3., 12., 13., 14., 15.],
        0.,
    );
    close(&ops::sum(&a, &[0, 1, 2], false).unwrap(), &[], &[276.], 0.);
    assert!(ops::sum(&a, &[2, 2], false).is_err());
    assert!(ops::max(&a, &[3], false).is_err());
}
#[test]
fn reduction_empty_and_identity() {
    let a = f64_tensor(&[], &[2, 0, 3]);
    close(&ops::sum(&a, &[1], false).unwrap(), &[2, 3], &[0.; 6], 0.);
    close(
        &ops::mean(&a, &[1], false).unwrap(),
        &[2, 3],
        &[f64::NAN; 6],
        0.,
    );
    close(
        &ops::logsumexp(&a, &[1], false).unwrap(),
        &[2, 3],
        &[f64::NEG_INFINITY; 6],
        0.,
    );
    assert!(ops::max(&a, &[1], false).is_err());
    close(&ops::max(&a, &[0], false).unwrap(), &[0, 3], &[], 0.);
    close(&ops::sum(&a, &[], false).unwrap(), &[2, 0, 3], &[], 0.);
    let s = f64_tensor(&[8.], &[]);
    close(&ops::mean(&s, &[], true).unwrap(), &[], &[8.], 0.);
}
#[test]
fn reduction_view_and_nan_semantics() {
    let a = f64_tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3])
        .transpose(0, 1)
        .unwrap();
    close(&ops::sum(&a, &[1], false).unwrap(), &[3], &[5., 7., 9.], 0.);
    let b = f64_tensor(&[1., f64::NAN, 2., 4.], &[2, 2]);
    close(
        &ops::max(&b, &[1], false).unwrap(),
        &[2],
        &[f64::NAN, 4.],
        0.,
    );
}
#[test]
fn softmax_stable_and_nonterminal_axis() {
    let a = f64_tensor(&[1000., 1001., 1002., -1000., -1001., -1002.], &[2, 3]);
    let got = ops::softmax(&a, 1).unwrap();
    let z = 1. + (-1f64).exp() + (-2f64).exp();
    let e = [
        (-2f64).exp() / z,
        (-1f64).exp() / z,
        1. / z,
        1. / z,
        (-1f64).exp() / z,
        (-2f64).exp() / z,
    ];
    close(&got, &[2, 3], &e, 1e-14);
    let view = a.transpose(0, 1).unwrap();
    let got = ops::softmax(&view, 0).unwrap().transpose(0, 1).unwrap();
    close(&got, &[2, 3], &e, 1e-14);
    close(
        &ops::sum(&got, &[1], false).unwrap(),
        &[2],
        &[1., 1.],
        1e-14,
    );
}
#[test]
fn softmax_infinite_and_empty_policy() {
    let a = f64_tensor(
        &[
            f64::INFINITY,
            2.,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            1.,
            f64::NAN,
            2.,
        ],
        &[3, 3],
    );
    close(
        &ops::softmax(&a, 1).unwrap(),
        &[3, 3],
        &[
            0.5,
            0.,
            0.5,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        0.,
    );
    close(
        &ops::log_softmax(&a, 1).unwrap(),
        &[3, 3],
        &[
            -2f64.ln(),
            f64::NEG_INFINITY,
            -2f64.ln(),
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        1e-14,
    );
    let empty = f64_tensor(&[], &[3, 0]);
    close(&ops::softmax(&empty, 1).unwrap(), &[3, 0], &[], 0.);
    assert!(ops::softmax(&a, 2).is_err());
}
#[test]
fn log_softmax_does_not_underflow_and_logsumexp() {
    let a = f64_tensor(&[1000., 0.], &[2]);
    close(
        &ops::log_softmax(&a, 0).unwrap(),
        &[2],
        &[0., -1000.],
        1e-14,
    );
    close(
        &ops::logsumexp(&a, &[0], false).unwrap(),
        &[],
        &[1000.],
        1e-14,
    );
    let b = f64_tensor(&[1200., 1201., 1202., 1203.], &[2, 2]);
    let expected = 1203. + (1. + (-1f64).exp() + (-2f64).exp() + (-3f64).exp()).ln();
    close(
        &ops::logsumexp(&b, &[0, 1], true).unwrap(),
        &[1, 1],
        &[expected],
        1e-14,
    );
    let c = f64_tensor(&[f64::NEG_INFINITY; 2], &[2]);
    close(
        &ops::logsumexp(&c, &[0], false).unwrap(),
        &[],
        &[f64::NEG_INFINITY],
        0.,
    );
}
#[test]
fn matmul_golden_and_vectors() {
    let a = f64_tensor(&[1., 2., 3., -1., 0., 2.], &[2, 3]);
    let b = f64_tensor(&[2., -1., 0., 3., -2., 1.], &[3, 2]);
    let c = ops::matmul(&a, &b).unwrap();
    close(&c, &[2, 2], &[-4., 8., -6., 3.], 0.);
    let bias = f64_tensor(&[5., -4.], &[2]);
    close(
        &ops::relu(&ops::add(&c, &bias).unwrap()).unwrap(),
        &[2, 2],
        &[1., 4., 0., 0.],
        0.,
    );
    let v = f64_tensor(&[2., 3., 4.], &[3]);
    close(&ops::matmul(&v, &b).unwrap(), &[2], &[-4., 11.], 0.);
    close(&ops::matmul(&a, &v).unwrap(), &[2], &[20., 6.], 0.);
    close(&ops::matmul(&v, &v).unwrap(), &[], &[29.], 0.);
}
#[test]
fn batched_broadcast_matmul_against_direct_oracle() {
    // A: [2,1,2,3], B: [1,3,3,2], expected [2,3,2,2].
    let av: Vec<f64> = (0..12).map(|x| (x as f64) - 3.).collect();
    let bv: Vec<f64> = (0..18).map(|x| (x as f64) - 5.).collect();
    let a = f64_tensor(&av, &[2, 1, 2, 3]);
    let b = f64_tensor(&bv, &[1, 3, 3, 2]);
    let mut expected = Vec::new();
    for x in 0..2 {
        for y in 0..3 {
            for i in 0..2 {
                for j in 0..2 {
                    let mut value = 0.;
                    for k in 0..3 {
                        value += av[x * 6 + i * 3 + k] * bv[y * 6 + k * 2 + j];
                    }
                    expected.push(value);
                }
            }
        }
    }
    close(&ops::matmul(&a, &b).unwrap(), &[2, 3, 2, 2], &expected, 0.);
}
#[test]
fn matmul_noncontig_and_zero_dimensions() {
    let a = f64_tensor(&[1., 4., 2., 5., 3., 6.], &[3, 2])
        .transpose(0, 1)
        .unwrap();
    let b = f64_tensor(&[7., 9., 11., 8., 10., 12.], &[2, 3])
        .transpose(0, 1)
        .unwrap();
    close(
        &ops::matmul(&a, &b).unwrap(),
        &[2, 2],
        &[58., 64., 139., 154.],
        0.,
    );
    let z = f64_tensor(&[], &[2, 0]);
    let q = f64_tensor(&[], &[0, 3]);
    close(&ops::matmul(&z, &q).unwrap(), &[2, 3], &[0.; 6], 0.);
    close(
        &ops::matmul(&f64_tensor(&[], &[0]), &f64_tensor(&[], &[0])).unwrap(),
        &[],
        &[0.],
        0.,
    );
    close(
        &ops::matmul(&f64_tensor(&[], &[0, 3]), &b).unwrap(),
        &[0, 2],
        &[],
        0.,
    );
    assert!(ops::matmul(&f64_tensor(&[1.], &[]), &b).is_err());
    assert!(ops::matmul(&b, &b).is_err());
}
#[test]
fn matmul_deterministic_random_small_oracle() {
    let mut state = 0xCAFE1234u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 32) % 1001) as f64 / 251. - 2.
    };
    for (m, n, k) in [(1, 1, 1), (2, 3, 4), (5, 7, 3), (13, 9, 37), (35, 34, 33)] {
        let av: Vec<f64> = (0..m * k).map(|_| next()).collect();
        let bv: Vec<f64> = (0..k * n).map(|_| next()).collect();
        let mut expected = Vec::new();
        // Independent straightforward dot-product reference, no tiled loops.
        for i in 0..m {
            for j in 0..n {
                expected.push((0..k).map(|q| av[i * k + q] * bv[q * n + j]).sum::<f64>());
            }
        }
        close(
            &ops::matmul(&f64_tensor(&av, &[m, k]), &f64_tensor(&bv, &[k, n])).unwrap(),
            &[m, n],
            &expected,
            1e-13,
        );
        let af: Vec<f32> = av.iter().map(|&x| x as f32).collect();
        let bf: Vec<f32> = bv.iter().map(|&x| x as f32).collect();
        let mut expected_f32 = Vec::new();
        for i in 0..m {
            for j in 0..n {
                expected_f32.push(
                    (0..k)
                        .map(|q| af[i * k + q] as f64 * bf[q * n + j] as f64)
                        .sum::<f64>(),
                );
            }
        }
        let actual = ops::matmul(&f32_tensor(&af, &[m, k]), &f32_tensor(&bf, &[k, n])).unwrap();
        assert_eq!(actual.dtype(), DType::F32);
        close(&actual, &[m, n], &expected_f32, 2e-5);
    }
}
#[test]
fn concat_stack_and_view() {
    let a = f64_tensor(&[1., 2., 3., 4.], &[2, 2])
        .transpose(0, 1)
        .unwrap();
    let b = f64_tensor(&[10., 20.], &[2, 1]);
    close(
        &ops::concat(&[&a, &b], 1).unwrap(),
        &[2, 3],
        &[1., 3., 10., 2., 4., 20.],
        0.,
    );
    close(
        &ops::stack(&[&a, &a], 1).unwrap(),
        &[2, 2, 2],
        &[1., 3., 1., 3., 2., 4., 2., 4.],
        0.,
    );
    assert!(ops::concat(&[&a, &b], 0).is_err());
    assert!(ops::stack(&[&a, &b], 0).is_err());
}
#[test]
fn concat_empty_and_mixed_dtypes() {
    let a = f32_tensor(&[], &[2, 0]);
    let b = f64_tensor(&[3., 4.], &[2, 1]);
    let result = ops::concat(&[&a, &b], 1).unwrap();
    assert_eq!(result.dtype(), DType::F64);
    close(&result, &[2, 1], &[3., 4.], 0.);
    close(&ops::stack(&[&a, &a], 0).unwrap(), &[2, 2, 0], &[], 0.);
    assert!(ops::concat(&[], 0).is_err());
}
#[test]
fn gather_index_select_scatter_add() {
    let a = f64_tensor(&[10., 20., 30., 40., 50., 60.], &[2, 3]);
    close(
        &ops::index_select(&a, 1, &[2, 0, 2]).unwrap(),
        &[2, 3],
        &[30., 10., 30., 60., 40., 60.],
        0.,
    );
    close(
        &ops::gather(&a, 1, &[2, 1, 0, 2], &[2, 2]).unwrap(),
        &[2, 2],
        &[30., 20., 40., 60.],
        0.,
    );
    let updates = f64_tensor(&[1., 2., 3., 4.], &[2, 2]);
    close(
        &ops::scatter_add(&a, 1, &[2, 2, 0, 0], &updates).unwrap(),
        &[2, 3],
        &[10., 20., 33., 47., 50., 60.],
        0.,
    );
    close(&a, &[2, 3], &[10., 20., 30., 40., 50., 60.], 0.);
    assert!(ops::gather(&a, 1, &[3, 0], &[2, 1]).is_err());
    assert!(ops::gather(&a, 1, &[0], &[2, 1]).is_err());
    assert!(ops::index_select(&a, 1, &[99]).is_err());
}
#[test]
fn exact_layer_norm_and_affine() {
    let a = f64_tensor(&[1., 2., 3., 4.], &[2, 2]);
    let y = ops::layer_norm(&a, 1, 1e-8, None, None).unwrap();
    let c = 0.5 / (0.25f64 + 1e-8).sqrt();
    close(&y, &[2, 2], &[-c, c, -c, c], 1e-14);
    let scale = f64_tensor(&[2., 3.], &[2]);
    let bias = f64_tensor(&[5., 6.], &[2]);
    close(
        &ops::layer_norm(&a, 1, 1e-8, Some(&scale), Some(&bias)).unwrap(),
        &[2, 2],
        &[5. - 2. * c, 6. + 3. * c, 5. - 2. * c, 6. + 3. * c],
        1e-13,
    );
    let constant = f64_tensor(&[1e12; 4], &[2, 2]);
    close(
        &ops::layer_norm(&constant, 1, 1e-5, None, None).unwrap(),
        &[2, 2],
        &[0.; 4],
        0.,
    );
}
#[test]
fn rms_norm_scaled_large_values_and_dtype() {
    let a = f64_tensor(&[3., 4.], &[2]);
    let scale = f64_tensor(&[2., 5.], &[2]);
    let denom = (12.5f64 + 1e-6).sqrt();
    close(
        &ops::rms_norm(&a, 1, 1e-6, Some(&scale)).unwrap(),
        &[2],
        &[6. / denom, 20. / denom],
        1e-14,
    );
    let large = f64_tensor(&[1e200, -1e200], &[2]);
    close(
        &ops::rms_norm(&large, 1, 1e-6, None).unwrap(),
        &[2],
        &[1., -1.],
        1e-14,
    );
    let fp = f32_tensor(&[1., 2.], &[2]);
    let output = ops::rms_norm(&fp, 1, 1e-5, Some(&scale)).unwrap();
    assert_eq!(output.dtype(), DType::F64);
    assert!(ops::layer_norm(&fp, 0, 1e-5, None, None).is_err());
    assert!(ops::rms_norm(&fp, 1, 0., None).is_err());
    assert!(ops::rms_norm(&fp, 1, 1e-5, Some(&f64_tensor(&[1.], &[1]))).is_err());
}

#[test]
fn conv2d_golden_and_group_isolation() {
    let a = f64_tensor(&[1., 2., 3., 4., 5., 6., 7., 8., 9.], &[1, 1, 3, 3]);
    let w = f64_tensor(&[1., 2., 3., 4.], &[1, 1, 2, 2]);
    let b = f64_tensor(&[1.], &[1]);
    let y = ops::conv2d(&a, &w, Some(&b), Default::default()).unwrap();
    close(&y, &[1, 1, 2, 2], &[38., 48., 68., 78.], 0.);
    let a = f64_tensor(&[1., 2., 3., 4., 10., 20., 30., 40.], &[1, 2, 2, 2]);
    let w = f64_tensor(&[2., 3.], &[2, 1, 1, 1]);
    let options = ops::Conv2dOptions {
        groups: 2,
        ..Default::default()
    };
    close(
        &ops::conv2d(&a, &w, None, options).unwrap(),
        &[1, 2, 2, 2],
        &[2., 4., 6., 8., 30., 60., 90., 120.],
        0.,
    );
    assert!(ops::conv2d(&a, &w, None, Default::default()).is_err());
}

#[test]
fn conv2d_asymmetric_pad_dilation_stride_oracle() {
    let a_data: Vec<f64> = (0..2 * 2 * 5 * 4).map(|x| (x % 11) as f64 - 5.).collect();
    let w_data: Vec<f64> = (0..4 * 2 * 3).map(|x| (x % 7) as f64 - 3.).collect();
    let a = f64_tensor(&a_data, &[2, 2, 5, 4]);
    let w = f64_tensor(&w_data, &[4, 1, 2, 3]);
    let params = ops::Conv2dOptions {
        stride: [2, 2],
        dilation: [2, 1],
        padding: [[1, 2], [2, 1]],
        groups: 2,
    };
    let y = ops::conv2d(&a, &w, None, params).unwrap();
    let mut expected = Vec::new();
    // Independent signed-coordinate 2x4x3x3 implementation.
    for b in 0..2 {
        for co in 0..4 {
            for h in 0..3 {
                for x in 0..3 {
                    let mut total = 0.;
                    for kh in 0..2 {
                        for kw in 0..3 {
                            let ih = h as isize * 2 + kh as isize * 2 - 1;
                            let iw = x as isize * 2 + kw as isize - 2;
                            if (0..5).contains(&ih) && (0..4).contains(&iw) {
                                let ai = ((b * 2 + co / 2) * 5 + ih as usize) * 4 + iw as usize;
                                let wi = (co * 2 + kh) * 3 + kw;
                                total += a_data[ai] * w_data[wi];
                            }
                        }
                    }
                    expected.push(total);
                }
            }
        }
    }
    close(&y, &[2, 4, 3, 3], &expected, 0.);
}
#[test]
fn conv2d_invalid_and_zero_output() {
    let a = Tensor::ones(&[1, 1, 1, 1], DType::F32).unwrap();
    let w = Tensor::ones(&[1, 1, 3, 3], DType::F32).unwrap();
    close(
        &ops::conv2d(&a, &w, None, Default::default()).unwrap(),
        &[1, 1, 0, 0],
        &[],
        0.,
    );
    let options = ops::Conv2dOptions {
        stride: [0, 1],
        ..Default::default()
    };
    assert!(ops::conv2d(&a, &w, None, options).is_err());
    let options = ops::Conv2dOptions {
        padding: [[usize::MAX, 1], [0, 0]],
        ..Default::default()
    };
    assert!(ops::conv2d(&a, &w, None, options).is_err());
    assert!(ops::conv2d(
        &a,
        &w,
        Some(&Tensor::ones(&[2], DType::F32).unwrap()),
        Default::default()
    )
    .is_err());
}
#[test]
fn pooling_padding_and_nan_policy() {
    let a = f64_tensor(&[1., 2., 3., 4.], &[1, 1, 2, 2]);
    let options = ops::Pool2dOptions::default();
    close(
        &ops::max_pool2d(&a, options).unwrap(),
        &[1, 1, 1, 1],
        &[4.],
        0.,
    );
    close(
        &ops::avg_pool2d(&a, options).unwrap(),
        &[1, 1, 1, 1],
        &[2.5],
        0.,
    );
    let mut options = ops::Pool2dOptions {
        stride: [1, 1],
        padding: [[1, 0], [1, 0]],
        ..Default::default()
    };
    close(
        &ops::max_pool2d(&a, options).unwrap(),
        &[1, 1, 2, 2],
        &[1., 2., 3., 4.],
        0.,
    );
    close(
        &ops::avg_pool2d(&a, options).unwrap(),
        &[1, 1, 2, 2],
        &[1., 1.5, 2., 2.5],
        0.,
    );
    options.count_include_pad = true;
    close(
        &ops::avg_pool2d(&a, options).unwrap(),
        &[1, 1, 2, 2],
        &[0.25, 0.75, 1.0, 2.5],
        0.,
    );
    let a = f64_tensor(&[1., f64::NAN, 2., 3.], &[1, 1, 2, 2]);
    close(
        &ops::max_pool2d(&a, Default::default()).unwrap(),
        &[1, 1, 1, 1],
        &[f64::NAN],
        0.,
    );
}
#[test]
fn normalization_extreme_f64_and_near_constant() {
    let a = f64_tensor(&[f64::MAX, -f64::MAX], &[2]);
    close(
        &ops::layer_norm(&a, 1, 1e-6, None, None).unwrap(),
        &[2],
        &[1., -1.],
        1e-14,
    );
    close(
        &ops::rms_norm(&a, 1, 1e-6, None).unwrap(),
        &[2],
        &[1., -1.],
        1e-14,
    );
    let b = f64_tensor(&[f64::MAX; 2], &[2]);
    close(
        &ops::layer_norm(&b, 1, f64::MIN_POSITIVE, None, None).unwrap(),
        &[2],
        &[0., 0.],
        0.,
    );
    let c = f64_tensor(&[1e12, 1e12 + 0.001], &[2]);
    let delta = (1e12 + 0.001) - 1e12;
    let expected = (delta / 2.) / ((delta * delta / 4. + 1e-6f64).sqrt());
    close(
        &ops::layer_norm(&c, 1, 1e-6, None, None).unwrap(),
        &[2],
        &[-expected, expected],
        1e-12,
    );
}

#[test]
fn attention_golden_and_causal_mask() {
    let q = f64_tensor(&[1., 0., 0., 1.], &[2, 2]);
    let k = f64_tensor(&[1., 0., 0., 1.], &[2, 2]);
    let v = f64_tensor(&[1., 2., 3., 4.], &[2, 2]);
    let e = 1f64.exp();
    let options = ops::AttentionOptions {
        scale: Some(1.),
        ..Default::default()
    };
    close(
        &ops::scaled_dot_product_attention(&q, &k, &v, options).unwrap(),
        &[2, 2],
        &[
            (e + 3.) / (e + 1.),
            (2. * e + 4.) / (e + 1.),
            (1. + 3. * e) / (e + 1.),
            (2. + 4. * e) / (e + 1.),
        ],
        1e-14,
    );
    let causal = ops::AttentionOptions {
        causal: true,
        ..options
    };
    close(
        &ops::scaled_dot_product_attention(&q, &k, &v, causal).unwrap(),
        &[2, 2],
        &[1., 2., (1. + 3. * e) / (e + 1.), (2. + 4. * e) / (e + 1.)],
        1e-14,
    );
    let mask = ops::AttentionMask {
        shape: &[2, 2],
        values: &[false, false, true, false],
    };
    let masked = ops::AttentionOptions {
        mask: Some(mask),
        ..options
    };
    close(
        &ops::scaled_dot_product_attention(&q, &k, &v, masked).unwrap(),
        &[2, 2],
        &[0., 0., 1., 2.],
        0.,
    );
}

#[test]
fn attention_independent_batched_reference() {
    // Broadcast two leading dimensions in opposite directions.
    let qv: Vec<f64> = (0..2 * 2 * 3).map(|x| (x as f64 - 4.) / 3.).collect();
    let kv: Vec<f64> = (0..2 * 3 * 3)
        .map(|x| ((x * 17 % 19) as f64 - 8.) / 5.)
        .collect();
    let vv: Vec<f64> = (0..2 * 3 * 4)
        .map(|x| ((x * 7 % 23) as f64 - 4.) / 2.)
        .collect();
    let q = f64_tensor(&qv, &[2, 1, 2, 3]);
    let k = f64_tensor(&kv, &[1, 2, 3, 3]);
    let v = f64_tensor(&vv, &[1, 2, 3, 4]);
    let mut expected = Vec::new();
    let scale = 1. / 3f64.sqrt();
    for a in 0..2 {
        for b in 0..2 {
            for qi in 0..2 {
                let mut scores = vec![];
                for ki in 0..3 {
                    scores.push(
                        (0..3)
                            .map(|d| qv[a * 6 + qi * 3 + d] * kv[b * 9 + ki * 3 + d])
                            .sum::<f64>()
                            * scale,
                    );
                }
                let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|&x| (x - largest).exp()).collect();
                let sum = weights.iter().sum::<f64>();
                for d in 0..4 {
                    expected.push(
                        (0..3)
                            .map(|ki| weights[ki] / sum * vv[b * 12 + ki * 4 + d])
                            .sum::<f64>(),
                    );
                }
            }
        }
    }
    let result = ops::scaled_dot_product_attention(&q, &k, &v, Default::default()).unwrap();
    close(&result, &[2, 2, 2, 4], &expected, 5e-14);
    // Native F32 path measured against the same independent F64 reference.
    let q = q.cast(DType::F32).unwrap();
    let k = k.cast(DType::F32).unwrap();
    let v = v.cast(DType::F32).unwrap();
    let result = ops::scaled_dot_product_attention(&q, &k, &v, Default::default()).unwrap();
    assert_eq!(result.dtype(), DType::F32);
    close(&result, &[2, 2, 2, 4], &expected, 2e-6);
}
#[test]
fn attention_extreme_logits_and_nonfinite_masks() {
    let q = f64_tensor(&[1000.], &[1, 1]);
    let k = f64_tensor(&[1., 0.], &[2, 1]);
    let v = f64_tensor(&[7., 100.], &[2, 1]);
    close(
        &ops::scaled_dot_product_attention(&q, &k, &v, Default::default()).unwrap(),
        &[1, 1],
        &[7.],
        0.,
    );
    let q = f64_tensor(&[f64::MAX], &[1, 1]);
    let k = f64_tensor(&[2., -2., 3.], &[3, 1]);
    let v = f64_tensor(&[2., 5., 8.], &[3, 1]);
    close(
        &ops::scaled_dot_product_attention(&q, &k, &v, Default::default()).unwrap(),
        &[1, 1],
        &[5.],
        0.,
    );
    let mask = ops::AttentionMask {
        shape: &[3],
        values: &[false, true, false],
    };
    close(
        &ops::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            ops::AttentionOptions {
                mask: Some(mask),
                ..Default::default()
            },
        )
        .unwrap(),
        &[1, 1],
        &[f64::NAN],
        0.,
    );
    let q = f64_tensor(&[1.], &[1, 1]);
    let k = f64_tensor(&[1., f64::NAN], &[2, 1]);
    let v = f64_tensor(&[9., f64::NAN], &[2, 1]);
    let mask = ops::AttentionMask {
        shape: &[2],
        values: &[true, false],
    };
    close(
        &ops::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            ops::AttentionOptions {
                mask: Some(mask),
                ..Default::default()
            },
        )
        .unwrap(),
        &[1, 1],
        &[9.],
        0.,
    );
    close(
        &ops::scaled_dot_product_attention(&q, &k, &v, Default::default()).unwrap(),
        &[1, 1],
        &[f64::NAN],
        0.,
    );
}
#[test]
fn attention_empty_and_shape_validation() {
    let q = f64_tensor(&[1., 2.], &[2, 1]);
    let k = f64_tensor(&[], &[0, 1]);
    let v = f64_tensor(&[], &[0, 3]);
    close(
        &ops::scaled_dot_product_attention(&q, &k, &v, Default::default()).unwrap(),
        &[2, 3],
        &[0.; 6],
        0.,
    );
    let invalid = f64_tensor(&[1., 2.], &[1, 2]);
    assert!(ops::scaled_dot_product_attention(&q, &invalid, &v, Default::default()).is_err());
    let k = f64_tensor(&[1., 2.], &[2, 1]);
    let v = f64_tensor(&[3., 4.], &[2, 1]);
    let invalid_mask = ops::AttentionMask {
        shape: &[3],
        values: &[true, true, true],
    };
    assert!(ops::scaled_dot_product_attention(
        &q,
        &k,
        &v,
        ops::AttentionOptions {
            mask: Some(invalid_mask),
            ..Default::default()
        }
    )
    .is_err());
    assert!(ops::scaled_dot_product_attention(
        &q,
        &k,
        &v,
        ops::AttentionOptions {
            scale: Some(f64::NAN),
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn register_tiled_matmul_preserves_native_rounding_and_batches() {
    // Sizes exercise vector boundaries, both register/column tails and
    // K block boundaries, with unequal magnitudes to expose reassociation.
    let mut checked = 0;
    for (m, k, n) in [
        (1, 9, 9),
        (1, 193, 257),
        (3, 17, 17),
        (4, 33, 32),
        (5, 129, 65),
        (7, 131, 129),
        (2, 257, 131),
        (9, 3, 5),
        (19, 257, 1),
        (5, 63, 3),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 % 53) as f32 - 26.0) * 0.03125 + (i % 3) as f32 * 0.00013)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 31 % 47) as f32 - 23.0) * 0.0625 - (i % 5) as f32 * 0.00027)
            .collect();
        let t = ops::matmul(
            &Tensor::from_f32(a.clone(), &[m, k]).unwrap(),
            &Tensor::from_f32(b.clone(), &[k, n]).unwrap(),
        )
        .unwrap();
        let actual = t.to_vec_f32().unwrap();
        for i in 0..m {
            for j in 0..n {
                let expected = (0..k).fold(0.0f32, |sum, p| sum + a[i * k + p] * b[p * n + j]);
                assert_eq!(
                    actual[i * n + j].to_bits(),
                    expected.to_bits(),
                    "F32 {m},{k},{n} at {i},{j}"
                );
                checked += 1;
            }
        }
        let a: Vec<f64> = a
            .iter()
            .enumerate()
            .map(|(i, &v)| f64::from(v) + (i % 3) as f64 * 1e-12)
            .collect();
        let b: Vec<f64> = b
            .iter()
            .enumerate()
            .map(|(i, &v)| f64::from(v) - (i % 5) as f64 * 1e-13)
            .collect();
        let t = ops::matmul(
            &Tensor::from_f64(a.clone(), &[m, k]).unwrap(),
            &Tensor::from_f64(b.clone(), &[k, n]).unwrap(),
        )
        .unwrap();
        let actual = t.to_vec_f64().unwrap();
        for i in 0..m {
            for j in 0..n {
                let expected = (0..k).fold(0.0f64, |sum, p| sum + a[i * k + p] * b[p * n + j]);
                assert_eq!(
                    actual[i * n + j].to_bits(),
                    expected.to_bits(),
                    "F64 {m},{k},{n} at {i},{j}"
                );
                checked += 1;
            }
        }
    }
    // Batch-invariant RHS folds without expanding weights or moving rows.
    let a: Vec<_> = (0..3 * 5 * 17).map(|i| (i % 13) as f32 - 6.).collect();
    let b: Vec<_> = (0..17 * 35).map(|i| (i % 11) as f32 - 5.).collect();
    let out = ops::matmul(
        &Tensor::from_f32(a.clone(), &[3, 5, 17]).unwrap(),
        &Tensor::from_f32(b.clone(), &[1, 17, 35]).unwrap(),
    )
    .unwrap();
    assert_eq!(out.shape(), [3, 5, 35]);
    for (i, row) in out
        .to_vec_f32()
        .unwrap()
        .as_chunks::<35>()
        .0
        .iter()
        .enumerate()
    {
        for (j, &v) in row.iter().enumerate() {
            let expected = (0..17).fold(0.0f32, |sum, p| sum + a[i * 17 + p] * b[p * 35 + j]);
            assert_eq!(v.to_bits(), expected.to_bits());
            checked += 1;
        }
    }
    println!("REGISTER_TILED_NATIVE_EXACT {checked} scalars");
}

#[test]
fn packed_panels_and_physical_strides_preserve_order() {
    // Non-multiple dimensions span multiple K/N/M cache blocks and
    // exercise both register tails and nonzero backing offsets.
    let (m, k, n) = (131, 259, 263);
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i * 7 % 97) as f32 - 48.) * 0.00231)
        .collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 103) as f32 - 51.) * 0.00379)
        .collect();
    let lhs = Tensor::from_f32(a.clone(), &[m, k]).unwrap();
    let mut backing = vec![0.; k];
    backing.extend_from_slice(&w);
    let rhs = Tensor::from_f32(backing, &[n + 1, k])
        .unwrap()
        .slice(0, 1, n + 1, 1)
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert!(!rhs.is_contiguous());
    let got = ops::matmul(&lhs, &rhs).unwrap();
    let dense = rhs.contiguous().unwrap();
    let contiguous = ops::matmul(&lhs, &dense).unwrap();
    assert_eq!(
        got.to_vec_f32()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        contiguous
            .to_vec_f32()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    let values = got.to_vec_f32().unwrap();
    for i in [0, 3, 7, 8, 127, 128, 130] {
        for j in [0, 7, 15, 16, 31, 32, 127, 128, 255, 256, 262] {
            let expected = (0..k).fold(0.0f32, |acc, p| acc + a[i * k + p] * w[j * k + p]);
            assert_eq!(values[i * n + j].to_bits(), expected.to_bits());
        }
    }
    // F64, nonzero offsets + zero-stride broadcast, both batch axes.
    let m = 9;
    let k = 137;
    let n = 17;
    let weights: Vec<f64> = (0..n * k)
        .map(|i| ((i * 17 % 61) as f64 - 30.) * 0.001337)
        .collect();
    let x: Vec<f64> = (0..2 * m * k * 2)
        .map(|i| ((i * 13 % 71) as f64 - 35.) * 0.002713)
        .collect();
    let x = Tensor::from_f64(x, &[2, 1, m, k * 2])
        .unwrap()
        .slice(3, 0, k * 2, 2)
        .unwrap();
    let w = Tensor::from_f64(weights.clone(), &[1, 1, n, k])
        .unwrap()
        .transpose(2, 3)
        .unwrap()
        .broadcast_to(&[1, 3, k, n])
        .unwrap();
    let y = ops::matmul(&x, &w).unwrap();
    assert_eq!(y.shape(), [2, 3, m, n]);
    let expected = ops::matmul(&x.contiguous().unwrap(), &w.contiguous().unwrap()).unwrap();
    assert_eq!(
        y.to_vec_f64()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        expected
            .to_vec_f64()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    // Thin strided path consumes the original transposed row.
    let x = Tensor::from_f64(vec![0.25; k], &[k]).unwrap();
    let w = Tensor::from_f64(weights.clone(), &[n, k])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let y = ops::matmul(&x, &w).unwrap().to_vec_f64().unwrap();
    for (j, &actual) in y.iter().enumerate() {
        let want = (0..k).fold(0., |v, p| v + 0.25 * weights[j * k + p]);
        assert_eq!(actual.to_bits(), want.to_bits());
    }
}
