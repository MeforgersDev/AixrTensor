use aixr_core::{ops, DType, Tensor};
use aixr_cpu_opt::{
    matmul, matmul_with_report, Activation, CpuCapabilities, CpuError, Epilogue, GemmConfig,
    KernelPolicy, ResolvedKernel,
};

fn tf64(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(values.to_vec(), shape).unwrap()
}
fn tf32(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(values.to_vec(), shape).unwrap()
}
fn close(got: &Tensor, shape: &[usize], expected: &[f64], tol: f64) {
    assert_eq!(got.shape(), shape);
    let values = got.to_vec_f64().unwrap();
    assert_eq!(values.len(), expected.len());
    for (i, (&x, &y)) in values.iter().zip(expected).enumerate() {
        if y.is_nan() {
            assert!(x.is_nan(), "at {i} expected NaN got {x}");
        } else if y.is_infinite() {
            assert_eq!(x, y, "at {i}");
        } else {
            assert!(
                (x - y).abs() <= tol + tol * y.abs(),
                "at {i}: {x} versus {y}"
            );
        }
    }
}
fn strict_config() -> GemmConfig {
    GemmConfig {
        block_m: 7,
        block_n: 19,
        block_k: 5,
        threads: 3,
        kernel: KernelPolicy::Scalar,
    }
}
fn same_bits(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    let xs = a.to_vec_f64().unwrap();
    let ys = b.to_vec_f64().unwrap();
    assert_eq!(xs.len(), ys.len());
    for (i, (&x, &y)) in xs.iter().zip(&ys).enumerate() {
        if y.is_nan() {
            assert!(x.is_nan(), "index {i}");
        } else {
            assert_eq!(x.to_bits(), y.to_bits(), "index {i}: {x} != {y}");
        }
    }
}
fn oracle(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut wanted = Vec::new();
    for row in 0..m {
        for col in 0..n {
            wanted.push((0..k).map(|p| a[row * k + p] * b[p * n + col]).sum::<f64>());
        }
    }
    wanted
}
fn generated(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 32) % 6553) as f64 / 3271. - 1.
        })
        .collect()
}
#[test]
fn golden_rectangular_and_vector_forms() {
    let a = tf64(&[1., 2., 3., -1., 0., 2.], &[2, 3]);
    let b = tf64(&[2., -1., 0., 3., -2., 1.], &[3, 2]);
    close(
        &matmul(&a, &b, strict_config()).unwrap(),
        &[2, 2],
        &[-4., 8., -6., 3.],
        0.,
    );
    let v = tf64(&[2., 3., 4.], &[3]);
    close(
        &matmul(&v, &b, strict_config()).unwrap(),
        &[2],
        &[-4., 11.],
        0.,
    );
    close(
        &matmul(&a, &v, strict_config()).unwrap(),
        &[2],
        &[20., 6.],
        0.,
    );
    close(&matmul(&v, &v, strict_config()).unwrap(), &[], &[29.], 0.);
}
#[test]
fn portable_f64_against_independent_oracle_and_core() {
    for (m, n, k) in [
        (1, 1, 1),
        (5, 7, 3),
        (17, 23, 11),
        (35, 65, 33),
        (65, 9, 71),
    ] {
        let av = generated(m * k, 17);
        let bv = generated(k * n, 23);
        let a = tf64(&av, &[m, k]);
        let b = tf64(&bv, &[k, n]);
        let result = matmul(&a, &b, strict_config()).unwrap();
        close(&result, &[m, n], &oracle(&av, &bv, m, n, k), 1e-13);
        same_bits(&result, &ops::matmul(&a, &b).unwrap());
    }
}
#[test]
fn native_f32_against_f64_oracle_and_core() {
    for (m, n, k) in [(1, 9, 3), (9, 5, 17), (31, 39, 19), (33, 37, 65)] {
        let av: Vec<f32> = generated(m * k, 43).into_iter().map(|x| x as f32).collect();
        let bv: Vec<f32> = generated(k * n, 47).into_iter().map(|x| x as f32).collect();
        let a = tf32(&av, &[m, k]);
        let b = tf32(&bv, &[k, n]);
        let result = matmul(&a, &b, strict_config()).unwrap();
        assert_eq!(result.dtype(), DType::F32);
        let af: Vec<f64> = av.iter().copied().map(f64::from).collect();
        let bf: Vec<f64> = bv.iter().copied().map(f64::from).collect();
        close(&result, &[m, n], &oracle(&af, &bf, m, n, k), 2e-5);
        same_bits(&result, &ops::matmul(&a, &b).unwrap());
    }
}
#[test]
fn avx2_native_parity_across_odd_tiles_and_workers() {
    let caps = CpuCapabilities::detect();
    if !caps.avx2 {
        let a = Tensor::ones(&[1, 1], DType::F32).unwrap();
        assert!(matches!(
            matmul(
                &a,
                &a,
                GemmConfig {
                    kernel: KernelPolicy::Avx2,
                    ..Default::default()
                }
            ),
            Err(CpuError::UnsupportedKernel(_))
        ));
        return;
    }
    for dtype in [DType::F32, DType::F64] {
        for (m, n, k) in [
            (1, 9, 13),
            (3, 17, 7),
            (5, 33, 19),
            (7, 35, 41),
            (37, 61, 23),
        ] {
            let a = tf64(&generated(m * k, 97), &[m, k]).cast(dtype).unwrap();
            let b = tf64(&generated(k * n, 109), &[k, n]).cast(dtype).unwrap();
            let baseline = ops::matmul(&a, &b).unwrap();
            for threads in [1, 2, 7] {
                for (bm, bn, bk) in [(1, 8, 1), (3, 19, 5), (9, 35, 17)] {
                    let cfg = GemmConfig {
                        block_m: bm,
                        block_n: bn,
                        block_k: bk,
                        threads,
                        kernel: KernelPolicy::Avx2,
                    };
                    let got = matmul_with_report(&a, &b, cfg, Default::default()).unwrap();
                    assert_eq!(got.report.selected_kernel, ResolvedKernel::Avx2);
                    assert!(got.report.simd_used);
                    assert!(got.report.worker_partitions <= threads.min(m));
                    same_bits(&got.tensor, &baseline);
                }
            }
        }
    }
}
#[test]
fn fma_opt_in_matches_scalar_fused_oracle() {
    let caps = CpuCapabilities::detect();
    if !(caps.avx2 && caps.fma) {
        let a = Tensor::ones(&[1, 1], DType::F64).unwrap();
        assert!(matches!(
            matmul(
                &a,
                &a,
                GemmConfig {
                    kernel: KernelPolicy::Avx2Fma,
                    ..Default::default()
                }
            ),
            Err(CpuError::UnsupportedKernel(_))
        ));
        return;
    }
    let (m, n, k) = (7, 21, 19);
    let av = generated(m * k, 71);
    let bv = generated(k * n, 79);
    let a = tf64(&av, &[m, k]);
    let b = tf64(&bv, &[k, n]);
    let cfg = GemmConfig {
        kernel: KernelPolicy::Avx2Fma,
        block_m: 5,
        block_n: 13,
        block_k: 7,
        threads: 2,
    };
    let mut expected = Vec::new();
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0f64;
            for p in 0..k {
                sum = av[i * k + p].mul_add(bv[p * n + j], sum);
            }
            expected.push(sum);
        }
    }
    let result = matmul_with_report(&a, &b, cfg, Default::default()).unwrap();
    assert_eq!(result.report.selected_kernel, ResolvedKernel::Avx2Fma);
    assert!(result.report.simd_used);
    same_bits(&result.tensor, &tf64(&expected, &[m, n]));
    let av: Vec<f32> = av.iter().map(|&x| x as f32).collect();
    let bv: Vec<f32> = bv.iter().map(|&x| x as f32).collect();
    let mut expected = Vec::new();
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0f32;
            for p in 0..k {
                sum = av[i * k + p].mul_add(bv[p * n + j], sum);
            }
            expected.push(sum);
        }
    }
    let result = matmul(&tf32(&av, &[m, k]), &tf32(&bv, &[k, n]), cfg).unwrap();
    same_bits(&result, &tf32(&expected, &[m, n]));
    let af: Vec<f64> = av.iter().copied().map(f64::from).collect();
    let bf: Vec<f64> = bv.iter().copied().map(f64::from).collect();
    close(&result, &[m, n], &oracle(&af, &bf, m, n, k), 2e-5);
}
#[test]
fn fma_rounding_is_intentionally_distinct() {
    let caps = CpuCapabilities::detect();
    if !(caps.avx2 && caps.fma) {
        return;
    }
    // -(1+2^-12)^2 rounded to F32, then fused multiply-add exposes
    // rounding residue that strict multiplication loses.
    let x = 1.000_244_1f32;
    let rounded = x * x;
    let a = tf32(&[-rounded, x], &[1, 2]);
    let b = tf32(&[1., x], &[2, 1]);
    let cfg = GemmConfig {
        kernel: KernelPolicy::Scalar,
        ..Default::default()
    };
    close(&matmul(&a, &b, cfg).unwrap(), &[1, 1], &[0.], 0.);
    let fused = matmul(
        &a,
        &b,
        GemmConfig {
            kernel: KernelPolicy::Avx2Fma,
            ..cfg
        },
    )
    .unwrap();
    let expected = x.mul_add(x, -rounded);
    assert_ne!(expected, 0.);
    close(&fused, &[1, 1], &[f64::from(expected)], 0.);
    let mut matrix = vec![1.; 9];
    matrix.extend_from_slice(&[x; 9]);
    let b = tf32(&matrix, &[2, 9]);
    let result = matmul_with_report(
        &a,
        &b,
        GemmConfig {
            kernel: KernelPolicy::Avx2Fma,
            ..cfg
        },
        Default::default(),
    )
    .unwrap();
    assert!(result.report.simd_used);
    close(&result.tensor, &[1, 9], &[f64::from(expected); 9], 0.);
}
#[test]
fn batch_broadcast_partitions_cross_matrix_boundaries() {
    let av = generated(2 * 5 * 7, 201);
    let bv = generated(3 * 7 * 11, 203);
    let a = tf64(&av, &[2, 1, 5, 7]);
    let b = tf64(&bv, &[1, 3, 7, 11]);
    let mut expected = Vec::new();
    for x in 0..2 {
        for y in 0..3 {
            expected.extend(oracle(
                &av[x * 35..x * 35 + 35],
                &bv[y * 77..y * 77 + 77],
                5,
                11,
                7,
            ));
        }
    }
    let cfg = GemmConfig {
        threads: 7,
        ..Default::default()
    };
    let got = matmul_with_report(&a, &b, cfg, Default::default()).unwrap();
    close(&got.tensor, &[2, 3, 5, 11], &expected, 1e-13);
    same_bits(&got.tensor, &ops::matmul(&a, &b).unwrap());
    assert!(got.report.worker_partitions > 1);
    same_bits(
        &got.tensor,
        &matmul(&a, &b, GemmConfig { threads: 1, ..cfg }).unwrap(),
    );
}
#[test]
fn vector_batch_broadcast_and_mixed_dtype() {
    let a = tf32(&[1., 2., 3.], &[3]);
    let b = tf64(&(0..24).map(|x| x as f64).collect::<Vec<_>>(), &[2, 3, 4]);
    let outcome = matmul_with_report(&a, &b, Default::default(), Default::default()).unwrap();
    assert_eq!(outcome.tensor.dtype(), DType::F64);
    assert!(!outcome.report.borrowed_left);
    assert!(outcome.report.borrowed_right);
    same_bits(&outcome.tensor, &ops::matmul(&a, &b).unwrap());
    let a = tf64(&(0..24).map(|x| x as f64).collect::<Vec<_>>(), &[2, 4, 3]);
    let b = tf32(&[1., 2., 3.], &[3]);
    same_bits(
        &matmul(&a, &b, Default::default()).unwrap(),
        &ops::matmul(&a, &b).unwrap(),
    );
}
#[test]
fn noncontiguous_views_are_materialized_in_logical_order() {
    let a = tf64(&[1., 4., 2., 5., 3., 6.], &[3, 2])
        .transpose(0, 1)
        .unwrap();
    let b = tf64(&[7., 9., 11., 8., 10., 12.], &[2, 3])
        .transpose(0, 1)
        .unwrap();
    let got = matmul_with_report(&a, &b, Default::default(), Default::default()).unwrap();
    close(&got.tensor, &[2, 2], &[58., 64., 139., 154.], 0.);
    assert!(!got.report.borrowed_left && !got.report.borrowed_right);
    let base = tf64(&[0., 1., 2., 3., 4., 5.], &[3, 2]);
    let contiguous_subview = base.slice(0, 1, 3, 1).unwrap();
    let rhs = tf64(&[1., 2.], &[2]);
    let result = matmul_with_report(
        &contiguous_subview,
        &rhs,
        Default::default(),
        Default::default(),
    )
    .unwrap();
    close(&result.tensor, &[2], &[8., 14.], 0.);
    assert!(result.report.borrowed_left && result.report.borrowed_right);
}
#[test]
fn epilogue_bias_relu_matches_separate_native_ops() {
    for dtype in [DType::F32, DType::F64] {
        let a = tf64(&generated(7 * 11, 43), &[7, 11]).cast(dtype).unwrap();
        let b = tf64(&generated(11 * 21, 45), &[11, 21])
            .cast(dtype)
            .unwrap();
        let bias = tf64(&generated(21, 47), &[21]).cast(dtype).unwrap();
        let expected = ops::relu(&ops::add(&ops::matmul(&a, &b).unwrap(), &bias).unwrap()).unwrap();
        let result = matmul_with_report(
            &a,
            &b,
            GemmConfig {
                threads: 3,
                ..Default::default()
            },
            Epilogue {
                bias: Some(&bias),
                activation: Activation::Relu,
            },
        )
        .unwrap();
        same_bits(&result.tensor, &expected);
    }
}
#[test]
fn epilogue_scalar_vector_validation_and_zero_k() {
    let a = tf64(&[], &[2, 0]);
    let b = tf64(&[], &[0, 3]);
    let bias = tf64(&[-1., 2., 3.], &[3]);
    let got = matmul_with_report(
        &a,
        &b,
        Default::default(),
        Epilogue {
            bias: Some(&bias),
            activation: Activation::Relu,
        },
    )
    .unwrap();
    close(&got.tensor, &[2, 3], &[0., 2., 3., 0., 2., 3.], 0.);
    assert_eq!(got.report.worker_partitions, 0);
    assert!(!got.report.simd_used);
    let a = tf64(&[1., 2.], &[2]);
    let scalar = tf64(&[-6.], &[]);
    close(
        &matmul_with_report(
            &a,
            &a,
            Default::default(),
            Epilogue {
                bias: Some(&scalar),
                activation: Activation::Relu,
            },
        )
        .unwrap()
        .tensor,
        &[],
        &[0.],
        0.,
    );
    let v = tf64(&[1.], &[1]);
    assert!(matmul_with_report(
        &a,
        &a,
        Default::default(),
        Epilogue {
            bias: Some(&v),
            activation: Activation::Identity
        }
    )
    .is_err());
    let mismatch = tf32(&[0.], &[]);
    assert!(matmul_with_report(
        &a,
        &a,
        Default::default(),
        Epilogue {
            bias: Some(&mismatch),
            activation: Activation::Identity
        }
    )
    .is_err());
}
#[test]
fn zero_output_does_not_materialize_huge_broadcast_views() {
    let one = tf64(&[1.], &[1, 1])
        .broadcast_to(&[100_000_000, 1])
        .unwrap();
    let empty = tf64(&[], &[1, 0]);
    let got = matmul_with_report(&one, &empty, Default::default(), Default::default()).unwrap();
    close(&got.tensor, &[100_000_000, 0], &[], 0.);
    assert_eq!(got.report.worker_partitions, 0);
    assert!(!got.report.borrowed_left && !got.report.borrowed_right);
}
#[test]
fn zero_batch_axis_and_zero_vector_dot() {
    let a = tf64(&[], &[0, 2, 3]);
    let b = Tensor::ones(&[1, 3, 4], DType::F64).unwrap();
    close(
        &matmul(&a, &b, Default::default()).unwrap(),
        &[0, 2, 4],
        &[],
        0.,
    );
    let z = tf64(&[], &[0]);
    close(&matmul(&z, &z, Default::default()).unwrap(), &[], &[0.], 0.);
}
#[test]
fn invalid_configuration_and_shapes() {
    let a = tf64(&[1., 2., 3.], &[3]);
    for cfg in [
        GemmConfig {
            threads: 0,
            ..Default::default()
        },
        GemmConfig {
            threads: 257,
            ..Default::default()
        },
        GemmConfig {
            block_m: 0,
            ..Default::default()
        },
        GemmConfig {
            block_n: 0,
            ..Default::default()
        },
        GemmConfig {
            block_k: 0,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            matmul(&a, &a, cfg),
            Err(CpuError::InvalidConfig(_))
        ));
    }
    assert!(matmul(&a, &tf64(&[1., 2.], &[2]), Default::default()).is_err());
    assert!(matmul(&tf64(&[1.], &[]), &a, Default::default()).is_err());
    assert!(matmul(
        &Tensor::ones(&[2, 3, 4], DType::F64).unwrap(),
        &Tensor::ones(&[3, 4, 5], DType::F64).unwrap(),
        Default::default()
    )
    .is_err());
}
#[test]
fn adversarial_cancellation_signed_zero_and_nonfinite() {
    let a = tf32(&[1e20, 1., -1e20, 1.], &[1, 4]);
    let b = Tensor::ones(&[4, 17], DType::F32).unwrap();
    let cfg = GemmConfig {
        block_k: 1,
        ..Default::default()
    };
    close(&matmul(&a, &b, cfg).unwrap(), &[1, 17], &[1.; 17], 0.);
    same_bits(&matmul(&a, &b, cfg).unwrap(), &ops::matmul(&a, &b).unwrap());
    let a = tf64(&[0., f64::INFINITY], &[1, 2]);
    let b = tf64(&[1., 0., 2., f64::INFINITY], &[2, 2]);
    same_bits(&matmul(&a, &b, cfg).unwrap(), &ops::matmul(&a, &b).unwrap());
    let a = tf64(&[f64::NAN, -0.], &[2, 1]);
    let b = tf64(&[1.], &[1, 1]);
    let result = matmul_with_report(
        &a,
        &b,
        cfg,
        Epilogue {
            bias: None,
            activation: Activation::Relu,
        },
    )
    .unwrap();
    let v = result.tensor.to_vec_f64().unwrap();
    assert!(v[0].is_nan());
    assert_eq!(v[1].to_bits(), 0.0f64.to_bits());
}
#[test]
fn selected_vector_policy_reports_scalar_tail_only_truthfully() {
    let a = Tensor::ones(&[2, 3], DType::F32).unwrap();
    let b = Tensor::ones(&[3, 2], DType::F32).unwrap();
    let got = matmul_with_report(&a, &b, Default::default(), Default::default()).unwrap();
    assert!(!got.report.simd_used);
    close(&got.tensor, &[2, 2], &[3.; 4], 0.);
}
