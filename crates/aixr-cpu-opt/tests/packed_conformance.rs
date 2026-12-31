use aixr_core::{DType, Tensor};
use aixr_cpu_opt::*;
fn config(kernel: KernelPolicy, threads: usize, m: usize, n: usize, k: usize) -> GemmConfig {
    GemmConfig {
        kernel,
        threads,
        block_m: m,
        block_n: n,
        block_k: k,
    }
}
fn input(m: usize, n: usize, dt: DType, seed: u64) -> Tensor {
    let mut s = seed;
    let v: Vec<_> = (0..m * n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 32) % 65537) as f64 / 32768. - 1.
        })
        .collect();
    Tensor::from_f64(v, &[m, n]).unwrap().cast(dt).unwrap()
}
fn same(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    for (x, y) in a
        .to_vec_f64()
        .unwrap()
        .into_iter()
        .zip(b.to_vec_f64().unwrap())
    {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{x} != {y}"
        );
    }
}
#[test]
fn odd_tiles_and_workers_exact() {
    if !CpuCapabilities::detect().avx2 {
        return;
    }
    for dt in [DType::F32, DType::F64] {
        for (m, k, n) in [
            (4, 16, 16),
            (7, 33, 19),
            (19, 47, 35),
            (31, 67, 57),
            (65, 129, 131),
        ] {
            let a = input(m, k, dt, 65);
            let b = input(k, n, dt, 71);
            for (bm, bn, bk) in [(64, 128, 128), (5, 19, 17), (11, 33, 31)] {
                for th in [1, 2, 5] {
                    let cfg = config(KernelPolicy::Auto, th, bm, bn, bk);
                    let p = matmul_packed_with_report(
                        &a,
                        &b,
                        cfg,
                        PackingConfig::default(),
                        Epilogue::default(),
                    )
                    .unwrap();
                    same(&p.gemm.tensor, &matmul(&a, &b, cfg).unwrap());
                    if th == 1 {
                        assert!(p.packing.packed_invocations > 0);
                    }
                    assert!(
                        p.packing.max_workspace_bytes_per_worker
                            <= PackingConfig::default().max_workspace_bytes_per_worker
                    );
                }
            }
        }
    }
}
#[test]
fn fallback_budget_and_scalar() {
    let a = input(17, 33, DType::F32, 15);
    let b = input(33, 35, DType::F32, 17);
    for cfg in [
        GemmConfig::default(),
        config(KernelPolicy::Scalar, 3, 17, 35, 33),
        config(KernelPolicy::Auto, 1, 3, 5, 7),
    ] {
        for bytes in [0, 1, 127] {
            let p = matmul_packed_with_report(
                &a,
                &b,
                cfg,
                PackingConfig {
                    max_workspace_bytes_per_worker: bytes,
                },
                Epilogue::default(),
            )
            .unwrap();
            assert_eq!(p.packing.packed_invocations, 0);
            assert_eq!(p.packing.max_workspace_bytes_per_worker, 0);
            same(&p.gemm.tensor, &matmul(&a, &b, cfg).unwrap());
        }
    }
    if CpuCapabilities::detect().avx2 {
        let cfg = config(KernelPolicy::Avx2, 1, 17, 35, 33);
        // A ceil(17/4)*4*33 + B floor(35/16)*16*33, times 4 bytes.
        let budget = (20 + 32) * 33 * 4;
        for bytes in [budget - 1, budget] {
            let r = matmul_packed_with_report(
                &a,
                &b,
                cfg,
                PackingConfig {
                    max_workspace_bytes_per_worker: bytes,
                },
                Epilogue::default(),
            )
            .unwrap();
            assert_eq!(r.packing.packed_invocations, usize::from(bytes == budget));
            assert_eq!(
                r.packing.max_workspace_bytes_per_worker,
                if bytes == budget { budget } else { 0 }
            );
            same(&r.gemm.tensor, &matmul(&a, &b, cfg).unwrap());
        }
    }
}
#[test]
fn fma_parity_and_nonfinite() {
    let caps = CpuCapabilities::detect();
    if !caps.avx2 || !caps.fma {
        return;
    }
    for dt in [DType::F32, DType::F64] {
        let (m, k, n) = (7, 43, 19);
        let mut av = input(m, k, dt, 29).to_vec_f64().unwrap();
        let mut bv = input(k, n, dt, 31).to_vec_f64().unwrap();
        av[1] = -0.;
        av[k] = f64::INFINITY;
        av[k * 2] = f64::NAN;
        bv[0] = 0.;
        let a = Tensor::from_f64(av, &[m, k]).unwrap().cast(dt).unwrap();
        let b = Tensor::from_f64(bv, &[k, n]).unwrap().cast(dt).unwrap();
        for policy in [KernelPolicy::Avx2, KernelPolicy::Avx2Fma] {
            let cfg = config(policy, 1, 5, 17, 19);
            let r = matmul_packed_with_report(
                &a,
                &b,
                cfg,
                PackingConfig::default(),
                Epilogue::default(),
            )
            .unwrap();
            assert!(r.packing.packed_invocations > 0);
            same(&r.gemm.tensor, &matmul(&a, &b, cfg).unwrap());
        }
    }
}
#[test]
fn batched_noncontiguous_mixed_epilogue() {
    let a = input(43, 19, DType::F32, 19)
        .reshape(&[1, 43, 19])
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .broadcast_to(&[3, 19, 43])
        .unwrap();
    let b = input(35, 43, DType::F64, 21).transpose(0, 1).unwrap();
    let bias = input(1, 35, DType::F64, 29).reshape(&[35]).unwrap();
    let e = Epilogue {
        bias: Some(&bias),
        activation: Activation::Relu,
    };
    let cfg = config(KernelPolicy::Auto, 3, 9, 17, 19);
    let r = matmul_packed_with_report(&a, &b, cfg, PackingConfig::default(), e).unwrap();
    same(
        &r.gemm.tensor,
        &matmul_with_report(&a, &b, cfg, e).unwrap().tensor,
    );
    if CpuCapabilities::detect().avx2 {
        assert!(r.packing.packed_invocations > 0);
    }
}
#[test]
fn empty_and_vector_forms() {
    for (a, b) in [
        (
            Tensor::zeros(&[3, 0], DType::F32).unwrap(),
            Tensor::zeros(&[0, 19], DType::F32).unwrap(),
        ),
        (
            Tensor::zeros(&[0, 32], DType::F32).unwrap(),
            Tensor::zeros(&[32, 19], DType::F32).unwrap(),
        ),
        (
            input(1, 33, DType::F32, 7).reshape(&[33]).unwrap(),
            input(33, 17, DType::F32, 11),
        ),
    ] {
        let cfg = GemmConfig::default();
        let r =
            matmul_packed_with_report(&a, &b, cfg, PackingConfig::default(), Epilogue::default())
                .unwrap();
        assert_eq!(r.packing.packed_invocations, 0);
        same(&r.gemm.tensor, &matmul(&a, &b, cfg).unwrap());
    }
}

#[test]
fn independent_packed_f64_oracle_and_f32_bound() {
    let caps = CpuCapabilities::detect();
    let (m, k, n) = (13, 35, 19);
    for dtype in [DType::F32, DType::F64] {
        let a = input(m, k, dtype, 91);
        let b = input(k, n, dtype, 97);
        let av = a.to_vec_f64().unwrap();
        let bv = b.to_vec_f64().unwrap();
        for policy in [KernelPolicy::Auto, KernelPolicy::Avx2Fma] {
            if policy == KernelPolicy::Avx2Fma && (!caps.avx2 || !caps.fma) {
                continue;
            }
            let cfg = config(policy, 1, 9, 17, 19);
            let packed = matmul_packed_with_report(
                &a,
                &b,
                cfg,
                PackingConfig::default(),
                Epilogue::default(),
            )
            .unwrap();
            if caps.avx2 {
                assert!(packed.packing.packed_invocations > 0);
            }
            let got = packed.gemm.tensor.to_vec_f64().unwrap();
            for i in 0..m {
                for j in 0..n {
                    let mut expected = 0_f64;
                    let mut magnitude = 0_f64;
                    for p in 0..k {
                        let x = av[i * k + p];
                        let y = bv[p * n + j];
                        expected = if policy == KernelPolicy::Avx2Fma {
                            x.mul_add(y, expected)
                        } else {
                            expected + x * y
                        };
                        magnitude += (x * y).abs();
                    }
                    if dtype == DType::F64 {
                        assert_eq!(got[i * n + j].to_bits(), expected.to_bits());
                    } else {
                        assert!(
                            (got[i * n + j] - expected).abs()
                                <= 2. * k as f64 * f32::EPSILON as f64 * magnitude
                        );
                    }
                }
            }
        }
    }
}
