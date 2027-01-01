use aixr_cpu_opt::*;
const LIMITS: IsaGemmLimits = IsaGemmLimits {
    max_output_bytes: 32 << 20,
    max_multiply_adds: 40_000_000,
};

fn f32_data(n: usize, mut seed: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) % 32729) as f32 / 2621. - 6.
        })
        .collect()
}
fn oracle32(a: &[f32], b: &[f32], s: IsaGemmShape, fused: bool) -> Vec<u32> {
    (0..s.rows * s.cols)
        .map(|idx| {
            let r = idx / s.cols;
            let c = idx % s.cols;
            let mut y = 0f32;
            for d in 0..s.inner {
                let left = a[r * s.inner + d];
                let right = b[d * s.cols + c];
                y = if fused {
                    left.mul_add(right, y)
                } else {
                    y + left * right
                };
            }
            y.to_bits()
        })
        .collect()
}
fn oracle64(a: &[f64], b: &[f64], s: IsaGemmShape, fused: bool) -> Vec<u64> {
    (0..s.rows * s.cols)
        .map(|idx| {
            let r = idx / s.cols;
            let c = idx % s.cols;
            let mut y = 0f64;
            for d in 0..s.inner {
                let left = a[r * s.inner + d];
                let right = b[d * s.cols + c];
                y = if fused {
                    left.mul_add(right, y)
                } else {
                    y + left * right
                };
            }
            y.to_bits()
        })
        .collect()
}
#[test]
fn actual_isa_portfolio_matches_ascending_k_and_rejects_unavailable() {
    let caps = IsaCapabilities::detect();
    println!("actual host capabilities {caps:?}");
    let mut checked = 0;
    let mut vector_work = 0;
    for kernel in [
        IsaKernel::Scalar,
        IsaKernel::Avx512,
        IsaKernel::Avx512Fma,
        IsaKernel::Neon,
        IsaKernel::Amx,
        IsaKernel::Sve,
    ] {
        if !caps.supports(kernel) {
            let s = IsaGemmShape {
                rows: 1,
                inner: 1,
                cols: 1,
            };
            assert!(matches!(
                isa_gemm_f32(&[1.], &[1.], s, LIMITS, kernel),
                Err(CpuError::UnsupportedKernel(_))
            ));
            continue;
        }
        for m in [0, 1, 2, 5, 7] {
            for k in [0, 1, 3, 16, 63] {
                for n in [0, 1, 3, 7, 8, 15, 16, 17, 33, 65] {
                    let s = IsaGemmShape {
                        rows: m,
                        inner: k,
                        cols: n,
                    };
                    let a = f32_data(m * k, 17);
                    let b = f32_data(k * n, 19);
                    let a64 = a
                        .iter()
                        .enumerate()
                        .map(|(i, x)| f64::from(*x) + (i % 3) as f64 * 1e-9)
                        .collect::<Vec<_>>();
                    let b64 = b
                        .iter()
                        .enumerate()
                        .map(|(i, x)| f64::from(*x) - (i % 7) as f64 * 1e-11)
                        .collect::<Vec<_>>();
                    let result = isa_gemm_f32(&a, &b, s, LIMITS, kernel).unwrap();
                    let result64 = isa_gemm_f64(&a64, &b64, s, LIMITS, kernel).unwrap();
                    assert_eq!(
                        result
                            .values
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        oracle32(&a, &b, s, result.report.fused_multiply_add)
                    );
                    assert_eq!(
                        result64
                            .values
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        oracle64(&a64, &b64, s, result.report.fused_multiply_add)
                    );
                    assert_eq!(
                        result.report.vector_output_elements + result.report.scalar_output_elements,
                        m * n
                    );
                    assert_eq!(
                        result.report.vector_multiply_adds + result.report.scalar_multiply_adds,
                        (m * n * k) as u64
                    );
                    assert_eq!(
                        result64.report.vector_multiply_adds + result64.report.scalar_multiply_adds,
                        (m * n * k) as u64
                    );
                    checked += 2 * m * n;
                    vector_work +=
                        result.report.vector_multiply_adds + result64.report.vector_multiply_adds;
                }
            }
        }
    }
    if caps.avx512 || caps.neon {
        assert!(vector_work > 0);
    }
    let s = IsaGemmShape {
        rows: 1,
        inner: 1,
        cols: 1,
    };
    assert!(isa_gemm_f32(&[], &[1.], s, LIMITS, IsaKernel::Scalar).is_err());
    assert!(isa_gemm_f64(
        &[1.],
        &[1.],
        s,
        IsaGemmLimits {
            max_output_bytes: 7,
            max_multiply_adds: 1
        },
        IsaKernel::Scalar
    )
    .is_err());
    assert!(isa_gemm_f32(
        &[1.],
        &[1.],
        s,
        IsaGemmLimits {
            max_output_bytes: 4,
            max_multiply_adds: 0
        },
        IsaKernel::Scalar
    )
    .is_err());
    println!("ISA native exact output bits={checked}, actual vector scalar-lane multiply-adds={vector_work}");
}

#[test]
#[ignore = "release measured host benchmark"]
fn benchmark_same_input_native_avx512() {
    let caps = IsaCapabilities::detect();
    if !caps.avx512 {
        println!("NOT_RUN_UNSUPPORTED AVX512F");
        return;
    }
    let s = IsaGemmShape {
        rows: 41,
        inner: 513,
        cols: 129,
    };
    let a = f32_data(s.rows * s.inner, 17);
    let b = f32_data(s.inner * s.cols, 19);
    let reference = oracle32(&a, &b, s, false);
    let mut samples = [vec![], vec![]];
    for run in 0..25 {
        for index in if run % 2 == 0 { [0, 1] } else { [1, 0] } {
            let kernel = if index == 0 {
                IsaKernel::Scalar
            } else {
                IsaKernel::Avx512
            };
            let start = std::time::Instant::now();
            let result = std::hint::black_box(isa_gemm_f32(&a, &b, s, LIMITS, kernel).unwrap());
            let elapsed = start.elapsed();
            assert_eq!(
                result
                    .values
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                reference
            );
            if run > 3 {
                samples[index].push(elapsed.as_secs_f64() * 1e6);
            }
        }
    }
    for (name, values) in ["scalar", "AVX512F"].into_iter().zip(samples.iter_mut()) {
        values.sort_by(f64::total_cmp);
        println!(
            "{name} same 41x513x129 F32 median {:.3}us p95 {:.3}us (21 alternating samples)",
            values[10], values[19]
        );
    }
}
