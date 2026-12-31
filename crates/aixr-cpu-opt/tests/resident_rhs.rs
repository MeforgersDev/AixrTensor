use aixr_core::DType;
use aixr_cpu_opt::{CpuCapabilities, CpuError, KernelPolicy, ResidentRhs, ResolvedKernel};

fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((x >> 33) % 2049) as f64 / 1024. - 1.
        })
        .collect()
}
fn bytes(v: &[f64], dt: DType) -> Vec<u8> {
    match dt {
        DType::F32 => v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
        DType::F64 => v.iter().flat_map(|&x| x.to_le_bytes()).collect(),
    }
}
fn expected(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, dt: DType) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..m {
        for j in 0..n {
            match dt {
                DType::F32 => {
                    let mut v = 0f32;
                    for p in 0..k {
                        v += (a[i * k + p] as f32) * (b[p * n + j] as f32);
                    }
                    out.extend_from_slice(&v.to_le_bytes());
                }
                DType::F64 => {
                    let mut v = 0f64;
                    for p in 0..k {
                        v += a[i * k + p] * b[p * n + j];
                    }
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}
#[test]
fn odd_shapes_unaligned_tiles_repeated_lhs_and_native_order() {
    let mut simd = 0;
    let mut total = 0;
    for dt in [DType::F32, DType::F64] {
        for (m, k, n) in [
            (1, 1, 1),
            (3, 5, 17),
            (7, 33, 19),
            (4, 0, 16),
            (0, 5, 12),
            (3, 5, 0),
            (5, 67, 32),
        ] {
            for policy in [KernelPolicy::Scalar, KernelPolicy::Auto] {
                let b = values(k * n, 22);
                let rhs = ResidentRhs::new(dt, k, n, b.iter().copied(), 1 << 20, policy).unwrap();
                assert_eq!(rhs.shape(), [k, n]);
                assert_eq!(rhs.dtype(), dt);
                let width = if dt == DType::F32 { 8 } else { 4 };
                assert_eq!(
                    rhs.capacity_bytes(),
                    n.div_ceil(width) * k * width * dt.size_bytes()
                );
                for seed in [1, 2, 123] {
                    let a = values(m * k, seed);
                    let ap = bytes(&a, dt);
                    let oracle = expected(&a, &b, m, k, n, dt);
                    for tile in [1, 3, 8, 17, 41, 1000] {
                        let mut out = vec![0u8; oracle.len()];
                        for i in (0..m * n).step_by(tile) {
                            let end = (i + tile).min(m * n);
                            let stats = rhs
                                .multiply_tile(
                                    m,
                                    &ap,
                                    i..end,
                                    &mut out[i * dt.size_bytes()..end * dt.size_bytes()],
                                    || false,
                                )
                                .unwrap();
                            let w = if dt == DType::F32 { 8 } else { 4 };
                            assert_eq!(stats.simd_groups * w + stats.scalar_elements, end - i);
                            if rhs.kernel() == ResolvedKernel::Scalar {
                                assert_eq!(stats.simd_groups, 0);
                            }
                            simd += stats.simd_groups;
                            total += end - i;
                        }
                        assert_eq!(out, oracle, "{dt:?}, {m}x{k}x{n}, seed={seed}, tile={tile}");
                    }
                }
            }
        }
    }
    assert!(total > 10000);
    if CpuCapabilities::detect().avx2 {
        assert!(simd > 0);
    }
}
#[test]
fn strict_error_bounds_and_mid_tile_cancellation() {
    let b = values(129 * 8, 2);
    let size = 129 * 8 * 4;
    assert!(ResidentRhs::new(
        DType::F32,
        129,
        8,
        b.iter().copied(),
        size - 1,
        KernelPolicy::Auto
    )
    .is_err());
    assert!(ResidentRhs::new(
        DType::F32,
        129,
        8,
        b[..8].iter().copied(),
        size,
        KernelPolicy::Auto
    )
    .is_err());
    assert!(ResidentRhs::new(
        DType::F64,
        usize::MAX,
        2,
        std::iter::empty(),
        usize::MAX,
        KernelPolicy::Auto
    )
    .is_err());
    assert!(ResidentRhs::new(
        DType::F32,
        129,
        8,
        b.iter().copied(),
        size,
        KernelPolicy::Avx2Fma
    )
    .is_err());
    let rhs = ResidentRhs::new(
        DType::F32,
        129,
        8,
        b.iter().copied(),
        size,
        KernelPolicy::Auto,
    )
    .unwrap();
    let a = bytes(&values(129, 3), DType::F32);
    let mut out = vec![0xff; 32];
    assert!(rhs
        .multiply_tile(1, &a[..4], 0..8, &mut out, || false)
        .is_err());
    assert!(rhs.multiply_tile(1, &a, 1..9, &mut out, || false).is_err());
    assert!(rhs
        .multiply_tile(1, &a, 0..8, &mut out[..4], || false)
        .is_err());
    let mut checks = 0;
    assert!(matches!(
        rhs.multiply_tile(1, &a, 0..8, &mut out, || {
            checks += 1;
            checks >= 4
        }),
        Err(CpuError::Cancelled)
    ));
    assert_eq!(checks, 4);
    rhs.multiply_tile(1, &a, 0..8, &mut out, || false).unwrap();
    let aa = values(129, 3);
    assert_eq!(out, expected(&aa, &b, 1, 129, 8, DType::F32));
}
#[test]
fn ieee_categories_and_signed_zero_follow_scalar_reference() {
    let a = [0.0, -0.0, 1.0, f64::INFINITY, f64::NAN];
    let b = [
        0.0, -0.0, -2., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13.,
    ];
    for dt in [DType::F32, DType::F64] {
        let rhs =
            ResidentRhs::new(dt, 1, b.len(), b.iter().copied(), 4096, KernelPolicy::Auto).unwrap();
        let oracle = expected(&a, &b, a.len(), 1, b.len(), dt);
        let mut out = vec![0; oracle.len()];
        rhs.multiply_tile(
            a.len(),
            &bytes(&a, dt),
            0..a.len() * b.len(),
            &mut out,
            || false,
        )
        .unwrap();
        let d = dt.size_bytes();
        for (x, y) in out.chunks_exact(d).zip(oracle.chunks_exact(d)) {
            let nan = match dt {
                DType::F32 => {
                    f32::from_le_bytes(x.try_into().unwrap()).is_nan()
                        && f32::from_le_bytes(y.try_into().unwrap()).is_nan()
                }
                DType::F64 => {
                    f64::from_le_bytes(x.try_into().unwrap()).is_nan()
                        && f64::from_le_bytes(y.try_into().unwrap()).is_nan()
                }
            };
            assert!(x == y || nan);
        }
    }
}

#[test]
fn four_row_microtile_keeps_independent_k_order_and_mixed_tile_tails() {
    for dt in [DType::F32, DType::F64] {
        for (m, k, n) in [(13, 71, 19), (8, 0, 16), (9, 17, 33), (4, 1, 8)] {
            let a = values(m * k, 1);
            let b = values(k * n, 2);
            let rhs =
                ResidentRhs::new(dt, k, n, b.iter().copied(), 1 << 20, KernelPolicy::Auto).unwrap();
            let oracle = expected(&a, &b, m, k, n, dt);
            let ap = bytes(&a, dt);
            let mut total_blocks = 0;
            for tile in [m * n, 4 * n + 3, 5 * n + 1, 7] {
                let mut got = vec![0; oracle.len()];
                let d = dt.size_bytes();
                for start in (0..m * n).step_by(tile) {
                    let end = (start + tile).min(m * n);
                    let stats = rhs
                        .multiply_tile(m, &ap, start..end, &mut got[start * d..end * d], || false)
                        .unwrap();
                    let width = if dt == DType::F32 { 8 } else { 4 };
                    assert_eq!(
                        stats.simd_groups * width + stats.scalar_elements,
                        end - start
                    );
                    assert!(stats.multirow_blocks * 4 <= stats.simd_groups);
                    total_blocks += stats.multirow_blocks;
                }
                assert_eq!(got, oracle);
            }
            if CpuCapabilities::detect().avx2 {
                assert!(total_blocks > 0);
            }
            let mut control = vec![0; oracle.len()];
            let stats = rhs
                .multiply_tile_single_row(m, &ap, 0..m * n, &mut control, || false)
                .unwrap();
            assert_eq!(stats.multirow_blocks, 0);
            assert_eq!(control, oracle);
        }
    }
}
