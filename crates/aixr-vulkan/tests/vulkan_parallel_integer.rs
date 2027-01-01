//! Native dispatch and independent widened arithmetic. Run on an explicitly
//! selected Vulkan adapter; the llvmpipe result is software, not physical GPU.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, Error, GpuTypedTensor, TypedDType as D,
    TypedHostData as H, TypedMatmulAccumulator as Acc, TypedMatmulAlgorithm as Mat,
    TypedOverflow as P, TypedReduction as R, TypedReductionAlgorithm as Red,
    TypedReductionLimits as Limits, TypedReductionPreference as Pref, TypedValues as V,
    VulkanBackend,
};
use std::time::{Duration, Instant};

fn gpu() -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let i = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let g = VulkanBackend::new_expected_uuid(i, devices[i].uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(g.info().kind, AdapterKind::SoftwareCpu);
    }
    g
}
fn upload(g: &VulkanBackend, dtype: D, shape: &[usize], values: &[u64]) -> GpuTypedTensor {
    match dtype {
        D::I8 => g.upload_typed(
            H::I8(&values.iter().map(|&v| v as i8).collect::<Vec<_>>()),
            shape,
        ),
        D::I16 => g.upload_typed(
            H::I16(&values.iter().map(|&v| v as i16).collect::<Vec<_>>()),
            shape,
        ),
        D::I32 => g.upload_typed(
            H::I32(&values.iter().map(|&v| v as i32).collect::<Vec<_>>()),
            shape,
        ),
        D::I64 => g.upload_typed(
            H::I64(&values.iter().map(|&v| v as i64).collect::<Vec<_>>()),
            shape,
        ),
        D::U8 => g.upload_typed(
            H::U8(&values.iter().map(|&v| v as u8).collect::<Vec<_>>()),
            shape,
        ),
        D::U16 => g.upload_typed(
            H::U16(&values.iter().map(|&v| v as u16).collect::<Vec<_>>()),
            shape,
        ),
        D::U32 => g.upload_typed(
            H::U32(&values.iter().map(|&v| v as u32).collect::<Vec<_>>()),
            shape,
        ),
        D::U64 => g.upload_typed(H::U64(values), shape),
        D::Bool => g.upload_typed(
            H::Bool(&values.iter().map(|&v| v != 0).collect::<Vec<_>>()),
            shape,
        ),
        _ => panic!("test integer dtype required"),
    }
    .unwrap()
}
fn read(g: &VulkanBackend, t: &GpuTypedTensor) -> Vec<u64> {
    match g.download_typed(t).unwrap() {
        V::I8(v) => v.into_iter().map(|x| x as u8 as u64).collect(),
        V::I16(v) => v.into_iter().map(|x| x as u16 as u64).collect(),
        V::I32(v) => v.into_iter().map(|x| x as u32 as u64).collect(),
        V::I64(v) => v.into_iter().map(|x| x as u64).collect(),
        V::U8(v) => v.into_iter().map(u64::from).collect(),
        V::U16(v) => v.into_iter().map(u64::from).collect(),
        V::U32(v) => v.into_iter().map(u64::from).collect(),
        V::U64(v) => v,
        V::Bool(v) => v.into_iter().map(u64::from).collect(),
        _ => panic!("test integer values required"),
    }
}
fn bits(d: D) -> u32 {
    (d.logical_element_bytes() * 8) as u32
}
fn mask(d: D) -> u64 {
    u64::MAX >> (64 - bits(d))
}
fn signed(d: D) -> bool {
    matches!(d, D::I8 | D::I16 | D::I32 | D::I64)
}
fn signed_value(d: D, x: u64) -> i128 {
    let shift = 64 - bits(d);
    i128::from(((x << shift) as i64) >> shift)
}
fn mathematical(d: D, x: u64, y: u64, op: R, p: P) -> Option<u64> {
    let m = mask(d);
    if d == D::Bool {
        return Some(if op == R::All { x & y } else { x | y });
    }
    if signed(d) {
        let a = signed_value(d, x);
        let b = signed_value(d, y);
        let r = match op {
            R::Sum => a + b,
            R::Product => a * b,
            R::Min => a.min(b),
            R::Max => a.max(b),
            _ => unreachable!(),
        };
        let lo = -(1i128 << (bits(d) - 1));
        let hi = -lo - 1;
        return match p {
            P::Checked if r < lo || r > hi => None,
            P::Saturating => Some(r.clamp(lo, hi) as u64 & m),
            _ => Some(r as u64 & m),
        };
    }
    let a = u128::from(x & m);
    let b = u128::from(y & m);
    let r = match op {
        R::Sum => a + b,
        R::Product => a * b,
        R::Min => a.min(b),
        R::Max => a.max(b),
        _ => unreachable!(),
    };
    Some(match p {
        P::Checked if r > u128::from(m) => return None,
        P::Saturating => r.min(u128::from(m)) as u64,
        _ => r as u64 & m,
    })
}
fn initial(d: D, op: R) -> u64 {
    match op {
        R::Sum | R::Any => 0,
        R::Product | R::All => 1,
        R::Min if signed(d) => mask(d) >> 1,
        R::Min => mask(d),
        R::Max if signed(d) => 1u64 << (bits(d) - 1),
        R::Max => 0,
    }
}
fn rng(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    *seed ^ (*seed >> 17)
}
fn expect_result(
    g: &VulkanBackend,
    result: Result<(GpuTypedTensor, Red), Error>,
    want: Option<Vec<u64>>,
    algo: Red,
) {
    if let Some(want) = want {
        let (t, actual) = result.unwrap();
        assert_eq!(actual, algo);
        assert_eq!(read(g, &t), want);
    } else {
        assert!(matches!(result, Err(Error::TypedIntegerOverflow)));
    }
}
#[test]
#[ignore = "actual Vulkan ICD with shaderInt64 required"]
fn native_parallel_policy_reductions_match_independent_order_oracle() {
    let g = gpu();
    assert!(g.info().shader_int64);
    let mut exact = 0;
    let mut checked_rejections = 0;
    let mut seed = 0xabcde_f0123_u64;
    for d in [D::I8, D::I16, D::I32, D::I64, D::U8, D::U16, D::U32, D::U64] {
        for &(outer, middle, inner) in &[(3, 5, 129), (2, 3, 257), (1, 1, 65)] {
            let shape = [outer, middle, inner];
            let mut raw = (0..outer * middle * inner)
                .map(|i| {
                    if i % 11 == 0 {
                        0
                    } else {
                        rng(&mut seed) & mask(d)
                    }
                })
                .collect::<Vec<_>>();
            raw[0] = initial(d, R::Min);
            let x = upload(&g, d, &shape, &raw);
            for op in [R::Sum, R::Product, R::Min, R::Max] {
                for p in [P::Checked, P::Saturating, P::Wrapping] {
                    let mut out = vec![initial(d, op); middle];
                    let mut valid = true;
                    for (i, &v) in raw.iter().enumerate() {
                        let lane = (i / inner) % middle;
                        if let Some(value) = mathematical(d, out[lane], v, op, p) {
                            out[lane] = value;
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    let want = valid.then_some(out);
                    let can_parallel = matches!(op, R::Min | R::Max)
                        || p == P::Wrapping
                        || (!signed(d) && p == P::Saturating);
                    let before = g.stats();
                    let ordered = g.typed_reduce_axes_with_preference(
                        &x,
                        &[2, 0],
                        true,
                        op,
                        p,
                        Limits::default(),
                        Pref::Ordered,
                    );
                    expect_result(&g, ordered, want.clone(), Red::Ordered);
                    let automatic = g.typed_reduce_axes_with_preference(
                        &x,
                        &[0, 2],
                        false,
                        op,
                        p,
                        Limits::default(),
                        Pref::Auto,
                    );
                    expect_result(
                        &g,
                        automatic,
                        want.clone(),
                        if can_parallel && outer * inner >= 128 {
                            Red::ParallelTree
                        } else {
                            Red::Ordered
                        },
                    );
                    let prior = g.stats();
                    let tree = g.typed_reduce_axes_with_preference(
                        &x,
                        &[2, 0],
                        false,
                        op,
                        p,
                        Limits::default(),
                        Pref::RequireParallel,
                    );
                    if can_parallel {
                        expect_result(&g, tree, want.clone(), Red::ParallelTree);
                    } else {
                        assert!(matches!(tree, Err(Error::Unsupported(_))));
                        assert_eq!(g.stats(), prior);
                    }
                    if valid {
                        exact += middle * (2 + usize::from(can_parallel));
                    } else {
                        checked_rejections += 2;
                    }
                    assert!(g.stats().dispatches >= before.dispatches + 2);
                }
            }
        }
    }
    for width in [0usize, 65, 129, 257, 1001] {
        let v = (0..5 * width)
            .map(|i| u64::from(i % 31 != 0))
            .collect::<Vec<_>>();
        let x = upload(&g, D::Bool, &[5, width], &v);
        for op in [R::All, R::Any] {
            let expected = (0..5)
                .map(|row| {
                    v[row * width..(row + 1) * width]
                        .iter()
                        .copied()
                        .fold(initial(D::Bool, op), |a, b| {
                            mathematical(D::Bool, a, b, op, P::Checked).unwrap()
                        })
                })
                .collect::<Vec<_>>();
            for pref in [Pref::Ordered, Pref::RequireParallel] {
                let (y, algorithm) = g
                    .typed_reduce_axes_with_preference(
                        &x,
                        &[1],
                        true,
                        op,
                        P::Checked,
                        Limits::default(),
                        pref,
                    )
                    .unwrap();
                assert_eq!(
                    algorithm,
                    if pref == Pref::Ordered {
                        Red::Ordered
                    } else {
                        Red::ParallelTree
                    }
                );
                assert_eq!(y.shape(), [5, 1]);
                assert_eq!(read(&g, &y), expected);
                exact += 5;
            }
        }
    }
    assert_eq!(g.memory_usage().total.live_bytes, 0);
    println!("policy reductions: {exact} exact scalar outputs, {checked_rejections} independent checked-overflow rejects; signed saturation/checked reassociation explicitly refused");
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn ordered_nonassociative_counterexamples_and_limits_preserve_failure() {
    let g = gpu();
    let mut x = vec![0u64; 129];
    x[..3].copy_from_slice(&[i32::MAX as u64, 1, (-1i32) as u32 as u64]);
    let x = upload(&g, D::I32, &[129], &x);
    assert!(matches!(
        g.typed_reduce_axes(&x, &[0], false, R::Sum, P::Checked, Limits::default()),
        Err(Error::TypedIntegerOverflow)
    ));
    let (s, algorithm) = g
        .typed_reduce_axes_with_preference(
            &x,
            &[0],
            false,
            R::Sum,
            P::Saturating,
            Limits::default(),
            Pref::Auto,
        )
        .unwrap();
    assert_eq!(algorithm, Red::Ordered);
    assert_eq!(read(&g, &s), vec![i32::MAX as u64 - 1]);
    let mut y = vec![1u64; 129];
    y[..3].copy_from_slice(&[255, 2, 0]);
    let y = upload(&g, D::U8, &[129], &y);
    assert!(matches!(
        g.typed_reduce_axes(&y, &[0], false, R::Product, P::Checked, Limits::default()),
        Err(Error::TypedIntegerOverflow)
    ));
    let (s, algorithm) = g
        .typed_reduce_axes_with_preference(
            &y,
            &[0],
            false,
            R::Product,
            P::Saturating,
            Limits::default(),
            Pref::Auto,
        )
        .unwrap();
    assert_eq!(algorithm, Red::ParallelTree);
    assert_eq!(read(&g, &s), vec![0]);
    let before = g.stats();
    assert!(matches!(
        g.typed_reduce_axes(
            &y,
            &[0],
            false,
            R::Sum,
            P::Wrapping,
            Limits {
                max_terms_per_lane: 128,
                max_total_terms: 1000
            }
        ),
        Err(Error::Limit { .. })
    ));
    assert_eq!(g.stats(), before);
    let (_, algo) = g
        .typed_reduce_axes_with_preference(
            &y,
            &[],
            true,
            R::Sum,
            P::Checked,
            Limits::default(),
            Pref::RequireParallel,
        )
        .unwrap();
    assert_eq!(algo, Red::IdentityAlias);
    let e = g.upload_typed(H::U8(&[]), &[0, 129]).unwrap();
    let (o, algo) = g
        .typed_reduce_axes_with_preference(
            &e,
            &[1],
            false,
            R::Sum,
            P::Wrapping,
            Limits::default(),
            Pref::RequireParallel,
        )
        .unwrap();
    assert_eq!(algo, Red::EmptyOutput);
    assert!(o.is_empty());
}

fn target(d: D, acc: Acc) -> D {
    match acc {
        Acc::SameWidth => d,
        Acc::WidenTo64 if signed(d) => D::I64,
        Acc::WidenTo64 => D::U64,
    }
}
fn expand(input: D, x: u64, out: D) -> u64 {
    if signed(input) {
        signed_value(input, x) as u64 & mask(out)
    } else {
        x & mask(input)
    }
}
fn dot(
    d: D,
    acc: Acc,
    p: P,
    a: impl Iterator<Item = u64>,
    b: impl Iterator<Item = u64>,
) -> Option<u64> {
    let out = target(d, acc);
    a.zip(b).try_fold(0u64, |sum, (x, y)| {
        let term = mathematical(out, expand(d, x, out), expand(d, y, out), R::Product, p)?;
        mathematical(out, sum, term, R::Sum, p)
    })
}
#[test]
#[ignore = "actual Vulkan shaderInt64 ICD required"]
fn native_same_and_widened_tiled_matmul_broadcast_and_extreme_order() {
    let g = gpu();
    assert!(g.info().shader_int64);
    let (m, k, n) = (9usize, 13usize, 11usize);
    let (as_, bs) = ([2, 1, m, k], [1, 3, k, n]);
    let mut seed = 0x5291_e71a_4305u64;
    let mut exact = 0;
    let mut failures = 0;
    for d in [D::I8, D::I16, D::I32, D::I64, D::U8, D::U16, D::U32, D::U64] {
        for extreme in [false, true] {
            let make = |i: usize, r: u64| {
                if extreme {
                    if i % 5 == 0 {
                        0
                    } else {
                        r & mask(d)
                    }
                } else if signed(d) {
                    ((r % 7) as i64 - 3) as u64 & mask(d)
                } else {
                    r % 4
                }
            };
            let a = (0..2 * m * k)
                .map(|i| make(i, rng(&mut seed)))
                .collect::<Vec<_>>();
            let b = (0..3 * k * n)
                .map(|i| make(i + 3, rng(&mut seed)))
                .collect::<Vec<_>>();
            let ga = upload(&g, d, &as_, &a);
            let gb = upload(&g, d, &bs, &b);
            for acc in [Acc::SameWidth, Acc::WidenTo64] {
                if bits(d) == 64 && acc == Acc::WidenTo64 {
                    assert!(g
                        .validate_typed_matmul_accumulator(&as_, &bs, d, Limits::default(), acc)
                        .is_err());
                    continue;
                }
                let meta = g
                    .validate_typed_matmul_accumulator(&as_, &bs, d, Limits::default(), acc)
                    .unwrap();
                assert_eq!(
                    meta,
                    (vec![2, 3, m, n], target(d, acc), (2 * 3 * m * n * k) as u64)
                );
                for p in [P::Checked, P::Saturating, P::Wrapping] {
                    let mut expected = Vec::with_capacity(2 * 3 * m * n);
                    let mut valid = true;
                    for ba in 0..2 {
                        for bb in 0..3 {
                            for row in 0..m {
                                for col in 0..n {
                                    match dot(
                                        d,
                                        acc,
                                        p,
                                        (0..k).map(|q| a[(ba * m + row) * k + q]),
                                        (0..k).map(|q| b[(bb * k + q) * n + col]),
                                    ) {
                                        Some(value) => expected.push(value),
                                        None => valid = false,
                                    }
                                }
                            }
                        }
                    }
                    for scalar in [true, false] {
                        let result = g.typed_matmul_with_accumulator(
                            &ga,
                            &gb,
                            p,
                            Limits::default(),
                            acc,
                            scalar,
                        );
                        if valid {
                            let (t, alg) = result.unwrap();
                            assert_eq!(
                                alg,
                                if scalar {
                                    Mat::ScalarLane
                                } else {
                                    Mat::Tile8x8
                                }
                            );
                            assert_eq!(t.shape(), [2, 3, m, n]);
                            assert_eq!(read(&g, &t), expected, "{d:?}/{p:?}/{acc:?}/{scalar}");
                            exact += expected.len();
                        } else {
                            assert!(matches!(result, Err(Error::TypedIntegerOverflow)));
                            failures += 1;
                        }
                    }
                }
            }
        }
    }
    for (d, a, b) in [
        (
            D::I32,
            [i32::MIN as u32 as u64, 1],
            [i32::MIN as u32 as u64, 2],
        ),
        (D::U32, [u32::MAX as u64, 1], [u32::MAX as u64, 2]),
    ] {
        let ga = upload(&g, d, &[2], &a);
        let gb = upload(&g, d, &[2], &b);
        assert!(matches!(
            g.typed_matmul(&ga, &gb, P::Checked, Limits::default()),
            Err(Error::TypedIntegerOverflow)
        ));
        let (w, alg) = g
            .typed_matmul_with_accumulator(
                &ga,
                &gb,
                P::Checked,
                Limits::default(),
                Acc::WidenTo64,
                false,
            )
            .unwrap();
        assert_eq!(alg, Mat::ScalarLane);
        assert_eq!(w.shape(), []);
        assert_eq!(
            read(&g, &w),
            vec![dot(d, Acc::WidenTo64, P::Checked, a.into_iter(), b.into_iter()).unwrap()]
        );
        exact += 1;
    }
    assert_eq!(g.memory_usage().total.live_bytes, 0);
    println!("integer matmul: {exact} exact outputs; {failures} whole-kernel checked-overflow rejects, broadcast odd tails, scalar/tile and same/widened result");
}

fn median(times: &mut [Duration]) -> Duration {
    times.sort_unstable();
    times[times.len() / 2]
}

#[test]
#[ignore = "same-process native Vulkan benchmark, not a physical GPU claim"]
fn native_parallel_reduction_and_tiled_matmul_measure_same_resident_input() {
    let g = gpu();
    let shape = [16usize, 8192];
    let raw = (0..shape.iter().product::<usize>())
        .map(|i| (i * 16807) as u32 as u64)
        .collect::<Vec<_>>();
    let x = upload(&g, D::I32, &shape, &raw);
    let expected = (0..shape[0])
        .map(|row| {
            raw[row * shape[1]..(row + 1) * shape[1]]
                .iter()
                .fold(0u32, |s, &x| s.wrapping_add(x as u32)) as u64
        })
        .collect::<Vec<_>>();
    let mut ordered = vec![];
    let mut parallel = vec![];
    for iteration in 0..10 {
        let order = if iteration % 2 == 0 {
            [Pref::Ordered, Pref::RequireParallel]
        } else {
            [Pref::RequireParallel, Pref::Ordered]
        };
        for pref in order {
            let start = Instant::now();
            let (out, _) = g
                .typed_reduce_axes_with_preference(
                    &x,
                    &[1],
                    false,
                    R::Sum,
                    P::Wrapping,
                    Limits::default(),
                    pref,
                )
                .unwrap();
            let elapsed = start.elapsed();
            assert_eq!(read(&g, &out), expected);
            if iteration != 0 {
                if pref == Pref::Ordered {
                    ordered.push(elapsed)
                } else {
                    parallel.push(elapsed)
                }
            }
        }
    }
    let (o, p) = (median(&mut ordered), median(&mut parallel));
    let (m, k, n) = (64usize, 65usize, 67usize);
    let a = (0..m * k)
        .map(|i| ((i % 31) as i64 - 15) as u64)
        .collect::<Vec<_>>();
    let b = (0..k * n)
        .map(|i| ((i % 13) as i64 - 6) as u64)
        .collect::<Vec<_>>();
    let ga = upload(&g, D::I64, &[m, k], &a);
    let gb = upload(&g, D::I64, &[k, n], &b);
    let gold = (0..m)
        .flat_map(|row| {
            (0..n)
                .map(|col| {
                    (0..k)
                        .map(|q| a[row * k + q].wrapping_mul(b[q * n + col]))
                        .fold(0u64, u64::wrapping_add)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut scalar = vec![];
    let mut tiled = vec![];
    for j in 0..8 {
        for path in if j % 2 == 0 {
            [true, false]
        } else {
            [false, true]
        } {
            let t = Instant::now();
            let (out, alg) = g
                .typed_matmul_with_accumulator(
                    &ga,
                    &gb,
                    P::Wrapping,
                    Limits::default(),
                    Acc::SameWidth,
                    path,
                )
                .unwrap();
            let elapsed = t.elapsed();
            assert_eq!(alg, if path { Mat::ScalarLane } else { Mat::Tile8x8 });
            assert_eq!(read(&g, &out), gold);
            if j > 0 {
                if path {
                    scalar.push(elapsed)
                } else {
                    tiled.push(elapsed)
                }
            }
        }
    }
    println!("adapter={:?}; exact resident I32 shape={shape:?} 9 warm pairs ordered median={o:?} parallel median={p:?}; I64 dimensions={m},{k},{n} 7 warm pairs scalar median={:?} tile median={:?}; host submission-to-return (no download in interval), not GPU timestamps",g.info().kind,median(&mut scalar),median(&mut tiled));
}
