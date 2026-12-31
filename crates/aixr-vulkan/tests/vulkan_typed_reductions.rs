//! Actual typed reduction dispatch with independent widened row-major oracle.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, Error, GpuTypedTensor, TypedDType,
    TypedHostData as H, TypedOverflow as P, TypedReduction as R, TypedReductionLimits as Limits,
    TypedValues as V, VulkanBackend,
};
fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, devices[index].uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    gpu
}
fn count(shape: &[usize]) -> usize {
    shape.iter().product()
}
fn coordinates(flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut coord = vec![0; shape.len()];
    let mut pos = flat;
    for i in (0..shape.len()).rev() {
        coord[i] = pos % shape[i];
        pos /= shape[i];
    }
    coord
}
fn output_shape(shape: &[usize], axes: &[usize], keepdim: bool) -> Vec<usize> {
    shape
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| {
            if axes.contains(&i) {
                keepdim.then_some(1)
            } else {
                Some(d)
            }
        })
        .collect()
}
fn lane_index(coord: &[usize], shape: &[usize], axes: &[usize]) -> usize {
    coord
        .iter()
        .zip(shape)
        .enumerate()
        .filter(|(i, _)| !axes.contains(i))
        .fold(0, |v, (_, (&c, &d))| v * d + c)
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Failure {
    Overflow,
    EmptyExtreme,
}
fn narrow(n: i128, lo: i128, hi: i128, p: P) -> Result<i128, Failure> {
    match p {
        P::Checked => {
            if n < lo || n > hi {
                Err(Failure::Overflow)
            } else {
                Ok(n)
            }
        }
        P::Saturating => Ok(n.clamp(lo, hi)),
        P::Wrapping => Ok(lo + (n - lo).rem_euclid(hi - lo + 1)),
    }
}
// Test-only independent coordinate oracle: visits original input flat order
// and updates its corresponding output lane, unlike the GPU lane-centric
// traversal. Each operation is widened in i128 before policy application.
fn oracle(
    values: &[i128],
    shape: &[usize],
    axes: &[usize],
    keepdim: bool,
    op: R,
    p: P,
    bounds: (i128, i128),
) -> Result<(Vec<usize>, Vec<i128>), Failure> {
    let (lo, hi) = bounds;
    let out_shape = output_shape(shape, axes, keepdim);
    if axes.is_empty() {
        return Ok((out_shape, values.to_vec()));
    }
    if matches!(op, R::Min | R::Max)
        && count(&out_shape) != 0
        && axes.iter().any(|&i| shape[i] == 0)
    {
        return Err(Failure::EmptyExtreme);
    }
    let initial = match op {
        R::Sum | R::Any => 0,
        R::Product | R::All => 1,
        R::Min => hi,
        R::Max => lo,
    };
    let mut out = vec![initial; count(&out_shape)];
    for (flat, &x) in values.iter().enumerate() {
        let index = lane_index(&coordinates(flat, shape), shape, axes);
        let current = out[index];
        let w = match op {
            R::Sum => current + x,
            R::Product => current * x,
            R::Min => current.min(x),
            R::Max => current.max(x),
            R::All => i128::from(current != 0 && x != 0),
            R::Any => i128::from(current != 0 || x != 0),
        };
        out[index] = narrow(w, lo, hi, p)?;
    }
    Ok((out_shape, out))
}
fn unpack(gpu: &VulkanBackend, t: &GpuTypedTensor) -> Vec<i128> {
    match gpu.download_typed(t).unwrap() {
        V::I32(v) => v.into_iter().map(i128::from).collect(),
        V::I64(v) => v.into_iter().map(i128::from).collect(),
        V::U8(v) => v.into_iter().map(i128::from).collect(),
        V::Bool(v) => v.into_iter().map(i128::from).collect(),
        _ => panic!("unexpected dtype in numeric reduction fixture"),
    }
}
const OPS: [R; 4] = [R::Sum, R::Product, R::Min, R::Max];
const POLICIES: [P; 3] = [P::Checked, P::Saturating, P::Wrapping];

#[test]
#[ignore = "requires real Vulkan ICD"]
fn multidimensional_numeric_reductions_match_independent_coordinate_oracle() {
    let gpu = backend();
    let workloads: Vec<(Vec<usize>, Vec<usize>, bool)> = vec![
        (vec![], vec![], false),
        (vec![2, 3, 4], vec![2, 0], false),
        (vec![2, 3, 4], vec![0, 2], true),
        (vec![3, 5], vec![1], false),
        (vec![2, 1, 3, 5], vec![1, 3], true),
        (vec![7, 65], vec![0], false),
        (vec![2, 65, 3], vec![1], true),
        (vec![3, 2, 4], vec![2, 1, 0], false),
        (vec![2, 3, 4], vec![], true),
        (vec![2, 0, 3], vec![1], false),
        (vec![2, 0, 3], vec![0], false),
        (vec![0, 2], vec![1], true),
    ];
    let edges = [i32::MIN, i32::MAX, -16777217, 16777217, -3, -1, 0, 1, 2, 3];
    let mut exact_values = 0;
    let mut cases = 0;
    let mut expected_overflow = 0;
    let mut empty_extreme = 0;
    for (shape, axes, keep) in workloads {
        let n = count(&shape);
        // Two data patterns: full-width extrema for numerical stress;
        // low magnitude values ensure checked arithmetic successes too.
        for large in [false, true] {
            let i32_values: Vec<_> = (0..n)
                .map(|i| {
                    if large {
                        edges[(i * 7 + 3) % edges.len()]
                    } else {
                        ((i * 7 + 3) % 3) as i32 - 1
                    }
                })
                .collect();
            let u8_values: Vec<_> = (0..n)
                .map(|i| {
                    if large {
                        ((i * 113 + 71) % 256) as u8
                    } else {
                        ((i * 7 + 3) % 2) as u8
                    }
                })
                .collect();
            let i32_wide: Vec<_> = i32_values.iter().map(|&x| i128::from(x)).collect();
            let u8_wide: Vec<_> = u8_values.iter().map(|&x| i128::from(x)).collect();
            let ints = gpu.upload_typed(H::I32(&i32_values), &shape).unwrap();
            let bytes = gpu.upload_typed(H::U8(&u8_values), &shape).unwrap();
            for (tensor, data, lo, hi) in [
                (
                    &ints,
                    i32_wide.as_slice(),
                    i32::MIN as i128,
                    i32::MAX as i128,
                ),
                (&bytes, u8_wide.as_slice(), 0, 255),
            ] {
                for op in OPS {
                    for p in POLICIES {
                        let expected = oracle(data, &shape, &axes, keep, op, p, (lo, hi));
                        let actual =
                            gpu.typed_reduce_axes(tensor, &axes, keep, op, p, Limits::default());
                        cases += 1;
                        match expected {
                            Ok((shape, values)) => {
                                let out = actual.unwrap();
                                assert_eq!(out.shape(), shape);
                                assert_eq!(out.dtype(), tensor.dtype());
                                assert_eq!(unpack(&gpu, &out), values, "{op:?}/{p:?}");
                                exact_values += values.len();
                            }
                            Err(Failure::Overflow) => {
                                assert!(matches!(actual, Err(Error::TypedIntegerOverflow)));
                                expected_overflow += 1;
                            }
                            Err(Failure::EmptyExtreme) => {
                                assert!(matches!(actual, Err(Error::InvalidShape(_))));
                                empty_extreme += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    assert_eq!(cases, 576);
    assert!(expected_overflow > 0 && empty_extreme > 0);
    eprintln!("native typed reductions: {cases} cases, {exact_values} exact successful values, {expected_overflow} checked overflow cases, {empty_extreme} empty extrema rejections");
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn bool_reductions_and_empty_axes_alias() {
    let gpu = backend();
    let shape = [2, 3, 65];
    let vals: Vec<_> = (0..count(&shape)).map(|i| i % 11 != 0).collect();
    let wide: Vec<_> = vals.iter().map(|&x| i128::from(x)).collect();
    let a = gpu.upload_typed(H::Bool(&vals), &shape).unwrap();
    let mut comparisons = 0;
    for axes in [vec![0], vec![1], vec![2], vec![2, 0], vec![0, 1, 2], vec![]] {
        for keepdim in [false, true] {
            for op in [R::All, R::Any] {
                let (shape, expected) =
                    oracle(&wide, &shape, &axes, keepdim, op, P::Wrapping, (0, 1)).unwrap();
                let result = gpu
                    .typed_reduce_axes(&a, &axes, keepdim, op, P::Wrapping, Limits::default())
                    .unwrap();
                assert_eq!(result.shape(), shape);
                assert_eq!(unpack(&gpu, &result), expected);
                comparisons += expected.len();
            }
        }
    }
    let e = gpu.upload_typed(H::Bool(&[]), &[2, 0, 3]).unwrap();
    for (op, identity) in [(R::All, 1), (R::Any, 0)] {
        let out = gpu
            .typed_reduce(&e, Some(1), op, P::Wrapping, Limits::default())
            .unwrap();
        assert_eq!(out.shape(), [2, 3]);
        assert_eq!(unpack(&gpu, &out), vec![identity; 6]);
    }
    let stats = gpu.stats();
    let alias = gpu
        .typed_reduce_axes(
            &a,
            &[],
            false,
            R::All,
            P::Wrapping,
            Limits {
                max_terms_per_lane: 0,
                max_total_terms: 0,
            },
        )
        .unwrap();
    assert_eq!(stats, gpu.stats());
    assert_eq!(alias.dtype(), TypedDType::Bool);
    assert_eq!(gpu.memory_usage().tensor.live_allocations, 2); // a, empty e; alias adds none
    eprintln!("Bool native reductions: {comparisons} exact output values");
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn exact_order_matters_checked_saturation_wrap_and_zero_after_overflow() {
    let gpu = backend();
    // Lanes are columns; each reduced sequence is rows, in original row-major
    // order, not a sorted or commutatively combined wider final accumulation.
    let v = [i32::MAX, i32::MAX, 1, 2, -1, 0];
    let a = gpu.upload_typed(H::I32(&v), &[3, 2]).unwrap();
    let baseline = gpu.memory_usage().total.live_bytes;
    let start = gpu.stats();
    assert!(matches!(
        gpu.typed_reduce(&a, Some(0), R::Sum, P::Checked, Limits::default()),
        Err(Error::TypedIntegerOverflow)
    ));
    assert_eq!(
        gpu.stats().validation_download_bytes - start.validation_download_bytes,
        4
    );
    assert_eq!(gpu.memory_usage().total.live_bytes, baseline);
    let sat = gpu
        .typed_reduce(&a, Some(0), R::Sum, P::Saturating, Limits::default())
        .unwrap();
    assert_eq!(
        unpack(&gpu, &sat),
        [i128::from(i32::MAX - 1), i128::from(i32::MAX)]
    );
    let wrap = gpu
        .typed_reduce(&a, Some(0), R::Sum, P::Wrapping, Limits::default())
        .unwrap();
    assert_eq!(
        unpack(&gpu, &wrap),
        [i128::from(i32::MAX), i128::from(i32::MIN + 1)]
    );
    // Exact product [MAX,2,0] is zero only after an intermediate overflow.
    assert!(matches!(
        gpu.typed_reduce(&a, Some(0), R::Product, P::Checked, Limits::default()),
        Err(Error::TypedIntegerOverflow)
    ));
    let p = gpu
        .typed_reduce(&a, Some(0), R::Product, P::Saturating, Limits::default())
        .unwrap();
    assert_eq!(unpack(&gpu, &p), [-i128::from(i32::MAX), 0]);
    let x = gpu
        .upload_typed(
            H::I32(&[16777217, -16777216, 16777217, -16777216]),
            &[2, 1, 2],
        )
        .unwrap();
    let first = gpu
        .typed_reduce_axes(&x, &[2, 0], false, R::Sum, P::Checked, Limits::default())
        .unwrap();
    let second = gpu
        .typed_reduce_axes(&x, &[0, 2], false, R::Sum, P::Checked, Limits::default())
        .unwrap();
    assert_eq!(unpack(&gpu, &first), [2]);
    assert_eq!(unpack(&gpu, &second), [2]);
    // UInt accumulation observes the same per-step overflow semantics.
    let u = gpu.upload_typed(H::U8(&[255, 2, 0]), &[3]).unwrap();
    assert!(matches!(
        gpu.typed_reduce(&u, None, R::Product, P::Checked, Limits::default()),
        Err(Error::TypedIntegerOverflow)
    ));
    assert_eq!(
        unpack(
            &gpu,
            &gpu.typed_reduce(&u, None, R::Product, P::Saturating, Limits::default())
                .unwrap()
        ),
        [0]
    );
    assert_eq!(
        unpack(
            &gpu,
            &gpu.typed_reduce(&u, None, R::Sum, P::Wrapping, Limits::default())
                .unwrap()
        ),
        [1]
    );
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn reduction_preflight_bounds_and_foreign_context_before_traffic() {
    let gpu = backend();
    let a = gpu.upload_typed(H::I32(&[1; 15]), &[3, 5]).unwrap();
    let other = backend();
    let foreign = other.upload_typed(H::I32(&[1; 15]), &[3, 5]).unwrap();
    let baseline = gpu.stats();
    for axes in [&[0, 0][..], &[2][..]] {
        assert!(gpu
            .typed_reduce_axes(&a, axes, true, R::Sum, P::Checked, Limits::default())
            .is_err());
    }
    assert!(gpu
        .typed_reduce(&a, Some(1), R::All, P::Wrapping, Limits::default())
        .is_err());
    assert!(gpu
        .typed_reduce(
            &a,
            Some(1),
            R::Sum,
            P::Wrapping,
            Limits {
                max_terms_per_lane: 4,
                max_total_terms: 100
            }
        )
        .is_err());
    assert!(gpu
        .typed_reduce(
            &a,
            Some(1),
            R::Sum,
            P::Wrapping,
            Limits {
                max_terms_per_lane: 5,
                max_total_terms: 14
            }
        )
        .is_err());
    assert!(matches!(
        gpu.typed_reduce(&foreign, Some(1), R::Sum, P::Wrapping, Limits::default()),
        Err(Error::ForeignBuffer)
    ));
    assert_eq!(gpu.stats(), baseline);
    let (shape, terms) = gpu
        .validate_typed_reduction(
            &[3, 5],
            TypedDType::I32,
            &[1],
            true,
            R::Sum,
            Limits {
                max_terms_per_lane: 5,
                max_total_terms: 15,
            },
        )
        .unwrap();
    assert_eq!(shape, [3, 1]);
    assert_eq!(terms, 15);
    let result = gpu
        .typed_reduce_axes(
            &a,
            &[1],
            true,
            R::Sum,
            P::Checked,
            Limits {
                max_terms_per_lane: 5,
                max_total_terms: 15,
            },
        )
        .unwrap();
    assert_eq!(unpack(&gpu, &result), [5, 5, 5]);
}
