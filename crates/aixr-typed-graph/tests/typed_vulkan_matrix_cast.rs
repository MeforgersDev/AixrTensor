#![cfg(feature = "vulkan")]
use aixr_typed_graph::{execute, execute_vulkan, Graph, Limits, TensorSet};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, TypedDType, TypedHostData, TypedOverflow,
    TypedReductionLimits, TypedValues, VulkanBackend,
};
use serde_json::json;

fn gpu() -> VulkanBackend {
    let i = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|i| i.kind == AdapterKind::SoftwareCpu)
        .expect("software Vulkan ICD required");
    VulkanBackend::new_expected_uuid(i.index, i.uuid, AdapterPolicy::AnyVulkan).unwrap()
}
fn narrow(n: i128, min: i128, max: i128, policy: TypedOverflow) -> Option<i128> {
    if (min..=max).contains(&n) {
        return Some(n);
    }
    match policy {
        TypedOverflow::Checked => None,
        TypedOverflow::Saturating => Some(n.clamp(min, max)),
        TypedOverflow::Wrapping => Some((n - min).rem_euclid(max - min + 1) + min),
    }
}
#[allow(clippy::too_many_arguments)]
fn oracle(
    a: &[i128],
    b: &[i128],
    m: usize,
    k: usize,
    n: usize,
    policy: TypedOverflow,
    min: i128,
    max: i128,
) -> Option<Vec<i128>> {
    let mut out = vec![];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0;
            for p in 0..k {
                let term = narrow(a[r * k + p] * b[p * n + c], min, max, policy)?;
                sum = narrow(sum + term, min, max, policy)?;
            }
            out.push(sum);
        }
    }
    Some(out)
}
const POLICIES: [TypedOverflow; 3] = [
    TypedOverflow::Checked,
    TypedOverflow::Saturating,
    TypedOverflow::Wrapping,
];
#[test]
#[ignore = "requires actual software Vulkan"]
fn exact_native_integer_matmul_matrix_tails_tiles_vectors_zero_and_batch() {
    let gpu = gpu();
    let mut successes = 0;
    let mut checked_failures = 0;
    let mut exact_elements = 0;
    let limits = TypedReductionLimits::default();
    for &(m, k, n) in &[
        (1, 1, 1),
        (1, 5, 3),
        (4, 7, 1),
        (3, 0, 5),
        (0, 4, 7),
        (4, 4, 0),
        (5, 3, 6),
        (8, 8, 8),
        (9, 13, 11),
        (17, 15, 19),
    ] {
        // deliberately exercise both scalar lanes and 8x8 shared-memory
        // tiles, including padded output lanes and K tails.
        let a: Vec<_> = (0..m * k).map(|j| ((j * 17 + 2) % 11) as i32 - 5).collect();
        let b: Vec<_> = (0..k * n).map(|j| ((j * 5 + 3) % 13) as i32 - 6).collect();
        let ae: Vec<_> = a.iter().map(|x| i128::from(*x)).collect();
        let be: Vec<_> = b.iter().map(|x| i128::from(*x)).collect();
        let ga = gpu.upload_typed(TypedHostData::I32(&a), &[m, k]).unwrap();
        let gb = gpu.upload_typed(TypedHostData::I32(&b), &[k, n]).unwrap();
        for policy in POLICIES {
            let result = gpu.typed_matmul(&ga, &gb, policy, limits).unwrap();
            let expected = oracle(
                &ae,
                &be,
                m,
                k,
                n,
                policy,
                i32::MIN as i128,
                i32::MAX as i128,
            )
            .unwrap();
            assert_eq!(result.shape(), &[m, n]);
            assert_eq!(
                gpu.download_typed(&result).unwrap(),
                TypedValues::I32(expected.iter().map(|x| *x as i32).collect())
            );
            exact_elements += expected.len();
            successes += 1;
        }
        let a: Vec<_> = (0..m * k).map(|j| ((j * 13 + 11) % 256) as u8).collect();
        let b: Vec<_> = (0..k * n).map(|j| ((j * 23 + 3) % 256) as u8).collect();
        let ae: Vec<_> = a.iter().map(|x| i128::from(*x)).collect();
        let be: Vec<_> = b.iter().map(|x| i128::from(*x)).collect();
        let ga = gpu.upload_typed(TypedHostData::U8(&a), &[m, k]).unwrap();
        let gb = gpu.upload_typed(TypedHostData::U8(&b), &[k, n]).unwrap();
        for policy in POLICIES {
            let result = gpu.typed_matmul(&ga, &gb, policy, limits);
            match oracle(&ae, &be, m, k, n, policy, 0, 255) {
                None => {
                    assert!(result.is_err());
                    checked_failures += 1;
                }
                Some(expected) => {
                    let result = result.unwrap();
                    assert_eq!(
                        gpu.download_typed(&result).unwrap(),
                        TypedValues::U8(expected.iter().map(|x| *x as u8).collect())
                    );
                    exact_elements += expected.len();
                    successes += 1;
                }
            }
        }
    }
    // Saturation/order-sensitive: widening accumulator or saturation only at
    // final output would produce a different answer, including on tiled path.
    for &(m, k, n) in &[(1, 3, 1), (9, 9, 10)] {
        let a: Vec<_> = (0..m * k)
            .map(|j| [i32::MAX, i32::MAX, -1, i32::MIN, 2][j % 5])
            .collect();
        let b: Vec<_> = (0..k * n).map(|j| [2, -1, 1, 3, -2][j % 5]).collect();
        let ga = gpu.upload_typed(TypedHostData::I32(&a), &[m, k]).unwrap();
        let gb = gpu.upload_typed(TypedHostData::I32(&b), &[k, n]).unwrap();
        let ae: Vec<_> = a.iter().map(|x| i128::from(*x)).collect();
        let be: Vec<_> = b.iter().map(|x| i128::from(*x)).collect();
        for policy in POLICIES {
            let result = gpu.typed_matmul(&ga, &gb, policy, limits);
            match oracle(
                &ae,
                &be,
                m,
                k,
                n,
                policy,
                i32::MIN as i128,
                i32::MAX as i128,
            ) {
                None => {
                    assert!(result.is_err());
                    checked_failures += 1;
                }
                Some(expected) => {
                    assert_eq!(
                        gpu.download_typed(&result.unwrap()).unwrap(),
                        TypedValues::I32(expected.iter().map(|x| *x as i32).collect())
                    );
                    exact_elements += expected.len();
                    successes += 1;
                }
            }
        }
    }
    // Independent N-D batch projection: a[2,1,9,11] x b[1,3,11,10],
    // exact outputs for six logical matrices.
    let a: Vec<_> = (0..2 * 9 * 11).map(|j| (j % 13) - 6).collect::<Vec<i32>>();
    let b: Vec<_> = (0..3 * 11 * 10).map(|j| (j % 7) - 3).collect::<Vec<i32>>();
    let ga = gpu
        .upload_typed(TypedHostData::I32(&a), &[2, 1, 9, 11])
        .unwrap();
    let gb = gpu
        .upload_typed(TypedHostData::I32(&b), &[1, 3, 11, 10])
        .unwrap();
    let mut expected = vec![];
    for i in 0..2 {
        let ae: Vec<_> = a[i * 99..(i + 1) * 99]
            .iter()
            .map(|x| i128::from(*x))
            .collect();
        for j in 0..3 {
            let be: Vec<_> = b[j * 110..(j + 1) * 110]
                .iter()
                .map(|x| i128::from(*x))
                .collect();
            expected.extend(
                oracle(
                    &ae,
                    &be,
                    9,
                    11,
                    10,
                    TypedOverflow::Checked,
                    i32::MIN as i128,
                    i32::MAX as i128,
                )
                .unwrap()
                .into_iter()
                .map(|x| x as i32),
            );
        }
    }
    let result = gpu
        .typed_matmul(&ga, &gb, TypedOverflow::Checked, limits)
        .unwrap();
    assert_eq!(result.shape(), &[2, 3, 9, 10]);
    assert_eq!(
        gpu.download_typed(&result).unwrap(),
        TypedValues::I32(expected.clone())
    );
    exact_elements += expected.len();
    successes += 1;
    let dot = gpu
        .upload_typed(TypedHostData::I32(&[16777217, 2, -3]), &[3])
        .unwrap();
    let rhs = gpu
        .upload_typed(TypedHostData::I32(&[1, 2, 3]), &[3])
        .unwrap();
    let d = gpu
        .typed_matmul(&dot, &rhs, TypedOverflow::Checked, limits)
        .unwrap();
    assert_eq!(d.shape(), &[] as &[usize]);
    assert_eq!(
        gpu.download_typed(&d).unwrap(),
        TypedValues::I32(vec![16777212])
    );
    exact_elements += 1;
    successes += 1;
    let before = gpu.stats();
    let low = TypedReductionLimits {
        max_terms_per_lane: 10,
        max_total_terms: 100,
    };
    assert!(gpu
        .validate_typed_matmul(ga.shape(), gb.shape(), TypedDType::I32, low)
        .is_err());
    assert!(gpu
        .typed_matmul(&ga, &gb, TypedOverflow::Checked, low)
        .is_err());
    assert!(gpu
        .validate_typed_matmul(&[2, 3], &[4, 2], TypedDType::I32, limits)
        .is_err());
    assert!(gpu
        .validate_typed_matmul(&[2, 3], &[3, 2], TypedDType::Bool, limits)
        .is_err());
    assert_eq!(
        gpu.stats(),
        before,
        "rejected work must not allocate or dispatch"
    );
    println!("{successes} real integer matmuls, {checked_failures} checked native failures, {exact_elements} independent exact outputs");
}
#[test]
#[ignore = "requires actual software Vulkan"]
fn native_cast_boundaries_and_typed_graph_matmul_cast_parity() {
    let gpu = gpu();
    let mut x: Vec<i32> = (-1024..=1024).collect();
    x.extend([i32::MIN, i32::MAX, -16777217, 16777217]);
    let ga = gpu
        .upload_typed(TypedHostData::I32(&x), &[x.len()])
        .unwrap();
    for policy in [TypedOverflow::Saturating, TypedOverflow::Wrapping] {
        let cast = gpu.typed_cast_integer(&ga, TypedDType::U8, policy).unwrap();
        let expected: Vec<_> = x
            .iter()
            .map(|&n| narrow(i128::from(n), 0, 255, policy).unwrap() as u8)
            .collect();
        assert_eq!(
            gpu.download_typed(&cast).unwrap(),
            TypedValues::U8(expected)
        );
        let widen = gpu
            .typed_cast_integer(&cast, TypedDType::I32, TypedOverflow::Checked)
            .unwrap();
        assert_eq!(
            gpu.download_typed(&widen).unwrap(),
            TypedValues::I32(
                x.iter()
                    .map(|&n| narrow(i128::from(n), 0, 255, policy).unwrap() as i32)
                    .collect()
            )
        );
    }
    assert!(gpu
        .typed_cast_integer(&ga, TypedDType::U8, TypedOverflow::Checked)
        .is_err());
    let gt = gpu.typed_truthy(&ga).unwrap();
    assert_eq!(
        gpu.download_typed(&gt).unwrap(),
        TypedValues::Bool(x.iter().map(|x| *x != 0).collect())
    );
    let bits = gpu
        .typed_cast_integer(&gt, TypedDType::U8, TypedOverflow::Checked)
        .unwrap();
    assert_eq!(
        gpu.download_typed(&bits).unwrap(),
        TypedValues::U8(x.iter().map(|x| u8::from(*x != 0)).collect())
    );
    let all: Vec<u8> = (0..=255).collect();
    let gu = gpu.upload_typed(TypedHostData::U8(&all), &[256]).unwrap();
    let gi = gpu
        .typed_cast_integer(&gu, TypedDType::I32, TypedOverflow::Checked)
        .unwrap();
    let roundtrip = gpu
        .typed_cast_integer(&gi, TypedDType::U8, TypedOverflow::Checked)
        .unwrap();
    assert_eq!(
        gpu.download_typed(&roundtrip).unwrap(),
        TypedValues::U8(all)
    );
    let g:Graph=serde_json::from_value(json!({
        "version":1,"inputs":[
            {"id":"a","shape":[2,3],"dtype":"i32","constant":{"dtype":"i32","values":[1,-2,3,4,5,6]}},
            {"id":"b","shape":[3,2],"dtype":"i32","constant":{"dtype":"i32","values":[7,8,9,-10,11,12]}}
        ],"nodes":[
            {"id":"c","inputs":["a","b"],"op":{"kind":"integer_matmul","overflow":"checked"}},
            {"id":"u","inputs":["c"],"op":{"kind":"cast","to":"u8","mode":"wrapping"}},
            {"id":"p","inputs":["u"],"op":{"kind":"cast","to":"bool","mode":"truthy"}},
            {"id":"i","inputs":["p"],"op":{"kind":"cast","to":"i32","mode":"exact"}},
            {"id":"alias","inputs":["i"],"op":{"kind":"cast","to":"i32","mode":"exact"}}
        ],"outputs":["c","u","p","i","alias"]
    })).unwrap();
    let l = Limits::default();
    let cpu = execute(&g, &TensorSet::new(), &l).unwrap();
    let native = execute_vulkan(&g, &TensorSet::new(), &l, &gpu, 4096).unwrap();
    assert_eq!(
        serde_json::to_value(&cpu.outputs).unwrap(),
        serde_json::to_value(&native.outputs).unwrap()
    );
    assert_eq!(native.stats.dispatches, 4);
    assert_eq!(native.stats.validation_download_bytes, 4);
    println!("{} I32 inputs, all U8 values, strict checked/sat/wrap casts and graph matmul+cast exact native outputs",x.len());
}

#[test]
#[ignore = "requires actual software Vulkan"]
fn exact_native_permute_slice_and_alias_boundaries() {
    let gpu = gpu();
    let x: Vec<i32> = (0..2 * 3 * 5).map(|n| 16777217 + n).collect();
    let src = gpu
        .upload_typed(TypedHostData::I32(&x), &[2, 3, 5])
        .unwrap();
    let perm = gpu.typed_permute(&src, &[2, 0, 1]).unwrap();
    assert_eq!(perm.shape(), &[5, 2, 3]);
    let mut expected = vec![];
    for k in 0..5 {
        for i in 0..2 {
            for j in 0..3 {
                expected.push(x[i * 15 + j * 5 + k]);
            }
        }
    }
    assert_eq!(
        gpu.download_typed(&perm).unwrap(),
        TypedValues::I32(expected)
    );
    let out = gpu.typed_slice(&perm, 0, 1, 5, 2).unwrap();
    assert_eq!(out.shape(), &[2, 2, 3]);
    let mut expected = vec![];
    for k in [1, 3] {
        for i in 0..2 {
            for j in 0..3 {
                expected.push(x[i * 15 + j * 5 + k]);
            }
        }
    }
    assert_eq!(
        gpu.download_typed(&out).unwrap(),
        TypedValues::I32(expected)
    );
    let before = gpu.stats();
    assert!(gpu.typed_permute(&src, &[2, 2, 0]).is_err());
    assert!(gpu.typed_slice(&src, 3, 0, 1, 1).is_err());
    assert!(gpu.typed_slice(&src, 1, 0, 4, 1).is_err());
    assert!(gpu.typed_slice(&src, 1, 0, 3, 0).is_err());
    let empty = gpu.typed_slice(&src, 2, 5, 5, 1).unwrap();
    assert!(empty.is_empty());
    let identity = gpu.typed_permute(&src, &[0, 1, 2]).unwrap();
    let sliced_identity = gpu.typed_slice(&src, 1, 0, 3, 1).unwrap();
    assert_eq!(
        before,
        gpu.stats(),
        "invalid/empty/identity layouts submit no native traffic"
    );
    drop(src);
    assert_eq!(
        gpu.download_typed(&identity).unwrap(),
        TypedValues::I32(x.clone())
    );
    assert_eq!(
        gpu.download_typed(&sliced_identity).unwrap(),
        TypedValues::I32(x)
    );
    let huge = gpu.typed_slice(&perm, 0, 3, 5, usize::MAX).unwrap();
    assert_eq!(huge.shape(), &[1, 2, 3]);
    let g:Graph=serde_json::from_value(json!({
        "version":1,"inputs":[{"id":"x","shape":[2,3],"dtype":"bool","constant":{"dtype":"bool","values":[true,false,false,false,true,true]}}],
        "nodes":[
            {"id":"p","inputs":["x"],"op":{"kind":"permute","axes":[1,0]}},
            {"id":"s","inputs":["p"],"op":{"kind":"slice","axis":0,"start":0,"end":3,"step":2}}
        ],"outputs":["s"]
    })).unwrap();
    let report = execute_vulkan(&g, &TensorSet::new(), &Limits::default(), &gpu, 4096).unwrap();
    assert_eq!(report.stats.dispatches, 2);
    let output = &report.outputs["s"];
    assert_eq!(output.shape, &[2, 2]);
    assert!(matches!(&output.data,aixr_typed_graph::Data::Bool(v) if v==&[true,false,false,true]));
    println!("native layout: 30 permuted, 12 sliced, 4 Bool outputs exact; alias/empty and invalid layout zero submission");
}
