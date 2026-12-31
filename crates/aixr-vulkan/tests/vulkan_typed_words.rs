//! Native typed Vulkan arithmetic against independent i128/coordinate oracles.
//! Software Vulkan is actual dispatch, not physical GPU qualification.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, Error, GpuTypedTensor,
    MemoryBudget, TypedArithmetic as A, TypedCompare as C, TypedDType, TypedHostData as H,
    TypedLogical as L, TypedOverflow as P, TypedUnary as U, TypedValues as V, VulkanBackend,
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
    eprintln!(
        "typed native adapter {} {:?} {:?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().uuid
    );
    gpu
}
fn i32_out(gpu: &VulkanBackend, t: &GpuTypedTensor) -> Vec<i32> {
    match gpu.download_typed(t).unwrap() {
        V::I32(v) => v,
        _ => panic!("typed I32 result was not I32"),
    }
}
fn u8_out(gpu: &VulkanBackend, t: &GpuTypedTensor) -> Vec<u8> {
    match gpu.download_typed(t).unwrap() {
        V::U8(v) => v,
        _ => panic!("typed U8 result was not U8"),
    }
}
fn bool_out(gpu: &VulkanBackend, t: &GpuTypedTensor) -> Vec<bool> {
    match gpu.download_typed(t).unwrap() {
        V::Bool(v) => v,
        _ => panic!("typed Bool result was not Bool"),
    }
}
fn widened(op: A, a: i128, b: i128) -> Option<i128> {
    Some(match op {
        A::Add => a + b,
        A::Sub => a - b,
        A::Mul => a * b,
        A::Div => {
            if b == 0 {
                return None;
            } else {
                a / b
            }
        }
        A::Rem => {
            if b == 0 {
                return None;
            } else {
                a % b
            }
        }
        A::Min => a.min(b),
        A::Max => a.max(b),
    })
}
fn narrow(v: i128, lo: i128, hi: i128, p: P) -> Option<i128> {
    Some(match p {
        P::Checked if v < lo || v > hi => return None,
        P::Checked => v,
        P::Saturating => v.clamp(lo, hi),
        P::Wrapping => lo + (v - lo).rem_euclid(hi - lo + 1),
    })
}
fn cmp(op: C, a: i128, b: i128) -> bool {
    match op {
        C::Eq => a == b,
        C::Ne => a != b,
        C::Lt => a < b,
        C::Le => a <= b,
        C::Gt => a > b,
        C::Ge => a >= b,
    }
}
const OPS: [A; 7] = [A::Add, A::Sub, A::Mul, A::Div, A::Rem, A::Min, A::Max];
const POLICIES: [P; 3] = [P::Checked, P::Saturating, P::Wrapping];
const COMPARES: [C; 6] = [C::Eq, C::Ne, C::Lt, C::Le, C::Gt, C::Ge];

#[test]
#[ignore = "requires a real Vulkan ICD"]
fn i32_extrema_arithmetic_and_comparisons_match_widened_oracle() {
    let gpu = backend();
    let edges = [
        i32::MIN,
        i32::MIN + 1,
        -2_147_483_000,
        -65537,
        -46341,
        -257,
        -1,
        0,
        1,
        257,
        46341,
        65537,
        16_777_217,
        2_147_483_000,
        i32::MAX - 1,
        i32::MAX,
    ];
    let mut pairs: Vec<(i32, i32)> = edges
        .iter()
        .flat_map(|&a| edges.iter().map(move |&b| (a, b)))
        .collect();
    // Independent deterministic high-bit pairs exercise signed arithmetic
    // beyond the exactly-representable F32 range.
    let mut state = 0x92de19a1u32;
    for _ in 0..2048 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let a = state as i32;
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        pairs.push((a, state as i32));
    }
    let mut tested = 0;
    for op in OPS {
        for p in POLICIES {
            let mut aa = vec![];
            let mut bb = vec![];
            let mut expected = vec![];
            let mut overflow_pairs = vec![];
            for &(a, b) in &pairs {
                if let Some(w) = widened(op, a as i128, b as i128) {
                    if let Some(n) = narrow(w, i32::MIN as i128, i32::MAX as i128, p) {
                        aa.push(a);
                        bb.push(b);
                        expected.push(n as i32);
                    } else {
                        overflow_pairs.push((a, b));
                    }
                }
            }
            let ta = gpu.upload_typed(H::I32(&aa), &[aa.len()]).unwrap();
            let tb = gpu.upload_typed(H::I32(&bb), &[bb.len()]).unwrap();
            let out = gpu.typed_arithmetic(op, p, &ta, &tb).unwrap();
            assert_eq!(i32_out(&gpu, &out), expected, "{op:?}/{p:?}");
            tested += expected.len();
            if !overflow_pairs.is_empty() {
                assert_eq!(p, P::Checked);
                let a: Vec<_> = overflow_pairs.iter().map(|x| x.0).collect();
                let b: Vec<_> = overflow_pairs.iter().map(|x| x.1).collect();
                let ta = gpu.upload_typed(H::I32(&a), &[a.len()]).unwrap();
                let tb = gpu.upload_typed(H::I32(&b), &[b.len()]).unwrap();
                assert!(matches!(
                    gpu.typed_arithmetic(op, p, &ta, &tb),
                    Err(Error::TypedIntegerOverflow)
                ));
                tested += a.len();
            }
        }
    }
    let aa: Vec<_> = pairs.iter().map(|x| x.0).collect();
    let bb: Vec<_> = pairs.iter().map(|x| x.1).collect();
    let ta = gpu.upload_typed(H::I32(&aa), &[aa.len()]).unwrap();
    let tb = gpu.upload_typed(H::I32(&bb), &[bb.len()]).unwrap();
    for op in COMPARES {
        let expected: Vec<_> = pairs
            .iter()
            .map(|&(a, b)| cmp(op, a as i128, b as i128))
            .collect();
        let out = gpu.typed_compare(op, &ta, &tb).unwrap();
        assert_eq!(out.dtype(), TypedDType::Bool);
        assert_eq!(bool_out(&gpu, &out), expected);
        tested += expected.len();
    }
    for p in POLICIES {
        for op in [U::Neg, U::Abs] {
            let expected: Vec<_> = edges
                .iter()
                .filter_map(|&a| {
                    let w = if op == U::Neg {
                        -(a as i128)
                    } else {
                        (a as i128).abs()
                    };
                    narrow(w, i32::MIN as i128, i32::MAX as i128, p).map(|v| (a, v as i32))
                })
                .collect();
            let source: Vec<_> = expected.iter().map(|x| x.0).collect();
            let t = gpu.upload_typed(H::I32(&source), &[source.len()]).unwrap();
            assert_eq!(
                i32_out(&gpu, &gpu.typed_unary(op, p, &t).unwrap()),
                expected.iter().map(|x| x.1).collect::<Vec<_>>()
            );
            tested += source.len();
        }
    }
    drop((ta, tb));
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    eprintln!("I32 native independent arithmetic/compare cases={tested}");
}

#[test]
#[ignore = "requires a real Vulkan ICD"]
fn exhaustive_u8_pairs_and_canonical_boolean_work() {
    let gpu = backend();
    // All 65,536 byte pairs; each individual operation tested independently,
    // including all overflow policies and comparison relations.
    let pairs: Vec<_> = (0u8..=255)
        .flat_map(|a| (0u8..=255).map(move |b| (a, b)))
        .collect();
    let mut tested = 0;
    for op in OPS {
        for p in POLICIES {
            let mut aa = vec![];
            let mut bb = vec![];
            let mut expected = vec![];
            let mut bad = vec![];
            for &(a, b) in &pairs {
                if let Some(w) = widened(op, a as i128, b as i128) {
                    if let Some(n) = narrow(w, 0, 255, p) {
                        aa.push(a);
                        bb.push(b);
                        expected.push(n as u8)
                    } else {
                        bad.push((a, b));
                    }
                }
            }
            let ta = gpu.upload_typed(H::U8(&aa), &[aa.len()]).unwrap();
            let tb = gpu.upload_typed(H::U8(&bb), &[bb.len()]).unwrap();
            let out = gpu.typed_arithmetic(op, p, &ta, &tb).unwrap();
            assert_eq!(u8_out(&gpu, &out), expected, "{op:?}/{p:?}");
            assert_eq!(out.resident_bytes(), out.logical_bytes().div_ceil(4) * 4);
            tested += expected.len();
            if !bad.is_empty() {
                let a: Vec<_> = bad.iter().map(|x| x.0).collect();
                let b: Vec<_> = bad.iter().map(|x| x.1).collect();
                let ta = gpu.upload_typed(H::U8(&a), &[a.len()]).unwrap();
                let tb = gpu.upload_typed(H::U8(&b), &[b.len()]).unwrap();
                assert!(matches!(
                    gpu.typed_arithmetic(op, p, &ta, &tb),
                    Err(Error::TypedIntegerOverflow)
                ));
                tested += a.len();
            }
        }
    }
    let aa: Vec<_> = pairs.iter().map(|x| x.0).collect();
    let bb: Vec<_> = pairs.iter().map(|x| x.1).collect();
    let a = gpu.upload_typed(H::U8(&aa), &[256, 256]).unwrap();
    let b = gpu.upload_typed(H::U8(&bb), &[256, 256]).unwrap();
    for op in COMPARES {
        let expected: Vec<_> = pairs
            .iter()
            .map(|&(a, b)| cmp(op, a as i128, b as i128))
            .collect();
        assert_eq!(
            bool_out(&gpu, &gpu.typed_compare(op, &a, &b).unwrap()),
            expected
        );
        tested += expected.len();
    }
    let a = gpu.upload_typed(H::Bool(&[false, true]), &[2, 1]).unwrap();
    let b = gpu.upload_typed(H::Bool(&[false, true]), &[1, 2]).unwrap();
    for op in [L::And, L::Or, L::Xor] {
        let result = gpu.typed_logical(op, &a, &b).unwrap();
        let expected: Vec<_> = [false, true]
            .into_iter()
            .flat_map(|a| {
                [false, true].into_iter().map(move |b| match op {
                    L::And => a && b,
                    L::Or => a || b,
                    L::Xor => a ^ b,
                })
            })
            .collect();
        assert_eq!(bool_out(&gpu, &result), expected);
    }
    assert_eq!(bool_out(&gpu, &gpu.typed_not(&a).unwrap()), [true, false]);
    assert_eq!(
        bool_out(&gpu, &gpu.typed_compare(C::Ne, &a, &b).unwrap()),
        [false, true, true, false]
    );
    assert_eq!(
        bool_out(&gpu, &gpu.typed_compare(C::Eq, &a, &b).unwrap()),
        [true, false, false, true]
    );
    eprintln!("exhaustive U8 native arithmetic/compare checks={tested}");
}

#[test]
#[ignore = "requires a real Vulkan ICD"]
fn checked_error_atomic_reduction_and_recovery_no_output_leak() {
    let gpu = backend();
    // Errors in different workgroups; final invalid lane is not lane zero.
    let mut a = vec![3i32; 197];
    let mut b = vec![1i32; 197];
    a[130] = i32::MIN;
    b[130] = -1;
    let ta = gpu.upload_typed(H::I32(&a), &[197]).unwrap();
    let tb = gpu.upload_typed(H::I32(&b), &[197]).unwrap();
    let baseline = gpu.memory_usage().device.live_bytes;
    let start = gpu.stats();
    assert!(matches!(
        gpu.typed_arithmetic(A::Div, P::Checked, &ta, &tb),
        Err(Error::TypedIntegerOverflow)
    ));
    assert_eq!(gpu.memory_usage().device.live_bytes, baseline);
    assert_eq!(
        gpu.stats().validation_download_bytes - start.validation_download_bytes,
        4
    );
    let wrap = gpu.typed_arithmetic(A::Div, P::Wrapping, &ta, &tb).unwrap();
    assert_eq!(i32_out(&gpu, &wrap)[130], i32::MIN);
    let sat = gpu
        .typed_arithmetic(A::Div, P::Saturating, &ta, &tb)
        .unwrap();
    assert_eq!(i32_out(&gpu, &sat)[130], i32::MAX);
    let rem = gpu.typed_arithmetic(A::Rem, P::Checked, &ta, &tb).unwrap();
    assert_eq!(i32_out(&gpu, &rem)[130], 0);
    let mut b_zero = b.clone();
    b_zero[196] = 0;
    let tz = gpu.upload_typed(H::I32(&b_zero), &[197]).unwrap();
    for p in POLICIES {
        for op in [A::Div, A::Rem] {
            assert!(matches!(
                gpu.typed_arithmetic(op, p, &ta, &tz),
                Err(Error::TypedZeroDivisor)
            ));
        }
    }
    let bad = gpu.upload_typed(H::I32(&[i32::MIN]), &[]).unwrap();
    for op in [U::Neg, U::Abs] {
        assert!(matches!(
            gpu.typed_unary(op, P::Checked, &bad),
            Err(Error::TypedIntegerOverflow)
        ));
        assert_eq!(
            i32_out(&gpu, &gpu.typed_unary(op, P::Wrapping, &bad).unwrap()),
            [i32::MIN]
        );
        assert_eq!(
            i32_out(&gpu, &gpu.typed_unary(op, P::Saturating, &bad).unwrap()),
            [i32::MAX]
        );
    }
    let byte = gpu.upload_typed(H::U8(&[255]), &[]).unwrap();
    assert!(matches!(
        gpu.typed_unary(U::Neg, P::Checked, &byte),
        Err(Error::TypedIntegerOverflow)
    ));
    assert_eq!(
        u8_out(&gpu, &gpu.typed_unary(U::Neg, P::Wrapping, &byte).unwrap()),
        [1]
    );
    assert_eq!(
        u8_out(
            &gpu,
            &gpu.typed_unary(U::Neg, P::Saturating, &byte).unwrap()
        ),
        [0]
    );
    for p in POLICIES {
        assert_eq!(
            u8_out(&gpu, &gpu.typed_unary(U::Abs, p, &byte).unwrap()),
            [255]
        );
    }
    let bzero = gpu.upload_typed(H::U8(&[0]), &[]).unwrap();
    for p in POLICIES {
        for op in [A::Div, A::Rem] {
            assert!(matches!(
                gpu.typed_arithmetic(op, p, &byte, &bzero),
                Err(Error::TypedZeroDivisor)
            ));
        }
    }
    drop((ta, tb, tz, wrap, sat, rem, bad, byte, bzero));
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires a real Vulkan ICD"]
fn resident_nd_broadcast_chain_and_exact_traffic() {
    let gpu = backend();
    let a = [-16_777_217, 1, 2, 16_777_217, 4, -5];
    let b = [0, 2, -3, 7];
    let start = gpu.stats();
    let a_gpu = gpu.upload_typed(H::I32(&a), &[2, 1, 3]).unwrap();
    let b_gpu = gpu.upload_typed(H::I32(&b), &[1, 4, 1]).unwrap();
    let sum = gpu
        .typed_arithmetic(A::Add, P::Wrapping, &a_gpu, &b_gpu)
        .unwrap();
    let two = gpu.upload_typed(H::I32(&[2]), &[]).unwrap();
    let product = gpu
        .typed_arithmetic(A::Mul, P::Checked, &sum, &two)
        .unwrap();
    let positive = gpu.typed_compare(C::Gt, &product, &two).unwrap();
    let reshaped = gpu.typed_reshape(&positive, &[8, 3]).unwrap();
    let not = gpu.typed_not(&reshaped).unwrap();
    let singleton = gpu.upload_typed(H::Bool(&[true]), &[1]).unwrap();
    let broadcast = gpu.typed_broadcast(&singleton, &[8, 3]).unwrap();
    let answer = gpu.typed_logical(L::And, &not, &broadcast).unwrap();
    let mid = gpu.stats();
    assert_eq!(mid.dispatches - start.dispatches, 6); // reshape is pure metadata
    assert_eq!(mid.tensor_upload_bytes - start.tensor_upload_bytes, 48);
    assert_eq!(mid.download_bytes - start.download_bytes, 4); // checked status only
    assert_eq!(
        mid.validation_download_bytes - start.validation_download_bytes,
        4
    );
    let mut expected = Vec::new();
    for i in 0..2 {
        for bias in b {
            for k in 0..3 {
                expected.push(((a[i * 3 + k] + bias) * 2) <= 2);
            }
        }
    }
    assert_eq!(answer.shape(), [8, 3]);
    assert_eq!(answer.logical_bytes(), 24);
    assert_eq!(answer.resident_bytes(), 24);
    assert_eq!(bool_out(&gpu, &answer), expected);
    assert_eq!(gpu.stats().download_bytes - start.download_bytes, 28);
    // Confirm the resident values did not escape to CPU or mutate inputs.
    assert_eq!(i32_out(&gpu, &a_gpu), a);
    assert_eq!(i32_out(&gpu, &b_gpu), b);
}

#[test]
#[ignore = "requires a real Vulkan ICD"]
fn shape_empty_context_and_budget_fail_before_traffic() {
    let gpu = backend();
    let other = backend();
    let a = gpu.upload_typed(H::I32(&[]), &[0, 3]).unwrap();
    let b = gpu.upload_typed(H::I32(&[1, 2, 3]), &[1, 3]).unwrap();
    let before = gpu.stats();
    let empty = gpu.typed_arithmetic(A::Div, P::Checked, &a, &b).unwrap();
    assert_eq!(empty.shape(), [0, 3]);
    assert_eq!(i32_out(&gpu, &empty), vec![]);
    assert_eq!(gpu.stats(), before);
    assert!(gpu.upload_typed(H::I32(&[1]), &[2]).is_err());
    assert!(gpu.validate_typed_shape(&[1; 17]).is_err());
    assert!(gpu
        .validate_typed_shape(&[0, u32::MAX as usize, 2])
        .is_err());
    assert!(gpu.typed_broadcast(&b, &[2]).is_err());
    assert!(gpu.typed_reshape(&b, &[1, 2]).is_err());
    let c = gpu.upload_typed(H::I32(&[1, 2]), &[2]).unwrap();
    let z = gpu.upload_typed(H::U8(&[1, 2]), &[2]).unwrap();
    let mask = gpu.upload_typed(H::Bool(&[true, false]), &[2]).unwrap();
    let foreign = other.upload_typed(H::I32(&[1, 2]), &[2]).unwrap();
    let before = gpu.stats();
    assert!(gpu.typed_arithmetic(A::Add, P::Checked, &c, &z).is_err());
    assert!(gpu
        .typed_arithmetic(A::Add, P::Checked, &mask, &mask)
        .is_err());
    assert!(gpu.typed_compare(C::Gt, &mask, &mask).is_err());
    assert!(gpu.typed_not(&c).is_err());
    assert!(matches!(
        gpu.typed_arithmetic(A::Add, P::Checked, &c, &foreign),
        Err(Error::ForeignBuffer)
    ));
    assert!(gpu.typed_arithmetic(A::Add, P::Wrapping, &c, &b).is_err());
    assert_eq!(gpu.stats(), before);
    let limited = VulkanBackend::open_with_memory_budget(
        AdapterSelector::Index(gpu.info().index),
        AdapterPolicy::AnyVulkan,
        MemoryBudget {
            max_device_bytes: 4,
            max_staging_bytes: 128,
            max_total_bytes: 132,
            max_allocations: 8,
        },
    )
    .unwrap();
    assert!(limited.upload_typed(H::I32(&[1, 2]), &[2]).is_err());
    assert_eq!(limited.stats().tensor_upload_bytes, 0);
    assert_eq!(limited.memory_usage().total.live_bytes, 0);
}
