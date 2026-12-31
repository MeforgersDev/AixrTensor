#![cfg(feature = "vulkan")]
use aixr_typed_graph::{execute, execute_vulkan, Graph, Limits, TensorSet};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, TypedArithmetic, TypedCompare, TypedDType,
    TypedHostData, TypedOverflow, TypedReduction, TypedReductionLimits, TypedUnary, TypedValues,
    VulkanBackend,
};
use serde_json::json;
fn gpu() -> VulkanBackend {
    let info = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|i| i.kind == AdapterKind::SoftwareCpu)
        .expect("software Vulkan ICD required");
    let gpu =
        VulkanBackend::new_expected_uuid(info.index, info.uuid, AdapterPolicy::AnyVulkan).unwrap();
    assert_eq!(gpu.info().shader_int64, info.shader_int64);
    assert!(
        gpu.info().shader_int64,
        "I64 qualification requires advertised native shaderInt64"
    );
    gpu
}
const POLICIES: [TypedOverflow; 3] = [
    TypedOverflow::Checked,
    TypedOverflow::Saturating,
    TypedOverflow::Wrapping,
];
fn narrow(x: i128, min: i128, max: i128, p: TypedOverflow) -> Option<i128> {
    match p {
        TypedOverflow::Checked => {
            if (min..=max).contains(&x) {
                Some(x)
            } else {
                None
            }
        }
        TypedOverflow::Saturating => Some(x.clamp(min, max)),
        TypedOverflow::Wrapping => Some((x - min).rem_euclid(max - min + 1) + min),
    }
}
fn narrow_i64(x: i128, p: TypedOverflow) -> Option<i64> {
    narrow(x, i64::MIN as i128, i64::MAX as i128, p).map(|x| x as i64)
}
fn oracle(a: i64, b: i64, op: TypedArithmetic, p: TypedOverflow) -> Option<i64> {
    let (a, b) = (i128::from(a), i128::from(b));
    let value = match op {
        TypedArithmetic::Add => a + b,
        TypedArithmetic::Sub => a - b,
        TypedArithmetic::Mul => a * b,
        TypedArithmetic::Div if b != 0 => a / b,
        TypedArithmetic::Rem if b != 0 => a % b,
        TypedArithmetic::Min => a.min(b),
        TypedArithmetic::Max => a.max(b),
        _ => return None,
    };
    narrow_i64(value, p)
}
#[test]
#[ignore = "requires actual software Vulkan with shaderInt64"]
fn native_i64_all_exact_arithmetic_comparison_unary_and_quotient_edges() {
    let gpu = gpu();
    let x = [
        i64::MIN,
        i64::MIN + 1,
        -(1 << 62),
        -3037000500,
        -9007199254740993,
        -4294967297,
        -256,
        -2,
        -1,
        0,
        1,
        2,
        255,
        4294967297,
        9007199254740993,
        3037000500,
        1 << 62,
        i64::MAX - 1,
        i64::MAX,
    ];
    let mut av = vec![];
    let mut bv = vec![];
    for &a in &x {
        for &b in &x {
            av.push(a);
            bv.push(b);
        }
    }
    let mut count = 0;
    let mut failures = 0;
    for op in [
        TypedArithmetic::Add,
        TypedArithmetic::Sub,
        TypedArithmetic::Mul,
        TypedArithmetic::Div,
        TypedArithmetic::Rem,
        TypedArithmetic::Min,
        TypedArithmetic::Max,
    ] {
        for p in POLICIES {
            let mut a_valid = vec![];
            let mut b_valid = vec![];
            let mut expected = vec![];
            let mut a_invalid = vec![];
            let mut b_invalid = vec![];
            for (&a, &b) in av.iter().zip(&bv) {
                match oracle(a, b, op, p) {
                    Some(value) => {
                        a_valid.push(a);
                        b_valid.push(b);
                        expected.push(value);
                    }
                    None => {
                        a_invalid.push(a);
                        b_invalid.push(b);
                    }
                }
            }
            let a = gpu
                .upload_typed(TypedHostData::I64(&a_valid), &[a_valid.len()])
                .unwrap();
            let b = gpu
                .upload_typed(TypedHostData::I64(&b_valid), &[b_valid.len()])
                .unwrap();
            assert_eq!(a.resident_bytes(), a_valid.len() as u64 * 8);
            assert_eq!(a.len(), a_valid.len());
            let result = gpu.typed_arithmetic(op, p, &a, &b).unwrap();
            assert_eq!(
                gpu.download_typed(&result).unwrap(),
                TypedValues::I64(expected.clone())
            );
            count += expected.len();
            if !a_invalid.is_empty() {
                let a = gpu
                    .upload_typed(TypedHostData::I64(&a_invalid), &[a_invalid.len()])
                    .unwrap();
                let b = gpu
                    .upload_typed(TypedHostData::I64(&b_invalid), &[b_invalid.len()])
                    .unwrap();
                assert!(gpu.typed_arithmetic(op, p, &a, &b).is_err());
                failures += a_invalid.len();
            }
        }
    }
    let a = gpu
        .upload_typed(TypedHostData::I64(&x), &[x.len(), 1])
        .unwrap();
    let b = gpu
        .upload_typed(TypedHostData::I64(&x), &[1, x.len()])
        .unwrap();
    for op in [
        TypedCompare::Eq,
        TypedCompare::Ne,
        TypedCompare::Lt,
        TypedCompare::Le,
        TypedCompare::Gt,
        TypedCompare::Ge,
    ] {
        let r = gpu.typed_compare(op, &a, &b).unwrap();
        assert_eq!(r.shape(), &[x.len(), x.len()]);
        assert_eq!(
            r.resident_bytes(),
            (x.len() * x.len()).div_ceil(4) as u64 * 4
        );
        let expected: Vec<_> = av
            .iter()
            .zip(&bv)
            .map(|(&a, &b)| match op {
                TypedCompare::Eq => a == b,
                TypedCompare::Ne => a != b,
                TypedCompare::Lt => a < b,
                TypedCompare::Le => a <= b,
                TypedCompare::Gt => a > b,
                TypedCompare::Ge => a >= b,
            })
            .collect();
        assert_eq!(
            gpu.download_typed(&r).unwrap(),
            TypedValues::Bool(expected.clone())
        );
        count += expected.len();
    }
    for op in [TypedUnary::Neg, TypedUnary::Abs] {
        for p in POLICIES {
            let r = gpu.typed_unary(op, p, &a);
            let expected: Option<Vec<_>> = x
                .iter()
                .map(|&v| {
                    narrow_i64(
                        if op == TypedUnary::Neg {
                            -i128::from(v)
                        } else {
                            i128::from(v).abs()
                        },
                        p,
                    )
                })
                .collect();
            if let Some(expected) = expected {
                assert_eq!(
                    gpu.download_typed(&r.unwrap()).unwrap(),
                    TypedValues::I64(expected.clone())
                );
                count += expected.len();
            } else {
                assert!(r.is_err());
                failures += 1;
            }
        }
    }
    println!("native shaderInt64 {}: {count} independent exact arithmetic/comparison/unary values; {failures} grouped invalid cases; no fallback",gpu.info().name);
}
#[test]
#[ignore = "requires actual software Vulkan with shaderInt64"]
fn native_i64_reduction_matmul_layout_cast_and_runtime_graph() {
    let gpu = gpu();
    let x = [
        9007199254740993,
        -9007199254740994,
        1,
        17000000000,
        -17000000002,
        3,
    ];
    let a = gpu.upload_typed(TypedHostData::I64(&x), &[2, 3]).unwrap();
    let limits = TypedReductionLimits::default();
    let r = gpu
        .typed_reduce_axes(
            &a,
            &[1],
            false,
            TypedReduction::Sum,
            TypedOverflow::Checked,
            limits,
        )
        .unwrap();
    assert_eq!(
        gpu.download_typed(&r).unwrap(),
        TypedValues::I64(vec![0, 1])
    );
    let p = gpu
        .typed_reduce_axes(
            &a,
            &[0],
            true,
            TypedReduction::Max,
            TypedOverflow::Checked,
            limits,
        )
        .unwrap();
    assert_eq!(
        gpu.download_typed(&p).unwrap(),
        TypedValues::I64(vec![9007199254740993, -17000000002, 3])
    );
    let b = gpu
        .upload_typed(TypedHostData::I64(&[1, 2, -1, -2, 1, 3]), &[3, 2])
        .unwrap();
    let r = gpu
        .typed_matmul(&a, &b, TypedOverflow::Checked, limits)
        .unwrap();
    let vals = [1, 2, -1, -2, 1, 3];
    let mut expected = vec![];
    for i in 0..2 {
        for j in 0..2 {
            let mut sum = 0i128;
            for k in 0..3 {
                sum += i128::from(x[i * 3 + k]) * i128::from(vals[k * 2 + j]);
            }
            expected.push(sum as i64);
        }
    }
    assert_eq!(gpu.download_typed(&r).unwrap(), TypedValues::I64(expected));
    let t = gpu.typed_permute(&a, &[1, 0]).unwrap();
    assert_eq!(
        gpu.download_typed(&t).unwrap(),
        TypedValues::I64(vec![x[0], x[3], x[1], x[4], x[2], x[5]])
    );
    let sl = gpu.typed_slice(&t, 0, 0, 3, 2).unwrap();
    assert_eq!(
        gpu.download_typed(&sl).unwrap(),
        TypedValues::I64(vec![x[0], x[3], x[2], x[5]])
    );
    let extrema = gpu
        .upload_typed(
            TypedHostData::I64(&[i64::MIN, i64::MAX, -1, 0, 1, 255, 256, 1 << 32]),
            &[8],
        )
        .unwrap();
    for (target, min, max) in [
        (TypedDType::I32, i32::MIN as i128, i32::MAX as i128),
        (TypedDType::U8, 0, 255),
    ] {
        for policy in POLICIES {
            let expected: Option<Vec<_>> = [i64::MIN, i64::MAX, -1, 0, 1, 255, 256, 1 << 32]
                .iter()
                .map(|&v| narrow(i128::from(v), min, max, policy))
                .collect();
            let got = gpu.typed_cast_integer(&extrema, target, policy);
            if let Some(expected) = expected {
                let expected = match target {
                    TypedDType::I32 => {
                        TypedValues::I32(expected.iter().map(|x| *x as i32).collect())
                    }
                    _ => TypedValues::U8(expected.iter().map(|x| *x as u8).collect()),
                };
                assert_eq!(gpu.download_typed(&got.unwrap()).unwrap(), expected);
            } else {
                assert!(got.is_err());
            }
        }
    }
    let gi = gpu
        .upload_typed(TypedHostData::I32(&[i32::MIN, -1, 0, i32::MAX]), &[4])
        .unwrap();
    let widened = gpu
        .typed_cast_integer(&gi, TypedDType::I64, TypedOverflow::Checked)
        .unwrap();
    assert_eq!(
        gpu.download_typed(&widened).unwrap(),
        TypedValues::I64(vec![i32::MIN as i64, -1, 0, i32::MAX as i64])
    );
    let truthy = gpu.typed_truthy(&extrema).unwrap();
    assert_eq!(
        gpu.download_typed(&truthy).unwrap(),
        TypedValues::Bool(vec![true, true, true, false, true, true, true, true])
    );
    let again = gpu
        .typed_cast_integer(&truthy, TypedDType::I64, TypedOverflow::Checked)
        .unwrap();
    assert_eq!(
        gpu.download_typed(&again).unwrap(),
        TypedValues::I64(vec![1, 1, 1, 0, 1, 1, 1, 1])
    );
    // Zero K must produce actual native zero output without reading inputs.
    let empty_a = gpu.upload_typed(TypedHostData::I64(&[]), &[2, 0]).unwrap();
    let empty_b = gpu.upload_typed(TypedHostData::I64(&[]), &[0, 3]).unwrap();
    let zero = gpu
        .typed_matmul(&empty_a, &empty_b, TypedOverflow::Checked, limits)
        .unwrap();
    assert_eq!(
        gpu.download_typed(&zero).unwrap(),
        TypedValues::I64(vec![0; 6])
    );
    let g:Graph=serde_json::from_value(json!({
        "version":1,
        "inputs":[
            {"id":"x","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[9007199254740993i64,-2,3,4]}},
            {"id":"w","shape":[2,1],"dtype":"i64","constant":{"dtype":"i64","values":[1,2]}}
        ],"nodes":[
            {"id":"y","inputs":["x","w"],"op":{"kind":"integer_matmul","overflow":"checked"}},
            {"id":"n","inputs":["y"],"op":{"kind":"integer_unary","op":"neg","overflow":"checked"}},
            {"id":"r","inputs":["n"],"op":{"kind":"integer_reduce_axes","op":"sum","axes":[0],"keepdim":true,"overflow":"checked"}},
            {"id":"i","inputs":["r"],"op":{"kind":"cast","to":"i32","mode":"wrapping"}},
            {"id":"widen","inputs":["i"],"op":{"kind":"cast","to":"i64","mode":"checked"}}
        ],"outputs":["y","n","r","i","widen"]
    })).unwrap();
    let cpu = execute(&g, &TensorSet::new(), &Limits::default()).unwrap();
    let native = execute_vulkan(&g, &TensorSet::new(), &Limits::default(), &gpu, 4096).unwrap();
    assert_eq!(
        serde_json::to_value(cpu.outputs).unwrap(),
        serde_json::to_value(native.outputs).unwrap()
    );
    assert_eq!(native.stats.dispatches, 5);
    assert_eq!(native.stats.validation_download_bytes, 12); // matmul, neg, sum, widening checked? widening never fails
}
#[test]
#[ignore = "requires actual software Vulkan with shaderInt64"]
fn exact_native_gather_axis_same_rank_nd_and_empty_validation() {
    let gpu = gpu();
    let lim = TypedReductionLimits::default();
    let x: Vec<i64> = (0..24).map(|i| 9007199254740993 + i).collect();
    let src = gpu
        .upload_typed(TypedHostData::I64(&x), &[2, 3, 4])
        .unwrap();
    let indices = gpu
        .upload_typed(TypedHostData::I64(&[2, 0, 1, 2]), &[2, 2])
        .unwrap();
    let result = gpu.typed_gather_axis(&src, &indices, 1, lim).unwrap();
    assert_eq!(result.shape(), &[2, 2, 2, 4]);
    let mut expected = vec![];
    for i in 0..2 {
        for j in [2, 0, 1, 2] {
            for k in 0..4 {
                expected.push(x[i * 12 + j * 4 + k]);
            }
        }
    }
    assert_eq!(
        gpu.download_typed(&result).unwrap(),
        TypedValues::I64(expected)
    );
    let x: Vec<i32> = (0..24).map(|i| 16777217 + i).collect();
    let src = gpu
        .upload_typed(TypedHostData::I32(&x), &[2, 3, 4])
        .unwrap();
    let same_ids: Vec<i64> = (0..16).map(|i| i % 3).collect();
    let ids = gpu
        .upload_typed(TypedHostData::I64(&same_ids), &[2, 2, 4])
        .unwrap();
    let result = gpu.typed_gather(&src, &ids, 1, lim).unwrap();
    assert_eq!(result.shape(), &[2, 2, 4]);
    let expected: Vec<_> = (0..16)
        .map(|i| x[(i / 8) * 12 + same_ids[i] as usize * 4 + i % 4])
        .collect();
    assert_eq!(
        gpu.download_typed(&result).unwrap(),
        TypedValues::I32(expected)
    );
    // explicit 1D batch prefix, two queries per batch, tuple length two.
    let nd_ids = [2, 3, 0, 1, 1, 2, 2, 0];
    let ids = gpu
        .upload_typed(TypedHostData::I64(&nd_ids), &[2, 2, 2])
        .unwrap();
    let result = gpu.typed_gather_nd(&src, &ids, 1, lim).unwrap();
    assert_eq!(result.shape(), &[2, 2]);
    assert_eq!(
        gpu.download_typed(&result).unwrap(),
        TypedValues::I32(vec![x[11], x[1], x[18], x[20]])
    );
    // Empty non-indexed dimensions still require each supplied axis/ND
    // coordinate to be validated by actual device work, including negative
    // and >2^53 out-of-range indices (not lossy host cast).
    let empty = gpu
        .upload_typed(TypedHostData::U8(&[]), &[0, 3, 2])
        .unwrap();
    let valid = gpu.upload_typed(TypedHostData::I64(&[2, 1]), &[2]).unwrap();
    let before = gpu.stats();
    let r = gpu.typed_gather_axis(&empty, &valid, 1, lim).unwrap();
    assert_eq!(r.shape(), &[0, 2, 2]);
    assert!(r.is_empty());
    assert_eq!(
        gpu.stats().validation_download_bytes - before.validation_download_bytes,
        4
    );
    for bad in [-1, 3, 9007199254740993] {
        let idx = gpu
            .upload_typed(TypedHostData::I64(&[2, bad]), &[2])
            .unwrap();
        assert!(gpu.typed_gather_axis(&src, &idx, 1, lim).is_err());
        assert!(gpu.typed_gather_axis(&empty, &idx, 1, lim).is_err());
    }
    let source = gpu
        .upload_typed(TypedHostData::Bool(&[]), &[3, 2, 0])
        .unwrap();
    let good = gpu
        .upload_typed(TypedHostData::I64(&[2, 1]), &[1, 2])
        .unwrap();
    let r = gpu.typed_gather_nd(&source, &good, 0, lim).unwrap();
    assert_eq!(r.shape(), &[1, 0]);
    assert!(r.is_empty());
    let bad = gpu
        .upload_typed(TypedHostData::I64(&[2, -1]), &[1, 2])
        .unwrap();
    assert!(gpu.typed_gather_nd(&source, &bad, 0, lim).is_err());
    let g:Graph=serde_json::from_value(json!({
        "version":1,"inputs":[
            {"id":"x","shape":[2,3],"dtype":"u8","constant":{"dtype":"u8","values":[0,255,1,254,2,253]}},
            {"id":"ix","shape":[2],"dtype":"i64","constant":{"dtype":"i64","values":[2,0]}},
            {"id":"nd","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[1,0,0,1]}}
        ],"nodes":[
            {"id":"a","inputs":["x","ix"],"op":{"kind":"index_select","axis":1}},
            {"id":"b","inputs":["x","nd"],"op":{"kind":"gather_nd","batch_dims":0}}
        ],"outputs":["a","b"]
    })).unwrap();
    let cpu = execute(&g, &TensorSet::new(), &Limits::default()).unwrap();
    let native = execute_vulkan(&g, &TensorSet::new(), &Limits::default(), &gpu, 4096).unwrap();
    assert_eq!(
        serde_json::to_value(cpu.outputs).unwrap(),
        serde_json::to_value(native.outputs).unwrap()
    );
    assert_eq!(native.stats.dispatches, 2);
    assert_eq!(native.stats.validation_download_bytes, 8);
    println!("native I64-indexed exact gathers: 32 I64, 20 I32, 6 U8 values; invalid and empty index validation on device");
}
