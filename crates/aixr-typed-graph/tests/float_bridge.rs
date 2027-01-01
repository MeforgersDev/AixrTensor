#![cfg(feature = "vulkan")]
use aixr_typed_graph as tg;
use aixr_vulkan::{AdapterKind, AdapterPolicy, VulkanBackend};
use tg::{
    Binary, DType, Data, FloatReduce, FloatScalar, FloatUnary, Graph, Input, Limits, Literal, Node,
    Op, TensorSet,
};
fn gpu() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(0);
    let g = VulkanBackend::new(index, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(g.info().kind, AdapterKind::SoftwareCpu);
    }
    g
}
fn input(id: &str, shape: &[usize], dt: DType) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype: dt,
        constant: None,
    }
}
fn literal(shape: &[usize], values: &[f32]) -> Literal {
    Literal {
        shape: shape.to_vec(),
        data: Data::F32(
            values
                .iter()
                .map(|v| FloatScalar::from_value(*v as f64))
                .collect(),
        ),
    }
}
fn vec32(l: &Literal) -> Vec<f32> {
    match &l.data {
        Data::F32(v) => v.iter().map(|v| v.value() as f32).collect(),
        _ => panic!("unexpected dtype"),
    }
}
fn n(id: &str, inputs: &[&str], op: Op) -> Node {
    Node {
        id: id.into(),
        inputs: inputs.iter().map(|x| (*x).into()).collect(),
        op,
    }
}
#[test]
#[ignore = "actual Vulkan ICD required"]
fn native_f32_binary_unary_ieee_broadcast_and_reductions() {
    let gpu = gpu();
    let l = Limits::default();
    let x = (0..3 * 2 * 5)
        .map(|i| i as f32 / 8. - 1.5)
        .collect::<Vec<_>>();
    let y = [-0.75, 0.25, 0.5, 1., 2.];
    let mut exact = 0;
    let mut approximate = 0;
    let mut max = 0f64;
    for op in [
        Binary::Add,
        Binary::Sub,
        Binary::Mul,
        Binary::Div,
        Binary::Min,
        Binary::Max,
    ] {
        let g = Graph {
            version: 1,
            inputs: vec![
                input("x", &[3, 2, 5], DType::F32),
                input("y", &[5], DType::F32),
            ],
            nodes: vec![n("out", &["x", "y"], Op::FloatBinary { op })],
            outputs: vec!["out".into()],
        };
        let f = TensorSet::from([
            ("x".into(), literal(&[3, 2, 5], &x)),
            ("y".into(), literal(&[5], &y)),
        ]);
        let r = tg::execute_vulkan(&g, &f, &l, &gpu, 1 << 20).unwrap();
        assert!(!r.fallback_used);
        assert!(r.stats.dispatches >= 2);
        let actual = vec32(&r.outputs["out"]);
        for (i, &v) in actual.iter().enumerate() {
            let a = x[i];
            let b = y[i % 5];
            let expected = match op {
                Binary::Add => a + b,
                Binary::Sub => a - b,
                Binary::Mul => a * b,
                Binary::Div => a / b,
                Binary::Min => a.min(b),
                Binary::Max => a.max(b),
            };
            assert_eq!(v.to_bits(), expected.to_bits(), "{op:?} lane {i}");
            exact += 1;
        }
    }
    let special = [
        -0.,
        0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -2.,
        3.,
        0.5,
    ];
    let rhs = [
        0.,
        -0.,
        f32::NEG_INFINITY,
        f32::INFINITY,
        2.,
        f32::NAN,
        2.,
        -4.,
    ];
    for op in [
        Binary::Add,
        Binary::Sub,
        Binary::Mul,
        Binary::Div,
        Binary::Min,
        Binary::Max,
    ] {
        let g = Graph {
            version: 1,
            inputs: vec![input("x", &[8], DType::F32), input("y", &[8], DType::F32)],
            nodes: vec![n("out", &["x", "y"], Op::FloatBinary { op })],
            outputs: vec!["out".into()],
        };
        let f = TensorSet::from([
            ("x".into(), literal(&[8], &special)),
            ("y".into(), literal(&[8], &rhs)),
        ]);
        let host = tg::execute(&g, &f, &l).unwrap();
        let native = tg::execute_vulkan(&g, &f, &l, &gpu, 4096).unwrap();
        for (a, b) in vec32(&native.outputs["out"])
            .iter()
            .zip(vec32(&host.outputs["out"]))
        {
            if b.is_nan() {
                assert!(a.is_nan());
            } else {
                assert_eq!(a.to_bits(), b.to_bits(), "{op:?} IEEE mismatch");
            }
            exact += 1;
        }
    }
    let positive = x.iter().map(|v| v.abs() + 0.25).collect::<Vec<_>>();
    for op in [
        FloatUnary::Neg,
        FloatUnary::Abs,
        FloatUnary::Relu,
        FloatUnary::Exp,
        FloatUnary::Log,
        FloatUnary::Sqrt,
        FloatUnary::Tanh,
        FloatUnary::Sigmoid,
    ] {
        let geom = if matches!(op, FloatUnary::Log | FloatUnary::Sqrt) {
            &positive
        } else {
            &x
        };
        let g = Graph {
            version: 1,
            inputs: vec![input("x", &[3, 2, 5], DType::F32)],
            nodes: vec![n("out", &["x"], Op::FloatUnary { op })],
            outputs: vec!["out".into()],
        };
        let f = TensorSet::from([("x".into(), literal(&[3, 2, 5], geom))]);
        let native = tg::execute_vulkan(&g, &f, &l, &gpu, 4096).unwrap();
        let actual = vec32(&native.outputs["out"]);
        for (i, &a) in actual.iter().enumerate() {
            let b = geom[i] as f64;
            let expected = match op {
                FloatUnary::Neg => -b,
                FloatUnary::Abs => b.abs(),
                FloatUnary::Relu => b.max(0.),
                FloatUnary::Exp => b.exp(),
                FloatUnary::Log => b.ln(),
                FloatUnary::Sqrt => b.sqrt(),
                FloatUnary::Tanh => b.tanh(),
                FloatUnary::Sigmoid => 1. / (1. + (-b).exp()),
                _ => unreachable!(),
            };
            let d = (a as f64 - expected).abs();
            assert!(
                d < 3e-6 * (1. + expected.abs()),
                "{op:?}: {a} vs {expected}"
            );
            max = max.max(d);
            approximate += 1;
        }
    }
    for axes in [vec![], vec![0], vec![1], vec![2], vec![0, 2], vec![0, 1, 2]] {
        for keepdim in [false, true] {
            for op in [
                FloatReduce::Sum,
                FloatReduce::Mean,
                FloatReduce::Min,
                FloatReduce::Max,
            ] {
                let g = Graph {
                    version: 1,
                    inputs: vec![input("x", &[3, 2, 5], DType::F32)],
                    nodes: vec![n(
                        "out",
                        &["x"],
                        Op::FloatReduceAxes {
                            op,
                            axes: axes.clone(),
                            keepdim,
                        },
                    )],
                    outputs: vec!["out".into()],
                };
                let f = TensorSet::from([("x".into(), literal(&[3, 2, 5], &x))]);
                let host = tg::execute(&g, &f, &l).unwrap();
                let native = tg::execute_vulkan(&g, &f, &l, &gpu, 4096).unwrap();
                assert_eq!(host.outputs["out"].shape, native.outputs["out"].shape);
                for (a, b) in vec32(&native.outputs["out"])
                    .iter()
                    .zip(vec32(&host.outputs["out"]))
                {
                    let d = (*a as f64 - b as f64).abs();
                    assert!(d <= 2e-6, "{op:?} {axes:?} {a} vs {b}");
                    max = max.max(d);
                    approximate += 1;
                }
            }
        }
    }
    let empty = |kind: FloatReduce| Graph {
        version: 1,
        inputs: vec![input("x", &[2, 0, 3], DType::F32)],
        nodes: vec![n(
            "out",
            &["x"],
            Op::FloatReduceAxes {
                op: kind,
                axes: vec![1],
                keepdim: false,
            },
        )],
        outputs: vec!["out".into()],
    };
    let f = TensorSet::from([("x".into(), literal(&[2, 0, 3], &[]))]);
    let sum = tg::execute_vulkan(&empty(FloatReduce::Sum), &f, &l, &gpu, 4096).unwrap();
    assert_eq!(vec32(&sum.outputs["out"]), vec![0.; 6]);
    let mean = tg::execute_vulkan(&empty(FloatReduce::Mean), &f, &l, &gpu, 4096).unwrap();
    assert!(vec32(&mean.outputs["out"]).iter().all(|x| x.is_nan()));
    let before = gpu.stats();
    assert!(tg::execute_vulkan(&empty(FloatReduce::Max), &f, &l, &gpu, 4096).is_err());
    assert_eq!(gpu.stats(), before);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    println!("{:?}: native F32 bridge {exact} exact IEEE/finite binary scalars, {approximate} floating unary/reduction comparisons, max abs {max:e}; empty and checked rollback",gpu.info().kind);
}
#[test]
#[ignore = "actual Vulkan ICD required"]
fn native_f32_bridge_rejects_unsupported_prefix_and_foreign_lease_without_traffic() {
    let gpu = gpu();
    let l = Limits::default();
    let graph = Graph {
        version: 1,
        inputs: vec![input("x", &[2], DType::F32)],
        nodes: vec![
            n("prefix", &["x", "x"], Op::FloatBinary { op: Binary::Add }),
            n(
                "unsupported",
                &["prefix"],
                Op::FloatUnary {
                    op: FloatUnary::Sin,
                },
            ),
        ],
        outputs: vec!["unsupported".into()],
    };
    let f = TensorSet::from([("x".into(), literal(&[2], &[1., 2.]))]);
    let before = gpu.stats();
    assert!(tg::execute_vulkan(&graph, &f, &l, &gpu, 4096).is_err());
    assert_eq!(gpu.stats(), before);
    let other = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    let a = other
        .upload_typed(
            aixr_vulkan::TypedHostData::F32Bits(&[1f32.to_bits(), 2f32.to_bits()]),
            &[2],
        )
        .unwrap();
    assert!(gpu
        .typed_f32_binary(aixr_vulkan::BinaryOp::Add, &a, &a)
        .is_err());
    assert_eq!(gpu.stats(), before);
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn native_f32_matmul_vectors_batched_broadcast_and_empty_contractions() {
    let gpu = gpu();
    let limits = Limits::default();
    let mut compared = 0;
    for (a, b) in [
        (vec![3], vec![3]),
        (vec![3], vec![3, 4]),
        (vec![2, 3], vec![3]),
        (vec![2, 3], vec![3, 4]),
        (vec![2, 1, 2, 3], vec![1, 3, 3, 4]),
        (vec![1, 3], vec![5, 3, 2]),
        (vec![2, 0], vec![0, 4]),
        (vec![0, 2, 3], vec![1, 3, 4]),
    ] {
        let len = |v: &[usize]| v.iter().product::<usize>();
        let x = (0..len(&a))
            .map(|i| ((i * 7 % 19) as f32 - 9.) / 8.)
            .collect::<Vec<_>>();
        let y = (0..len(&b))
            .map(|i| ((i * 11 % 23) as f32 - 11.) / 8.)
            .collect::<Vec<_>>();
        let g = Graph {
            version: 1,
            inputs: vec![input("a", &a, DType::F32), input("b", &b, DType::F32)],
            nodes: vec![n("out", &["a", "b"], Op::FloatMatmul)],
            outputs: vec!["out".into()],
        };
        let f = TensorSet::from([("a".into(), literal(&a, &x)), ("b".into(), literal(&b, &y))]);
        let host = tg::execute(&g, &f, &limits).unwrap();
        let native = tg::execute_vulkan(&g, &f, &limits, &gpu, 1 << 20).unwrap();
        let got = vec32(&native.outputs["out"]);
        assert_eq!(got, vec32(&host.outputs["out"]));
        let av = a.len() == 1;
        let bv = b.len() == 1;
        let m = if av { 1 } else { a[a.len() - 2] };
        let k = a[a.len() - 1];
        let n = if bv { 1 } else { b[b.len() - 1] };
        let ab = if av { &a[..0] } else { &a[..a.len() - 2] };
        let bb = if bv { &b[..0] } else { &b[..b.len() - 2] };
        let orank = native.outputs["out"].shape.len() - usize::from(!av) - usize::from(!bv);
        let out_batch = &native.outputs["out"].shape[..orank];
        let batch_index = |coord: &[usize], shape: &[usize]| -> usize {
            shape
                .iter()
                .zip(&coord[coord.len() - shape.len()..])
                .fold(0, |s, (&d, &i)| s * d + if d == 1 { 0 } else { i })
        };
        for lane in 0..len(out_batch) {
            let mut q = lane;
            let mut coordinate = vec![0; orank];
            for (i, &dim) in out_batch.iter().enumerate().rev() {
                coordinate[i] = q % dim;
                q /= dim;
            }
            let ai = batch_index(&coordinate, ab);
            let bi = batch_index(&coordinate, bb);
            for row in 0..m {
                for col in 0..n {
                    let want = (0..k)
                        .map(|v| {
                            x[(ai * m + row) * k + v] as f64 * y[(bi * k + v) * n + col] as f64
                        })
                        .sum::<f64>() as f32;
                    assert_eq!(got[(lane * m + row) * n + col], want);
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    println!(
        "{:?}: {compared} exact native typed F32 vector/matrix/batched contraction values",
        gpu.info().kind
    );
}
