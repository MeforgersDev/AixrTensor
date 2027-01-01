#![cfg(feature = "vulkan")]
use aixr_typed_graph as tg;
use aixr_vulkan::*;
use tg::{
    Binary, DType, Data, FloatReduce, FloatScalar, FloatUnary, Graph, Input, Limits, Literal, Node,
    Op, TensorSet,
};
fn input(id: &str, shape: &[usize]) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype: DType::F64,
        constant: None,
    }
}
fn node(id: &str, ids: &[&str], op: Op) -> Node {
    Node {
        id: id.into(),
        inputs: ids.iter().map(|v| (*v).into()).collect(),
        op,
    }
}
fn lit(shape: &[usize], values: &[f64]) -> Literal {
    Literal {
        shape: shape.to_vec(),
        data: Data::F64(values.iter().map(|&v| FloatScalar::from_value(v)).collect()),
    }
}
#[test]
#[ignore = "actual native Vulkan"]
fn strict_f64_resident_graph_preserves_precision_and_no_fallback() {
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let graph = Graph {
        version: 1,
        inputs: vec![input("x", &[2, 3]), input("w", &[3, 2]), input("b", &[2])],
        nodes: vec![
            node("mm", &["x", "w"], Op::FloatMatmul),
            node("add", &["mm", "b"], Op::FloatBinary { op: Binary::Add }),
            node(
                "abs",
                &["add"],
                Op::FloatUnary {
                    op: FloatUnary::Abs,
                },
            ),
            node(
                "mean",
                &["abs"],
                Op::FloatReduceAxes {
                    op: FloatReduce::Mean,
                    axes: vec![0],
                    keepdim: true,
                },
            ),
            node(
                "neg",
                &["mean"],
                Op::FloatUnary {
                    op: FloatUnary::Neg,
                },
            ),
        ],
        outputs: vec![
            "mm".into(),
            "add".into(),
            "abs".into(),
            "mean".into(),
            "neg".into(),
        ],
    };
    let x = [9007199254740994., -3., 4., 2., -4., 1.];
    let w = [1., 2., -3., 4., 5., -6.];
    let b = [3., -7.];
    let feed = TensorSet::from([
        ("x".into(), lit(&[2, 3], &x)),
        ("w".into(), lit(&[3, 2], &w)),
        ("b".into(), lit(&[2], &b)),
    ]);
    let limits = Limits::default();
    let before = gpu.stats();
    if !gpu.info().shader_float64 || !gpu.info().shader_int64 {
        assert!(tg::execute_vulkan(&graph, &feed, &limits, &gpu, 1 << 20).is_err());
        assert_eq!(before, gpu.stats());
        return;
    }
    let result = tg::execute_vulkan(&graph, &feed, &limits, &gpu, 1 << 20).unwrap();
    assert!(!result.fallback_used);
    assert_eq!(result.stats.dispatches, 5);
    let cpu = tg::execute(&graph, &feed, &limits).unwrap();
    for (id, value) in &result.outputs {
        assert_eq!(value.shape, cpu.outputs[id].shape);
        match (&value.data, &cpu.outputs[id].data) {
            (Data::F64(a), Data::F64(b)) => assert_eq!(
                a.iter().map(|v| v.value().to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.value().to_bits()).collect::<Vec<_>>()
            ),
            _ => panic!("unexpected native F64 output dtype"),
        }
    }
    let mut mm = vec![];
    for r in 0..2 {
        for c in 0..2 {
            let mut v = 0.;
            for k in 0..3 {
                v += x[r * 3 + k] * w[k * 2 + c];
            }
            mm.push(v);
        }
    }
    let add = mm
        .iter()
        .enumerate()
        .map(|(i, v)| v + b[i % 2])
        .collect::<Vec<_>>();
    let abs = add.iter().map(|v| v.abs()).collect::<Vec<_>>();
    let mean = [(abs[0] + abs[2]) / 2., (abs[1] + abs[3]) / 2.];
    let neg = mean.map(|v| -v);
    for (id, shape, values) in [
        ("mm", vec![2, 2], mm.as_slice()),
        ("add", vec![2, 2], add.as_slice()),
        ("abs", vec![2, 2], abs.as_slice()),
        ("mean", vec![1, 2], mean.as_slice()),
        ("neg", vec![1, 2], neg.as_slice()),
    ] {
        assert_eq!(result.outputs[id].shape, shape);
        let Data::F64(actual) = &result.outputs[id].data else {
            panic!("F64 expected")
        };
        assert_eq!(
            actual
                .iter()
                .map(|v| v.value().to_bits())
                .collect::<Vec<_>>(),
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    let before = gpu.stats();
    let mut bad = graph.clone();
    bad.nodes.push(node(
        "unsupported",
        &["neg"],
        Op::FloatUnary {
            op: FloatUnary::Sin,
        },
    ));
    bad.outputs = vec!["unsupported".into()];
    assert!(tg::execute_vulkan(&bad, &feed, &limits, &gpu, 1 << 20).is_err());
    assert_eq!(gpu.stats(), before);
    assert!(tg::execute_vulkan(&graph, &feed, &limits, &gpu, 1).is_err());
    assert_eq!(gpu.stats(), before);
    println!("actual strict resident F64 five-node graph: 16 bit-exact CPU+independent scalars incl >2^53, 5 native dispatches; unsupported prefix and budget reject before traffic");
}
