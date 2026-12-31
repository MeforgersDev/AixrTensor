#![cfg(feature = "vulkan")]
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs, Tolerances},
    schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorSet},
    vulkan::{execute_vulkan, preflight},
    Limits,
};
fn input(id: &str, shape: &[usize], v: &[f64]) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype: FloatType::F32,
        data: Some(v.iter().copied().map(Scalar::Number).collect()),
    }
}
fn node(id: &str, op: Operation, args: &[&str], attrs: Attributes) -> Node {
    Node {
        id: id.into(),
        op,
        inputs: args.iter().map(|s| s.to_string()).collect(),
        attrs,
    }
}
fn fixture() -> Graph {
    use Operation::*;
    Graph {
        version: 1,
        inputs: vec![
            input(
                "x",
                &[1, 2, 3, 4],
                &(0..24).map(|v| v as f64 - 11.).collect::<Vec<_>>(),
            ),
            input("w", &[2, 1, 2, 2], &[1., -1., 2., 0., 1., 2., -1., 0.]),
            input("b", &[2], &[1., -2.]),
            input("z", &[], &[0.]),
        ],
        nodes: vec![
            node(
                "conv",
                Conv2d,
                &["x", "w", "b"],
                Attributes {
                    stride: Some([1, 2]),
                    padding: Some([[1, 0], [0, 1]]),
                    groups: Some(2),
                    ..Default::default()
                },
            ),
            node(
                "maxpool",
                MaxPool2d,
                &["conv"],
                Attributes {
                    kernel: Some([2, 2]),
                    stride: Some([1, 1]),
                    ..Default::default()
                },
            ),
            node(
                "avgpool",
                AvgPool2d,
                &["conv"],
                Attributes {
                    kernel: Some([2, 2]),
                    stride: Some([1, 1]),
                    padding: Some([[1, 0], [1, 0]]),
                    count_include_pad: Some(true),
                    ..Default::default()
                },
            ),
            node("maximum", Maximum, &["avgpool", "z"], Attributes::default()),
            node("minimum", Minimum, &["avgpool", "z"], Attributes::default()),
            node("greater", Greater, &["avgpool", "z"], Attributes::default()),
            node("equal", Equal, &["minimum", "z"], Attributes::default()),
            node(
                "clamp",
                Clamp,
                &["avgpool"],
                Attributes {
                    lo: Some(Scalar::Number(-3.)),
                    hi: Some(Scalar::Number(3.)),
                    ..Default::default()
                },
            ),
            node("silu", Silu, &["clamp"], Attributes::default()),
        ],
        outputs: vec![
            "conv", "maxpool", "avgpool", "maximum", "minimum", "greater", "equal", "clamp", "silu",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
    }
}
#[test]
fn native_spatial_preflight_uses_backend_exact_tap_and_shape_contract() {
    let g = fixture();
    let limits = Limits::default();
    let v = preflight(&g, &limits).unwrap();
    assert_eq!(v.node_order.len(), 9);
    // Graph schema validates a legal padded output with huge effective kernel
    // but the native preflight rejects kernel-coordinate u32 overflow.
    let huge = Graph {
        version: 1,
        inputs: vec![input("x", &[1, 1, 1, 1], &[2.])],
        nodes: vec![node(
            "p",
            Operation::AvgPool2d,
            &["x"],
            Attributes {
                kernel: Some([65537, 1]),
                dilation: Some([65537, 1]),
                ..Default::default()
            },
        )],
        outputs: vec!["p".into()],
    };
    assert!(aixr_graph::validate(&huge, &limits).is_ok());
    assert!(preflight(&huge, &limits).is_err());
}
#[test]
#[ignore = "requires explicitly selected real software Vulkan adapter"]
fn actual_grouped_conv_pool_elementwise_graph_oracle() {
    let g = fixture();
    let limits = Limits::default();
    let external = TensorSet::new();
    let idx = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let soft = std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let out = execute_vulkan(&g, &external, &limits, idx, soft).unwrap();
    let reference = reference_outputs(&g, &external, &limits).unwrap();
    let comp = compare_outputs(
        &out.outputs,
        &reference,
        Some(Tolerances {
            atol: 1e-5,
            rtol: 1e-5,
        }),
    )
    .unwrap();
    assert!(comp.passed, "{:?}", comp.checks);
    let native = out.vulkan.unwrap();
    assert!(native.dispatches >= 9);
    assert_eq!(
        native.download_bytes,
        out.outputs
            .values()
            .map(|v| v.data.len() as u64 * 4)
            .sum::<u64>()
            + native.validation_download_bytes
    );
    assert!(!out.fallback_used);
    println!("native spatial+elementwise graph oracle passed, dispatches={} uploads={} metadata={} readback={} validation={}",native.dispatches,native.tensor_upload_bytes,native.index_upload_bytes,native.download_bytes,native.validation_download_bytes);
}
