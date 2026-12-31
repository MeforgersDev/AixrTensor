#![cfg(feature = "vulkan")]
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs, Tolerances},
    schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorSet},
    vulkan::{execute_vulkan, preflight},
    Limits,
};

fn input(id: &str, shape: &[usize], data: &[f64]) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype: FloatType::F32,
        data: Some(data.iter().copied().map(Scalar::Number).collect()),
    }
}
fn node(id: &str, op: Operation, input_ids: &[&str], attrs: Attributes) -> Node {
    Node {
        id: id.into(),
        op,
        inputs: input_ids.iter().map(|s| s.to_string()).collect(),
        attrs,
    }
}
fn fixture() -> Graph {
    let norm = Attributes {
        trailing_axes: Some(2),
        epsilon: Some(1e-4),
        ..Default::default()
    };
    let lse = Attributes {
        axes: Some(vec![2]),
        keepdim: Some(true),
        ..Default::default()
    };
    Graph {
        version: 1,
        inputs: vec![
            input(
                "x",
                &[2, 2, 3],
                &[
                    3., -2., 0., 1., 8., -4., 1000., 1001., 999., -997., -998., -1000.,
                ],
            ),
            input("scale", &[2, 3], &[1., 0.5, -2., 3., 1., 0.]),
            input("bias", &[2, 3], &[-3., 2., 7., -1., 0., 0.25]),
        ],
        nodes: vec![
            node(
                "layer",
                Operation::LayerNorm,
                &["x", "scale", "bias"],
                norm.clone(),
            ),
            node("rms", Operation::RmsNorm, &["x", "scale"], norm),
            node("reduced", Operation::LogSumExp, &["layer"], lse.clone()),
            node("stable", Operation::LogSumExp, &["x"], lse),
        ],
        outputs: ["layer", "rms", "reduced", "stable"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
    }
}
#[test]
fn host_preflight_accepts_resident_affine_and_last_axis_lse() {
    let g = fixture();
    assert_eq!(
        preflight(&g, &Limits::default()).unwrap().node_order.len(),
        4
    );
    let mut invalid = g.clone();
    invalid.nodes[3].attrs.axes = Some(vec![0]);
    assert!(preflight(&invalid, &Limits::default()).is_err());
}
#[test]
#[ignore = "requires actual Vulkan software or physical adapter explicitly selected"]
fn affine_norm_and_lse_graph_matches_independent_cpu_reference() {
    let g = fixture();
    let limits = Limits::default();
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let allow_software = std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let result = execute_vulkan(&g, &TensorSet::new(), &limits, index, allow_software).unwrap();
    let reference = reference_outputs(&g, &TensorSet::new(), &limits).unwrap();
    let comparison = compare_outputs(
        &result.outputs,
        &reference,
        Some(Tolerances {
            atol: 2e-4,
            rtol: 3e-5,
        }),
    )
    .unwrap();
    assert!(comparison.passed, "{comparison:?}");
    let stats = result.vulkan.unwrap();
    assert_eq!(stats.dispatches, 4);
    assert_eq!(stats.tensor_upload_bytes, 96);
    assert!(!result.fallback_used);
}
