#![cfg(feature = "vulkan")]

use aixr_graph::{
    schema::{Graph, TensorSet},
    GraphError, Limits,
};

#[test]
#[ignore = "requires explicit real software Vulkan ICD"]
fn strict_graph_expected_uuid_executes_and_mismatch_fails() {
    let adapter = aixr_vulkan::enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|a| {
            a.kind == aixr_vulkan::AdapterKind::SoftwareCpu && a.compute_queue_family.is_some()
        })
        .expect("explicit software Vulkan ICD required");
    let g: Graph =
        serde_json::from_str(include_str!("../fixtures/matmul_bias_relu.axt.json")).unwrap();
    let expected = aixr_graph::vulkan::execute_vulkan_expected(
        &g,
        &TensorSet::new(),
        &Limits::default(),
        adapter.index,
        true,
        adapter.uuid,
    )
    .unwrap();
    let cpu = aixr_graph::execute(&g, &TensorSet::new(), &Limits::default()).unwrap();
    assert_eq!(
        expected.vulkan.as_ref().unwrap().adapter.uuid,
        adapter
            .uuid
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
    );
    for (name, value) in &expected.outputs {
        let other = &cpu.outputs[name];
        assert_eq!(value.shape, other.shape);
        for (a, b) in value.data.iter().zip(&other.data) {
            assert!((a.value() - b.value()).abs() <= 1e-6);
        }
    }
    let mut wrong = adapter.uuid;
    wrong[0] ^= 1;
    let error = aixr_graph::vulkan::execute_vulkan_expected(
        &g,
        &TensorSet::new(),
        &Limits::default(),
        adapter.index,
        true,
        wrong,
    )
    .unwrap_err();
    assert!(matches!(error, GraphError::AdapterIdentity(_)));
}
