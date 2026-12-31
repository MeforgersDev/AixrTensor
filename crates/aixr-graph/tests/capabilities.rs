use aixr_graph::{
    capability::{
        catalog, inspect_backend, operation_capability, Admission, Backend, Support, OPERATIONS,
    },
    schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar},
    Limits,
};
fn fixture() -> Graph {
    Graph {
        version: 1,
        inputs: vec![Input {
            id: "x".into(),
            shape: vec![2, 3],
            dtype: FloatType::F32,
            data: Some((0..6).map(|i| Scalar::Number(i as f64)).collect()),
        }],
        nodes: vec![Node {
            id: "y".into(),
            op: Operation::Transpose,
            inputs: vec!["x".into()],
            attrs: Attributes {
                axes: Some(vec![0, 1]),
                ..Default::default()
            },
        }],
        outputs: vec!["y".into()],
    }
}
#[test]
fn exhaustive_catalog_has_unique_schema_names_and_matching_arity() {
    let c = catalog();
    assert_eq!(c.operators.len(), 44);
    let mut names = std::collections::BTreeSet::new();
    for cap in &c.operators {
        assert!(names.insert(cap.operation.name()));
        assert_eq!(cap.cpu, Support::Native);
        assert_eq!(cap.minimum_inputs, cap.operation.arity());
        for n in 0..=5 {
            assert_eq!(
                cap.operation.accepts_arity(n),
                n >= cap.minimum_inputs && cap.maximum_inputs.is_none_or(|m| n <= m)
            );
        }
        assert_eq!(
            cap.vulkan_dtypes.is_empty(),
            cap.vulkan == Support::Unsupported
        );
        let serialized = serde_json::to_string(&cap.operation).unwrap();
        assert_eq!(
            serde_json::from_str::<Operation>(&serialized).unwrap(),
            cap.operation
        );
    }
    assert_eq!(OPERATIONS.len(), 44);
    assert_eq!(
        operation_capability(Operation::LogSumExp).vulkan,
        Support::Unsupported
    );
    assert_eq!(
        operation_capability(Operation::Transpose).vulkan,
        Support::Lowered
    );
}
#[test]
fn host_only_preflight_distinguishes_available_and_unsupported() {
    let l = Limits::default();
    let mut g = fixture();
    let cpu = inspect_backend(&g, &l, Backend::Cpu).unwrap();
    assert_eq!(cpu.admission, Admission::Validated);
    assert!(!cpu.opens_device && !cpu.fallback_allowed);
    let gpu = inspect_backend(&g, &l, Backend::Vulkan).unwrap();
    let expected = if cfg!(feature = "vulkan") {
        Admission::Validated
    } else {
        Admission::FeatureUnavailable
    };
    assert_eq!(gpu.admission, expected);
    assert!(!gpu.opens_device && !gpu.fallback_allowed);
    g.nodes[0].op = Operation::LogSumExp;
    g.nodes[0].attrs = Attributes {
        axes: Some(vec![0]),
        ..Attributes::default()
    };
    let gpu = inspect_backend(&g, &l, Backend::Vulkan).unwrap();
    if cfg!(feature = "vulkan") {
        assert_eq!(gpu.admission, Admission::Unsupported);
    } else {
        assert_eq!(gpu.admission, Admission::FeatureUnavailable);
    }
    assert!(gpu.first_rejection.is_some());
    g.nodes[0].inputs.clear();
    assert!(inspect_backend(&g, &l, Backend::Cpu).is_err());
}
#[test]
fn catalog_and_inspect_cli_serialize_actual_results() {
    let bin = env!("CARGO_BIN_EXE_aixr-capabilities");
    let output = std::process::Command::new(bin)
        .arg("catalog")
        .output()
        .unwrap();
    assert!(output.status.success());
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["operators"].as_array().unwrap().len(), 44);
    let output = std::process::Command::new(bin)
        .args([
            "inspect",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/fixtures/matmul_bias_relu.axt.json"
            ),
            "cpu",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["admission"], "validated");
    assert_eq!(json["opens_device"], false);
}
