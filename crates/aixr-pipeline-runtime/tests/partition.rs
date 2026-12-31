use aixr_graph::schema::{Graph, TensorSet};
use aixr_pipeline_runtime::{
    partition::{partition, verify_original, Policy},
    CancellationToken, PipelineLimits, PipelineRuntime,
};
fn graph() -> Graph {
    serde_json::from_slice(include_bytes!("../fixtures/partition.axt.json")).unwrap()
}
fn inputs() -> TensorSet {
    serde_json::from_slice(include_bytes!("../fixtures/partition.inputs.json")).unwrap()
}
#[test]
fn cpu_only_preserves_out_of_order_graph_and_original_math() {
    let l = PipelineLimits::default();
    let g = graph();
    let x = inputs();
    let r = partition(&g, Policy::CpuOnly, &l).unwrap();
    assert!(!r.fallback_allowed);
    assert_eq!(r.pipeline.stages.len(), 1);
    assert_eq!(
        r.placements
            .iter()
            .map(|p| p.node.as_str())
            .collect::<Vec<_>>(),
        vec!["P", "P32", "S", "R", "D", "F"]
    );
    let runtime = PipelineRuntime::open(&[], &l).unwrap();
    let actual = runtime
        .run(&r.pipeline, &x, &l, &CancellationToken::new())
        .unwrap();
    assert!(verify_original(&g, &x, &actual, &l).unwrap().passed);
    assert_eq!(
        actual.outputs["F"]
            .data
            .iter()
            .map(|s| s.value())
            .collect::<Vec<_>>(),
        vec![2., 8., 0., 0.]
    );
}
#[test]
fn input_only_and_direct_outputs_remain_explicit_stages() {
    let g:Graph=serde_json::from_str(r#"{"version":1,"inputs":[{"id":"A","shape":[2],"dtype":"f32"},{"id":"B","shape":[2],"dtype":"f64","data":[2,3]}],"nodes":[],"outputs":["A","B"]}"#).unwrap();
    let x: TensorSet =
        serde_json::from_str(r#"{"A":{"shape":[2],"dtype":"f32","data":[4,5]}}"#).unwrap();
    let l = PipelineLimits::default();
    let r = partition(&g, Policy::CpuOnly, &l).unwrap();
    assert_eq!(r.pipeline.stages.len(), 2);
    let actual = PipelineRuntime::open(&[], &l)
        .unwrap()
        .run(&r.pipeline, &x, &l, &CancellationToken::new())
        .unwrap();
    assert!(verify_original(&g, &x, &actual, &l).unwrap().passed);
}
#[test]
fn invalid_graph_and_pipeline_budgets_reject() {
    let l = PipelineLimits::default();
    let mut g = graph();
    g.nodes[0].inputs[0] = "missing".into();
    assert!(partition(&g, Policy::CpuOnly, &l).is_err());
    assert!(partition(
        &graph(),
        Policy::CpuOnly,
        &PipelineLimits {
            max_stages: 0,
            ..l.clone()
        }
    )
    .is_err());
    assert!(partition(
        &graph(),
        Policy::CpuOnly,
        &PipelineLimits {
            max_total_nodes: 2,
            ..l.clone()
        }
    )
    .is_err());
    assert!(partition(
        &graph(),
        Policy::StrictVulkan {
            device: "bad name".into()
        },
        &l
    )
    .is_err());
}
#[cfg(not(feature = "vulkan"))]
#[test]
fn unavailable_vulkan_never_becomes_implicit_cpu() {
    assert!(partition(
        &graph(),
        Policy::VulkanWithCpu {
            device: "accel".into()
        },
        &PipelineLimits::default()
    )
    .is_err());
}
#[cfg(feature = "vulkan")]
#[test]
fn strict_vulkan_rejects_f64_hybrid_and_explicit_policy_groups() {
    let g = graph();
    let l = PipelineLimits::default();
    assert!(partition(
        &g,
        Policy::StrictVulkan {
            device: "accel".into()
        },
        &l
    )
    .is_err());
    let r = partition(
        &g,
        Policy::VulkanWithCpu {
            device: "accel".into(),
        },
        &l,
    )
    .unwrap();
    assert_eq!(
        r.pipeline
            .stages
            .iter()
            .map(|s| s.backend.clone())
            .collect::<Vec<_>>(),
        vec![
            aixr_pipeline_runtime::StageBackend::Cpu,
            aixr_pipeline_runtime::StageBackend::Vulkan("accel".into()),
            aixr_pipeline_runtime::StageBackend::Cpu
        ]
    );
    assert_eq!(r.estimate.logical_heterogeneous_boundary_bytes, 32);
    assert_eq!(r.estimate.logical_stage_boundary_bytes, 32);
    assert_eq!(r.estimate.extra_sink_outputs, 0);
    // stage-1 exports exactly the value crossing into GPU stage
    assert_eq!(r.pipeline.stages[0].graph.outputs, vec!["P32"]);
    assert_eq!(r.pipeline.stages[1].graph.outputs, vec!["R"]);
    assert!(r.placements[0].reason.contains("explicit CPU permission"));
    assert!(r.placements[2].reason.contains("preflight passed"));
}
#[cfg(feature = "vulkan")]
#[test]
fn dead_cpu_nodes_remain_executed_and_have_internal_sink() {
    let g:Graph=serde_json::from_str(r#"{
      "version":1,"inputs":[{"id":"A","shape":[1],"dtype":"f64","data":[1]},{"id":"B","shape":[1],"dtype":"f32","data":[2]}],
      "nodes":[{"id":"D","op":"neg","inputs":["A"]},{"id":"R","op":"relu","inputs":["B"]}],"outputs":["R"]
    }"#).unwrap();
    let r = partition(
        &g,
        Policy::VulkanWithCpu {
            device: "accel".into(),
        },
        &PipelineLimits::default(),
    )
    .unwrap();
    assert_eq!(r.pipeline.stages[0].graph.outputs, vec!["D"]);
    assert_eq!(r.estimate.extra_sink_outputs, 1);
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual software Vulkan UUID"]
fn actual_auto_partition_explicit_cpu_permission_matches_original_oracle() {
    use aixr_pipeline_runtime::VulkanRegistration;
    let c = VulkanRegistration {
        id: "accel".into(),
        uuid: std::env::var("AIXR_PIPELINE_TEST_UUID").unwrap(),
        expected_index: None,
        allow_software: true,
        cache_bytes: 1024,
        cache_entries: 8,
        device_pool: Default::default(),
        staging_pool: Default::default(),
        memory_budget: None,
        suballocation: None,
    };
    let l = PipelineLimits::default();
    let g = graph();
    let x = inputs();
    let r = partition(
        &g,
        Policy::VulkanWithCpu {
            device: "accel".into(),
        },
        &l,
    )
    .unwrap();
    let runtime = PipelineRuntime::open(&[c], &l).unwrap();
    let a = runtime
        .run(&r.pipeline, &x, &l, &CancellationToken::new())
        .unwrap();
    let b = runtime
        .run(&r.pipeline, &x, &l, &CancellationToken::new())
        .unwrap();
    for actual in [&a, &b] {
        assert_eq!(actual.status, aixr_pipeline_runtime::Status::Completed);
        assert!(verify_original(&g, &x, actual, &l).unwrap().passed);
        assert_eq!(
            actual.logical_heterogeneous_boundary_bytes,
            r.estimate.logical_heterogeneous_boundary_bytes
        );
        assert_eq!(actual.transfers.dispatches, 2);
        assert_eq!(actual.transfers.device_download_bytes, 16);
    }
    assert_eq!(a.transfers.device_tensor_upload_bytes, 24);
    assert_eq!(b.transfers.device_tensor_upload_bytes, 16);
    assert_eq!(a.trace[1].native_session_id, b.trace[1].native_session_id);
    assert!(
        aixr_graph::oracle::compare_outputs(&a.outputs, &b.outputs, None)
            .unwrap()
            .passed
    );
}

#[test]
fn actual_partition_cli_cpu_policy() {
    let p = std::env::temp_dir().join(format!("aixr-partition-policy-{}.json", std::process::id()));
    std::fs::write(&p, b"{\"policy\":\"cpu_only\"}").unwrap();
    let graph = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/partition.axt.json");
    let inputs = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/partition.inputs.json"
    );
    let exe = env!("CARGO_BIN_EXE_aixr-pipeline");
    let plan = std::process::Command::new(exe)
        .arg("partition")
        .arg(graph)
        .arg(&p)
        .output()
        .unwrap();
    assert!(
        plan.status.success(),
        "{}",
        String::from_utf8_lossy(&plan.stderr)
    );
    let j: serde_json::Value = serde_json::from_slice(&plan.stdout).unwrap();
    assert_eq!(j["estimate"]["cpu_stages"], 1);
    assert_eq!(j["fallback_allowed"], false);
    let run = std::process::Command::new(exe)
        .arg("verify-partition")
        .arg(graph)
        .arg(&p)
        .arg(inputs)
        .output()
        .unwrap();
    std::fs::remove_file(p).unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&run.stdout).unwrap()["verification"]["passed"],
        true
    );
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual software Vulkan UUID"]
fn actual_cli_partition_heterogeneous() {
    let p = std::env::temp_dir().join(format!("aixr-partition-device-{}.json", std::process::id()));
    let uuid = std::env::var("AIXR_PIPELINE_TEST_UUID").unwrap();
    std::fs::write(&p,serde_json::to_vec(&serde_json::json!([{"id":"accel","uuid":uuid,"allow_software":true,"cache_bytes":1024,"cache_entries":8}])).unwrap()).unwrap();
    let actual = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-pipeline"))
        .args([
            "verify-partition",
            concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/partition.axt.json"),
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/fixtures/partition.policy.json"
            ),
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/fixtures/partition.inputs.json"
            ),
        ])
        .arg(&p)
        .output()
        .unwrap();
    std::fs::remove_file(p).unwrap();
    assert!(
        actual.status.success(),
        "{}",
        String::from_utf8_lossy(&actual.stderr)
    );
    let r: serde_json::Value = serde_json::from_slice(&actual.stdout).unwrap();
    assert_eq!(r["verification"]["passed"], true);
    assert_eq!(r["partition"]["estimate"]["cpu_stages"], 2);
    assert_eq!(r["partition"]["estimate"]["vulkan_stages"], 1);
    assert_eq!(
        r["execution"]["transfers"]["device_tensor_upload_bytes"],
        24
    );
}
