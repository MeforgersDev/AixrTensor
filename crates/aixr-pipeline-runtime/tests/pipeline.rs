use aixr_graph::{oracle::compare_outputs, schema::TensorSet};
use aixr_pipeline_runtime::{
    parse, plan, reference, Binding, CancellationToken, Pipeline, PipelineLimits, PipelineRuntime,
    Source, StageBackend, Status,
};
fn model() -> Pipeline {
    parse(
        include_bytes!("../fixtures/heterogeneous.pipeline.json"),
        &PipelineLimits::default(),
    )
    .unwrap()
}
fn inputs() -> TensorSet {
    serde_json::from_slice(include_bytes!("../fixtures/inputs.json")).unwrap()
}
fn cpu() -> Pipeline {
    let mut p = model();
    p.stages[1].backend = StageBackend::Cpu;
    p
}
fn math(p: &Pipeline, r: &aixr_pipeline_runtime::PipelineReport, x: &TensorSet) {
    assert_eq!(r.status, Status::Completed, "{:?}", r.error);
    assert!(!r.fallback_used);
    assert_eq!(
        r.outputs["final"]
            .data
            .iter()
            .map(|s| s.value())
            .collect::<Vec<_>>(),
        vec![2., 8., 0., 0.]
    );
    assert_eq!(
        r.outputs["activation"]
            .data
            .iter()
            .map(|s| s.value())
            .collect::<Vec<_>>(),
        vec![1., 4., 0., 0.]
    );
    assert!(
        compare_outputs(
            &r.outputs,
            &reference(p, x, &PipelineLimits::default()).unwrap(),
            None
        )
        .unwrap()
        .passed
    );
}
#[test]
fn cpu_dag_topology_and_math() {
    let p = cpu();
    let l = PipelineLimits::default();
    let x = inputs();
    let plan = plan(&p, &l).unwrap();
    assert_eq!(plan.stage_ids, vec!["pre", "gpu", "post"]);
    assert_eq!(plan.logical_stage_boundary_bytes, 32);
    assert_eq!(plan.logical_input_binding_bytes, 48);
    assert_eq!(plan.logical_heterogeneous_boundary_bytes, 0);
    let r = PipelineRuntime::open(&[], &l).unwrap();
    let out = r.run(&p, &x, &l, &CancellationToken::new()).unwrap();
    math(&p, &out, &x);
    assert_eq!(out.transfers.dispatches, 0);
    assert_eq!(out.logical_stage_boundary_bytes, 32);
}
#[test]
fn preflight_rejects_invalid_binding_and_limits() {
    let l = PipelineLimits::default();
    let mut p = cpu();
    p.stages[1].bindings[0].from = Source::Stage {
        stage: "post".into(),
        output: "F".into(),
    };
    assert!(plan(&p, &l).is_err());
    let mut p = cpu();
    let dup = p.stages[0].bindings[0].clone();
    p.stages[0].bindings.push(dup);
    assert!(plan(&p, &l).is_err());
    let mut p = cpu();
    p.stages[0].bindings.clear();
    assert!(plan(&p, &l).is_err());
    let mut p = cpu();
    p.stages[0].bindings.push(Binding {
        input: "two".into(),
        from: Source::Input { id: "A".into() },
    });
    assert!(plan(&p, &l).is_err());
    let mut p = cpu();
    p.outputs[0].from = Source::Stage {
        stage: "pre".into(),
        output: "not_declared".into(),
    };
    assert!(plan(&p, &l).is_err());
    let mut p = cpu();
    p.outputs.push(p.outputs[0].clone());
    assert!(plan(&p, &l).is_err());
    let p = cpu();
    assert!(plan(
        &p,
        &PipelineLimits {
            max_total_nodes: 1,
            ..l.clone()
        }
    )
    .is_err());
    assert!(plan(
        &p,
        &PipelineLimits {
            max_boundary_bytes: 1,
            ..l.clone()
        }
    )
    .is_err());
    assert!(plan(
        &p,
        &PipelineLimits {
            max_total_scalar_work: 1,
            ..l.clone()
        }
    )
    .is_err());
    let mut x = inputs();
    x.remove("A");
    assert!(PipelineRuntime::open(&[], &l)
        .unwrap()
        .run(&p, &x, &l, &CancellationToken::new())
        .is_err());
    assert!(parse(
        include_bytes!("../fixtures/heterogeneous.pipeline.json"),
        &PipelineLimits {
            pipeline_file_bytes: 1,
            ..l
        }
    )
    .is_err());
}
#[test]
fn true_cycle_even_with_matching_shapes() {
    let p:Pipeline=serde_json::from_str(r#"{"version":1,"inputs":[],"stages":[
      {"id":"a","backend":"cpu","graph":{"version":1,"inputs":[{"id":"x","shape":[1],"dtype":"f32"}],"nodes":[{"id":"y","op":"relu","inputs":["x"]}],"outputs":["y"]},"bindings":[{"input":"x","from":{"source":"stage","stage":"b","output":"y"}}]},
      {"id":"b","backend":"cpu","graph":{"version":1,"inputs":[{"id":"x","shape":[1],"dtype":"f32"}],"nodes":[{"id":"y","op":"relu","inputs":["x"]}],"outputs":["y"]},"bindings":[{"input":"x","from":{"source":"stage","stage":"a","output":"y"}}]}
      ],"outputs":[{"id":"result","from":{"source":"stage","stage":"a","output":"y"}}]}"#).unwrap();
    assert!(plan(&p, &PipelineLimits::default())
        .unwrap_err()
        .to_string()
        .contains("cycle"));
}
#[test]
fn pre_cancel_no_publication_and_unregistered_rejected() {
    let l = PipelineLimits::default();
    let r = PipelineRuntime::open(&[], &l).unwrap();
    let token = CancellationToken::new();
    token.cancel();
    let done = r.run(&cpu(), &inputs(), &l, &token).unwrap();
    assert_eq!(done.status, Status::Cancelled);
    assert!(done.outputs.is_empty());
    assert!(done.trace.is_empty());
    assert!(r
        .run(&model(), &inputs(), &l, &CancellationToken::new())
        .is_err());
}
#[test]
fn actual_cpu_cli() {
    let file = std::env::temp_dir().join(format!("aixr-pipeline-cpu-{}.json", std::process::id()));
    std::fs::write(&file, serde_json::to_vec(&cpu()).unwrap()).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-pipeline"))
        .arg("verify")
        .arg(&file)
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/inputs.json"))
        .output()
        .unwrap();
    std::fs::remove_file(file).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()["passed"],
        true
    );
}
#[cfg(feature = "vulkan")]
mod native {
    use super::*;
    fn config() -> aixr_pipeline_runtime::VulkanRegistration {
        let uuid = std::env::var("AIXR_PIPELINE_TEST_UUID").expect("explicit software Vulkan UUID");
        aixr_pipeline_runtime::VulkanRegistration {
            id: "accel".into(),
            uuid,
            expected_index: None,
            allow_software: true,
            cache_bytes: 1024,
            cache_entries: 8,
            device_pool: Default::default(),
            staging_pool: Default::default(),
            memory_budget: None,
            suballocation: None,
        }
    }
    #[test]
    #[ignore = "requires actual software Vulkan ICD and UUID"]
    fn heterogeneous_cpu_gpu_cpu_repeated_math_and_real_transfers() {
        let p = model();
        let l = PipelineLimits::default();
        let x = inputs();
        let c = config();
        let r = PipelineRuntime::open(std::slice::from_ref(&c), &l).unwrap();
        let first = r.run(&p, &x, &l, &CancellationToken::new()).unwrap();
        math(&p, &first, &x);
        let second = r.run(&p, &x, &l, &CancellationToken::new()).unwrap();
        math(&p, &second, &x);
        for out in [&first, &second] {
            assert_eq!(out.logical_heterogeneous_boundary_bytes, 32);
            assert_eq!(out.logical_stage_boundary_bytes, 32);
            assert_eq!(out.transfers.dispatches, 2);
            assert_eq!(out.transfers.device_download_bytes, 16);
            assert_eq!(out.trace[0].backend, StageBackend::Cpu);
            assert_eq!(out.trace[2].backend, StageBackend::Cpu);
            assert_eq!(out.trace[1].uuid.as_deref(), Some(c.uuid.as_str()));
            assert_eq!(out.trace[1].physical_gpu, Some(false));
        }
        assert_eq!(first.transfers.device_tensor_upload_bytes, 24);
        assert_eq!(second.transfers.device_tensor_upload_bytes, 16);
        assert_eq!(
            first.trace[1].native_session_id,
            second.trace[1].native_session_id
        );
        assert_eq!(first.trace[1].session_job_id, Some(1));
        assert_eq!(second.trace[1].session_job_id, Some(2));
        assert_eq!(second.trace[1].cache_hits, Some(1));
        assert_eq!(first.run_id, 1);
        assert_eq!(second.run_id, 2);
        // Every stage input is refreshed despite the inline bias cache.
        let mut changed = x.clone();
        changed.get_mut("A").unwrap().data[0] = aixr_graph::schema::Scalar::Number(3.);
        let third = r.run(&p, &changed, &l, &CancellationToken::new()).unwrap();
        assert!(
            compare_outputs(&third.outputs, &reference(&p, &changed, &l).unwrap(), None)
                .unwrap()
                .passed
        );
        assert_ne!(
            third.outputs["final"].data[0].value(),
            first.outputs["final"].data[0].value()
        );
    }
    #[test]
    #[ignore = "requires actual software Vulkan ICD and UUID"]
    fn unsupported_late_stage_rejects_before_pipeline_execution() {
        let l = PipelineLimits::default();
        let runtime = PipelineRuntime::open(&[config()], &l).unwrap();
        let mut p = model();
        p.stages[1].graph.nodes[1].op = aixr_graph::schema::Operation::Sum;
        p.stages[1].graph.nodes[1].attrs.axes = Some(vec![0]);
        assert!(runtime
            .run(&p, &inputs(), &l, &CancellationToken::new())
            .is_err());
        let out = runtime
            .run(&model(), &inputs(), &l, &CancellationToken::new())
            .unwrap();
        assert_eq!(out.trace[1].session_job_id, Some(1));
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual software Vulkan ICD and UUID"]
fn actual_middle_stage_budget_failure_never_publishes_prior_cpu_values() {
    let l = PipelineLimits::default();
    let c = aixr_pipeline_runtime::VulkanRegistration {
        id: "accel".into(),
        uuid: std::env::var("AIXR_PIPELINE_TEST_UUID").unwrap(),
        expected_index: None,
        allow_software: true,
        cache_bytes: 0,
        cache_entries: 0,
        device_pool: Default::default(),
        staging_pool: Default::default(),
        suballocation: None,
        memory_budget: Some(aixr_pipeline_runtime::MemoryBudgetSpec {
            max_device_bytes: 0,
            max_staging_bytes: 1024,
            max_total_bytes: 1024,
            max_allocations: 8,
        }),
    };
    let r = PipelineRuntime::open(&[c], &l).unwrap();
    let result = r
        .run(&model(), &inputs(), &l, &CancellationToken::new())
        .unwrap();
    assert_eq!(result.status, Status::Failed);
    assert!(result.outputs.is_empty());
    assert_eq!(result.trace.len(), 2);
    assert_eq!(result.trace[0].id, "pre");
    assert_eq!(result.trace[0].status, Status::Completed);
    assert_eq!(result.trace[1].id, "gpu");
    assert_eq!(result.trace[1].status, Status::Failed);
    assert_eq!(result.transfers.device_tensor_upload_bytes, 0);
    // Failure of this device stage does not substitute CPU, but an explicitly
    // declared CPU pipeline remains legal on the same runtime afterward.
    math(
        &cpu(),
        &r.run(&cpu(), &inputs(), &l, &CancellationToken::new())
            .unwrap(),
        &inputs(),
    );
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual software Vulkan ICD and UUID"]
fn actual_heterogeneous_cli() {
    let path = std::env::temp_dir().join(format!("aixr-pipeline-gpu-{}.json", std::process::id()));
    let c = serde_json::json!([{"id":"accel","uuid":std::env::var("AIXR_PIPELINE_TEST_UUID").unwrap(),"allow_software":true,"cache_bytes":1024,"cache_entries":8}]);
    std::fs::write(&path, serde_json::to_vec(&c).unwrap()).unwrap();
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-pipeline"))
        .args([
            "run",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/fixtures/heterogeneous.pipeline.json"
            ),
            concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/inputs.json"),
        ])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(
        j["outputs"]["final"]["data"],
        serde_json::json!([2., 8., 0., 0.])
    );
    assert_eq!(j["transfers"]["device_tensor_upload_bytes"], 24);
    assert_eq!(j["transfers"]["device_download_bytes"], 16);
    assert_eq!(j["logical_heterogeneous_boundary_bytes"], 32);
}
