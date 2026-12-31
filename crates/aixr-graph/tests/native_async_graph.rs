#![cfg(feature = "vulkan")]
//! End-to-end user-facing native async graph CLI and Rust session qualification.
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{Graph, Limits, TensorSet},
    vulkan::native_async::{submit_native_graph, NativeGraphStatus},
};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, AsyncLimits, MemoryBudget,
    SuballocationConfig, VulkanBackend,
};
use std::{path::PathBuf, process::Command, time::Duration};

fn selected() -> (usize, AdapterSelector, AdapterPolicy) {
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(0, |s| s.parse().unwrap());
    let info = enumerate_devices().unwrap().remove(index);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(info.kind, AdapterKind::SoftwareCpu);
    }
    let policy = if std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1") {
        AdapterPolicy::AnyVulkan
    } else {
        AdapterPolicy::PhysicalGpuOnly
    };
    (
        index,
        AdapterSelector::ExpectedUuid {
            index,
            uuid: info.uuid,
        },
        policy,
    )
}
fn gpu() -> VulkanBackend {
    let (_, selector, policy) = selected();
    let config = SuballocationConfig {
        block_bytes: 4096,
        max_blocks: 32,
        max_idle_blocks: 2,
        max_live_slices: 256,
    };
    VulkanBackend::open_with_mapped_shared_pools(
        selector,
        policy,
        MemoryBudget::UNLIMITED,
        config,
        config,
    )
    .unwrap()
}
fn fixture() -> Graph {
    serde_json::from_str(r#"{
      "version":1,
      "inputs":[
        {"id":"a","shape":[2,3],"dtype":"f32","data":[1,2,3,-1,0,2]},
        {"id":"b","shape":[3,4],"dtype":"f32","data":[2,-1,3,4,0,3,-1,1,-2,1,2,-3]},
        {"id":"bias","shape":[4],"dtype":"f32","data":[5,-4,1,2]},
        {"id":"ba","shape":[2,1,3],"dtype":"f32","data":[1,2,3,-1,0,2]},
        {"id":"bb","shape":[2,3,2],"dtype":"f32","data":[2,-1,0,3,-2,1,1,2,3,4,5,6]},
        {"id":"empty","shape":[2,0],"dtype":"f32","data":[]}
      ],
      "nodes":[
        {"id":"mm","op":"matmul","inputs":["a","b"]},
        {"id":"bm","op":"matmul","inputs":["ba","bb"]},
        {"id":"biased","op":"add","inputs":["bias","mm"]},
        {"id":"clipped","op":"clamp","inputs":["biased"],"attrs":{"lo":-2,"hi":3}},
        {"id":"rel","op":"relu","inputs":["clipped"]},
        {"id":"sq","op":"mul","inputs":["rel","rel"]},
        {"id":"prob","op":"softmax","inputs":["sq"],"attrs":{"axis":1}},
        {"id":"total","op":"sum","inputs":["prob"],"attrs":{"axes":[1]}},
        {"id":"norm","op":"rms_norm","inputs":["biased"],"attrs":{"trailing_axes":1,"epsilon":0.00001}},
        {"id":"ln","op":"layer_norm","inputs":["mm"],"attrs":{"trailing_axes":1,"epsilon":0.00001}},
        {"id":"zero","op":"sum","inputs":["empty"],"attrs":{"axes":[1]}},
        {"id":"lse","op":"logsumexp","inputs":["empty"],"attrs":{"axes":[1]}}
      ],
      "outputs":["mm","bm","prob","total","norm","ln","zero","lse"]
    }"#).unwrap()
}
fn compare(g: &Graph, outputs: &TensorSet) {
    let oracle = reference_outputs(g, &TensorSet::new(), &Limits::default()).unwrap();
    let check = compare_outputs(outputs, &oracle, None).unwrap();
    assert!(check.passed, "{check:?}");
}
fn purge(gpu: &VulkanBackend) {
    gpu.purge_mapped_staging();
    gpu.purge_suballocation();
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires selected actual Vulkan ICD"]
fn submits_complete_native_graph_before_poll_and_matches_scalar_reference() {
    let gpu = gpu();
    let g = fixture();
    let mut job = submit_native_graph(
        &gpu,
        &g,
        &TensorSet::new(),
        &Limits::default(),
        AsyncLimits::default(),
    )
    .unwrap();
    let submitted = job.submitted();
    assert_eq!(submitted.native_submissions, 25);
    assert_eq!(submitted.native_dispatches_submitted, 12);
    assert_eq!(submitted.unobserved_submissions, 25);
    assert_eq!(submitted.native_fences_completed, 0);
    assert_eq!((submitted.fence_waits, submitted.fence_polls), (0, 0));
    assert_eq!(gpu.stats().submissions, 0);
    assert!(job.report().is_err());
    assert_eq!(job.status(), NativeGraphStatus::Pending);
    let _ = job.poll().unwrap();
    assert_eq!(job.wait(Duration::MAX).unwrap(), NativeGraphStatus::Ready);
    let report = job.report().unwrap();
    compare(&g, &report.output);
    assert_eq!(report.events.len(), 26);
    assert_eq!(report.completed.native_fences_completed, 25);
    assert_eq!(report.completed.unobserved_submissions, 0);
    assert!(!report.fallback_used);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert!(!report.adapter.physical_gpu);
    }
    let by_value = report
        .events
        .iter()
        .filter(|e| e.role != "output")
        .map(|event| (event.value.as_str(), event))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(by_value["sq"].dependencies, vec![by_value["rel"].event]);
    assert_eq!(
        by_value["biased"].dependencies,
        vec![by_value["mm"].event, by_value["bias"].event]
    );
    assert_eq!(
        report
            .events
            .iter()
            .find(|e| e.role == "output" && e.value == "prob")
            .unwrap()
            .dependencies,
        vec![by_value["prob"].event]
    );
    assert_eq!(gpu.stats().submissions, 25);
    assert_eq!(gpu.stats().dispatches, 12);
    assert_eq!(gpu.stats().host_submit_wait_ns, 0);
    let mapped = gpu.mapped_staging_usage().unwrap();
    assert!(mapped.native_maps > 0);
    drop(job);
    purge(&gpu);
    eprintln!(
        "graph {} values matched independent reference, submitted {submitted:?}, mapped={mapped:?}",
        report.output.values().map(|v| v.data.len()).sum::<usize>()
    );
}

#[test]
#[ignore = "requires selected actual Vulkan ICD"]
fn graph_capability_and_capacity_preflight_rejects_without_native_upload() {
    let gpu = gpu();
    let body = fixture();
    let l = Limits::default();
    let defaults = AsyncLimits::default();
    let g = &body;
    for limits in [
        AsyncLimits {
            max_events: 25,
            max_pending_submissions: 25,
            ..defaults
        },
        AsyncLimits {
            max_pending_submissions: 24,
            ..defaults
        },
        AsyncLimits {
            max_retained_readback_bytes: 4,
            ..defaults
        },
    ] {
        assert!(submit_native_graph(&gpu, g, &TensorSet::new(), &l, limits).is_err());
    }
    let mut bad = body.clone();
    bad.nodes[0].op = aixr_graph::schema::Operation::Concat;
    bad.nodes[0].attrs.axis = Some(0);
    assert!(submit_native_graph(&gpu, &bad, &TensorSet::new(), &l, defaults).is_err());
    let mut f64 = body.clone();
    f64.inputs[0].dtype = aixr_graph::schema::FloatType::F64;
    assert!(submit_native_graph(&gpu, &f64, &TensorSet::new(), &l, defaults).is_err());
    let mut affine = body.clone();
    affine
        .nodes
        .iter_mut()
        .find(|n| n.id == "norm")
        .unwrap()
        .inputs
        .push("bias".into());
    assert!(submit_native_graph(&gpu, &affine, &TensorSet::new(), &l, defaults).is_err());
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    assert_eq!(gpu.stats().submissions, 0);
    assert_eq!(gpu.mapped_staging_usage().unwrap().native_maps, 0);
}

#[test]
#[ignore = "requires selected actual Vulkan ICD"]
fn two_graphs_submit_independently_and_cancel_one_without_harming_other() {
    let gpu = gpu();
    let g = fixture();
    let mut first = submit_native_graph(
        &gpu,
        &g,
        &TensorSet::new(),
        &Limits::default(),
        AsyncLimits::default(),
    )
    .unwrap();
    let mut second = submit_native_graph(
        &gpu,
        &g,
        &TensorSet::new(),
        &Limits::default(),
        AsyncLimits::default(),
    )
    .unwrap();
    assert_eq!(first.submitted().native_submissions, 25);
    assert_eq!(second.submitted().native_submissions, 25);
    assert_eq!(gpu.stats().submissions, 0);
    assert_eq!(
        first.cancel().unwrap(),
        NativeGraphStatus::CancelledDraining
    );
    assert!(first.report().is_err());
    // Do not wait on first's fences before second; native queue dependencies
    // and backing lease ownership must suffice.
    assert_eq!(
        second.wait(Duration::MAX).unwrap(),
        NativeGraphStatus::Ready
    );
    compare(&g, &second.report().unwrap().output);
    assert_eq!(
        first.wait(Duration::MAX).unwrap(),
        NativeGraphStatus::Cancelled
    );
    assert!(first.report().is_err());
    assert_eq!(first.statistics().retained_readback_bytes, 0);
    assert_eq!(gpu.stats().submissions, 50);
    drop(first);
    drop(second);
    purge(&gpu);
}

#[test]
#[ignore = "requires selected actual Vulkan ICD"]
fn actual_cli_issues_fence_dag_and_returns_no_output_on_preflight_error() {
    let (index, _, policy) = selected();
    let graph =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/matmul_bias_relu.axt.json");
    let cli = env!("CARGO_BIN_EXE_aixr-async");
    let options = || {
        let mut cmd = Command::new(cli);
        cmd.arg(&graph)
            .arg("--device")
            .arg(format!("vulkan:{index}"));
        if policy == AdapterPolicy::AnyVulkan {
            cmd.arg("--allow-software-vulkan");
        }
        cmd
    };
    let output = options()
        .arg("--mapped-staging-block")
        .arg("4096")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(doc["submitted"]["native_submissions"], 7);
    assert_eq!(doc["submitted"]["fence_waits"], 0);
    assert_eq!(doc["completed"]["native_fences_completed"], 7);
    assert_eq!(doc["fallback_used"], false);
    let outputs: TensorSet = serde_json::from_value(doc["output"].clone()).unwrap();
    let g: Graph = serde_json::from_slice(&std::fs::read(&graph).unwrap()).unwrap();
    compare(&g, &outputs);
    let bad = options().args(["--max-pending", "2"]).output().unwrap();
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("pending submission cap"));
}
