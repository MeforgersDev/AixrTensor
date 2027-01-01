#![cfg(feature = "vulkan")]
use aixr_runtime::{
    typed_graph as tg, NativeFenceLimits, Runtime, RuntimeConfig, SuballocationConfig,
    TypedJobPhase, VulkanDeviceConfig, VulkanMemoryBudget,
};
use std::time::Duration;

fn graph() -> tg::Graph {
    let n = 512usize;
    let mut nodes = vec![];
    let mut prev = "x".to_owned();
    for i in 0..40 {
        let id = format!("v{i:02}");
        nodes.push(tg::Node {
            id: id.clone(),
            inputs: vec![prev, "b".into()],
            op: tg::Op::IntegerBinary {
                op: tg::IntegerBinary::Add,
                overflow: tg::Overflow::Checked,
            },
        });
        prev = id;
    }
    nodes.reverse();
    tg::Graph {
        version: 1,
        inputs: vec![
            tg::Input {
                id: "x".into(),
                shape: vec![n],
                dtype: tg::DType::I64,
                constant: None,
            },
            tg::Input {
                id: "b".into(),
                shape: vec![n],
                dtype: tg::DType::I64,
                constant: Some(tg::Data::I64(vec![5; n])),
            },
        ],
        nodes,
        outputs: vec![prev],
    }
}
fn input(value: i64) -> tg::TensorSet {
    tg::TensorSet::from([(
        "x".into(),
        tg::Literal {
            shape: vec![512],
            data: tg::Data::I64(vec![value; 512]),
        },
    )])
}
#[test]
#[ignore = "requires actual software Vulkan native signed queue"]
fn common_runtime_windowed_session_admission_failure_cancel_and_replay() {
    let info = aixr_runtime::enumerate_vulkan_adapters()
        .unwrap()
        .into_iter()
        .find(|a| a.software_cpu && a.compute_queue)
        .expect("actual software ICD");
    let mut config = RuntimeConfig::bounded(16 << 20, 2);
    let mut d = VulkanDeviceConfig::new(info.adapter_index, true);
    d.expected_uuid = Some(info.uuid.clone());
    d.max_contexts = 1;
    d.max_inflight = 2;
    d.suballocation_per_context = Some(SuballocationConfig {
        block_bytes: 8192,
        max_blocks: 32,
        max_idle_blocks: 2,
        max_live_slices: 128,
    });
    d.device_memory_budget_per_context = Some(VulkanMemoryBudget {
        max_device_bytes: 64 * 1024,
        max_staging_bytes: 64 * 1024,
        max_total_bytes: 128 * 1024,
        max_allocations: 128,
    });
    config.vulkan_devices.push(d);
    let runtime = Runtime::new(config).unwrap();
    let device = runtime
        .find_device(&format!("vulkan:{}", info.adapter_index))
        .unwrap();
    let graph = graph();
    let limits = tg::Limits::default();
    let conf = tg::SessionConfig {
        workers: tg::WorkerConfig {
            workers: 1,
            queue_capacity: 2,
        },
        max_inflight_jobs: 2,
        max_inflight_logical_bytes: 2 << 20,
    };
    let fence = NativeFenceLimits {
        max_events: 128,
        max_pending_submissions: 2,
        max_retained_readback_bytes: 8192,
    };
    assert!(runtime
        .open_typed_session_native_fence(device, &graph, &limits, conf, 32 * 1024, fence)
        .is_err());
    assert!(runtime
        .open_typed_session_native_fence_windowed(
            runtime.cpu_device(),
            &graph,
            &limits,
            conf,
            32 * 1024,
            fence
        )
        .is_err());
    assert!(runtime
        .open_typed_session_native_fence_windowed(device, &graph, &limits, conf, 1, fence)
        .is_err());
    assert_eq!(
        runtime.vulkan_context_stats(device).unwrap()[0].jobs_started,
        0
    );
    let session = runtime
        .open_typed_session_native_fence_windowed(device, &graph, &limits, conf, 32 * 1024, fence)
        .unwrap();
    runtime.pause_dispatch().unwrap();
    let queued = runtime.submit_typed_job(session, input(1)).unwrap();
    runtime.request_typed_cancel(session, queued).unwrap();
    assert_eq!(
        runtime
            .wait_typed_job(session, queued, Duration::from_secs(10))
            .unwrap()
            .phase,
        TypedJobPhase::Cancelled
    );
    assert!(runtime.take_typed_result(session, queued).is_err());
    runtime.release_typed_job(session, queued).unwrap();
    runtime.resume_dispatch().unwrap();
    let fail = runtime
        .submit_typed_job(session, input(i64::MAX - 1))
        .unwrap();
    assert_eq!(
        runtime
            .wait_typed_job(session, fail, Duration::from_secs(60))
            .unwrap()
            .phase,
        TypedJobPhase::Failed
    );
    assert!(runtime.take_typed_result(session, fail).is_err());
    runtime.release_typed_job(session, fail).unwrap();
    let mut values = 0;
    for v in [-(1i64 << 55), -5, 7] {
        let job = runtime.submit_typed_job(session, input(v)).unwrap();
        assert_eq!(
            runtime
                .wait_typed_job(session, job, Duration::from_secs(60))
                .unwrap()
                .phase,
            TypedJobPhase::Succeeded
        );
        let result = runtime.take_typed_result(session, job).unwrap();
        assert!(!result.report.execution.fallback_used);
        assert!(
            matches!(&result.report.execution.outputs["v39"].data,tg::Data::I64(data) if data==&vec![v+200;512])
        );
        let t = result.vulkan.unwrap();
        assert_eq!(t.adapter, info);
        let f = t.native_fence.unwrap();
        assert_eq!(f.issue_mode, "windowed");
        assert_eq!(f.submitted.peak_unobserved_submissions, 2);
        assert!(f.submitted.released_events > 35);
        assert_eq!(f.completed.fences_completed, 43);
        assert_eq!(f.completed.live_events, 1);
        assert_eq!(t.dispatches, 40);
        values += 512;
        runtime.release_typed_job(session, job).unwrap();
    }
    runtime.close_session(session).unwrap();
    runtime.purge_vulkan_suballocation(device).unwrap();
    let t = &runtime.vulkan_context_stats(device).unwrap()[0];
    assert_eq!(t.memory.total_live_allocations, 0);
    assert_eq!(t.memory.total_pending_bytes, 0);
    assert!(t.terminal_reason.is_none());
    assert_eq!(t.jobs_completed, 3);
    assert_eq!(t.jobs_failed, 1);
    runtime.validate_accounting().unwrap();
    eprintln!("common native Runtime windowed: {values} exact signed outputs; actual peak {} bytes, shared backing reuse {}",t.memory.total_peak_reserved_bytes,t.suballocation.as_ref().unwrap().counters.slices_from_existing_blocks);
}
