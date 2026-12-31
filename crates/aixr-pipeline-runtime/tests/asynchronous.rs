use aixr_graph::{
    oracle::compare_outputs,
    schema::{Scalar, TensorSet},
};
use aixr_pipeline_runtime::{
    asynchronous::{AsyncPipelineRuntime, CancelResult, Phase, QueueError, QueueLimits},
    parse, plan, reference, Pipeline, PipelineLimits, StageBackend,
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn cpu() -> Pipeline {
    let mut p = parse(
        include_bytes!("../fixtures/heterogeneous.pipeline.json"),
        &PipelineLimits::default(),
    )
    .unwrap();
    p.stages[1].backend = StageBackend::Cpu;
    p
}
fn inputs() -> TensorSet {
    serde_json::from_slice(include_bytes!("../fixtures/inputs.json")).unwrap()
}
fn queue(p: &Pipeline) -> (PipelineLimits, QueueLimits) {
    let l = PipelineLimits::default();
    let bytes = plan(p, &l).unwrap().total_elements * 8;
    (l, QueueLimits::bounded(bytes * 8))
}
#[test]
fn paused_timeout_queued_cancel_release_and_shutdown() {
    let p = cpu();
    let (l, q) = queue(&p);
    let r = AsyncPipelineRuntime::open(&[], l, q).unwrap();
    let s = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let e = r.submit(s, p.clone(), inputs()).unwrap();
    assert_eq!(r.poll(s, e).unwrap().phase, Phase::Queued);
    assert_eq!(
        r.wait(s, e, Duration::ZERO).unwrap_err(),
        QueueError::Timeout
    );
    assert_eq!(r.release(s, e).unwrap_err(), QueueError::NotTerminal);
    assert_eq!(r.cancel(s, e).unwrap(), CancelResult::CancelledQueued);
    assert_eq!(r.cancel(s, e).unwrap(), CancelResult::AlreadyTerminal);
    let status = r.poll(s, e).unwrap();
    assert_eq!(status.phase, Phase::Cancelled);
    assert!(status.started_ns.is_none());
    assert_eq!(status.charged_logical_bytes, 0);
    assert!(r.take_result(s, e).unwrap().report.is_none());
    assert_eq!(r.poll(s, e).unwrap_err(), QueueError::StaleJob);
    let e = r.submit(s, p, inputs()).unwrap();
    r.shutdown().unwrap();
    assert!(r.stats().unwrap().worker_exited);
    assert_eq!(r.poll(s, e).unwrap().phase, Phase::Cancelled);
    assert_eq!(r.open_session().unwrap_err(), QueueError::Shutdown);
    r.release(s, e).unwrap();
    r.close_session(s).unwrap();
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
}
#[test]
fn actual_logical_admission_retained_output_budget_and_owned_take() {
    let p = cpu();
    let l = PipelineLimits::default();
    let plan = plan(&p, &l).unwrap();
    let charge = plan.total_elements * 8;
    let mut q = QueueLimits::bounded(charge);
    q.max_inflight = 1;
    q.max_session_inflight = 1;
    let r = AsyncPipelineRuntime::open(&[], l.clone(), q).unwrap();
    let s = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let j = r.submit(s, p.clone(), inputs()).unwrap();
    assert!(matches!(
        r.submit(s, p.clone(), inputs()),
        Err(QueueError::Busy {
            resource: "global inflight",
            ..
        })
    ));
    assert_eq!(r.stats().unwrap().active_logical_bytes, charge);
    r.resume_dispatch().unwrap();
    let done = r.wait(s, j, Duration::from_secs(30)).unwrap();
    assert_eq!(done.phase, Phase::Completed);
    assert_eq!(done.charged_logical_bytes, plan.logical_publication_bytes);
    assert_eq!(done.published_output_count, 2);
    assert_eq!(
        r.stats().unwrap().retained_output_logical_bytes,
        plan.logical_publication_bytes
    );
    assert!(matches!(
        r.submit(s, p.clone(), inputs()),
        Err(QueueError::Busy {
            resource: "global logical bytes",
            ..
        })
    ));
    let owned = r.take_result(s, j).unwrap().report.unwrap();
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
    assert!(
        compare_outputs(&owned.outputs, &reference(&p, &inputs(), &l).unwrap(), None)
            .unwrap()
            .passed
    );
    let next = r.submit(s, p, inputs()).unwrap();
    assert_eq!(
        r.wait(s, next, Duration::from_secs(30)).unwrap().phase,
        Phase::Completed
    );
    r.release(s, next).unwrap();
    assert_eq!(r.poll(s, next).unwrap_err(), QueueError::StaleJob);
    // Moved owned output is valid independently of the released handle.
    assert_eq!(owned.outputs["final"].data[1].value(), 8.);
}
#[test]
fn concurrent_submit_independent_results_and_cross_session_isolation() {
    let p = cpu();
    let (l, q) = queue(&p);
    let r = Arc::new(AsyncPipelineRuntime::open(&[], l.clone(), q).unwrap());
    let a = r.open_session().unwrap();
    let b = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let mut workers = vec![];
    for (i, s) in [(0, a), (1, b), (2, a), (3, b)] {
        let r = r.clone();
        let p = p.clone();
        workers.push(std::thread::spawn(move || {
            let mut x = inputs();
            x.get_mut("A").unwrap().data[0] = Scalar::Number(i as f64);
            let e = r.submit(s, p, x.clone()).unwrap();
            (s, e, x)
        }));
    }
    let mut jobs = workers
        .into_iter()
        .map(|w| w.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(r.stats().unwrap().queued, 4);
    let wrong = if jobs[0].0 == a { b } else { a };
    assert_eq!(
        r.poll(wrong, jobs[0].1).unwrap_err(),
        QueueError::ForeignHandle
    );
    r.resume_dispatch().unwrap();
    jobs.sort_by_key(|(_, e, _)| e.sequence());
    let mut prior = 0;
    for (s, e, x) in jobs {
        let status = r.wait(s, e, Duration::from_secs(30)).unwrap();
        assert_eq!(status.phase, Phase::Completed);
        assert!(status.started_ns.unwrap() >= prior);
        prior = status.finished_ns.unwrap();
        let report = r.take_result(s, e).unwrap().report.unwrap();
        assert!(
            compare_outputs(&report.outputs, &reference(&p, &x, &l).unwrap(), None)
                .unwrap()
                .passed
        );
    }
    assert_eq!(r.stats().unwrap().completed, 4);
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
    r.close_session(a).unwrap();
    assert_eq!(
        r.submit(a, p.clone(), inputs()).unwrap_err(),
        QueueError::StaleSession
    );
    let other = AsyncPipelineRuntime::open(&[], l, QueueLimits::bounded(1 << 20)).unwrap();
    assert_eq!(
        other.submit(b, p, inputs()).unwrap_err(),
        QueueError::ForeignHandle
    );
}
#[test]
fn invalid_admission_job_count_and_close_drop() {
    let p = cpu();
    let (l, mut q) = queue(&p);
    q.max_jobs = 2;
    q.max_inflight = 2;
    q.max_session_inflight = 2;
    let r = AsyncPipelineRuntime::open(&[], l, q).unwrap();
    let s = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let mut x = inputs();
    x.remove("A");
    assert!(matches!(
        r.submit(s, p.clone(), x),
        Err(QueueError::InvalidSubmission(_))
    ));
    assert_eq!(r.stats().unwrap().queued, 0);
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
    let a = r.submit(s, p.clone(), inputs()).unwrap();
    let _b = r.submit(s, p.clone(), inputs()).unwrap();
    r.cancel(s, a).unwrap();
    assert!(matches!(
        r.submit(s, p, inputs()),
        Err(QueueError::Busy {
            resource: "job record",
            ..
        })
    ));
    r.close_session(s).unwrap();
    assert_eq!(r.stats().unwrap().queued, 0);
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
    assert_eq!(r.poll(s, a).unwrap_err(), QueueError::StaleSession);
}
#[test]
fn running_cancellation_has_no_partial_output() {
    let p:Pipeline=serde_json::from_str(r#"{"version":1,"inputs":[],"stages":[{"id":"slow","backend":"cpu","graph":{"version":1,"inputs":[{"id":"X","shape":[96,96],"dtype":"f32","data":[]}],"nodes":[],"outputs":["X"]},"bindings":[]}],"outputs":[{"id":"Y","from":{"source":"stage","stage":"slow","output":"Y"}}]}"#).unwrap();
    let mut p = p;
    p.stages[0].graph.inputs[0].data = Some(vec![Scalar::Number(1. / 96.); 96 * 96]);
    let mut previous = "X".to_owned();
    for i in 0..80 {
        let id = format!("M{i}");
        p.stages[0].graph.nodes.push(aixr_graph::schema::Node {
            id: id.clone(),
            op: aixr_graph::schema::Operation::Matmul,
            inputs: vec![previous, "X".into()],
            attrs: Default::default(),
        });
        previous = id;
    }
    p.stages[0].graph.outputs = vec![previous.clone()];
    p.outputs[0].from = aixr_pipeline_runtime::Source::Stage {
        stage: "slow".into(),
        output: previous,
    };
    let (l, q) = queue(&p);
    let r = AsyncPipelineRuntime::open(&[], l, q).unwrap();
    let s = r.open_session().unwrap();
    let e = r.submit(s, p, TensorSet::new()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let state = r.poll(s, e).unwrap();
        if state.phase == Phase::Running {
            break;
        }
        assert!(!state.phase.is_terminal());
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert_eq!(r.cancel(s, e).unwrap(), CancelResult::RequestedRunning);
    let result = r.wait(s, e, Duration::from_secs(60)).unwrap();
    assert_eq!(result.phase, Phase::Cancelled);
    assert_eq!(result.published_output_count, 0);
    assert_eq!(result.charged_logical_bytes, 0);
    let result = r.take_result(s, e).unwrap();
    if let Some(report) = result.report {
        assert!(report.outputs.is_empty());
    }
    let e = r.submit(s, cpu(), inputs()).unwrap();
    assert_eq!(
        r.wait(s, e, Duration::from_secs(30)).unwrap().phase,
        Phase::Completed
    );
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual software Vulkan UUID"]
fn queued_partition_jobs_preserve_native_context_and_original_oracle() {
    use aixr_pipeline_runtime::{
        partition::{partition, verify_original, Policy},
        VulkanRegistration,
    };
    let g: aixr_graph::Graph =
        serde_json::from_slice(include_bytes!("../fixtures/partition.axt.json")).unwrap();
    let x: TensorSet =
        serde_json::from_slice(include_bytes!("../fixtures/partition.inputs.json")).unwrap();
    let l = PipelineLimits::default();
    let planned = partition(
        &g,
        Policy::VulkanWithCpu {
            device: "accel".into(),
        },
        &l,
    )
    .unwrap()
    .pipeline;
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
    let r = AsyncPipelineRuntime::open(&[c], l.clone(), QueueLimits::bounded(1 << 20)).unwrap();
    let s = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let a = r.submit(s, planned.clone(), x.clone()).unwrap();
    let b = r.submit(s, planned, x.clone()).unwrap();
    assert_eq!(r.stats().unwrap().queued, 2);
    r.resume_dispatch().unwrap();
    for e in [a, b] {
        assert_eq!(
            r.wait(s, e, Duration::from_secs(60)).unwrap().phase,
            Phase::Completed
        );
    }
    let a = r.take_result(s, a).unwrap().report.unwrap();
    let b = r.take_result(s, b).unwrap().report.unwrap();
    assert!(verify_original(&g, &x, &a, &l).unwrap().passed);
    assert!(verify_original(&g, &x, &b, &l).unwrap().passed);
    assert_eq!(a.trace[1].native_session_id, b.trace[1].native_session_id);
    assert_eq!(a.transfers.device_tensor_upload_bytes, 24);
    assert_eq!(b.transfers.device_tensor_upload_bytes, 16);
    assert_eq!(a.transfers.dispatches, 2);
    assert_eq!(b.transfers.dispatches, 2);
    assert_eq!(a.transfers.device_download_bytes, 16);
    assert_eq!(b.transfers.device_download_bytes, 16);
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
}

#[test]
fn session_budget_is_independent_of_global_budget() {
    let p = cpu();
    let l = PipelineLimits::default();
    let charge = plan(&p, &l).unwrap().total_elements * 8;
    let mut q = QueueLimits::bounded(charge * 2);
    q.max_session_logical_bytes = charge;
    let r = AsyncPipelineRuntime::open(&[], l, q).unwrap();
    let a = r.open_session().unwrap();
    let b = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let one = r.submit(a, p.clone(), inputs()).unwrap();
    assert!(matches!(
        r.submit(a, p.clone(), inputs()),
        Err(QueueError::Busy {
            resource: "session logical bytes",
            ..
        })
    ));
    let two = r.submit(b, p, inputs()).unwrap();
    assert_eq!(r.stats().unwrap().active_logical_bytes, charge * 2);
    r.cancel(a, one).unwrap();
    r.cancel(b, two).unwrap();
    r.release(a, one).unwrap();
    r.release(b, two).unwrap();
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
}

#[test]
fn actual_queued_cli_runs_native_pipeline() {
    let path = std::env::temp_dir().join(format!("aixr-queue-cli-{}.json", std::process::id()));
    std::fs::write(&path, serde_json::to_vec(&cpu()).unwrap()).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-pipeline"))
        .arg("queue-verify")
        .arg(&path)
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/inputs.json"))
        .arg("2")
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let records: Vec<serde_json::Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(records.len(), 3);
    assert_eq!(records[0]["verification"]["passed"], true);
    assert_eq!(records[1]["verification"]["passed"], true);
    assert_eq!(records[2]["queue"]["completed"], 2);
    assert_eq!(records[2]["queue"]["charged_logical_bytes"], 0);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual software Vulkan UUID"]
fn actual_queued_device_budget_failure_releases_logical_charge_and_recovers() {
    use aixr_pipeline_runtime::{MemoryBudgetSpec, Status, VulkanRegistration};
    let c = VulkanRegistration {
        id: "accel".into(),
        uuid: std::env::var("AIXR_PIPELINE_TEST_UUID").unwrap(),
        expected_index: None,
        allow_software: true,
        cache_bytes: 0,
        cache_entries: 0,
        device_pool: Default::default(),
        staging_pool: Default::default(),
        suballocation: None,
        memory_budget: Some(MemoryBudgetSpec {
            max_device_bytes: 0,
            max_staging_bytes: 1024,
            max_total_bytes: 1024,
            max_allocations: 8,
        }),
    };
    let p = parse(
        include_bytes!("../fixtures/heterogeneous.pipeline.json"),
        &PipelineLimits::default(),
    )
    .unwrap();
    let (l, q) = queue(&p);
    let r = AsyncPipelineRuntime::open(&[c], l, q).unwrap();
    let s = r.open_session().unwrap();
    let e = r.submit(s, p, inputs()).unwrap();
    let status = r.wait(s, e, Duration::from_secs(30)).unwrap();
    assert_eq!(status.phase, Phase::Failed);
    assert_eq!(status.charged_logical_bytes, 0);
    assert_eq!(status.published_output_count, 0);
    let report = r.take_result(s, e).unwrap().report.unwrap();
    assert!(report.outputs.is_empty());
    assert_eq!(report.trace.len(), 2);
    assert_eq!(report.trace[0].status, Status::Completed);
    assert_eq!(report.trace[1].status, Status::Failed);
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
    let e = r.submit(s, cpu(), inputs()).unwrap();
    assert_eq!(
        r.wait(s, e, Duration::from_secs(30)).unwrap().phase,
        Phase::Completed
    );
}

#[test]
fn no_device_pool_api_does_not_invent_vulkan_context() {
    let l = PipelineLimits::default();
    let r = AsyncPipelineRuntime::open(&[], l, QueueLimits::bounded(1 << 20)).unwrap();
    assert!(r.staging_pool_stats().unwrap().is_empty());
    assert!(r.device_pool_stats().unwrap().is_empty());
    assert!(r.purge_device_pool("invalid").is_err());
    assert!(r.purge_staging_pool("invalid").is_err());
    r.shutdown().unwrap();
    assert!(matches!(
        r.purge_staging_pool("invalid"),
        Err(QueueError::Shutdown)
    ));
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual software Vulkan UUID"]
fn actual_staging_pool_async_queue_owns_persistent_native_context() {
    use aixr_pipeline_runtime::{
        partition::{partition, verify_original, Policy},
        StagingPoolConfig, VulkanRegistration,
    };
    let graph: aixr_graph::Graph =
        serde_json::from_slice(include_bytes!("../fixtures/partition.axt.json")).unwrap();
    let x: TensorSet =
        serde_json::from_slice(include_bytes!("../fixtures/partition.inputs.json")).unwrap();
    let l = PipelineLimits::default();
    let p = partition(
        &graph,
        Policy::VulkanWithCpu {
            device: "accel".into(),
        },
        &l,
    )
    .unwrap()
    .pipeline;
    let c = VulkanRegistration {
        id: "accel".into(),
        uuid: std::env::var("AIXR_PIPELINE_TEST_UUID").unwrap(),
        expected_index: None,
        allow_software: true,
        cache_bytes: 0,
        cache_entries: 0,
        memory_budget: None,
        suballocation: None,
        device_pool: aixr_pipeline_runtime::DevicePoolConfig {
            max_cached_bytes: 64 * 1024,
            max_cached_allocations: 32,
        },
        staging_pool: StagingPoolConfig {
            max_cached_bytes: 64 * 1024,
            max_cached_allocations: 8,
        },
    };
    let r = AsyncPipelineRuntime::open(&[c], l.clone(), QueueLimits::bounded(1 << 20)).unwrap();
    let s1 = r.open_session().unwrap();
    let s2 = r.open_session().unwrap();
    let before = r.staging_pool_stats().unwrap();
    assert_eq!(before.len(), 1);
    assert_eq!(before[0].staging.cached_bytes, 0);
    let run = |session| {
        let e = r.submit(session, p.clone(), x.clone()).unwrap();
        assert_eq!(
            r.wait(session, e, Duration::from_secs(30)).unwrap().phase,
            Phase::Completed
        );
        let report = r.take_result(session, e).unwrap().report.unwrap();
        assert!(verify_original(&graph, &x, &report, &l).unwrap().passed);
        assert!(!report.fallback_used);
        assert!(report.trace[0].staging.is_none());
        assert_eq!(report.trace[1].physical_gpu, Some(false));
        assert_eq!(
            report.trace[1].native_session_id,
            Some(before[0].native_session_id)
        );
        (
            report.trace[1].staging.unwrap(),
            report.trace[1].device_pool.unwrap(),
        )
    };
    let (first, device_first) = run(s1);
    let (second, device_second) = run(s2);
    assert!(device_first.delta.unwrap().new_allocations > 0);
    assert_eq!(device_second.delta.unwrap().new_allocations, 0);
    assert!(device_second.delta.unwrap().hits > 0);
    assert!(first.delta.unwrap().new_allocations > 0);
    assert_eq!(second.delta.unwrap().new_allocations, 0);
    assert!(second.delta.unwrap().hits > 0);
    let warm = r.staging_pool_stats().unwrap();
    assert_eq!(warm[0].staging, second.after);
    assert_eq!(warm[0].staging.cached_bytes, warm[0].staging_live_bytes);
    assert!(warm[0].staging.cached_bytes > 0);
    r.pause_dispatch().unwrap();
    let queued = r.submit(s1, p.clone(), x.clone()).unwrap();
    let purged = r.purge_staging_pool("accel").unwrap();
    assert_eq!(purged.removed_bytes, warm[0].staging.cached_bytes);
    assert_eq!(
        purged.removed_allocations,
        warm[0].staging.cached_allocations
    );
    assert_eq!(r.poll(s1, queued).unwrap().phase, Phase::Queued);
    assert_eq!(r.staging_pool_stats().unwrap()[0].staging_live_bytes, 0);
    let device_warm = r.device_pool_stats().unwrap();
    assert_eq!(device_warm[0].device_pool, device_second.after);
    let p = r.purge_device_pool("accel").unwrap();
    assert_eq!(p.removed_bytes, device_warm[0].device_pool.cached_bytes);
    assert_eq!(r.device_pool_stats().unwrap()[0].device_live_bytes, 0);
    r.resume_dispatch().unwrap();
    assert_eq!(
        r.wait(s1, queued, Duration::from_secs(30)).unwrap().phase,
        Phase::Completed
    );
    let report = r.take_result(s1, queued).unwrap().report.unwrap();
    assert!(verify_original(&graph, &x, &report, &l).unwrap().passed);
    assert!(
        report.trace[1]
            .staging
            .unwrap()
            .delta
            .unwrap()
            .new_allocations
            > 0
    );
    assert_eq!(r.stats().unwrap().charged_logical_bytes, 0);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires explicit actual Vulkan adapter UUID"]
fn real_async_pipeline_shared_suballocation_reuse_and_purge() {
    use aixr_pipeline_runtime::{
        partition::{partition, verify_original, Policy},
        DevicePoolConfig, StagingPoolConfig, SuballocationConfig, VulkanRegistration,
    };
    let graph: aixr_graph::Graph =
        serde_json::from_slice(include_bytes!("../fixtures/partition.axt.json")).unwrap();
    let inputs: TensorSet =
        serde_json::from_slice(include_bytes!("../fixtures/partition.inputs.json")).unwrap();
    let limits = PipelineLimits::default();
    let pipeline = partition(
        &graph,
        Policy::VulkanWithCpu {
            device: "accel".into(),
        },
        &limits,
    )
    .unwrap()
    .pipeline;
    let config = VulkanRegistration {
        id: "accel".into(),
        uuid: std::env::var("AIXR_PIPELINE_TEST_UUID").unwrap(),
        expected_index: None,
        allow_software: true,
        cache_bytes: 0,
        cache_entries: 0,
        memory_budget: None,
        staging_pool: StagingPoolConfig::DISABLED,
        device_pool: DevicePoolConfig::DISABLED,
        suballocation: Some(SuballocationConfig {
            block_bytes: 4096,
            max_blocks: 4,
            max_idle_blocks: 2,
            max_live_slices: 16,
        }),
    };
    let mut conflict = config.clone();
    conflict.device_pool = DevicePoolConfig {
        max_cached_bytes: 4096,
        max_cached_allocations: 4,
    };
    assert!(
        AsyncPipelineRuntime::open(&[conflict], limits.clone(), QueueLimits::bounded(1 << 20))
            .is_err()
    );
    let runtime =
        AsyncPipelineRuntime::open(&[config], limits.clone(), QueueLimits::bounded(1 << 20))
            .unwrap();
    let s1 = runtime.open_session().unwrap();
    let s2 = runtime.open_session().unwrap();
    let identity = runtime.suballocation_stats().unwrap()[0].native_session_id;
    let run = |session| {
        let e = runtime
            .submit(session, pipeline.clone(), inputs.clone())
            .unwrap();
        assert_eq!(
            runtime
                .wait(session, e, Duration::from_secs(30))
                .unwrap()
                .phase,
            Phase::Completed
        );
        let report = runtime.take_result(session, e).unwrap().report.unwrap();
        assert!(
            verify_original(&graph, &inputs, &report, &limits)
                .unwrap()
                .passed
        );
        assert!(!report.fallback_used);
        assert!(report.trace[0].suballocation.is_none());
        assert_eq!(report.trace[1].native_session_id, Some(identity));
        report.trace[1].suballocation.unwrap()
    };
    let first = run(s1);
    let second = run(s2);
    assert_eq!(first.delta.unwrap().native_blocks_allocated, 2);
    assert_eq!(second.delta.unwrap().native_blocks_allocated, 0);
    assert!(second.delta.unwrap().slices_from_existing_blocks > 0);
    let stat = runtime.suballocation_stats().unwrap();
    assert_eq!(stat[0].suballocation, Some(second.after));
    assert_eq!(stat[0].device_live_bytes, second.after.backing_bytes);
    let removed = runtime.purge_suballocation("accel").unwrap().unwrap();
    assert_eq!(removed.removed_blocks, 2);
    assert_eq!(
        runtime.suballocation_stats().unwrap()[0].device_live_bytes,
        0
    );
    let third = run(s1);
    assert_eq!(third.delta.unwrap().native_blocks_allocated, 2);
    runtime.purge_suballocation("accel").unwrap();
    runtime.close_session(s1).unwrap();
    runtime.close_session(s2).unwrap();
    runtime.shutdown().unwrap();
}
