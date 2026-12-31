#![cfg(feature = "vulkan")]
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{Graph, Limits, Scalar, TensorSet},
    vulkan::{
        CancellationToken, JobStatus, SessionSelector, SessionState, StatsSnapshot,
        VulkanGraphSession,
    },
};
use std::{env, sync::Arc};

fn fixture() -> Graph {
    serde_json::from_slice(include_bytes!("../fixtures/matmul_bias_relu.axt.json")).unwrap()
}
fn selector() -> (SessionSelector, bool, [u8; 16]) {
    let index: usize = env::var("AIXR_VULKAN_TEST_DEVICE")
        .expect("set device")
        .parse()
        .unwrap();
    let software = env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let devices = aixr_vulkan::enumerate_devices().unwrap();
    let id = devices[index].uuid;
    assert_ne!(id, [0; 16]);
    (
        SessionSelector::ExpectedUuid { index, uuid: id },
        software,
        id,
    )
}
fn check(g: &Graph, job: &aixr_graph::vulkan::SessionJob) {
    assert_eq!(job.status, JobStatus::Completed, "{:?}", job.error);
    let r = job.report.as_ref().unwrap();
    assert!(!r.fallback_used);
    assert!(
        compare_outputs(
            &r.outputs,
            &reference_outputs(g, &TensorSet::new(), &Limits::default()).unwrap(),
            None
        )
        .unwrap()
        .passed
    );
    let d = job.counters_delta.unwrap();
    let v = r.vulkan.as_ref().unwrap();
    assert_eq!(v.dispatches, d.dispatches);
    assert_eq!(v.download_bytes, d.download_bytes);
    assert_eq!(v.tensor_upload_bytes, d.tensor_upload_bytes);
    assert_eq!(
        d,
        job.counters_after
            .checked_delta(job.counters_before)
            .unwrap()
    );
}
#[test]
fn checked_delta_rejects_corrupt_snapshots() {
    let a = StatsSnapshot {
        dispatches: 2,
        download_bytes: 4,
        ..StatsSnapshot::default()
    };
    let b = StatsSnapshot {
        dispatches: 5,
        download_bytes: 20,
        ..StatsSnapshot::default()
    };
    assert_eq!(b.checked_delta(a).unwrap().dispatches, 3);
    assert!(a.checked_delta(b).is_err());
    assert!(StatsSnapshot {
        dispatches: u64::MAX,
        ..b
    }
    .checked_delta(a)
    .is_err());
}
#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn real_repeated_graph_resident_constants_and_job_counters() {
    let (sel, soft, id) = selector();
    let s = VulkanGraphSession::open(sel, soft, 1024, 16).unwrap();
    let l = Limits::default();
    let g = fixture();
    let empty = TensorSet::new();
    let a = s.run(&g, &empty, &l, &CancellationToken::new()).unwrap();
    check(&g, &a);
    assert_eq!(a.id, 1);
    assert_eq!(a.cache.hits, 0);
    assert_eq!(a.cache.misses, 3);
    assert_eq!(a.counters_delta.unwrap().tensor_upload_bytes, 56);
    let b = s.run(&g, &empty, &l, &CancellationToken::new()).unwrap();
    check(&g, &b);
    assert_eq!(b.id, 2);
    assert_eq!(b.cache.hits, 3);
    assert_eq!(b.cache.retained_device_logical_bytes, 56);
    assert_eq!(b.counters_delta.unwrap().tensor_upload_bytes, 0);
    assert_eq!(b.counters_delta.unwrap().dispatches, 3);
    assert_eq!(b.counters_delta.unwrap().download_bytes, 16);
    assert_eq!(b.counters_before, a.counters_after);
    // Same input ID, changed bits. No stale cache reuse.
    let mut changed = g.clone();
    changed.inputs[0].data.as_mut().unwrap()[0] = Scalar::Number(3.);
    let c = s
        .run(&changed, &empty, &l, &CancellationToken::new())
        .unwrap();
    check(&changed, &c);
    assert_eq!(c.cache.hits, 2);
    assert_eq!(c.cache.misses, 1);
    assert_eq!(c.cache.evictions, 1);
    assert_eq!(c.counters_delta.unwrap().tensor_upload_bytes, 24);
    let stats = s.statistics().unwrap();
    assert_eq!(stats.jobs_started, 3);
    assert_eq!(stats.jobs_completed, 3);
    assert_eq!(stats.cumulative.dispatches, 9);
    assert_eq!(stats.cumulative.tensor_upload_bytes, 80);
    assert_eq!(stats.cumulative.download_bytes, 48);
    assert_eq!(
        stats.adapter.uuid,
        id.iter().map(|x| format!("{x:02x}")).collect::<String>()
    );
    if !soft {
        assert!(stats.adapter.physical_gpu);
    }
    s.clear_cache().unwrap();
    assert_eq!(s.statistics().unwrap().cache.retained_entries, 0);
    let d = s.run(&g, &empty, &l, &CancellationToken::new()).unwrap();
    check(&g, &d);
    assert_eq!(d.counters_delta.unwrap().tensor_upload_bytes, 56);
    eprintln!("persistent session UUID={} first=56B second=0B input upload, changed=24B, each 3 dispatch and 16B readback",stats.adapter.uuid);
}
#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn real_exclusive_workers_cancel_error_and_recovery() {
    let (sel, soft, _) = selector();
    let s = Arc::new(VulkanGraphSession::open(sel, soft, 0, 0).unwrap());
    let l = Limits::default();
    let g = fixture();
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let a = s.run(&g, &TensorSet::new(), &l, &cancelled).unwrap();
    assert_eq!(a.status, JobStatus::Cancelled);
    assert_eq!(a.counters_delta.unwrap(), StatsSnapshot::default());
    assert!(a.report.is_none());
    assert_eq!(a.state_after, SessionState::Ready);
    let mut bad = g.clone();
    bad.nodes[0].op = aixr_graph::schema::Operation::Conv2d;
    let b = s
        .run(&bad, &TensorSet::new(), &l, &CancellationToken::new())
        .unwrap();
    assert_eq!(b.status, JobStatus::Failed);
    assert_eq!(b.counters_delta.unwrap(), StatsSnapshot::default());
    let workers: Vec<_> = (0..3)
        .map(|_| {
            let s = s.clone();
            let g = g.clone();
            let l = l.clone();
            std::thread::spawn(move || {
                let r = s
                    .run(&g, &TensorSet::new(), &l, &CancellationToken::new())
                    .unwrap();
                check(&g, &r);
                r
            })
        })
        .collect();
    let mut jobs: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
    jobs.sort_by_key(|r| r.id);
    assert_eq!(jobs.iter().map(|r| r.id).collect::<Vec<_>>(), vec![3, 4, 5]);
    for pair in jobs.windows(2) {
        assert_eq!(pair[0].counters_after, pair[1].counters_before);
    }
    for job in jobs {
        let d = job.counters_delta.unwrap();
        assert_eq!(d.tensor_upload_bytes, 56);
        assert_eq!(d.dispatches, 3);
    }
    let stats = s.statistics().unwrap();
    assert_eq!(stats.jobs_started, 5);
    assert_eq!(stats.jobs_cancelled, 1);
    assert_eq!(stats.jobs_failed, 1);
    assert_eq!(stats.jobs_completed, 3);
    assert_eq!(stats.cumulative.dispatches, 9);
}
#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn real_uuid_and_bounded_cache() {
    let (sel, soft, id) = selector();
    let mut wrong = id;
    wrong[0] ^= 1;
    assert!(VulkanGraphSession::open(SessionSelector::Uuid(wrong), soft, 1024, 16).is_err());
    assert!(VulkanGraphSession::open(SessionSelector::Uuid([0; 16]), soft, 1024, 16).is_err());
    let s = VulkanGraphSession::open(sel, soft, 24, 1).unwrap();
    let g = fixture();
    let l = Limits::default();
    for _ in 0..2 {
        let j = s
            .run(&g, &TensorSet::new(), &l, &CancellationToken::new())
            .unwrap();
        check(&g, &j);
        assert!(j.cache.retained_entries <= 1);
        assert!(j.cache.retained_device_logical_bytes <= 24);
        assert!(j.cache.retained_host_key_bytes <= 24);
    }
    if soft && !s.statistics().unwrap().adapter.physical_gpu {
        assert!(VulkanGraphSession::open(sel, false, 0, 0).is_err());
    }
}
#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn real_cli_repeats_same_uuid_session() {
    let (_, soft, id) = selector();
    let uuid = id.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-session"));
    command.args([&uuid, "1024", "16"]);
    if soft {
        command.arg("--allow-software-vulkan");
    }
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/matmul_bias_relu.axt.json"
    );
    let r = command.args([path, path]).output().unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let lines: Vec<serde_json::Value> = String::from_utf8(r.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["job"]["counters_delta"]["tensor_upload_bytes"], 56);
    assert_eq!(lines[1]["job"]["counters_delta"]["tensor_upload_bytes"], 0);
    assert_eq!(lines[1]["verification"]["passed"], true);
    assert_eq!(lines[2]["session"]["cumulative"]["dispatches"], 6);
}

#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn external_inputs_never_reuse_inline_cache_and_masks_remain_per_job() {
    let (sel, soft, _) = selector();
    let session = VulkanGraphSession::open(sel, soft, 4096, 32).unwrap();
    let l = Limits::default();
    let mut g = fixture();
    let first = session
        .run(&g, &TensorSet::new(), &l, &CancellationToken::new())
        .unwrap();
    check(&g, &first);
    let id = g.inputs[0].id.clone();
    let mut data = g.inputs[0].data.take().unwrap();
    data[0] = Scalar::Number(-2.);
    let external: TensorSet = [(
        id,
        aixr_graph::schema::TensorData {
            shape: g.inputs[0].shape.clone(),
            dtype: g.inputs[0].dtype,
            data,
        },
    )]
    .into();
    for _ in 0..2 {
        let job = session
            .run(&g, &external, &l, &CancellationToken::new())
            .unwrap();
        assert_eq!(job.status, JobStatus::Completed);
        assert_eq!(job.cache.hits, 2);
        assert_eq!(job.counters_delta.unwrap().tensor_upload_bytes, 24);
        let r = job.report.unwrap();
        assert!(
            compare_outputs(
                &r.outputs,
                &reference_outputs(&g, &external, &l).unwrap(),
                None
            )
            .unwrap()
            .passed
        );
    }
    session.clear_cache().unwrap();
    let attention: Graph =
        serde_json::from_slice(include_bytes!("../fixtures/batched_attention.axt.json")).unwrap();
    let a = session
        .run(&attention, &TensorSet::new(), &l, &CancellationToken::new())
        .unwrap();
    check(&attention, &a);
    let b = session
        .run(&attention, &TensorSet::new(), &l, &CancellationToken::new())
        .unwrap();
    check(&attention, &b);
    assert_eq!(a.counters_delta.unwrap().tensor_upload_bytes, 440);
    assert_eq!(b.counters_delta.unwrap().tensor_upload_bytes, 120);
    assert_eq!(b.report.unwrap().vulkan.unwrap().mask_upload_bytes, 120);
}

#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn real_graph_context_actual_memory_budget_and_cache_release() {
    use aixr_vulkan::MemoryBudget;
    let (sel, soft, _) = selector();
    let l = Limits::default();
    let g = fixture();
    let empty = TensorSet::new();
    let deny = VulkanGraphSession::open_with_memory_budget(
        sel,
        soft,
        0,
        0,
        MemoryBudget {
            max_device_bytes: 0,
            max_staging_bytes: 0,
            max_total_bytes: 0,
            max_allocations: 0,
        },
    )
    .unwrap();
    let denied = deny.run(&g, &empty, &l, &CancellationToken::new()).unwrap();
    assert_eq!(denied.status, JobStatus::Failed);
    assert!(denied.report.is_none());
    assert_eq!(denied.counters_delta.unwrap().dispatches, 0);
    let memory = deny.memory_usage().unwrap();
    assert_eq!(memory.total.live_bytes, 0);
    assert!(memory.denied_reservations > 0);
    let ok = VulkanGraphSession::open_with_memory_budget(
        sel,
        soft,
        1024,
        16,
        MemoryBudget {
            max_device_bytes: 65536,
            max_staging_bytes: 65536,
            max_total_bytes: 131072,
            max_allocations: 128,
        },
    )
    .unwrap();
    let a = ok.run(&g, &empty, &l, &CancellationToken::new()).unwrap();
    check(&g, &a);
    let used = ok.statistics().unwrap();
    assert!(used.memory.device.live_bytes >= 56);
    assert_eq!(used.memory.staging.live_bytes, 0);
    assert!(used.memory.total.peak_reserved_bytes <= 131072);
    assert_ne!(
        used.native_session_id,
        deny.statistics().unwrap().native_session_id
    );
    ok.clear_cache().unwrap();
    assert_eq!(ok.memory_usage().unwrap().total.live_bytes, 0);
    let b = ok.run(&g, &empty, &l, &CancellationToken::new()).unwrap();
    check(&g, &b);
    assert_eq!(b.counters_delta.unwrap().tensor_upload_bytes, 56);
    println!("actual graph budget denied zero-cap native allocations; cache live={} peak_reserved={} bytes; clear releases all",used.memory.device.live_bytes,used.memory.total.peak_reserved_bytes);
}
