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

#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn persistent_staging_pool_reuses_native_allocations_and_purges() {
    use aixr_graph::staging::StagingPoolConfig;
    let (selector, software, _) = selector();
    let config = StagingPoolConfig {
        max_cached_bytes: 64 * 1024,
        max_cached_allocations: 8,
    };
    let session = VulkanGraphSession::open_with_staging_pool(
        selector,
        software,
        0,
        0,
        aixr_vulkan::MemoryBudget::UNLIMITED,
        config,
    )
    .unwrap();
    let graph = fixture();
    let input = TensorSet::new();
    let limits = Limits::default();
    let first = session
        .run(&graph, &input, &limits, &CancellationToken::new())
        .unwrap();
    check(&graph, &first);
    assert_eq!(first.staging.before.config, config);
    assert_eq!(first.staging.before.cached_bytes, 0);
    assert!(first.staging.delta.unwrap().new_allocations > 0);
    let warm = first.staging.after;
    assert!(warm.cached_allocations >= 2);
    assert!(warm.cached_allocations <= config.max_cached_allocations);
    assert!(warm.cached_bytes > 0 && warm.cached_bytes <= config.max_cached_bytes);
    assert_eq!(warm.checked_out_bytes, 0);
    let before = session.statistics().unwrap();
    assert_eq!(before.memory.staging.live_bytes, warm.cached_bytes);
    let mut hits = 0;
    for _ in 0..6 {
        let repeated = session
            .run(&graph, &input, &limits, &CancellationToken::new())
            .unwrap();
        check(&graph, &repeated);
        let delta = repeated.staging.delta.unwrap();
        assert_eq!(delta.new_allocations, 0);
        assert_eq!(delta.misses, 0);
        assert!(delta.hits > 0);
        hits += delta.hits;
        assert_eq!(repeated.staging.after.checked_out_allocations, 0);
    }
    let after = session.statistics().unwrap();
    assert_eq!(after.native_session_id, before.native_session_id);
    assert_eq!(
        after.staging.counters.new_allocations,
        warm.counters.new_allocations
    );
    assert_eq!(after.staging.counters.hits - warm.counters.hits, hits);
    assert_eq!(after.memory.staging.live_bytes, warm.cached_bytes);
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let cancelled = session.run(&graph, &input, &limits, &cancelled).unwrap();
    assert_eq!(cancelled.status, JobStatus::Cancelled);
    assert_eq!(cancelled.staging.before, cancelled.staging.after);
    let p = session.purge_staging_pool().unwrap();
    assert_eq!(p.removed_allocations, warm.cached_allocations);
    assert_eq!(p.removed_bytes, warm.cached_bytes);
    assert_eq!(session.purge_staging_pool().unwrap().removed_bytes, 0);
    let purged = session.statistics().unwrap();
    assert_eq!(purged.staging.cached_bytes, 0);
    assert_eq!(purged.memory.total.live_bytes, 0);
    let refill = session
        .run(&graph, &input, &limits, &CancellationToken::new())
        .unwrap();
    check(&graph, &refill);
    assert!(refill.staging.delta.unwrap().new_allocations > 0);
    println!(
        "actual staging pool: warm allocations={}, bytes={}, reused_hits={}",
        warm.cached_allocations, warm.cached_bytes, hits
    );
}

#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn allocation_pools_keep_constant_cache_separate_and_purge_independently() {
    use aixr_graph::{device_pool::DevicePoolConfig, staging::StagingPoolConfig};
    let (selector, software, _) = selector();
    let pool = StagingPoolConfig {
        max_cached_bytes: 64 * 1024,
        max_cached_allocations: 32,
    };
    let session = VulkanGraphSession::open_with_allocation_pools(
        selector,
        software,
        1024,
        16,
        aixr_vulkan::MemoryBudget::UNLIMITED,
        pool,
        DevicePoolConfig {
            max_cached_bytes: 64 * 1024,
            max_cached_allocations: 32,
        },
    )
    .unwrap();
    let graph = fixture();
    let limits = Limits::default();
    let run = || {
        session
            .run(
                &graph,
                &TensorSet::new(),
                &limits,
                &CancellationToken::new(),
            )
            .unwrap()
    };
    let first = run();
    check(&graph, &first);
    assert!(first.device_pool.delta.unwrap().new_allocations > 0);
    assert!(first.device_pool.after.cached_bytes > 0);
    let mut hits = 0;
    for _ in 0..5 {
        let warm = run();
        check(&graph, &warm);
        assert_eq!(warm.cache.hits, 3);
        assert_eq!(warm.device_pool.delta.unwrap().new_allocations, 0);
        hits += warm.device_pool.delta.unwrap().hits;
    }
    assert!(hits > 0);
    let stats = session.statistics().unwrap();
    assert_eq!(stats.cache.retained_entries, 3);
    assert!(stats.device_pool.checked_out_allocations >= 3);
    let device_removed = session.purge_device_pool().unwrap();
    assert_eq!(device_removed.removed_bytes, stats.device_pool.cached_bytes);
    let after = session.statistics().unwrap();
    assert_eq!(after.device_pool.cached_bytes, 0);
    assert_eq!(
        stats.device_pool.checked_out_allocations,
        after.device_pool.checked_out_allocations
    );
    assert_eq!(stats.staging, after.staging);
    assert_eq!(after.cache.retained_entries, 3);
    assert!(after.memory.device.live_bytes > 0);
    let stage_removed = session.purge_staging_pool().unwrap();
    assert_eq!(stage_removed.removed_bytes, stats.staging.cached_bytes);
    assert_eq!(session.statistics().unwrap().memory.staging.live_bytes, 0);
    session.clear_cache().unwrap();
    // Clearing the constant cache may return its backing to device pool.
    session.purge_device_pool().unwrap();
    assert_eq!(session.statistics().unwrap().memory.total.live_bytes, 0);
    let refill = run();
    check(&graph, &refill);
    assert!(refill.device_pool.delta.unwrap().new_allocations > 0);
    assert!(refill.staging.delta.unwrap().new_allocations > 0);
    println!(
        "actual device pool: idle bytes={}, allocations={}, reused hits={}",
        stats.device_pool.cached_bytes, stats.device_pool.cached_allocations, hits
    );
}

#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn real_shared_block_persistent_graph_math_and_purge() {
    use aixr_graph::{staging::StagingPoolConfig, suballocation::SuballocationConfig};
    let (sel, soft, id) = selector();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        let devices = aixr_vulkan::enumerate_devices().unwrap();
        assert_eq!(
            devices.iter().find(|d| d.uuid == id).unwrap().kind,
            aixr_vulkan::AdapterKind::SoftwareCpu
        );
    }
    let session = VulkanGraphSession::open_with_suballocation(
        sel,
        soft,
        1024,
        16,
        aixr_vulkan::MemoryBudget {
            max_device_bytes: 4 * 4096,
            max_staging_bytes: 4096,
            max_total_bytes: 5 * 4096,
            max_allocations: 8,
        },
        StagingPoolConfig::DISABLED,
        SuballocationConfig {
            block_bytes: 4096,
            max_blocks: 4,
            max_idle_blocks: 2,
            max_live_slices: 16,
        },
    )
    .unwrap();
    let g = fixture();
    let l = Limits::default();
    let input = TensorSet::new();
    let cold = session
        .run(&g, &input, &l, &CancellationToken::new())
        .unwrap();
    check(&g, &cold);
    let cold_memory = cold.suballocation.unwrap();
    assert_eq!(cold_memory.before.blocks, 0);
    assert_eq!(cold_memory.after.live_slices, 3); // native resident constants
    assert_eq!(cold_memory.after.backing_bytes, 8192);
    assert_eq!(cold_memory.delta.unwrap().native_blocks_allocated, 2);
    for _ in 0..6 {
        let warm = session
            .run(&g, &input, &l, &CancellationToken::new())
            .unwrap();
        check(&g, &warm);
        assert_eq!(warm.cache.hits, 3);
        assert_eq!(warm.counters_delta.unwrap().tensor_upload_bytes, 0);
        let shared = warm.suballocation.unwrap();
        assert_eq!(shared.delta.unwrap().native_blocks_allocated, 0);
        assert!(shared.delta.unwrap().slices_from_existing_blocks >= 3);
        assert_eq!(shared.after.live_slices, 3);
        assert_eq!(shared.after.backing_bytes, 8192);
    }
    let state = session.statistics().unwrap();
    assert_eq!(
        state.adapter.uuid,
        id.iter().map(|b| format!("{b:02x}")).collect::<String>()
    );
    assert_eq!(state.memory.device.live_allocations, 2);
    assert_eq!(
        state.memory.device.live_bytes,
        state.suballocation.unwrap().backing_bytes
    );
    let purged = session.purge_suballocation().unwrap().unwrap();
    assert_eq!((purged.removed_blocks, purged.retired_blocks), (1, 1));
    // The constant-bearing shared block is retired, but the next real graph
    // still uses its valid resident inputs and allocates new outputs.
    let recovered = session
        .run(&g, &input, &l, &CancellationToken::new())
        .unwrap();
    check(&g, &recovered);
    assert_eq!(recovered.cache.hits, 3);
    let shared = recovered.suballocation.unwrap();
    assert_eq!(shared.delta.unwrap().native_blocks_allocated, 2);
    assert_eq!(shared.after.retired_blocks, 1);
    assert_eq!(shared.after.live_slices, 3);
    session.clear_cache().unwrap();
    assert_eq!(
        session
            .statistics()
            .unwrap()
            .suballocation
            .unwrap()
            .retired_blocks,
        0
    );
    session.purge_suballocation().unwrap();
    assert_eq!(session.memory_usage().unwrap().total.live_allocations, 0);
    eprintln!("cold native blocks=2, all six warm graphs=0 new native blocks; retired constant block remained valid and reclaimed on clear");
}

#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn real_shared_block_session_cli_reports_native_usage() {
    use std::process::Command;
    let (_, software, id) = selector();
    let uuid = id.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/matmul_bias_relu.axt.json"
    );
    let mut command = Command::new(env!("CARGO_BIN_EXE_aixr-session"));
    command.args([uuid.as_str(), "1024", "16"]);
    if software {
        command.arg("--allow-software-vulkan");
    }
    let output = command
        .args([
            "--suballocation",
            "4096",
            "4",
            "2",
            "16",
            "--purge-suballocation",
            path,
            path,
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines: Vec<serde_json::Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["verification"]["passed"], true);
    assert_eq!(lines[1]["verification"]["passed"], true);
    assert_eq!(
        lines[0]["job"]["suballocation"]["delta"]["native_blocks_allocated"],
        2
    );
    assert_eq!(
        lines[1]["job"]["suballocation"]["delta"]["native_blocks_allocated"],
        0
    );
    assert_eq!(lines[2]["suballocation_purge"]["removed_blocks"], 1);
    assert_eq!(lines[2]["suballocation_purge"]["retired_blocks"], 1);
}
