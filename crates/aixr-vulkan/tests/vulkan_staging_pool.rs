//! Actual native Vulkan staging pool, real allocation ledger and transfer counters.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, Error, MemoryBudget,
    StagingPoolConfig, TransferBudget, UnaryOp, VulkanBackend,
};
fn backend(budget: MemoryBudget, pool: StagingPoolConfig) -> VulkanBackend {
    let i = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let dev = &devices[i];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::open_with_staging_pool(
        AdapterSelector::ExpectedUuid {
            index: i,
            uuid: dev.uuid,
        },
        policy,
        budget,
        pool,
    )
    .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "native adapter {} {:?}, session {}",
        gpu.info().name,
        gpu.info().kind,
        gpu.session_id()
    );
    gpu
}
fn pool(bytes: u64, count: u64) -> StagingPoolConfig {
    StagingPoolConfig {
        max_cached_bytes: bytes,
        max_cached_allocations: count,
    }
}
fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn default_disabled_allocates_and_releases_each_stage() {
    let gpu = backend(MemoryBudget::UNLIMITED, StagingPoolConfig::DISABLED);
    for i in 0..3 {
        let values = vec![i as f32; 17];
        let x = gpu.upload(&values).unwrap();
        assert_eq!(gpu.download(&x).unwrap(), values);
    }
    let usage = gpu.staging_pool_usage();
    assert_eq!(
        (
            usage.hits,
            usage.misses,
            usage.new_allocations,
            usage.cached_bytes,
            usage.checked_out_bytes
        ),
        (0, 6, 6, 0, 0)
    );
    assert_eq!(
        (usage.recycled, usage.discarded, usage.unfinished_discarded),
        (0, 6, 0)
    );
    assert_eq!(gpu.memory_usage().staging.live_bytes, 0);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn reuse_larger_capacity_direction_separation_and_math_without_stale_data() {
    let gpu = backend(MemoryBudget::UNLIMITED, pool(64 * 1024, 2));
    let large: Vec<f32> = (0..257).map(|i| i as f32 - 100.).collect();
    let x = gpu.upload(&large).unwrap();
    assert_eq!(gpu.download(&x).unwrap(), large);
    drop(x);
    let warm = gpu.staging_pool_usage();
    assert_eq!(
        (
            warm.hits,
            warm.misses,
            warm.new_allocations,
            warm.cached_allocations
        ),
        (0, 2, 2, 2)
    );
    assert!(warm.cached_bytes >= 2 * 257 * 4);
    assert_eq!(gpu.memory_usage().staging.live_bytes, warm.cached_bytes);
    let before = gpu.stats();
    let alias = gpu.clone();
    let mut expected_bytes = 0;
    for (i, n) in [3, 129, 257, 1, 65].into_iter().enumerate() {
        let data: Vec<f32> = (0..n).map(|j| ((j + i * 17) as f32 - 31.) / 4.).collect();
        expected_bytes += n as u64 * 4;
        let staged = alias.upload(&data).unwrap();
        // Native same-device copy does not use staging.
        let (copy, _) = alias
            .copy_device_buffer(&staged, 0..n, TransferBudget::UNLIMITED)
            .unwrap();
        assert_eq!(bits(&alias.download(&copy).unwrap()), bits(&data));
        let out = alias.unary_buffer(UnaryOp::Neg, &staged).unwrap();
        assert_eq!(
            bits(&alias.download(&out).unwrap()),
            bits(&data.iter().map(|x| -x).collect::<Vec<_>>())
        );
    }
    let after = gpu.stats();
    let reused = gpu.staging_pool_usage();
    // Each loop: upload SRC, download DST, parameter SRC, download DST.
    assert_eq!(reused.hits - warm.hits, 20);
    assert_eq!(reused.new_allocations, warm.new_allocations);
    assert_eq!(reused.misses, warm.misses);
    assert_eq!(reused.cached_bytes, warm.cached_bytes);
    assert_eq!(reused.checked_out_allocations, 0);
    assert_eq!(
        after.tensor_upload_bytes - before.tensor_upload_bytes,
        expected_bytes
    );
    assert_eq!(
        after.download_bytes - before.download_bytes,
        2 * expected_bytes
    );
    assert_eq!(
        after.device_copy_bytes - before.device_copy_bytes,
        expected_bytes
    );
    assert_eq!(
        after.parameter_upload_bytes - before.parameter_upload_bytes,
        5 * 16
    );
    assert_eq!(gpu.memory_usage().tensor.live_bytes, 0);
    let report = alias.purge_staging_pool();
    assert_eq!(
        (report.removed_bytes, report.removed_allocations),
        (warm.cached_bytes, 2)
    );
    assert_eq!(gpu.memory_usage().staging.live_bytes, 0);
    assert_eq!(gpu.staging_pool_usage().cached_bytes, 0);
    drop(alias);
    let a = gpu.upload(&[7.]).unwrap();
    assert_eq!(gpu.download(&a).unwrap(), [7.]);
    assert_eq!(
        gpu.staging_pool_usage().new_allocations,
        reused.new_allocations + 2
    );
    eprintln!("warm={warm:?}; reused={reused:?}; purge={report:?}");
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn cached_budget_charge_rejects_other_direction_until_explicit_purge() {
    // Discover actual native staging allocation cost, not nominal bytes.
    let probe = backend(MemoryBudget::UNLIMITED, StagingPoolConfig::DISABLED);
    let x = probe.upload(&[1.; 65]).unwrap();
    let stage_size = probe.memory_usage().staging.peak_live_bytes;
    drop(x);
    drop(probe);
    let gpu = backend(
        MemoryBudget {
            max_staging_bytes: stage_size,
            ..MemoryBudget::UNLIMITED
        },
        pool(stage_size, 1),
    );
    let x = gpu.upload(&[3.; 65]).unwrap();
    let cached = gpu.staging_pool_usage();
    assert_eq!(cached.cached_bytes, stage_size);
    let before = gpu.stats();
    // A SRC entry cannot serve a DST transfer, and it is still live budget.
    assert!(matches!(
        gpu.download(&x),
        Err(Error::Limit {
            name: "staging memory budget",
            ..
        })
    ));
    assert_eq!(gpu.stats(), before);
    let usage = gpu.staging_pool_usage();
    assert_eq!(usage.failed_allocations, 1);
    assert_eq!(usage.cached_bytes, stage_size);
    assert_eq!(usage.checked_out_bytes, 0);
    assert_eq!(gpu.memory_usage().total.pending_bytes, 0);
    assert_eq!(gpu.purge_staging_pool().removed_bytes, stage_size);
    let actual = gpu.download(&x).unwrap();
    assert_eq!(actual, vec![3.; 65]);
    // Only one direction can be cached; explicit purge retains no idle budget.
    assert_eq!(gpu.staging_pool_usage().cached_allocations, 1);
    gpu.purge_staging_pool();
    drop(x);
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn cache_caps_and_concurrent_clones() {
    let gpu = backend(MemoryBudget::UNLIMITED, pool(4096, 2));
    let gate = std::sync::Arc::new(std::sync::Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|worker| {
            let gpu = gpu.clone();
            let gate = gate.clone();
            std::thread::spawn(move || {
                gate.wait();
                for iteration in 0..4 {
                    let values: Vec<f32> = (0..65)
                        .map(|i| (worker * 1000 + iteration * 100 + i) as f32)
                        .collect();
                    let x = gpu.upload(&values).unwrap();
                    assert_eq!(gpu.download(&x).unwrap(), values);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let usage = gpu.staging_pool_usage();
    assert_eq!(usage.hits + usage.misses, 64);
    assert_eq!(usage.new_allocations, usage.misses);
    assert_eq!(usage.recycled + usage.discarded, 64);
    assert_eq!(usage.checked_out_allocations, 0);
    assert!(usage.cached_allocations <= 2 && usage.cached_bytes <= 4096);
    assert!(usage.peak_cached_allocations <= 2 && usage.peak_cached_bytes <= 4096);
    assert_eq!(usage.unfinished_discarded, 0);
    assert_eq!(gpu.memory_usage().staging.live_bytes, usage.cached_bytes);
    assert_eq!(gpu.memory_usage().tensor.live_bytes, 0);
    gpu.purge_staging_pool();
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn explicit_host_staged_cross_context_reuses_both_legs_and_rejects_foreign() {
    let a = backend(MemoryBudget::UNLIMITED, pool(64 * 1024, 2));
    let b = backend(MemoryBudget::UNLIMITED, pool(64 * 1024, 2));
    assert_ne!(a.session_id(), b.session_id());
    let values = [0x80000000, 0x7fc12345, 0x7fa00001, 0x00000001, 0x3f800000].map(f32::from_bits);
    let src = a.upload(&values).unwrap();
    let (out, _) = b
        .copy_host_staged_from(&a, &src, 0..5, TransferBudget::UNLIMITED)
        .unwrap();
    assert_eq!(bits(&b.download(&out).unwrap()), bits(&values));
    let wa = a.staging_pool_usage();
    let wb = b.staging_pool_usage();
    let sa = a.stats();
    let sb = b.stats();
    // Both host-staged legs use their own session pools.
    let (smaller, report) = b
        .copy_host_staged_from(&a, &src, 1..4, TransferBudget::UNLIMITED)
        .unwrap();
    assert_eq!(report.host_download_bytes, 12);
    assert_eq!(report.host_upload_bytes, 12);
    assert_eq!(bits(&b.download(&smaller).unwrap()), bits(&values[1..4]));
    let aa = a.staging_pool_usage();
    let bb = b.staging_pool_usage();
    assert_eq!(aa.new_allocations, wa.new_allocations);
    assert_eq!(bb.new_allocations, wb.new_allocations);
    assert_eq!(aa.hits - wa.hits, 1);
    assert_eq!(bb.hits - wb.hits, 2);
    assert_eq!(
        a.stats().host_staged_download_bytes - sa.host_staged_download_bytes,
        12
    );
    assert_eq!(
        b.stats().host_staged_upload_bytes - sb.host_staged_upload_bytes,
        12
    );
    assert!(matches!(b.download(&src), Err(Error::ForeignBuffer)));
    assert_eq!(b.staging_pool_usage(), bb);
    assert_eq!(a.staging_pool_usage(), aa);
}
