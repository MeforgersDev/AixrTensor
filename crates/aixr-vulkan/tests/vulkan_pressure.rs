//! Opt-in shared ledger pressure coordination. Tests discover actual native
//! allocation costs and verify no active resource is reclaimed.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, AsyncEventStatus, AsyncLimits,
    DevicePoolConfig, Error, MemoryBudget, StagingPoolConfig, SuballocationConfig, TransferBudget,
    VulkanBackend,
};
use std::time::Duration;

fn selection() -> (AdapterSelector, AdapterPolicy) {
    let index = std::env::var("AIXR_VULKAN_DEVICE").map_or(0, |v| v.parse().unwrap());
    let info = enumerate_devices().unwrap().remove(index);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(info.kind, AdapterKind::SoftwareCpu);
    }
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    (
        AdapterSelector::ExpectedUuid {
            index,
            uuid: info.uuid,
        },
        policy,
    )
}
fn probe() -> (u64, u64) {
    let (selector, policy) = selection();
    let gpu = VulkanBackend::open(selector, policy).unwrap();
    let x = gpu.upload(&[1.; 65]).unwrap();
    let device = x.allocation_bytes();
    let stage = gpu.memory_usage().staging.peak_live_bytes;
    (device, stage)
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn whole_cache_pressure_reclaims_staging_for_device_copy_only_when_opted_in() {
    let (device, stage) = probe();
    let (selector, policy) = selection();
    let cap = (2 * device + stage).max(3 * device);
    let gpu = VulkanBackend::open_with_allocation_pools(
        selector,
        policy,
        MemoryBudget {
            max_total_bytes: cap,
            ..MemoryBudget::UNLIMITED
        },
        StagingPoolConfig {
            max_cached_bytes: stage,
            max_cached_allocations: 1,
        },
        DevicePoolConfig::DISABLED,
    )
    .unwrap();
    let a = gpu.upload(&[2.; 65]).unwrap();
    let b = gpu.upload(&[3.; 65]).unwrap();
    assert_eq!(gpu.staging_pool_usage().cached_bytes, stage);
    assert!(matches!(
        gpu.copy_device_buffer(&a, 0..65, TransferBudget::UNLIMITED),
        Err(Error::Limit {
            name: "total memory budget",
            ..
        })
    ));
    assert_eq!(
        gpu.pressure_reclaim_stats().retries_reclaiming_staging_idle,
        0
    );
    // The clone opts into pressure; default original retains old semantics.
    let pressure = gpu.clone().with_cross_pool_pressure(true);
    let copied = pressure
        .copy_device_buffer(&a, 0..65, TransferBudget::UNLIMITED)
        .unwrap()
        .0;
    assert_eq!(gpu.staging_pool_usage().cached_bytes, 0);
    assert_eq!(
        gpu.pressure_reclaim_stats().retries_reclaiming_staging_idle,
        1
    );
    assert_eq!(gpu.pressure_reclaim_stats().retries_succeeded, 1);
    assert_eq!(gpu.memory_usage().device.live_allocations, 3);
    drop(b);
    // If staging exceeds device bytes, release a as well before verification.
    drop(a);
    assert_eq!(pressure.download(&copied).unwrap(), [2.; 65]);
    drop(copied);
    gpu.purge_staging_pool();
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn whole_device_idle_reclaimed_for_staging_readback_at_total_cap() {
    let (device, stage) = probe();
    let (selector, policy) = selection();
    let cap = (device + stage).max(device * 2);
    let gpu = VulkanBackend::open_with_allocation_pools(
        selector,
        policy,
        MemoryBudget {
            max_total_bytes: cap,
            ..MemoryBudget::UNLIMITED
        },
        StagingPoolConfig::DISABLED,
        DevicePoolConfig {
            max_cached_bytes: device * 2,
            max_cached_allocations: 2,
        },
    )
    .unwrap()
    .with_cross_pool_pressure(true);
    let a = gpu.upload(&[7.; 65]).unwrap();
    let b = gpu
        .copy_device_buffer(&a, 0..65, TransferBudget::UNLIMITED)
        .unwrap()
        .0;
    drop(b);
    assert_eq!(gpu.device_pool_usage().cached_bytes, device);
    assert_eq!(gpu.download(&a).unwrap(), [7.; 65]);
    assert_eq!(gpu.device_pool_usage().cached_bytes, 0);
    assert_eq!(
        gpu.pressure_reclaim_stats().retries_reclaiming_device_idle,
        1
    );
    assert_eq!(gpu.pressure_reclaim_stats().retries_succeeded, 1);
    assert_eq!(gpu.memory_usage().device.live_allocations, 1);
    drop(a);
    gpu.purge_device_pool();
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn shared_mapped_and_device_blocks_reclaim_each_other_without_retiring_active_lease() {
    let (selector, policy) = selection();
    let block = 4096;
    let config = SuballocationConfig {
        block_bytes: block,
        max_blocks: 4,
        max_idle_blocks: 2,
        max_live_slices: 32,
    };
    let gpu = VulkanBackend::open_with_mapped_shared_pools(
        selector,
        policy,
        MemoryBudget {
            max_total_bytes: 2 * block,
            ..MemoryBudget::UNLIMITED
        },
        config,
        config,
    )
    .unwrap()
    .with_cross_pool_pressure(true);
    let payload = vec![1.75; 1000];
    let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
    let a = q.upload(&payload).unwrap();
    assert_eq!(gpu.memory_usage().total.live_bytes, 2 * block);
    // No idle staging block while upload's native fence is unobserved.
    assert!(matches!(
        q.copy(a, 0..1000, TransferBudget::UNLIMITED),
        Err(Error::Limit {
            name: "total memory budget",
            ..
        })
    ));
    assert_eq!(q.stats().native_submissions, 1);
    assert_eq!(gpu.mapped_staging_usage().unwrap().live_slices, 1);
    assert_eq!(gpu.pressure_reclaim_stats().retries_succeeded, 0);
    assert_eq!(q.wait(a, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
    // Same request can now reclaim the idle mapped block.
    let b = q.copy(a, 0..1000, TransferBudget::UNLIMITED).unwrap();
    assert_eq!(gpu.mapped_staging_usage().unwrap().mapped_bytes, 0);
    assert_eq!(gpu.suballocation_usage().unwrap().live_slices, 2);
    assert_eq!(gpu.suballocation_usage().unwrap().retired_blocks, 0);
    assert_eq!(q.wait(b, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
    q.release(b).unwrap();
    assert_eq!(gpu.suballocation_usage().unwrap().idle_blocks, 1);
    // Reclaim idle device block to remap staging; live A survives.
    let read = q.download(a).unwrap();
    assert_eq!(gpu.suballocation_usage().unwrap().retired_blocks, 0);
    assert_eq!(
        q.wait(read, Duration::MAX).unwrap(),
        AsyncEventStatus::Ready
    );
    assert_eq!(q.readback_result(read).unwrap(), payload);
    let stats = gpu.pressure_reclaim_stats();
    assert_eq!(stats.retries_reclaiming_staging_idle, 1);
    assert_eq!(stats.retries_reclaiming_device_idle, 1);
    assert_eq!(stats.retries_succeeded, 2);
    assert_eq!(stats.retries_failed, 0);
    drop(q);
    gpu.purge_mapped_staging();
    gpu.purge_suballocation();
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    eprintln!("actual coordinated shared pool retries={stats:?}");
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn coordinator_does_not_bypass_category_budget() {
    let (device, stage) = probe();
    let (selector, policy) = selection();
    let gpu = VulkanBackend::open_with_staging_pool(
        selector,
        policy,
        MemoryBudget {
            max_device_bytes: device,
            max_staging_bytes: stage,
            ..MemoryBudget::UNLIMITED
        },
        StagingPoolConfig {
            max_cached_bytes: stage,
            max_cached_allocations: 1,
        },
    )
    .unwrap()
    .with_cross_pool_pressure(true);
    let a = gpu.upload(&[5.; 65]).unwrap();
    assert!(matches!(
        gpu.copy_device_buffer(&a, 0..65, TransferBudget::UNLIMITED),
        Err(Error::Limit {
            name: "device memory budget",
            ..
        })
    ));
    assert_eq!(
        gpu.pressure_reclaim_stats().retries_reclaiming_staging_idle,
        0
    );
    // Staging cache direction change under explicit stage ceiling can reclaim
    // its own idle SRC without touching device ownership.
    assert_eq!(gpu.download(&a).unwrap(), [5.; 65]);
    assert_eq!(
        gpu.pressure_reclaim_stats().retries_reclaiming_staging_idle,
        1
    );
    assert_eq!(gpu.memory_usage().device.live_allocations, 1);
    drop(a);
    gpu.purge_staging_pool();
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}
