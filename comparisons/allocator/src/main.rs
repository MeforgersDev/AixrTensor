use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, DevicePoolConfig, MemoryBudget,
    StagingPoolConfig, SuballocationConfig, VulkanBackend,
};
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
fn main() {
    let index = 0;
    let actual = enumerate_devices().unwrap().remove(index);
    assert_eq!(actual.kind, AdapterKind::SoftwareCpu);
    let selector = AdapterSelector::ExpectedUuid {
        index,
        uuid: actual.uuid,
    };
    let budget = MemoryBudget::UNLIMITED;
    println!(
        "actual software adapter {}, same UUID {:?}; no physical device/timing claim",
        actual.name, actual.uuid
    );
    for (mode, shared) in [
        ("direct", None),
        ("whole-cache", None),
        ("shared-4096", Some(4096)),
        ("shared-1024", Some(1024)),
    ] {
        let gpu = match shared {
            Some(block_bytes) => VulkanBackend::open_with_suballocation(
                selector,
                AdapterPolicy::AnyVulkan,
                budget,
                StagingPoolConfig::DISABLED,
                SuballocationConfig {
                    block_bytes,
                    max_blocks: 8,
                    max_idle_blocks: 8,
                    max_live_slices: 64,
                },
            )
            .unwrap(),
            None => VulkanBackend::open_with_allocation_pools(
                selector,
                AdapterPolicy::AnyVulkan,
                budget,
                StagingPoolConfig::DISABLED,
                if mode == "whole-cache" {
                    DevicePoolConfig {
                        max_cached_bytes: 65536,
                        max_cached_allocations: 64,
                    }
                } else {
                    DevicePoolConfig::DISABLED
                },
            )
            .unwrap(),
        };
        let mut exact = 0usize;
        for round in 0..4 {
            for (m, k, n) in [
                (3, 5, 7),
                (2, 8, 3),
                (9, 1, 13),
                (1, 11, 5),
                (5, 7, 2),
                (7, 6, 1),
            ] {
                let a: Vec<_> = (0..m * k)
                    .map(|i| (((i + round) % 19) as f32 - 9.) * 0.25)
                    .collect();
                let b: Vec<_> = (0..k * n)
                    .map(|i| (((i * 3 + round) % 17) as f32 - 8.) * 0.5)
                    .collect();
                let ga = gpu.upload(&a).unwrap();
                let gb = gpu.upload(&b).unwrap();
                let gc = gpu.matmul_buffers(&ga, &gb, m, k, n).unwrap();
                let gold: Vec<_> = (0..m * n)
                    .map(|q| {
                        (0..k).fold(0.0f64, |acc, inner| {
                            acc + f64::from(a[(q / n) * k + inner])
                                * f64::from(b[inner * n + q % n])
                        }) as f32
                    })
                    .collect();
                assert_eq!(bits(&gpu.download(&gc).unwrap()), bits(&gold));
                exact += gold.len();
                assert_eq!(gpu.download(&ga).unwrap(), a);
                assert_eq!(gpu.download(&gb).unwrap(), b);
            }
        }
        let mem = gpu.memory_usage().device;
        let pool = gpu.device_pool_usage();
        let physical = gpu
            .suballocation_usage()
            .map_or(pool.new_allocations, |sub| {
                assert_eq!(
                    sub.dedicated_required_requests
                        + sub.dedicated_preferred_requests
                        + sub.oversized_requests,
                    0
                );
                sub.native_blocks_allocated
            });
        assert_eq!(gpu.stats().dispatches, 24);
        assert_eq!(exact, 664);
        println!("{mode}: dispatches=24 exact={exact} buffers_created={} actual_device_memory_allocations={physical} peak_live_device_allocations={} peak_reserved_device_bytes={} retained_device_bytes={} retained_device_allocations={} whole_cache_hits={} shared_existing_placements={}",pool.new_allocations,mem.peak_live_allocations,mem.peak_reserved_bytes,mem.live_bytes,mem.live_allocations,pool.hits,gpu.suballocation_usage().map_or(0,|u|u.slices_from_existing_blocks));
        if shared.is_some() {
            gpu.purge_suballocation().unwrap();
        } else {
            gpu.purge_device_pool();
        }
        assert_eq!(gpu.memory_usage().total.live_allocations, 0);
    }
}
