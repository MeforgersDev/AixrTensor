//! Actual native software or physical Vulkan compute with independently
//! checked values. Only explicit opt-in selects shared device-local blocks.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, Error, MemoryBudget,
    StagingPoolConfig, SuballocationConfig, TransferBudget, UnaryOp, VulkanBackend,
};

const BLOCK: u64 = 4096;
fn selector() -> (AdapterSelector, AdapterPolicy) {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map_or(0, |v| v.parse().unwrap());
    let info = enumerate_devices().unwrap().remove(index);
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(info.kind, AdapterKind::SoftwareCpu);
    }
    eprintln!("native {} {:?}", info.name, info.kind);
    (
        AdapterSelector::ExpectedUuid {
            index,
            uuid: info.uuid,
        },
        policy,
    )
}
fn config() -> SuballocationConfig {
    SuballocationConfig {
        block_bytes: BLOCK,
        max_blocks: 8,
        max_idle_blocks: 2,
        max_live_slices: 64,
    }
}
fn open(config: SuballocationConfig, budget: MemoryBudget) -> VulkanBackend {
    let (selector, policy) = selector();
    VulkanBackend::open_with_suballocation(
        selector,
        policy,
        budget,
        StagingPoolConfig::DISABLED,
        config,
    )
    .unwrap()
}
fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn native_distinct_ranges_compute_copy_and_reuse() {
    let gpu = open(config(), MemoryBudget::UNLIMITED);
    let a: Vec<_> = (0..17).map(|i| i as f32 - 8.).collect();
    let b: Vec<_> = (0..29).map(|i| i as f32 * 0.25 + 2.).collect();
    let x = gpu.upload(&a).unwrap();
    let alias = x.clone();
    let y = gpu.upload(&b).unwrap();
    let initial = gpu.suballocation_usage().unwrap();
    assert_eq!(initial.blocks, 1);
    assert_eq!(initial.native_blocks_allocated, 1);
    assert_eq!(initial.live_slices, 2);
    assert_eq!(initial.backing_bytes, BLOCK);
    assert_eq!(
        initial.live_range_bytes,
        x.allocation_bytes() + y.allocation_bytes()
    );
    let z = gpu.unary_buffer(UnaryOp::Neg, &x).unwrap();
    let copy = gpu
        .copy_device_buffer(&z, 0..z.len(), TransferBudget::UNLIMITED)
        .unwrap()
        .0;
    let expected: Vec<_> = a.iter().map(|&v| -v).collect();
    assert_eq!(bits(&gpu.download(&copy).unwrap()), bits(&expected));
    assert_eq!(bits(&gpu.download(&x).unwrap()), bits(&a));
    assert_eq!(bits(&gpu.download(&y).unwrap()), bits(&b));
    let warm = gpu.suballocation_usage().unwrap();
    assert_eq!((warm.blocks, warm.native_blocks_allocated), (2, 2));
    assert_eq!(warm.live_slices, 4);
    assert_eq!(warm.backing_bytes, 2 * BLOCK);
    assert_eq!(gpu.memory_usage().device.live_allocations, 2);
    assert_eq!(gpu.memory_usage().device.live_bytes, 2 * BLOCK);
    assert_eq!(gpu.memory_usage().tensor.live_allocations, 1);
    assert_eq!(gpu.memory_usage().parameter.live_allocations, 1);
    drop(z);
    drop(copy);
    drop(x);
    assert_eq!(gpu.suballocation_usage().unwrap().live_slices, 2);
    for i in 0..20 {
        let v: Vec<_> = (0..19).map(|j| i as f32 + j as f32 * 0.5).collect();
        let q = gpu.upload(&v).unwrap();
        let r = gpu.unary_buffer(UnaryOp::Neg, &q).unwrap();
        assert_eq!(
            bits(&gpu.download(&r).unwrap()),
            bits(&v.iter().map(|&x| -x).collect::<Vec<_>>())
        );
    }
    let after = gpu.suballocation_usage().unwrap();
    assert_eq!(after.native_blocks_allocated, 2);
    assert!(after.slices_from_existing_blocks - warm.slices_from_existing_blocks >= 60);
    assert_eq!(after.live_slices, 2);
    assert_eq!(
        after.backing_bytes,
        after.available_range_bytes + after.live_range_bytes
    );
    assert_eq!(bits(&gpu.download(&alias).unwrap()), bits(&a));
    assert_eq!(bits(&gpu.download(&y).unwrap()), bits(&b));
    drop(alias);
    drop(y);
    let idle = gpu.suballocation_usage().unwrap();
    assert_eq!(idle.idle_blocks, 2);
    assert_eq!(idle.available_range_bytes, 2 * BLOCK);
    assert_eq!(idle.largest_free_range, BLOCK);
    let purged = gpu.purge_suballocation().unwrap();
    assert_eq!(
        (purged.removed_blocks, purged.removed_bytes),
        (2, 2 * BLOCK)
    );
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
    eprintln!("initial={initial:?}; after={after:?}; purge={purged:?}");
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn purge_retires_live_blocks_while_new_blocks_work() {
    let gpu = open(config(), MemoryBudget::UNLIMITED);
    let x = gpu.upload(&[1., 2., 3., 4.]).unwrap();
    let clone = x.clone();
    let report = gpu.purge_suballocation().unwrap();
    assert_eq!((report.removed_blocks, report.retired_blocks), (0, 1));
    let retired = gpu.suballocation_usage().unwrap();
    assert_eq!(retired.available_range_bytes, 0);
    assert_eq!(retired.retired_free_bytes + retired.live_range_bytes, BLOCK);
    assert_eq!(gpu.download(&clone).unwrap(), [1., 2., 3., 4.]);
    let fresh = gpu.upload(&[7., 8.]).unwrap();
    assert_eq!(gpu.suballocation_usage().unwrap().blocks, 2);
    assert_eq!(gpu.download(&fresh).unwrap(), [7., 8.]);
    drop(x);
    assert_eq!(gpu.suballocation_usage().unwrap().retired_blocks, 1);
    drop(clone);
    assert_eq!(gpu.suballocation_usage().unwrap().retired_blocks, 0);
    assert_eq!(gpu.memory_usage().device.live_bytes, BLOCK);
    drop(fresh);
    gpu.purge_suballocation();
    assert_eq!(gpu.memory_usage().device.live_bytes, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn budget_slice_caps_and_oversized_dedicated_path() {
    let budget = MemoryBudget {
        max_device_bytes: BLOCK - 1,
        max_staging_bytes: BLOCK,
        max_total_bytes: BLOCK * 2,
        max_allocations: 4,
    };
    let denied = open(config(), budget);
    assert!(matches!(
        denied.upload(&[1., 2.]),
        Err(Error::Limit {
            name: "device memory budget",
            ..
        })
    ));
    assert_eq!(denied.memory_usage().total.live_bytes, 0);
    assert_eq!(denied.suballocation_usage().unwrap().blocks, 0);
    let restricted = open(
        SuballocationConfig {
            max_live_slices: 1,
            ..config()
        },
        MemoryBudget::UNLIMITED,
    );
    let held = restricted.upload(&[5., 6.]).unwrap();
    assert!(matches!(
        restricted.upload(&[9.]),
        Err(Error::Limit {
            name: "shared device live slice count",
            ..
        })
    ));
    assert_eq!(restricted.download(&held).unwrap(), [5., 6.]);
    drop(held);
    let next = restricted.upload(&[17.]).unwrap();
    assert_eq!(restricted.download(&next).unwrap(), [17.]);
    drop(next);
    restricted.purge_suballocation();
    assert_eq!(restricted.memory_usage().device.live_bytes, 0);
    // Oversized requests are explicit dedicated native allocations.
    let large = open(config(), MemoryBudget::UNLIMITED);
    let payload = vec![3.25; BLOCK as usize / 4 + 17];
    let buffer = large.upload(&payload).unwrap();
    assert_eq!(large.download(&buffer).unwrap(), payload);
    let usage = large.suballocation_usage().unwrap();
    assert_eq!(usage.blocks, 0);
    assert_eq!(usage.oversized_requests, 1);
    assert_eq!(large.memory_usage().device.live_allocations, 1);
    assert_eq!(
        large.memory_usage().device.live_bytes,
        buffer.allocation_bytes()
    );
    drop(buffer);
    assert_eq!(large.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn independent_context_and_concurrent_clones_remain_isolated() {
    let gpu = open(config(), MemoryBudget::UNLIMITED);
    let foreign = open(config(), MemoryBudget::UNLIMITED);
    let x = gpu.upload(&[2., -5.]).unwrap();
    assert!(matches!(foreign.download(&x), Err(Error::ForeignBuffer)));
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for thread in 0..4 {
            let gpu = gpu.clone();
            let barrier = &barrier;
            scope.spawn(move || {
                let input = [thread as f32, -0.0, thread as f32 * 2.];
                let a = gpu.upload(&input).unwrap();
                barrier.wait();
                let b = gpu.unary_buffer(UnaryOp::Neg, &a).unwrap();
                assert_eq!(bits(&gpu.download(&a).unwrap()), bits(&input));
                assert_eq!(bits(&gpu.download(&b).unwrap()), bits(&input.map(|v| -v)));
            });
        }
    });
    assert_eq!(gpu.download(&x).unwrap(), [2., -5.]);
    assert_eq!(gpu.suballocation_usage().unwrap().live_slices, 1);
    drop(x);
    gpu.purge_suballocation();
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
    assert_eq!(foreign.memory_usage().total.live_allocations, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn explicit_mode_and_zero_idle_releases() {
    let (selector, policy) = selector();
    let ordinary = VulkanBackend::open(selector, policy).unwrap();
    assert!(ordinary.suballocation_usage().is_none());
    assert!(ordinary.purge_suballocation().is_none());
    let invalid = SuballocationConfig {
        max_blocks: 0,
        ..config()
    };
    assert!(matches!(
        VulkanBackend::open_with_suballocation(
            selector,
            policy,
            MemoryBudget::UNLIMITED,
            StagingPoolConfig::DISABLED,
            invalid
        ),
        Err(Error::InvalidShape(_))
    ));
    let fresh = open(
        SuballocationConfig {
            max_idle_blocks: 0,
            ..config()
        },
        MemoryBudget::UNLIMITED,
    );
    let a = fresh.upload(&[2.]).unwrap();
    assert_eq!(fresh.memory_usage().device.live_bytes, BLOCK);
    drop(a);
    assert_eq!(fresh.memory_usage().device.live_bytes, 0);
    assert_eq!(fresh.suballocation_usage().unwrap().blocks, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn oversized_pressure_reclaims_idle_shared_backing_before_dedicated_retry() {
    let gpu = open(
        config(),
        MemoryBudget {
            max_device_bytes: BLOCK + 512,
            max_staging_bytes: BLOCK + 512,
            max_total_bytes: 2 * (BLOCK + 512),
            max_allocations: 4,
        },
    );
    drop(gpu.upload(&[3.25, 5.]).unwrap());
    assert_eq!(gpu.suballocation_usage().unwrap().idle_blocks, 1);
    let payload = vec![-11.25; BLOCK as usize / 4 + 16];
    let dedicated = gpu.upload(&payload).unwrap();
    assert_eq!(gpu.download(&dedicated).unwrap(), payload);
    assert_eq!(
        gpu.suballocation_usage().unwrap().pressure_evicted_blocks,
        1
    );
    assert_eq!(gpu.suballocation_usage().unwrap().blocks, 0);
    assert_eq!(
        gpu.memory_usage().device.live_bytes,
        dedicated.allocation_bytes()
    );
    drop(dedicated);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn varying_native_matmul_shapes_match_independent_f64() {
    let gpu = open(config(), MemoryBudget::UNLIMITED);
    let shapes = [
        (3, 5, 7),
        (2, 8, 3),
        (9, 1, 13),
        (1, 11, 5),
        (5, 7, 2),
        (7, 6, 1),
    ];
    let mut exact = 0;
    for round in 0..4 {
        for (m, k, n) in shapes {
            let a: Vec<_> = (0..m * k)
                .map(|i| (((i + round) % 19) as f32 - 9.) * 0.25)
                .collect();
            let b: Vec<_> = (0..k * n)
                .map(|i| (((i * 3 + round) % 17) as f32 - 8.) * 0.5)
                .collect();
            let ga = gpu.upload(&a).unwrap();
            let gb = gpu.upload(&b).unwrap();
            let gc = gpu.matmul_buffers(&ga, &gb, m, k, n).unwrap();
            let actual = gpu.download(&gc).unwrap();
            let expected: Vec<_> = (0..m * n)
                .map(|q| {
                    let row = q / n;
                    let col = q % n;
                    // The kernel initializes its contraction accumulator
                    // with +0. Independently use the same positive-zero
                    // initial mathematical sum (Iterator::sum has -0).
                    (0..k).fold(0.0f64, |acc, inner| {
                        acc + f64::from(a[row * k + inner]) * f64::from(b[inner * n + col])
                    }) as f32
                })
                .collect();
            assert_eq!(bits(&actual), bits(&expected));
            assert_eq!(gpu.download(&ga).unwrap(), a);
            assert_eq!(gpu.download(&gb).unwrap(), b);
            exact += expected.len();
        }
    }
    let stats = gpu.suballocation_usage().unwrap();
    assert_eq!(stats.native_blocks_allocated, 2);
    assert_eq!(stats.slices_allocated, 96);
    assert_eq!(stats.slices_from_existing_blocks, 94);
    assert_eq!(stats.available_range_bytes, 2 * BLOCK);
    assert_eq!(gpu.stats().dispatches, 24);
    assert_eq!(exact, 664);
    eprintln!("24 native shared-block matmuls, {exact} exact F64 oracle values, {stats:?}");
    gpu.purge_suballocation();
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
}
