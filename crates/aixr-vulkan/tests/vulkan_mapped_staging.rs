//! Real Vulkan persistently mapped shared staging pools: explicitly test with
//! synchronization validation. Driver may expose only coherent memory; log
//! actual flags rather than claiming physical noncoherent qualification.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, AsyncEventStatus, AsyncLimits,
    BinaryOp, DevicePoolConfig, Error, MemoryBudget, SuballocationConfig, TransferBudget, UnaryOp,
    VulkanBackend,
};
use std::time::Duration;

const BLOCK: u64 = 4096;
fn config() -> SuballocationConfig {
    SuballocationConfig {
        block_bytes: BLOCK,
        max_blocks: 16,
        max_idle_blocks: 2,
        max_live_slices: 128,
    }
}
fn selector() -> (AdapterSelector, AdapterPolicy) {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map_or(0, |v| v.parse().unwrap());
    let info = enumerate_devices().unwrap().remove(index);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(info.kind, AdapterKind::SoftwareCpu);
    }
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    eprintln!("native {} {:?}", info.name, info.kind);
    (
        AdapterSelector::ExpectedUuid {
            index,
            uuid: info.uuid,
        },
        policy,
    )
}
fn open(device_shared: bool, budget: MemoryBudget, staging: SuballocationConfig) -> VulkanBackend {
    let (selector, policy) = selector();
    if device_shared {
        VulkanBackend::open_with_mapped_shared_pools(selector, policy, budget, staging, config())
            .unwrap()
    } else {
        VulkanBackend::open_with_mapped_staging(
            selector,
            policy,
            budget,
            staging,
            DevicePoolConfig::DISABLED,
        )
        .unwrap()
    }
}
fn purge(gpu: &VulkanBackend) {
    gpu.purge_mapped_staging();
    gpu.purge_device_pool();
    gpu.purge_suballocation();
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    assert_eq!(gpu.memory_usage().total.pending_bytes, 0);
    assert_eq!(gpu.mapped_staging_usage().unwrap().mapped_blocks, 0);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn mapped_shared_ranges_retain_one_native_map_and_exact_bits() {
    let gpu = open(false, MemoryBudget::UNLIMITED, config());
    assert!(gpu
        .mapped_staging_usage()
        .unwrap()
        .atom_alignment
        .is_power_of_two());
    let samples = [
        0x00000000, 0x80000000, 0x3f800000, 0xff800000, 0x7fc00012, 0x00000001, 0x7f800000,
    ];
    for i in 0..80 {
        let payload: Vec<_> = samples
            .iter()
            .cycle()
            .take(7 + i % 11)
            .map(|&bits| f32::from_bits(bits))
            .collect();
        let x = gpu.upload(&payload).unwrap();
        let actual = gpu.download(&x).unwrap();
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            payload.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    let staging = gpu.mapped_staging_usage().unwrap();
    assert_eq!(staging.native_blocks_allocated, 1);
    assert_eq!(staging.native_maps, 1);
    assert_eq!(staging.mapped_blocks, 1);
    assert_eq!(
        staging.coherent_mapped_blocks + staging.noncoherent_mapped_blocks,
        1
    );
    assert_eq!(staging.mapped_bytes, BLOCK);
    assert_eq!(staging.slices_allocated, 160);
    assert_eq!(staging.slices_from_existing_blocks, 159);
    assert_eq!(staging.live_slices, 0);
    assert_eq!(staging.available_range_bytes, BLOCK);
    assert_eq!(gpu.memory_usage().staging.live_allocations, 1);
    assert_eq!(gpu.memory_usage().staging.live_bytes, BLOCK);
    let whole = gpu.staging_pool_usage();
    assert_eq!(whole.checked_out_allocations, 0);
    assert_eq!(whole.cached_allocations, 0);
    assert_eq!(whole.new_allocations, 160); // VkBuffer creations, not VkDeviceMemory
    eprintln!("repeat exact bits and native map reuse: {staging:?}");
    purge(&gpu);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn async_upload_params_readback_share_mapped_block_and_retire_after_fences() {
    for device_shared in [false, true] {
        let gpu = open(device_shared, MemoryBudget::UNLIMITED, config());
        let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
        let payload: Vec<_> = (0..37).map(|x| x as f32 / 4. - 4.).collect();
        let a = q.upload(&payload).unwrap();
        let b = q.unary(UnaryOp::Neg, a).unwrap();
        let c = q.binary(BinaryOp::Mul, b, b).unwrap();
        let copy = q.copy(c, 3..33, TransferBudget::UNLIMITED).unwrap();
        let r = q.download(copy).unwrap();
        let pending = gpu.mapped_staging_usage().unwrap();
        assert_eq!(pending.live_slices, 4);
        assert_eq!(pending.mapped_blocks, 1);
        assert_eq!(pending.native_maps, 1);
        assert_eq!(pending.live_range_bytes % pending.atom_alignment, 0);
        assert_eq!(
            gpu.staging_pool_usage().checked_out_bytes,
            pending.live_range_bytes
        );
        assert_eq!(gpu.memory_usage().staging.live_allocations, 1);
        assert_eq!(gpu.memory_usage().staging.live_bytes, BLOCK);
        assert!(pending.available_range_bytes + pending.live_range_bytes == BLOCK);
        assert_eq!(q.stats().unobserved_submissions, 5);
        assert_eq!(q.stats().fence_waits, 0);
        let retired = gpu.purge_mapped_staging().unwrap();
        assert_eq!((retired.removed_blocks, retired.retired_blocks), (0, 1));
        assert_eq!(gpu.mapped_staging_usage().unwrap().mapped_bytes, BLOCK);
        let fresh = q.upload(&[9., -7.]).unwrap();
        let rr = q.download(fresh).unwrap();
        let newer = gpu.mapped_staging_usage().unwrap();
        assert_eq!(newer.native_maps, 2);
        assert_eq!(newer.mapped_blocks, 2);
        assert_eq!(newer.retired_blocks, 1);
        assert_eq!(newer.mapped_bytes, 2 * BLOCK);
        assert_eq!(q.wait(r, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
        assert_eq!(
            q.readback_result(r).unwrap(),
            payload[3..33].iter().map(|x| x * x).collect::<Vec<_>>()
        );
        assert_eq!(q.wait(rr, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
        assert_eq!(q.readback_result(rr).unwrap(), [9., -7.]);
        q.cancel(b).unwrap();
        for (_, result) in q.drain() {
            assert!(result.unwrap().is_terminal());
        }
        assert_eq!(gpu.mapped_staging_usage().unwrap().retired_blocks, 0);
        assert_eq!(gpu.mapped_staging_usage().unwrap().mapped_bytes, BLOCK);
        assert_eq!(gpu.mapped_staging_usage().unwrap().live_slices, 0);
        assert_eq!(gpu.stats().host_submit_wait_ns, 0);
        drop(q);
        purge(&gpu);
        eprintln!("device_shared={device_shared}, pending={pending:?}; newer={newer:?}");
    }
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn mapped_pool_budget_dedicated_oversized_and_admission_errors() {
    let gpu = open(
        false,
        MemoryBudget {
            max_device_bytes: 8192,
            max_staging_bytes: BLOCK - 1,
            max_total_bytes: 16384,
            max_allocations: 4,
        },
        config(),
    );
    assert!(matches!(
        gpu.upload(&[1., 2.]),
        Err(Error::Limit {
            name: "staging memory budget",
            ..
        })
    ));
    assert_eq!(gpu.mapped_staging_usage().unwrap().mapped_bytes, 0);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    let gpu = open(
        false,
        MemoryBudget::UNLIMITED,
        SuballocationConfig {
            max_live_slices: 1,
            ..config()
        },
    );
    let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
    let a = q.upload(&[7., -8.]).unwrap();
    assert!(matches!(
        q.download(a),
        Err(Error::Limit {
            name: "shared staging live slice count",
            ..
        })
    ));
    assert_eq!(q.stats().native_submissions, 1);
    assert_eq!(q.wait(a, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
    let b = q.download(a).unwrap();
    assert_eq!(q.wait(b, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
    assert_eq!(q.readback_result(b).unwrap(), &[7., -8.]);
    drop(q);
    purge(&gpu);
    let gpu = open(false, MemoryBudget::UNLIMITED, config());
    let data = vec![3.25; BLOCK as usize / 4 + 17];
    let a = gpu.upload(&data).unwrap();
    assert_eq!(gpu.download(&a).unwrap(), data);
    let after = gpu.mapped_staging_usage().unwrap();
    assert_eq!(after.oversized_requests, 2);
    assert_eq!(after.mapped_blocks, 0);
    assert_eq!(after.native_maps, 0);
    assert_eq!(gpu.memory_usage().staging.live_allocations, 0);
    drop(a);
    purge(&gpu);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn threaded_mapped_regions_share_blocks_without_host_aliases() {
    let gpu = open(
        true,
        MemoryBudget::UNLIMITED,
        SuballocationConfig {
            block_bytes: 16 * BLOCK,
            ..config()
        },
    );
    let gate = std::sync::Barrier::new(6);
    std::thread::scope(|scope| {
        for t in 0..6 {
            let gpu = gpu.clone();
            let gate = &gate;
            scope.spawn(move || {
                let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
                gate.wait();
                for round in 0..10 {
                    let values: Vec<_> = (0..(63 + t))
                        .map(|x| x as f32 * 0.25 + t as f32 + round as f32)
                        .collect();
                    let a = q.upload(&values).unwrap();
                    let b = q.binary(BinaryOp::Add, a, a).unwrap();
                    let c = q.unary(UnaryOp::Neg, b).unwrap();
                    let r = q.download(c).unwrap();
                    q.wait(r, Duration::MAX).unwrap();
                    assert_eq!(
                        q.readback_result(r).unwrap(),
                        values.iter().map(|x| -2. * x).collect::<Vec<_>>()
                    );
                    for (_, status) in q.drain() {
                        assert_eq!(status.unwrap(), AsyncEventStatus::Ready);
                    }
                    for event in [a, b, c, r] {
                        q.release(event).unwrap();
                    }
                }
            });
        }
    });
    let state = gpu.mapped_staging_usage().unwrap();
    assert_eq!(state.slices_allocated, 240);
    assert_eq!(state.live_slices, 0);
    assert_eq!(state.native_maps, state.native_blocks_allocated);
    assert!(state.slices_from_existing_blocks > 200);
    assert_eq!(gpu.stats().dispatches, 120);
    assert_eq!(gpu.stats().submissions, 240);
    eprintln!("multi-threaded mapped ranges: {state:?}");
    purge(&gpu);
}
