//! Actual native Vulkan allocation accounting. Limits use driver-reported
//! VkMemoryRequirements sizes, not assumptions about heap capacity or padding.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, Error, MemoryBudget,
    TransferBudget, UnaryOp, VulkanBackend,
};
fn backend(budget: MemoryBudget) -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let dev = &devices[index];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::open_with_memory_budget(
        AdapterSelector::ExpectedUuid {
            index,
            uuid: dev.uuid,
        },
        policy,
        budget,
    )
    .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "native adapter {} {:?} session {}, effective allocation limit {}",
        gpu.info().name,
        gpu.info().kind,
        gpu.session_id(),
        gpu.memory_usage().effective_allocation_limit
    );
    gpu
}
fn budget(device: u64, staging: u64, total: u64, count: u64) -> MemoryBudget {
    MemoryBudget {
        max_device_bytes: device,
        max_staging_bytes: staging,
        max_total_bytes: total,
        max_allocations: count,
    }
}
fn probe(n: usize) -> (u64, u64) {
    let gpu = backend(MemoryBudget::UNLIMITED);
    let buffer = gpu.upload(&vec![1.; n]).unwrap();
    let ledger = gpu.memory_usage();
    assert_eq!(ledger.tensor.live_bytes, buffer.allocation_bytes());
    assert_eq!(ledger.total.live_bytes, buffer.allocation_bytes());
    assert_eq!(ledger.staging.live_bytes, 0);
    assert!(ledger.staging.peak_live_bytes >= n as u64 * 4);
    assert_eq!(ledger.total.pending_bytes, 0);
    (buffer.allocation_bytes(), ledger.staging.peak_live_bytes)
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn real_requirement_bytes_and_final_clone_release() {
    let (device, staging) = probe(257);
    let gpu = backend(budget(device, staging, device + staging, 2));
    let x = gpu.upload(&vec![3.; 257]).unwrap();
    assert_eq!(x.allocation_bytes(), device);
    let y = x.clone();
    let alias = gpu.clone();
    let usage = alias.memory_usage();
    assert_eq!(
        (usage.total.live_bytes, usage.total.live_allocations),
        (device, 1)
    );
    assert_eq!(usage.tensor.live_bytes, device);
    assert_eq!(usage.staging.live_bytes, 0);
    assert_eq!(usage.total.peak_live_bytes, device + staging);
    assert_eq!(usage.total.pending_bytes, 0);
    assert!(matches!(
        alias.upload(&[1.]),
        Err(Error::Limit {
            name: "device memory budget",
            ..
        })
    ));
    drop(x);
    assert_eq!(gpu.memory_usage().total.live_bytes, device);
    drop(gpu);
    assert_eq!(alias.download(&y).unwrap(), vec![3.; 257]);
    drop(y);
    assert_eq!(alias.memory_usage().total.live_bytes, 0);
    let again = alias.upload(&vec![4.; 257]).unwrap();
    assert_eq!(alias.memory_usage().total.live_bytes, device);
    drop(again);
    assert_eq!(alias.memory_usage().total.live_allocations, 0);
    eprintln!("bounded ledger after release={:?}", alias.memory_usage());
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn staging_total_parameter_and_count_admission_rejection() {
    let (device, staging) = probe(65);
    let gpu = backend(budget(device, 0, u64::MAX, u64::MAX));
    assert!(matches!(
        gpu.upload(&[1.; 65]),
        Err(Error::Limit {
            name: "staging memory budget",
            ..
        })
    ));
    assert_eq!(gpu.stats().tensor_upload_bytes, 0);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    assert_eq!(gpu.memory_usage().total.pending_bytes, 0);
    assert_eq!(gpu.memory_usage().tensor.peak_live_bytes, device);
    let gpu = backend(budget(u64::MAX, u64::MAX, device + staging - 1, u64::MAX));
    assert!(matches!(
        gpu.upload(&[1.; 65]),
        Err(Error::Limit {
            name: "total memory budget",
            ..
        })
    ));
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    let gpu = backend(budget(u64::MAX, u64::MAX, u64::MAX, 1));
    assert!(matches!(
        gpu.upload(&[1.; 65]),
        Err(Error::Limit {
            name: "memory allocation count",
            ..
        })
    ));
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
    let empty = gpu.upload(&[]).unwrap();
    assert_eq!(
        gpu.memory_usage().tensor.live_bytes,
        empty.allocation_bytes()
    );
    drop(empty);
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);

    let gpu = backend(budget(device * 2, u64::MAX, u64::MAX, u64::MAX));
    let input = gpu.upload(&[1.; 65]).unwrap();
    let before = gpu.stats();
    // Output fits, but shader parameter device allocation must also fit.
    assert!(matches!(
        gpu.unary_buffer(UnaryOp::Neg, &input),
        Err(Error::Limit {
            name: "device memory budget",
            ..
        })
    ));
    let usage = gpu.memory_usage();
    assert_eq!(usage.total.live_bytes, device);
    assert_eq!(usage.parameter.live_bytes, 0);
    assert_eq!(usage.parameter.pending_bytes, 0);
    assert_eq!(gpu.stats().dispatches, before.dispatches);
    assert_eq!(
        gpu.stats().parameter_upload_bytes,
        before.parameter_upload_bytes
    );
    drop(input);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn successful_compute_categories_and_repeated_clone_admission() {
    let (device, _) = probe(129);
    let gpu = backend(MemoryBudget::UNLIMITED);
    let a = gpu.upload(&[2.; 129]).unwrap();
    let b = gpu.unary_buffer(UnaryOp::Neg, &a).unwrap();
    let usage = gpu.memory_usage();
    assert_eq!(
        usage.tensor.live_bytes,
        a.allocation_bytes() + b.allocation_bytes()
    );
    assert!(usage.parameter.peak_live_bytes >= 16);
    assert!(usage.staging.peak_live_bytes >= 516);
    assert_eq!(usage.parameter.live_allocations, 0);
    assert_eq!(usage.staging.live_allocations, 0);
    let expected = gpu.download(&b).unwrap();
    assert_eq!(expected, vec![-2.; 129]);
    drop((a, b));
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);

    let limited = backend(budget(device * 2, u64::MAX, u64::MAX, u64::MAX));
    let gate = std::sync::Arc::new(std::sync::Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let worker = limited.clone();
            let gate = gate.clone();
            std::thread::spawn(move || {
                gate.wait();
                worker.upload(&[1.; 129])
            })
        })
        .collect();
    let results: Vec<_> = threads.into_iter().map(|w| w.join().unwrap()).collect();
    let mut admitted = 0;
    for r in &results {
        match r {
            Ok(_) => admitted += 1,
            Err(Error::Limit {
                name: "device memory budget",
                ..
            }) => {}
            Err(e) => panic!("unexpected allocation result {e}"),
        }
    }
    assert_eq!(admitted, 2);
    let report = limited.memory_usage();
    assert_eq!(report.total.live_bytes, device * 2);
    assert_eq!(report.device.peak_reserved_bytes, device * 2);
    assert_eq!(report.total.pending_bytes, 0);
    assert_eq!(report.denied_reservations, 6);
    drop(results);
    assert_eq!(limited.memory_usage().total.live_bytes, 0);
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn transfer_budgets_and_partial_host_staging_failures() {
    let (device, _) = probe(33);
    let a = backend(MemoryBudget::UNLIMITED);
    let src = a.upload(&[7.; 33]).unwrap();
    let denied = backend(budget(0, u64::MAX, u64::MAX, u64::MAX));
    let before = a.stats();
    assert!(matches!(
        denied.copy_host_staged_from(&a, &src, 0..33, TransferBudget::UNLIMITED),
        Err(Error::Limit {
            name: "device memory budget",
            ..
        })
    ));
    assert_eq!(a.stats(), before);
    assert_eq!(denied.memory_usage().total.live_bytes, 0);
    let staging_denied = backend(budget(device, 0, u64::MAX, u64::MAX));
    assert!(matches!(
        staging_denied.copy_host_staged_from(&a, &src, 0..33, TransferBudget::UNLIMITED),
        Err(Error::Limit {
            name: "staging memory budget",
            ..
        })
    ));
    assert_eq!(
        a.stats().host_staged_download_bytes - before.host_staged_download_bytes,
        132
    );
    assert_eq!(staging_denied.stats().host_staged_upload_bytes, 0);
    assert_eq!(staging_denied.memory_usage().total.live_bytes, 0);
    assert_eq!(staging_denied.memory_usage().total.pending_bytes, 0);
    let b = backend(budget(device, u64::MAX, u64::MAX, u64::MAX));
    let (copied, _) = b
        .copy_host_staged_from(&a, &src, 0..33, TransferBudget::UNLIMITED)
        .unwrap();
    assert_eq!(b.memory_usage().tensor.live_bytes, device);
    assert_eq!(b.download(&copied).unwrap(), vec![7.; 33]);
    assert!(matches!(
        b.copy_device_buffer(&copied, 0..33, TransferBudget::UNLIMITED),
        Err(Error::Limit {
            name: "device memory budget",
            ..
        })
    ));
    drop(copied);
    assert_eq!(b.memory_usage().total.live_bytes, 0);
    drop(src);
    assert_eq!(a.memory_usage().total.live_bytes, 0);
}
