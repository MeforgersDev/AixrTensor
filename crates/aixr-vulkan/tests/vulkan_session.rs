//! Native Vulkan device identity and resident session lifetime, explicit ICD.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, BinaryOp, Error, UnaryOp, VulkanBackend,
};
fn selected() -> (aixr_vulkan::DeviceInfo, AdapterPolicy) {
    let i = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let dev = enumerate_devices()
        .expect("Vulkan ICD required")
        .into_iter()
        .nth(i)
        .expect("selected adapter");
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(dev.kind, AdapterKind::SoftwareCpu);
    }
    assert_ne!(dev.uuid, [0; 16]);
    eprintln!(
        "native adapter {} {:?} uuid={:02x?}",
        dev.name, dev.kind, dev.uuid
    );
    (dev, policy)
}
#[test]
#[ignore = "requires a Vulkan ICD"]
fn uuid_open_and_expected_uuid_enforced_before_dispatch() {
    let (dev, policy) = selected();
    let by_id = VulkanBackend::new_by_uuid(dev.uuid, policy).unwrap();
    assert_eq!(by_id.info().uuid, dev.uuid);
    let expected = VulkanBackend::new_expected_uuid(dev.index, dev.uuid, policy).unwrap();
    assert_eq!(expected.info().uuid, dev.uuid);
    assert!(!by_id.same_session(&expected));
    let mut wrong = dev.uuid;
    wrong[0] ^= 0xff;
    if wrong == [0; 16] {
        wrong[15] = 1;
    }
    assert!(
        matches!(VulkanBackend::new_expected_uuid(dev.index,wrong,policy),
        Err(Error::AdapterUuidMismatch{expected,actual,..}) if expected==wrong && actual==dev.uuid)
    );
    assert!(matches!(
        VulkanBackend::new_by_uuid([0; 16], policy),
        Err(Error::InvalidAdapterUuid)
    ));
    let a = by_id.upload(&[1., 2., 3., -1., 0., 2.]).unwrap();
    let b = by_id.upload(&[2., -1., 0., 3., -2., 1.]).unwrap();
    assert_eq!(
        by_id
            .download(&by_id.matmul_buffers(&a, &b, 2, 3, 2).unwrap())
            .unwrap(),
        [-4., 8., -6., 3.]
    );
    assert!(matches!(expected.download(&a), Err(Error::ForeignBuffer)));
    if dev.kind == AdapterKind::SoftwareCpu {
        assert!(matches!(
            VulkanBackend::new_by_uuid(dev.uuid, AdapterPolicy::PhysicalGpuOnly),
            Err(Error::DeviceKindMismatch(_))
        ));
    }
}
#[test]
#[ignore = "requires a Vulkan ICD"]
fn clone_keeps_resident_buffers_cache_stats_and_queue_alive() {
    let (dev, policy) = selected();
    let root = VulkanBackend::new_by_uuid(dev.uuid, policy).unwrap();
    let session = root.clone();
    assert!(root.same_session(&session));
    let a = root.upload(&[1., -2., 3., -4.]).unwrap();
    let b = root.upload(&[2., 2., 2., 2.]).unwrap();
    drop(root);
    session.check_health().unwrap();
    let before = session.stats();
    let joined: Vec<_> = (0..4)
        .map(|_| {
            let worker = session.clone();
            let a = a.clone();
            let b = b.clone();
            std::thread::spawn(move || {
                let sum = worker.binary_buffers(BinaryOp::Add, &a, &b).unwrap();
                worker.unary_buffer(UnaryOp::Relu, &sum).unwrap()
            })
        })
        .collect();
    let results: Vec<_> = joined.into_iter().map(|h| h.join().unwrap()).collect();
    let after = session.stats();
    assert_eq!(after.dispatches - before.dispatches, 8);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(after.download_bytes, before.download_bytes);
    for output in &results {
        assert_eq!(session.download(output).unwrap(), [3., 0., 5., 0.]);
    }
    assert_eq!(session.stats().download_bytes - after.download_bytes, 64);
    // Buffers retain the native device even after all executor handles drop;
    // their final freeing cannot use a destroyed VkDevice.
    drop(session);
    drop(a);
    drop(b);
    drop(results);
}
