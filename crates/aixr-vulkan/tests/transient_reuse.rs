use aixr_vulkan::*;
use std::time::Duration;

fn open() -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(devices[index].kind, AdapterKind::SoftwareCpu);
    }
    VulkanBackend::new_expected_uuid(index, devices[index].uuid, AdapterPolicy::AnyVulkan).unwrap()
}

#[test]
#[ignore = "actual native Vulkan"]
fn actual_transient_reuse_alternating_shape_fences_and_descriptors() {
    let gpu = open();
    let config = TransientPoolConfig {
        max_idle_commands: 4,
        max_idle_descriptors: 3,
    };
    gpu.configure_transient_pool(config).unwrap();
    let mut checked = 0usize;
    // Separate command recordings, not replay of a captured fixed graph.
    for i in 0..1000 {
        let len = [1, 7, 16, 65, 127, 257][i % 6];
        let input = (0..len)
            .map(|j| ((j + i) % 79) as f32 - 30.)
            .collect::<Vec<_>>();
        let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
        let a = q.upload(&input).unwrap();
        let b = q.unary(UnaryOp::Neg, a).unwrap();
        let c = q.download(b).unwrap();
        assert_eq!(q.wait(c, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
        assert_eq!(
            q.readback_result(c).unwrap(),
            input.iter().map(|x| -x).collect::<Vec<_>>()
        );
        // Dropping unobserved parents drains their real fences before reuse.
        drop(q);
        checked += len;
        let stats = gpu.transient_pool_stats();
        assert!(stats.idle_commands <= 4 && stats.idle_descriptors <= 3);
    }
    let stats = gpu.transient_pool_stats();
    assert_eq!(stats.command_created + stats.command_reused, 3000);
    assert_eq!(stats.command_recycled, 3000);
    assert!(stats.command_created <= 4);
    assert!(stats.descriptor_created <= 3);
    assert_eq!(stats.descriptor_created + stats.descriptor_reused, 1000);
    assert_eq!(stats.descriptor_recycled, 1000);
    println!(
        "actual transient reuse 1000 recordings, {checked} exact scalars; {:?}",
        stats
    );
    gpu.configure_transient_pool(TransientPoolConfig::default())
        .unwrap();
    let purged = gpu.transient_pool_stats();
    assert_eq!((purged.idle_commands, purged.idle_descriptors), (0, 0));
    assert_eq!(purged.command_created, purged.command_destroyed);
    assert_eq!(purged.descriptor_created, purged.descriptor_destroyed);
}

#[test]
#[ignore = "actual native Vulkan"]
fn actual_transient_cancel_drain_concurrent_and_cap_shrink() {
    let gpu = open();
    gpu.configure_transient_pool(TransientPoolConfig {
        max_idle_commands: 2,
        max_idle_descriptors: 1,
    })
    .unwrap();
    let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
    let a = q.upload(&vec![1.; 8193]).unwrap();
    let b = q.unary(UnaryOp::Neg, a).unwrap();
    let c = q.unary(UnaryOp::Abs, b).unwrap();
    let pending = gpu.transient_pool_stats();
    assert_eq!(pending.idle_commands, 0);
    assert_eq!(pending.command_reused, 0);
    assert_eq!(q.cancel(c).unwrap(), AsyncEventStatus::CancelledDraining);
    gpu.configure_transient_pool(TransientPoolConfig::default())
        .unwrap();
    assert_eq!(
        q.wait(c, Duration::MAX).unwrap(),
        AsyncEventStatus::Cancelled
    );
    drop(q);
    let drained = gpu.transient_pool_stats();
    assert_eq!(drained.command_created, drained.command_destroyed);
    assert_eq!(drained.descriptor_created, drained.descriptor_destroyed);
    assert_eq!(drained.idle_commands, 0);
    assert_eq!(drained.idle_descriptors, 0);
    assert!(gpu
        .configure_transient_pool(TransientPoolConfig {
            max_idle_commands: 257,
            max_idle_descriptors: 0
        })
        .is_err());
}
