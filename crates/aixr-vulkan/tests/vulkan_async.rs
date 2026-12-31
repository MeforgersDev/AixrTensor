//! Native async submission tests: no host workers, no synthetic event states.
//! Explicitly run on actual software Vulkan with synchronization validation.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, AsyncEventKind,
    AsyncEventStatus, AsyncLimits, BinaryOp, DevicePoolConfig, Error, MemoryBudget,
    StagingPoolConfig, SuballocationConfig, TransferBudget, UnaryOp, VulkanBackend,
};
use std::time::Duration;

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
    eprintln!(
        "native {} {:?}, uuid={:02x?}",
        info.name, info.kind, info.uuid
    );
    (
        AdapterSelector::ExpectedUuid {
            index,
            uuid: info.uuid,
        },
        policy,
    )
}

fn staging() -> StagingPoolConfig {
    StagingPoolConfig {
        max_cached_bytes: 32768,
        max_cached_allocations: 32,
    }
}
fn open(shared: bool, budget: MemoryBudget) -> VulkanBackend {
    let (selector, policy) = selector();
    if shared {
        VulkanBackend::open_with_suballocation(
            selector,
            policy,
            budget,
            staging(),
            SuballocationConfig {
                block_bytes: 4096,
                max_blocks: 48,
                max_idle_blocks: 4,
                max_live_slices: 256,
            },
        )
        .unwrap()
    } else {
        VulkanBackend::open_with_allocation_pools(
            selector,
            policy,
            budget,
            staging(),
            DevicePoolConfig {
                max_cached_bytes: 32768,
                max_cached_allocations: 64,
            },
        )
        .unwrap()
    }
}
fn purge(gpu: &VulkanBackend) {
    gpu.purge_staging_pool();
    gpu.purge_device_pool();
    gpu.purge_suballocation();
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
    assert_eq!(gpu.memory_usage().total.pending_allocations, 0);
}
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|i| {
            (0..k).fold(0.0, |sum, j| {
                sum + f64::from(a[i / n * k + j]) * f64::from(b[j * n + i % n])
            })
        })
        .collect()
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn fork_join_native_dag_never_waits_during_submission() {
    for shared in [false, true] {
        let gpu = open(shared, MemoryBudget::UNLIMITED);
        let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
        let (m, k, n) = (19, 13, 17);
        let a: Vec<_> = (0..m * k)
            .map(|i| (i as i32 % 17 - 8) as f32 / 8.)
            .collect();
        let b: Vec<_> = (0..k * n)
            .map(|i| (i as i32 % 13 - 6) as f32 / 4.)
            .collect();
        let aa = q.upload(&a).unwrap();
        let bb = q.upload(&b).unwrap();
        let mm = q.matmul(aa, bb, m, k, n).unwrap();
        let neg = q.unary(UnaryOp::Neg, mm).unwrap();
        let squared = q.binary(BinaryOp::Mul, mm, mm).unwrap();
        let out = q.binary(BinaryOp::Add, neg, squared).unwrap();
        let copied = q
            .copy(out, 13..m * n - 7, TransferBudget::UNLIMITED)
            .unwrap();
        let read = q.download(copied).unwrap();
        let independent = q.download(neg).unwrap();
        // Every event already reached vkQueueSubmit; none has been observed
        // and no hidden synchronous parameter upload has occurred.
        let submitted = q.stats();
        assert_eq!(submitted.native_submissions, 9);
        assert_eq!(submitted.native_dispatches_submitted, 4);
        assert_eq!(submitted.unobserved_submissions, 9);
        assert_eq!(submitted.peak_unobserved_submissions, 9);
        assert_eq!((submitted.fence_waits, submitted.fence_polls), (0, 0));
        assert_eq!(gpu.stats().submissions, 0);
        assert_eq!(gpu.stats().host_submit_wait_ns, 0);
        assert_eq!(gpu.stats().dispatches, 0);
        assert_eq!(q.event_info(squared).unwrap().dependencies, vec![mm]);
        assert_eq!(q.event_info(out).unwrap().dependencies, vec![neg, squared]);
        assert_eq!(q.event_info(read).unwrap().kind, AsyncEventKind::Readback);
        assert!(matches!(q.tensor_result(mm), Err(Error::AsyncPending)));
        assert!(matches!(q.readback_result(read), Err(Error::AsyncPending)));
        // Wait only on dependent readback, not on any predecessor. It must
        // observe correct native data via the producer barriers in queue order.
        assert_eq!(
            q.wait(read, Duration::MAX).unwrap(),
            AsyncEventStatus::Ready
        );
        let expected = matmul(&a, &b, m, k, n);
        for (&actual, &base) in q
            .readback_result(read)
            .unwrap()
            .iter()
            .zip(&expected[13..m * n - 7])
        {
            assert_eq!(f64::from(actual), base * base - base);
        }
        assert_eq!(
            q.wait(independent, Duration::MAX).unwrap(),
            AsyncEventStatus::Ready
        );
        for (&actual, &base) in q
            .readback_result(independent)
            .unwrap()
            .iter()
            .zip(&expected)
        {
            assert_eq!(f64::from(actual), -base);
        }
        assert_eq!(q.stats().native_fences_completed, 2);
        for (_, status) in q.drain() {
            assert_eq!(status.unwrap(), AsyncEventStatus::Ready);
        }
        assert_eq!(q.stats().native_fences_completed, 9);
        assert_eq!(q.stats().unobserved_submissions, 0);
        assert_eq!(gpu.stats().submissions, 9);
        assert_eq!(gpu.stats().dispatches, 4);
        assert_eq!(
            gpu.stats().tensor_upload_bytes,
            ((a.len() + b.len()) * 4) as u64
        );
        assert_eq!(gpu.stats().parameter_upload_bytes, 64);
        assert_eq!(
            gpu.stats().download_bytes,
            ((m * n - 20 + m * n) * 4) as u64
        );
        assert_eq!(gpu.stats().device_copy_bytes, ((m * n - 20) * 4) as u64);
        assert_eq!(gpu.stats().host_submit_wait_ns, 0);
        let completed = q.tensor_result(mm).unwrap();
        for event in [aa, bb, mm, neg, squared, out, copied, read, independent] {
            q.release(event).unwrap();
        }
        assert_eq!(q.stats().live_events, 0);
        assert!(matches!(q.event_info(mm), Err(Error::UnknownEvent)));
        // A completed owned tensor can cross into existing synchronous entry.
        let actual = gpu.download(&completed).unwrap();
        for (&actual, &base) in actual.iter().zip(&expected) {
            assert_eq!(f64::from(actual), base);
        }
        drop(completed);
        drop(q);
        purge(&gpu);
        eprintln!(
            "shared={shared}, native submitted={submitted:?}, verified {} exact oracle values",
            m * n * 3 - 20
        );
    }
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn cancellation_and_purge_do_not_recycle_inflight_leases() {
    for shared in [false, true] {
        let gpu = open(shared, MemoryBudget::UNLIMITED);
        let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
        let data: Vec<_> = (0..61).map(|x| x as f32 * 0.25 - 7.).collect();
        let a = q.upload(&data).unwrap();
        let b = q.unary(UnaryOp::Neg, a).unwrap();
        let c = q.binary(BinaryOp::Mul, b, b).unwrap();
        let read = q.download(c).unwrap();
        let before = gpu.memory_usage();
        assert!(before.total.live_allocations >= 4);
        let staging_before = gpu.staging_pool_usage();
        assert_eq!(staging_before.checked_out_allocations, 4);
        assert_eq!(q.cancel(a).unwrap(), AsyncEventStatus::CancelledDraining);
        assert!(matches!(
            q.unary(UnaryOp::Neg, a),
            Err(Error::AsyncCancelled)
        ));
        assert!(matches!(q.release(a), Err(Error::AsyncPending)));
        assert!(matches!(q.tensor_result(a), Err(Error::AsyncCancelled)));
        assert_eq!(q.cancel(b).unwrap(), AsyncEventStatus::CancelledDraining);
        gpu.purge_staging_pool();
        gpu.purge_device_pool();
        gpu.purge_suballocation();
        // Native event leases remain checked out after explicit cache purges.
        assert_eq!(gpu.staging_pool_usage().checked_out_allocations, 4);
        if shared {
            let u = gpu.suballocation_usage().unwrap();
            assert!(u.retired_blocks > 0);
            assert!(u.live_slices >= 5);
        }
        // Already-issued descendants remain valid even when parent results are
        // discarded. Cancel does not attempt to preempt submitted Vulkan work.
        assert_eq!(
            q.wait(read, Duration::MAX).unwrap(),
            AsyncEventStatus::Ready
        );
        let expected: Vec<_> = data.iter().map(|x| x * x).collect();
        assert_eq!(q.readback_result(read).unwrap(), expected.as_slice());
        assert_eq!(
            q.wait(a, Duration::MAX).unwrap(),
            AsyncEventStatus::Cancelled
        );
        q.release(a).unwrap();
        assert_eq!(
            q.wait(b, Duration::MAX).unwrap(),
            AsyncEventStatus::Cancelled
        );
        q.release(b).unwrap();
        q.cancel(c).unwrap();
        assert_eq!(
            q.wait(c, Duration::MAX).unwrap(),
            AsyncEventStatus::Cancelled
        );
        q.release(c).unwrap();
        q.cancel(read).unwrap();
        assert!(matches!(
            q.readback_result(read),
            Err(Error::AsyncCancelled)
        ));
        q.release(read).unwrap();
        assert_eq!(q.stats().native_fences_completed, 4);
        assert_eq!(q.stats().native_fences_failed, 0);
        assert_eq!(gpu.staging_pool_usage().checked_out_allocations, 0);
        drop(q);
        purge(&gpu);
        eprintln!("shared={shared}, before={before:?}");
    }
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn limits_foreign_handles_zero_work_and_release_fail_closed() {
    let gpu = open(false, MemoryBudget::UNLIMITED);
    assert!(gpu
        .async_execution(AsyncLimits {
            max_events: 1,
            max_pending_submissions: 2,
            ..AsyncLimits::default()
        })
        .is_err());
    let mut q = gpu
        .async_execution(AsyncLimits {
            max_events: 4,
            max_pending_submissions: 2,
            ..AsyncLimits::default()
        })
        .unwrap();
    let mut other = gpu.async_execution(AsyncLimits::default()).unwrap();
    let a = q.upload(&[3., -4.]).unwrap();
    let b = q.unary(UnaryOp::Abs, a).unwrap();
    let foreign = other.upload(&[1., 1.]).unwrap();
    assert!(matches!(
        q.binary(BinaryOp::Add, a, foreign),
        Err(Error::ForeignEvent)
    ));
    assert!(matches!(
        q.download(a),
        Err(Error::Limit {
            name: "async pending submissions",
            ..
        })
    ));
    assert_eq!(q.stats().native_submissions, 2);
    assert_eq!(q.stats().fence_waits, 0);
    let empty = q.upload(&[]).unwrap();
    assert_eq!(q.event_info(empty).unwrap().status, AsyncEventStatus::Ready);
    assert!(!q.event_info(empty).unwrap().native_submission);
    assert!(matches!(
        q.binary(BinaryOp::Add, a, empty),
        Err(Error::InvalidShape(_))
    ));
    let zero = q.download(empty).unwrap();
    assert_eq!(q.readback_result(zero).unwrap(), &[]);
    assert!(matches!(
        q.tensor_result(zero),
        Err(Error::AsyncEventKindMismatch)
    ));
    assert!(matches!(
        q.download(zero),
        Err(Error::AsyncEventKindMismatch)
    ));
    assert!(matches!(
        q.upload(&[]),
        Err(Error::Limit {
            name: "async live events",
            ..
        })
    ));
    assert!(matches!(
        q.download_range(
            a,
            0..2,
            TransferBudget {
                max_payload_bytes: 4
            }
        ),
        Err(Error::Limit {
            name: "transfer payload budget",
            ..
        })
    ));
    let status = q.poll(b).unwrap();
    assert!(matches!(
        status,
        AsyncEventStatus::Pending | AsyncEventStatus::Ready
    ));
    assert_eq!(q.stats().fence_polls, 1);
    assert_eq!(q.wait(b, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
    assert_eq!(q.wait(a, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
    q.release(a).unwrap();
    q.release(empty).unwrap();
    assert!(matches!(q.tensor_result(a), Err(Error::UnknownEvent)));
    let read = q.download(b).unwrap();
    assert!(read.sequence() > zero.sequence());
    q.release(b).unwrap(); // dependent retains the input despite parent release
    let _ = q.wait(read, Duration::from_nanos(1)).unwrap();
    assert_eq!(
        q.wait(read, Duration::MAX).unwrap(),
        AsyncEventStatus::Ready
    );
    assert_eq!(q.readback_result(read).unwrap(), &[3., 4.]);
    assert!(matches!(
        q.wait(foreign, Duration::ZERO),
        Err(Error::ForeignEvent)
    ));
    drop(other); // implicit drain, no host worker leaks
    drop(q);
    purge(&gpu);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn admission_failure_is_transactional_and_drop_drains_remaining_work() {
    // One tiny upload fits. A larger second operation fails admission after
    // allocating no persistent new event. Original native event still drains.
    let gpu = open(
        false,
        MemoryBudget {
            max_device_bytes: 96,
            max_staging_bytes: 96,
            max_total_bytes: 192,
            max_allocations: 16,
        },
    );
    {
        let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
        let a = q.upload(&[1., 2., 3., 4.]).unwrap();
        let before = q.stats();
        assert!(matches!(q.upload(&[0.; 128]), Err(Error::Limit { .. })));
        assert_eq!(q.stats(), before);
        let read = q.download(a).unwrap();
        assert_eq!(
            q.wait(read, Duration::MAX).unwrap(),
            AsyncEventStatus::Ready
        );
        assert_eq!(q.readback_result(read).unwrap(), [1., 2., 3., 4.]);
        let b = q.unary(UnaryOp::Neg, a).unwrap();
        let c = q.download(b).unwrap();
        assert_eq!(q.event_info(c).unwrap().status, AsyncEventStatus::Pending);
        // Neither b nor c is awaited. Destructor cancels readback mapping,
        // drains fences and releases all native resources safely.
    }
    assert_eq!(gpu.stats().dispatches, 1);
    assert_eq!(gpu.stats().submissions, 4);
    assert_eq!(gpu.staging_pool_usage().checked_out_allocations, 0);
    purge(&gpu);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn concurrent_executors_and_synchronous_submissions_share_native_context() {
    let gpu = open(true, MemoryBudget::UNLIMITED);
    let gate = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for thread in 0..4 {
            let gpu = gpu.clone();
            let gate = &gate;
            scope.spawn(move || {
                let mut q = gpu.async_execution(AsyncLimits::default()).unwrap();
                let x = gpu.upload(&[thread as f32, -2., 3.]).unwrap();
                let a = q.import_ready(&x).unwrap();
                gate.wait();
                let b = q.unary(UnaryOp::Neg, a).unwrap();
                let c = q.binary(BinaryOp::Add, b, b).unwrap();
                let r = q.download(c).unwrap();
                let sync = gpu.unary_buffer(UnaryOp::Abs, &x).unwrap();
                assert_eq!(gpu.download(&sync).unwrap(), [thread as f32, 2., 3.]);
                assert_eq!(q.wait(r, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
                assert_eq!(
                    q.readback_result(r).unwrap(),
                    [-2. * thread as f32, 4., -6.]
                );
                for (_, status) in q.drain() {
                    assert_eq!(status.unwrap(), AsyncEventStatus::Ready);
                }
                assert_eq!(q.stats().native_fences_completed, 3);
                // No cross-executor event IDs or host-staged fallback.
            });
        }
    });
    assert_eq!(gpu.stats().dispatches, 12);
    purge(&gpu);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn retained_readback_budget_counts_pending_ready_and_cancelled_lifetimes() {
    let gpu = open(false, MemoryBudget::UNLIMITED);
    let mut q = gpu
        .async_execution(AsyncLimits {
            max_retained_readback_bytes: 8,
            ..AsyncLimits::default()
        })
        .unwrap();
    let a = q.upload(&[3., 7.]).unwrap();
    let r = q.download(a).unwrap();
    assert_eq!(q.stats().retained_readback_bytes, 8);
    let before = q.stats().native_submissions;
    assert!(matches!(
        q.download(a),
        Err(Error::Limit {
            name: "async retained readback bytes",
            requested: 16,
            maximum: 8
        })
    ));
    assert_eq!(q.stats().native_submissions, before);
    q.cancel(r).unwrap();
    // The reservation is retained until actual fence observation, even after cancellation.
    assert_eq!(q.stats().retained_readback_bytes, 8);
    assert_eq!(
        q.wait(r, Duration::MAX).unwrap(),
        AsyncEventStatus::Cancelled
    );
    assert_eq!(q.stats().retained_readback_bytes, 0);
    q.release(r).unwrap();
    let r = q.download(a).unwrap();
    assert_eq!(q.wait(r, Duration::MAX).unwrap(), AsyncEventStatus::Ready);
    assert_eq!(q.readback_result(r).unwrap(), &[3., 7.]);
    assert_eq!(q.stats().retained_readback_bytes, 8);
    q.release(r).unwrap();
    assert_eq!(q.stats().retained_readback_bytes, 0);
    let r = q.download(a).unwrap();
    q.wait(r, Duration::MAX).unwrap();
    q.cancel(r).unwrap();
    assert_eq!(q.stats().retained_readback_bytes, 0);
    q.release(r).unwrap();
    assert_eq!(q.stats().peak_retained_readback_bytes, 8);
    drop(q);
    purge(&gpu);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn driver_budget_query_is_native_or_explicitly_unsupported() {
    let gpu = open(false, MemoryBudget::UNLIMITED);
    let before = gpu.driver_memory_budget();
    if !gpu.supports_driver_memory_budget() {
        assert!(matches!(before, Err(Error::Unsupported(_))));
        eprintln!("VK_EXT_memory_budget explicitly unavailable, no static-budget substitute");
        return;
    }
    let before = before.unwrap();
    assert_eq!(before.session_id, gpu.session_id());
    assert_eq!(before.uuid, gpu.info().uuid);
    assert_eq!(before.driver_version, gpu.info().driver_version);
    assert_eq!(before.heaps.len(), gpu.info().memory_heaps.len());
    let payload = vec![0.25f32; 131072];
    let x = gpu.upload(&payload).unwrap();
    let current = gpu.driver_memory_budget().unwrap();
    assert!(current.unix_timestamp_ms >= before.unix_timestamp_ms);
    assert_eq!(current.owned_memory, gpu.memory_usage());
    assert!(current.owned_memory.total.live_bytes >= 524288);
    for (i, (actual, static_heap)) in current
        .heaps
        .iter()
        .zip(&gpu.info().memory_heaps)
        .enumerate()
    {
        assert_eq!(actual.heap_index, i);
        assert_eq!(actual.size_bytes, static_heap.size_bytes);
        assert_eq!(actual.device_local, static_heap.device_local);
        assert!(actual.budget_bytes <= actual.size_bytes);
        assert_eq!(
            actual.estimated_headroom(),
            actual.budget_bytes.saturating_sub(actual.usage_bytes)
        );
    }
    // Native estimates may remain unchanged or exceed application charge; no
    // false equality or monotonicity relation to the exact context ledger.
    eprintln!(
        "driver advisory before={:?}, after={:?}, exact context owned={} bytes",
        before.heaps, current.heaps, current.owned_memory.total.live_bytes
    );
    drop(x);
    purge(&gpu);
}
