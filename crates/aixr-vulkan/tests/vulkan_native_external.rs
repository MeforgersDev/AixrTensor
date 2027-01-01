//! Actual software/physical adapter capability checks: no fallback and
//! no inference of external handles or physical GPU bandwidth.
use aixr_vulkan::*;
fn open() -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let backend = VulkanBackend::open(
        AdapterSelector::ExpectedUuid {
            index,
            uuid: devices[index].uuid,
        },
        AdapterPolicy::AnyVulkan,
    )
    .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(backend.info().kind, AdapterKind::SoftwareCpu);
    }
    backend
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn physical_storage_buffer_address_is_dereferenced_by_real_shader() {
    let backend = open();
    let capabilities = backend.native_memory_capabilities().unwrap();
    println!(
        "actual adapter {:?} native capabilities {capabilities:?}",
        backend.info().kind
    );
    if !capabilities.buffer_device_address {
        assert!(backend.upload_addressable(&[1.]).is_err());
        assert!(backend.prepare_address_xor().is_err());
        println!("NOT_RUN_UNSUPPORTED address capability");
        return;
    }
    let kernel = backend.prepare_address_xor().unwrap();
    let other = open();
    let foreign_kernel = other.prepare_address_xor().unwrap();
    let mut seed = 0x41d8_c9a7u32;
    let mut comparisons = 0;
    for len in [1usize, 2, 63, 64, 65, 129, 1025, 4097] {
        let values = (0..len)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f32::from_bits(match i % 7 {
                    0 => 0x7fc0_0001,
                    1 => 0x8000_0000,
                    2 => 0xff80_0000,
                    3 => 1,
                    _ => seed,
                })
            })
            .collect::<Vec<_>>();
        let input = backend.upload_addressable(&values).unwrap();
        assert!(input.allocation_bytes() >= 4 * len as u64);
        let before = backend.stats();
        assert!(backend
            .address_xor(&foreign_kernel, &input, 0..len, 0x7)
            .is_err());
        assert!(backend
            .address_xor(&kernel, &input, 0..len + 1, 0x7)
            .is_err());
        assert_eq!(before, backend.stats());
        for (start, end, mask) in [
            (0, len, 0),
            (0, len, 0x8000_0000),
            (len / 3, len, 0x31ce_2731),
            (len, len, 1),
        ] {
            let output = backend
                .address_xor(&kernel, &input, start..end, mask)
                .unwrap();
            let actual = backend.download(&output).unwrap();
            assert_eq!(
                actual.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                values[start..end]
                    .iter()
                    .map(|f| f.to_bits() ^ mask)
                    .collect::<Vec<_>>()
            );
            comparisons += end - start;
        }
        assert!(other.download_addressable(&input).is_err());
        assert_eq!(
            backend
                .download_addressable(&input)
                .unwrap()
                .iter()
                .map(|f| f.to_bits())
                .collect::<Vec<_>>(),
            values.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        );
    }
    assert!(backend.upload_addressable(&[]).is_err());
    assert_eq!(backend.memory_usage().total.live_bytes, 0);
    assert_eq!(backend.stats().dispatches, 24);
    println!(
        "actual address shader exact raw output words={comparisons}, dispatches={}",
        backend.stats().dispatches
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "actual Vulkan ICD + opaque FD support required"]
fn external_fd_memory_is_imported_and_computed_without_host_staging() {
    let src = open();
    let dst = open();
    let cap = src.native_memory_capabilities().unwrap();
    assert_eq!(cap, dst.native_memory_capabilities().unwrap());
    if !cap.opaque_fd_exportable || !cap.opaque_fd_importable {
        assert!(src.export_native_values(&[1.]).is_err());
        println!("NOT_RUN_UNSUPPORTED opaque-FD actual capabilities {cap:?}");
        return;
    }
    assert_ne!(src.session_id(), dst.session_id());
    let mut exact = 0;
    for size in [1usize, 63, 65, 513, 1027, 4097] {
        let values = (0..size)
            .map(|i| ((i * 71 + 3) % 83) as f32 / 4. - 10.)
            .collect::<Vec<_>>();
        let ticket = src.export_native_values(&values).unwrap();
        assert_eq!(src.memory_usage().device.live_allocations, 1);
        let src_before = src.stats();
        let dst_before = dst.stats();
        let (imported, report) = dst.import_native_values(ticket).unwrap();
        assert_eq!(src.memory_usage().device.live_bytes, 0);
        assert_eq!(dst.memory_usage().device.live_allocations, 1);
        assert_eq!(report.payload_bytes, 4 * size as u64);
        assert_eq!(report.source_session, src.session_id());
        assert_eq!(report.destination_session, dst.session_id());
        assert_eq!(report.adapter_uuid, src.info().uuid);
        assert!(report.native_handle_imported);
        assert_ne!(report.driver_uuid, [0; 16]);
        assert_eq!(report.host_staged_copy_bytes, 0);
        assert_eq!(src.stats(), src_before);
        let dst_after = dst.stats();
        assert_eq!(
            dst_after.tensor_upload_bytes,
            dst_before.tensor_upload_bytes
        );
        assert_eq!(dst_after.download_bytes, dst_before.download_bytes);
        assert_eq!(dst_after.submissions - dst_before.submissions, 1);
        assert!(src.download(&imported).is_err());
        let output = dst
            .binary_buffers(BinaryOp::Add, &imported, &imported)
            .unwrap();
        assert_eq!(
            dst.download(&output).unwrap(),
            values.iter().map(|x| x + x).collect::<Vec<_>>()
        );
        assert_eq!(dst.download(&imported).unwrap(), values);
        exact += size * 2;
        drop(imported);
        drop(output);
        assert_eq!(dst.memory_usage().total.live_bytes, 0);
        println!(
            "native opaque FD size={size} real imported reservation={} B",
            report.allocation_bytes
        );
    }
    let same = src.export_native_values(&[4.]).unwrap();
    assert!(matches!(
        src.import_native_values(same),
        Err(Error::TransferPathMismatch)
    ));
    assert_eq!(src.memory_usage().total.live_bytes, 0);
    let abandoned = src.export_native_values(&[2.]).unwrap();
    drop(abandoned);
    assert_eq!(src.memory_usage().total.live_bytes, 0);
    println!("actual opaque-FD import + native compute exact scalars={exact}");
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn strict_actual_ranked_memory_requirements_and_admission() {
    let device = open();
    let policy = RankedMemoryPolicy::default();
    let plan = device.ranked_memory_plan(257, policy).unwrap();
    let eligible = plan
        .candidates
        .iter()
        .filter(|c| c.status == MemoryCandidateStatus::Eligible)
        .copied()
        .collect::<Vec<_>>();
    assert!(!eligible.is_empty());
    println!(
        "actual memory types={} eligible={} requirement={:?}",
        plan.candidates.len(),
        eligible.len(),
        plan
    );
    let mut outputs = 0;
    for candidate in &eligible {
        let selected = RankedMemoryPolicy {
            allowed_memory_types: 1u32 << candidate.memory_type_index,
            ..policy
        };
        let values = (0..257).map(|v| v as f32 / 4.).collect::<Vec<_>>();
        let (data, report) = device.upload_ranked(&values, selected).unwrap();
        assert_eq!(report.memory_type_index, candidate.memory_type_index);
        assert_eq!(report.heap_index, candidate.heap_index);
        assert_eq!(report.attempts.len(), 1);
        assert_eq!(report.attempts[0].status, NativeAttemptStatus::Allocated);
        assert_eq!(report.allocation_bytes, data.allocation_bytes());
        let output = device.binary_buffers(BinaryOp::Add, &data, &data).unwrap();
        assert_eq!(
            device.download(&output).unwrap(),
            values.iter().map(|v| v + v).collect::<Vec<_>>()
        );
        outputs += values.len();
    }
    assert_eq!(device.memory_usage().total.live_bytes, 0);
    let before = device.stats();
    assert!(device
        .upload_ranked(
            &[1.],
            RankedMemoryPolicy {
                allowed_memory_types: 0,
                ..policy
            }
        )
        .is_err());
    assert!(device
        .upload_ranked(
            &[1.],
            RankedMemoryPolicy {
                excluded_heaps: u32::MAX,
                ..policy
            }
        )
        .is_err());
    assert!(device
        .upload_ranked(
            &[1.],
            RankedMemoryPolicy {
                max_attempts: 0,
                ..policy
            }
        )
        .is_err());
    assert_eq!(before, device.stats());
    assert_eq!(device.memory_usage().total.live_bytes, 0);
    let budget = RankedMemoryPolicy {
        driver_budget: Some(DriverBudgetPolicy {
            min_headroom_bytes: u64::MAX,
            max_usage_basis_points: 0,
        }),
        ..policy
    };
    assert!(device.upload_ranked(&[1.], budget).is_err());
    println!(
        "ranked actual exact outputs={outputs}, native pressure alternative status={}",
        if eligible.len() > 1 {
            "NOT_RUN_NO_FORCED_DRIVER_OOM"
        } else {
            "NOT_RUN_SINGLE_ELIGIBLE_TYPE"
        }
    );
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn device_clock_queries_are_actual_copy_observations() {
    let d = open();
    let cap = match d.timestamp_capability() {
        Ok(c) => c,
        Err(Error::Unsupported(_)) => {
            println!("NOT_RUN_UNSUPPORTED device timestamps");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let mut total = 0;
    let mut samples = vec![];
    for size in [1usize, 17, 257, 4097, 65537] {
        let values = (0..size)
            .map(|i| f32::from_bits((i as u32).wrapping_mul(0x1234_5321)))
            .collect::<Vec<_>>();
        let source = d.upload(&values).unwrap();
        for _ in 0..3 {
            let before = d.stats();
            let (out, obs) = d
                .profile_device_copy(
                    &source,
                    0..size,
                    TransferBudget {
                        max_payload_bytes: 4 * size as u64,
                    },
                )
                .unwrap();
            let after = d.stats();
            assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
            assert_eq!(after.download_bytes, before.download_bytes);
            assert_eq!(
                after.device_copy_bytes - before.device_copy_bytes,
                4 * size as u64
            );
            assert_eq!(after.submissions - before.submissions, 1);
            assert_eq!(obs.device_uuid, d.info().uuid);
            assert_eq!(obs.session_id, d.session_id());
            assert_eq!(obs.capability, cap);
            assert_eq!(
                obs.elapsed_device_ns,
                obs.elapsed_ticks as f64 * cap.period_ns
            );
            assert_eq!(obs.payload_bytes, 4 * size as u64);
            assert_eq!(
                d.download(&out)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            total += size;
            samples.push((size, obs.elapsed_device_ns, obs.host_submit_wait_ns));
        }
        assert!(d
            .profile_device_copy(&source, 0..0, TransferBudget::UNLIMITED)
            .is_err());
        assert!(d
            .profile_device_copy(
                &source,
                0..size,
                TransferBudget {
                    max_payload_bytes: 0
                }
            )
            .is_err());
    }
    assert_eq!(d.memory_usage().total.live_bytes, 0);
    assert!(samples.iter().any(|(_, ns, _)| *ns > 0.));
    println!("native device clock exact copy words={total}, capability={cap:?}, size/device ns/host wait ns={samples:?}");
}
