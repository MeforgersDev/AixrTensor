//! Actual explicit native Vulkan copies, with distinct logical contexts even
//! when the selected physical adapter is the same software ICD.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, Error, TransferBudget, TransferPath, UnaryOp,
    VulkanBackend,
};
fn sessions() -> (VulkanBackend, VulkanBackend) {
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
    let a = VulkanBackend::new_expected_uuid(index, dev.uuid, policy).unwrap();
    let b = VulkanBackend::new_by_uuid(dev.uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(a.info().kind, AdapterKind::SoftwareCpu);
    }
    assert_ne!(a.session_id(), b.session_id());
    eprintln!(
        "native adapter {} {:?} UUID {:02x?}, sessions {} {}",
        a.info().name,
        a.info().kind,
        a.info().uuid,
        a.session_id(),
        b.session_id()
    );
    (a, b)
}
fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|x| x.to_bits()).collect()
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn native_device_copy_range_preserves_bits_and_chains() {
    let (gpu, _) = sessions();
    let original = [
        0x3f800000, 0x80000000, 0x7fc12345, 0x7fa00001, 0x00000001, 0x7f800000, 0xff800000,
        0x40000000,
    ]
    .map(f32::from_bits);
    let input = gpu.upload(&original).unwrap();
    let before = gpu.stats();
    let alias = gpu.clone();
    assert_eq!(alias.session_id(), gpu.session_id());
    let (copy, r) = alias
        .copy_device_buffer(
            &input,
            1..7,
            TransferBudget {
                max_payload_bytes: 24,
            },
        )
        .unwrap();
    assert_eq!(r.path, TransferPath::SameContextDeviceCopy);
    assert!(r.same_session);
    assert_eq!(r.source, r.destination);
    assert_eq!(r.source_session_id, r.destination_session_id);
    assert_eq!(r.source_session_id, gpu.session_id());
    assert_eq!(
        (
            r.source_offset_elements,
            r.elements,
            r.payload_bytes,
            r.native_device_copy_bytes
        ),
        (1, 6, 24, 24)
    );
    assert_eq!(
        (
            r.host_download_bytes,
            r.host_upload_bytes,
            r.source_submissions,
            r.destination_submissions
        ),
        (0, 0, 0, 1)
    );
    let (second, r2) = gpu
        .copy_device_buffer(&copy, 2..5, TransferBudget::UNLIMITED)
        .unwrap();
    assert_eq!(r2.native_device_copy_bytes, 12);
    let after = gpu.stats();
    assert_eq!(after.device_copy_bytes - before.device_copy_bytes, 36);
    assert_eq!(after.submissions - before.submissions, 2);
    assert_eq!(after.dispatches, before.dispatches);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(after.download_bytes, before.download_bytes);
    drop(input);
    drop(copy);
    drop(alias);
    assert_eq!(bits(&gpu.download(&second).unwrap()), bits(&original[3..6]));
    // Copy from a shader-written allocation; downstream shader reads the
    // copied output, exercising transfer->compute barrier visibility.
    let x = gpu.upload(&[-1., 2., -3., 4.]).unwrap();
    let y = gpu.unary_buffer(UnaryOp::Neg, &x).unwrap();
    let (z, _) = gpu
        .copy_device_buffer(&y, 1..4, TransferBudget::UNLIMITED)
        .unwrap();
    assert_eq!(
        gpu.download(&gpu.unary_buffer(UnaryOp::Relu, &z).unwrap())
            .unwrap(),
        [0., 3., 0.]
    );
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn explicit_cross_context_host_staging_roundtrip_and_accounting() {
    let (a, b) = sessions();
    let data = [
        0x00000001, 0x80000000, 0x7f800000, 0x7fc12233, 0x7fa00555, 0xff800000, 0x3f800000,
    ]
    .map(f32::from_bits);
    let x = a.upload(&data).unwrap();
    let sa = a.stats();
    let sb = b.stats();
    let (y, r) = b
        .copy_host_staged_from(
            &a,
            &x,
            1..6,
            TransferBudget {
                max_payload_bytes: 20,
            },
        )
        .unwrap();
    assert_eq!(r.path, TransferPath::DistinctContextHostStaged);
    assert!(!r.same_session);
    assert_eq!(r.source.uuid, r.destination.uuid);
    assert_eq!(
        (r.source_session_id, r.destination_session_id),
        (a.session_id(), b.session_id())
    );
    assert_eq!(
        (r.source_offset_elements, r.elements, r.payload_bytes),
        (1, 5, 20)
    );
    assert_eq!(
        (
            r.native_device_copy_bytes,
            r.host_download_bytes,
            r.host_upload_bytes,
            r.source_submissions,
            r.destination_submissions
        ),
        (0, 20, 20, 1, 1)
    );
    let aa = a.stats();
    let bb = b.stats();
    assert_eq!(aa.download_bytes - sa.download_bytes, 20);
    assert_eq!(
        aa.host_staged_download_bytes - sa.host_staged_download_bytes,
        20
    );
    assert_eq!(bb.tensor_upload_bytes - sb.tensor_upload_bytes, 20);
    assert_eq!(
        bb.host_staged_upload_bytes - sb.host_staged_upload_bytes,
        20
    );
    assert_eq!(
        (
            aa.submissions - sa.submissions,
            bb.submissions - sb.submissions
        ),
        (1, 1)
    );
    assert_eq!(
        (aa.dispatches, bb.dispatches),
        (sa.dispatches, sb.dispatches)
    );
    assert_eq!((aa.device_copy_bytes, bb.device_copy_bytes), (0, 0));
    assert!(matches!(a.download(&y), Err(Error::ForeignBuffer)));
    drop(x);
    let (z, back) = a
        .copy_host_staged_from(&b, &y, 1..4, TransferBudget::UNLIMITED)
        .unwrap();
    drop(y);
    drop(b);
    assert_eq!(back.payload_bytes, 12);
    assert_eq!(bits(&a.download(&z).unwrap()), bits(&data[2..5]));
    eprintln!("source before={sa:?}, source after={aa:?}, dest before={sb:?}, dest after={bb:?}");
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn transfers_validate_before_traffic_and_empty_copies_are_zero() {
    let (a, b) = sessions();
    let x = a.upload(&[1., 2., 3.]).unwrap();
    let before_a = a.stats();
    let before_b = b.stats();
    assert!(matches!(
        a.copy_device_buffer(
            &x,
            0..3,
            TransferBudget {
                max_payload_bytes: 11
            }
        ),
        Err(Error::Limit {
            requested: 12,
            maximum: 11,
            ..
        })
    ));
    assert!(matches!(
        b.copy_host_staged_from(
            &a,
            &x,
            0..3,
            TransferBudget {
                max_payload_bytes: 11
            }
        ),
        Err(Error::Limit {
            requested: 12,
            maximum: 11,
            ..
        })
    ));
    assert!(matches!(
        a.copy_device_buffer(&x, 0..4, TransferBudget::UNLIMITED),
        Err(Error::InvalidShape(_))
    ));
    let reversed = std::ops::Range { start: 2, end: 1 };
    assert!(matches!(
        b.copy_host_staged_from(&a, &x, reversed, TransferBudget::UNLIMITED),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        b.copy_device_buffer(&x, 0..3, TransferBudget::UNLIMITED),
        Err(Error::ForeignBuffer)
    ));
    assert!(matches!(
        a.copy_host_staged_from(&a.clone(), &x, 0..3, TransferBudget::UNLIMITED),
        Err(Error::TransferPathMismatch)
    ));
    let z = VulkanBackend::new_by_uuid(a.info().uuid, AdapterPolicy::AnyVulkan).unwrap();
    assert!(matches!(
        b.copy_host_staged_from(&z, &x, 0..3, TransferBudget::UNLIMITED),
        Err(Error::ForeignBuffer)
    ));
    let budget = TransferBudget {
        max_payload_bytes: 0,
    };
    let (empty, r) = a.copy_device_buffer(&x, 3..3, budget).unwrap();
    let (other, q) = b.copy_host_staged_from(&a, &x, 1..1, budget).unwrap();
    assert!(empty.is_empty() && other.is_empty());
    for v in [r, q] {
        assert_eq!(
            (
                v.payload_bytes,
                v.native_device_copy_bytes,
                v.host_download_bytes,
                v.host_upload_bytes,
                v.source_submissions,
                v.destination_submissions
            ),
            (0, 0, 0, 0, 0, 0)
        );
    }
    assert_eq!(a.stats(), before_a);
    assert_eq!(b.stats(), before_b);
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn opposite_direction_concurrent_transfers_and_lifetime() {
    let (a, b) = sessions();
    let x = a.upload(&[1., 2., 3., 4., 5.]).unwrap();
    let y = b.upload(&[-1., -2., -3., -4., -5.]).unwrap();
    let handles: Vec<_> = (0..6)
        .map(|i| {
            let (src, dst, buf) = if i % 2 == 0 {
                (a.clone(), b.clone(), x.clone())
            } else {
                (b.clone(), a.clone(), y.clone())
            };
            std::thread::spawn(move || {
                let (copied, report) = dst
                    .copy_host_staged_from(
                        &src,
                        &buf,
                        1..4,
                        TransferBudget {
                            max_payload_bytes: 12,
                        },
                    )
                    .unwrap();
                assert_eq!(report.source_session_id, src.session_id());
                assert_eq!(report.destination_session_id, dst.session_id());
                (dst, copied, i)
            })
        })
        .collect();
    let ca = a.clone();
    let cb = b.clone();
    drop(a);
    drop(b);
    drop(x);
    drop(y);
    let out: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (dst, copied, i) in out {
        let expected = if i % 2 == 0 {
            [2., 3., 4.]
        } else {
            [-2., -3., -4.]
        };
        assert_eq!(dst.download(&copied).unwrap(), expected);
    }
    for session in [ca, cb] {
        let stats = session.stats();
        assert_eq!(
            (
                stats.host_staged_download_bytes,
                stats.host_staged_upload_bytes
            ),
            (36, 36)
        );
        assert_eq!(stats.device_copy_bytes, 0);
    }
}
