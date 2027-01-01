#![cfg(target_os = "linux")]
use aixr_vulkan::{AdapterKind, AdapterPolicy, BinaryOp, Error, TransferBudget, VulkanBackend};
#[test]
#[ignore = "actual Vulkan external-memory implementation"]
fn resident_external_fence_chain_and_owned_pending_leases() {
    let a = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(a.info().kind, AdapterKind::SoftwareCpu);
    }
    let caps = a.native_memory_capabilities().unwrap();
    if !caps.opaque_fd_exportable || !caps.opaque_fd_importable {
        println!("NOT_RUN_UNSUPPORTED actual opaque FD capabilities {caps:?}");
        return;
    }
    let b = VulkanBackend::new_by_uuid(a.info().uuid, AdapterPolicy::AnyVulkan).unwrap();
    let c = VulkanBackend::new_by_uuid(a.info().uuid, AdapterPolicy::AnyVulkan).unwrap();
    let mut total = 0;
    for n in [3usize, 19, 65, 513, 1029] {
        let lhs = (0..n)
            .map(|i| ((i * 17 % 127) as f32 - 60.) / 4.)
            .collect::<Vec<_>>();
        let x = a.upload(&lhs).unwrap();
        // Actual compute-produced resident tensor, not a host upload masquerading
        // as an interop transfer.
        let y = a.binary_buffers(BinaryOp::Add, &x, &x).unwrap();
        let before_a = a.stats();
        let before_b = b.stats();
        let task = b
            .submit_external_resident(
                &a,
                &y,
                1..n,
                TransferBudget {
                    max_payload_bytes: (n * 4) as u64,
                },
            )
            .unwrap();
        drop(y);
        let (remote, r) = task.wait().unwrap();
        assert_eq!(r.native_resident_copy_bytes, (n - 1) as u64 * 4);
        assert_eq!(r.external.host_staged_copy_bytes, 0);
        assert_eq!(r.source_offset_elements, 1);
        assert_eq!(
            a.stats().device_copy_bytes - before_a.device_copy_bytes,
            (n - 1) as u64 * 4
        );
        assert_eq!(a.stats().download_bytes, before_a.download_bytes);
        assert_eq!(a.stats().tensor_upload_bytes, before_a.tensor_upload_bytes);
        assert_eq!(b.stats().tensor_upload_bytes, before_b.tensor_upload_bytes);
        assert_eq!(b.stats().download_bytes, before_b.download_bytes);
        let computed = b.binary_buffers(BinaryOp::Mul, &remote, &remote).unwrap();
        let (transferred, report) = c
            .copy_external_resident_from(&b, &computed, 0..n - 1, TransferBudget::UNLIMITED)
            .unwrap();
        assert_eq!(report.external.host_staged_copy_bytes, 0);
        let final_data = c.download(&transferred).unwrap();
        assert_eq!(
            final_data,
            lhs[1..]
                .iter()
                .map(|x| (2. * x) * (2. * x))
                .collect::<Vec<_>>()
        );
        total += n - 1;
        // Original immutable source stays usable after external handoff.
        assert_eq!(a.download(&x).unwrap(), lhs);
        total += n;
        assert!(matches!(
            b.submit_external_resident(
                &a,
                &x,
                0..n,
                TransferBudget {
                    max_payload_bytes: 0
                }
            ),
            Err(Error::Limit { .. })
        ));
        assert!(matches!(
            a.submit_external_resident(&a, &x, 0..n, TransferBudget::UNLIMITED),
            Err(Error::TransferPathMismatch)
        ));
        assert!(matches!(
            b.submit_external_resident(&c, &x, 0..n, TransferBudget::UNLIMITED),
            Err(Error::ForeignBuffer)
        ));
    }
    // Bound outstanding results even after native completion. The final
    // request is refused before any traffic, all others drain on cancellation.
    let data = a.upload(&[1., 2., 3., 4.]).unwrap();
    let mut pending = Vec::new();
    for _ in 0..16 {
        pending.push(
            b.submit_external_resident(&a, &data, 0..4, TransferBudget::UNLIMITED)
                .unwrap(),
        );
    }
    assert!(matches!(
        b.submit_external_resident(&a, &data, 0..4, TransferBudget::UNLIMITED),
        Err(Error::Limit { .. })
    ));
    for p in &pending {
        p.cancel();
    }
    for p in pending {
        assert!(matches!(p.wait(), Err(Error::AsyncCancelled)));
    }
    let (out, _) = b
        .submit_external_resident(&a, &data, 0..4, TransferBudget::UNLIMITED)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(b.download(&out).unwrap(), [1., 2., 3., 4.]);
    println!("W21 resident native external chain: {total} exact scalars, 16 cancellation/ownership drains, no host payload staging, device {:?}",a.info().kind);
}

#[test]
#[ignore = "actual native external stream graph"]
fn native_stream_dag_cross_context_preflight_liveness_cancel() {
    use aixr_vulkan::{ExternalStreamLimits, ExternalStreamOp as Op, ResidentExternalStream};
    let a = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(a.info().kind, AdapterKind::SoftwareCpu);
    }
    let caps = a.native_memory_capabilities().unwrap();
    if !caps.opaque_fd_exportable || !caps.opaque_fd_importable {
        println!("NOT_RUN_UNSUPPORTED opaque FD external stream");
        return;
    }
    let b = VulkanBackend::new_by_uuid(a.info().uuid, AdapterPolicy::AnyVulkan).unwrap();
    let c = VulkanBackend::new_by_uuid(a.info().uuid, AdapterPolicy::AnyVulkan).unwrap();
    let sessions = [a.clone(), b.clone(), c.clone()];
    let mut exact = 0;
    let mut nodes = 0;
    for n in [7usize, 33, 129, 511] {
        let x = (0..n)
            .map(|i| ((i * 11 % 29) as f32 - 13.) / 4.)
            .collect::<Vec<_>>();
        let y = (0..n)
            .map(|i| ((i * 17 % 31) as f32 - 15.) / 4.)
            .collect::<Vec<_>>();
        let inputs = [(0, a.upload(&x).unwrap()), (0, a.upload(&y).unwrap())];
        let ops = [
            Op::Binary {
                lhs: 0,
                rhs: 1,
                operation: BinaryOp::Add,
            },
            Op::Copy {
                input: 2,
                destination: 1,
                range: 0..n,
            },
            Op::Binary {
                lhs: 3,
                rhs: 3,
                operation: BinaryOp::Mul,
            },
            Op::Copy {
                input: 4,
                destination: 2,
                range: 1..n,
            },
            Op::Binary {
                lhs: 5,
                rhs: 5,
                operation: BinaryOp::Add,
            },
            Op::Copy {
                input: 6,
                destination: 0,
                range: 0..n - 1,
            },
        ];
        let limits = ExternalStreamLimits {
            max_nodes: 6,
            max_live_bytes: (n * 4 * 4) as u64,
            max_transfer_bytes: (n * 4 * 3) as u64,
        };
        let before = [a.stats(), b.stats(), c.stats()];
        let plan =
            ResidentExternalStream::prepare(&sessions, &inputs, &ops, &[4, 7], limits).unwrap();
        assert_eq!([a.stats(), b.stats(), c.stats()], before);
        assert!(ResidentExternalStream::prepare(
            &sessions,
            &inputs,
            &ops,
            &[4, 7],
            ExternalStreamLimits {
                max_live_bytes: 1,
                ..limits
            }
        )
        .is_err());
        assert!(
            ResidentExternalStream::prepare(&sessions, &inputs, &ops, &[4, 4], limits).is_err()
        );
        let bad = [Op::Binary {
            lhs: 0,
            rhs: 5,
            operation: BinaryOp::Add,
        }];
        assert!(ResidentExternalStream::prepare(&sessions, &inputs, &bad, &[2], limits).is_err());
        assert_eq!([a.stats(), b.stats(), c.stats()], before);
        let (out, report) = plan.submit().unwrap().wait().unwrap();
        assert_eq!(report.executed_nodes, 6);
        nodes += 6;
        assert_eq!(report.actual_external_transfers.len(), 3);
        assert_eq!(report.host_staged_payload_bytes, 0);
        assert_eq!(
            report.plan.planned_peak_logical_bytes,
            report.observed_peak_logical_bytes
        );
        for (i, session) in sessions.iter().enumerate() {
            let after = session.stats();
            assert_eq!(after.download_bytes, before[i].download_bytes);
            assert_eq!(after.tensor_upload_bytes, before[i].tensor_upload_bytes);
        }
        let expected = x
            .iter()
            .zip(&y)
            .map(|(a, b)| (a + b) * (a + b))
            .collect::<Vec<_>>();
        assert_eq!(b.download(&out[0]).unwrap(), expected);
        assert_eq!(
            a.download(&out[1]).unwrap(),
            expected[1..].iter().map(|x| x + x).collect::<Vec<_>>()
        );
        exact += 2 * n - 1;
        let pending = ResidentExternalStream::prepare(&sessions, &inputs, &ops, &[7], limits)
            .unwrap()
            .submit()
            .unwrap();
        pending.cancel();
        assert!(matches!(pending.wait(), Err(Error::AsyncCancelled)));
    }
    println!("W21 graph native fenced external stream: {nodes} executed nodes and {exact} exact scalars, 4 cancellation drains, no host payload staging");
}
