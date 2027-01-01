//! Actual native Vulkan rank-group execution and explicit parity gates.
use aixr_vulkan::{
    AdapterKind, AdapterPolicy, Error, NativeCollectiveLimits, NativeCollectiveRoute,
    NativeRankGroup, VulkanBackend,
};
fn sessions() -> Vec<VulkanBackend> {
    let first = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(first.info().kind, AdapterKind::SoftwareCpu);
    }
    let second = VulkanBackend::new_by_uuid(first.info().uuid, AdapterPolicy::AnyVulkan).unwrap();
    let third = VulkanBackend::new_by_uuid(first.info().uuid, AdapterPolicy::AnyVulkan).unwrap();
    vec![first, second, third]
}
fn limits() -> NativeCollectiveLimits {
    NativeCollectiveLimits {
        max_ranks: 4,
        max_logical_live_bytes: 8 << 20,
        max_transfer_bytes: 8 << 20,
        max_compute_dispatches: 64,
    }
}
#[test]
#[ignore = "actual native Vulkan rank group"]
fn genuine_rank_collectives_same_adapter_external_and_explicit_host_staged() {
    let sessions = sessions();
    let mut exact = 0usize;
    let mut cases = 0;
    let mut transfer_bytes = 0u64;
    let mut dispatches = 0u64;
    for route in [
        NativeCollectiveRoute::ExternalCompatible,
        NativeCollectiveRoute::ExplicitHostStaged,
    ] {
        if route == NativeCollectiveRoute::ExternalCompatible {
            #[cfg(not(target_os = "linux"))]
            {
                println!("NOT_RUN_UNSUPPORTED external FD rank collective");
                continue;
            }
            #[cfg(target_os = "linux")]
            {
                let cap = sessions[0].native_memory_capabilities().unwrap();
                if !cap.opaque_fd_exportable || !cap.opaque_fd_importable {
                    println!("NOT_RUN_UNSUPPORTED external FD rank collective");
                    continue;
                }
            }
        }
        for rank_count in [2usize, 3] {
            let rank_sessions = &sessions[..rank_count];
            let group = NativeRankGroup::new(rank_sessions, route, limits()).unwrap();
            for len in [9usize, 35, 257, 1027] {
                let values = (0..rank_count)
                    .map(|r| {
                        (0..len)
                            .map(|i| ((r * 19 + i * 13) % 53) as f32 / 8. - 3.)
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                // Explicit shuffled rank arrivals.
                let mut inputs = (0..rank_count)
                    .map(|r| (r, rank_sessions[r].upload(&values[r]).unwrap()))
                    .collect::<Vec<_>>();
                inputs.reverse();
                let expected = (0..len)
                    .map(|i| values.iter().fold(0f64, |a, v| a + f64::from(v[i])) as f32)
                    .collect::<Vec<_>>();
                let before = rank_sessions.iter().map(|s| s.stats()).collect::<Vec<_>>();
                let root = (len + rank_count) % rank_count;
                let out = group.all_reduce_sum(&inputs, root, || false).unwrap();
                let report = out.report;
                assert_eq!(report.native_compute_dispatches, (rank_count - 1) as u64);
                assert_eq!(
                    report.intercontext_payload_bytes,
                    (2 * (rank_count - 1) * len * 4) as u64
                );
                assert_eq!(report.transfers.len(), 2 * (rank_count - 1));
                let after = rank_sessions.iter().map(|s| s.stats()).collect::<Vec<_>>();
                assert_eq!(
                    after
                        .iter()
                        .zip(&before)
                        .map(|(a, b)| a.dispatches - b.dispatches)
                        .sum::<u64>(),
                    report.native_compute_dispatches
                );
                assert_eq!(
                    after
                        .iter()
                        .zip(&before)
                        .map(|(a, b)| a.download_bytes - b.download_bytes)
                        .sum::<u64>(),
                    report.host_download_bytes
                );
                assert_eq!(
                    after
                        .iter()
                        .zip(&before)
                        .map(|(a, b)| a.tensor_upload_bytes - b.tensor_upload_bytes)
                        .sum::<u64>(),
                    report.host_upload_bytes
                );
                if route == NativeCollectiveRoute::ExternalCompatible {
                    assert_eq!(report.host_download_bytes + report.host_upload_bytes, 0);
                    assert_eq!(
                        report.native_intercontext_copy_bytes,
                        report.intercontext_payload_bytes
                    );
                } else {
                    assert_eq!(
                        report.host_download_bytes,
                        report.intercontext_payload_bytes
                    );
                    assert_eq!(report.host_upload_bytes, report.intercontext_payload_bytes);
                    assert_eq!(report.native_intercontext_copy_bytes, 0);
                }
                for (rank, buffer) in out.rank_outputs.iter().enumerate() {
                    assert_eq!(rank_sessions[rank].download(buffer).unwrap(), expected);
                    exact += len;
                }
                transfer_bytes += report.intercontext_payload_bytes;
                dispatches += report.native_compute_dispatches;
                cases += 1;
                let mut splits = vec![len / rank_count; rank_count];
                splits[rank_count - 1] += len % rank_count;
                let before = rank_sessions.iter().map(|s| s.stats()).collect::<Vec<_>>();
                let scatter = group
                    .reduce_scatter_sum(&inputs, &splits, || false)
                    .unwrap();
                assert_eq!(scatter.report.output_elements, splits);
                assert_eq!(
                    scatter.report.native_compute_dispatches,
                    (rank_count * (rank_count - 1)) as u64
                );
                assert_eq!(scatter.report.native_local_copy_bytes, (len * 4) as u64);
                assert_eq!(
                    scatter.report.intercontext_payload_bytes,
                    ((rank_count - 1) * len * 4) as u64
                );
                let after = rank_sessions.iter().map(|s| s.stats()).collect::<Vec<_>>();
                assert_eq!(
                    after
                        .iter()
                        .zip(&before)
                        .map(|(a, b)| a.dispatches - b.dispatches)
                        .sum::<u64>(),
                    scatter.report.native_compute_dispatches
                );
                assert_eq!(
                    after
                        .iter()
                        .zip(&before)
                        .map(|(a, b)| a.download_bytes - b.download_bytes)
                        .sum::<u64>(),
                    scatter.report.host_download_bytes
                );
                let mut start = 0;
                for (rank, (&chunk, buf)) in splits.iter().zip(&scatter.rank_outputs).enumerate() {
                    assert_eq!(
                        rank_sessions[rank].download(buf).unwrap(),
                        expected[start..start + chunk]
                    );
                    start += chunk;
                    exact += chunk;
                }
                transfer_bytes += scatter.report.intercontext_payload_bytes;
                dispatches += scatter.report.native_compute_dispatches;
                cases += 1;
                // Broadcast raw IEEE bit patterns (not arithmetic).
                let raw = (0..len)
                    .map(|i| f32::from_bits((i as u32).wrapping_mul(0x9e3779b9)))
                    .collect::<Vec<_>>();
                let resident = rank_sessions[root].upload(&raw).unwrap();
                let broad = group.broadcast(root, &resident, || false).unwrap();
                assert_eq!(broad.report.native_compute_dispatches, 0);
                assert_eq!(
                    broad.report.intercontext_payload_bytes,
                    ((rank_count - 1) * len * 4) as u64
                );
                for (rank, buf) in broad.rank_outputs.iter().enumerate() {
                    let got = rank_sessions[rank].download(buf).unwrap();
                    assert!(got
                        .iter()
                        .zip(&raw)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    exact += len;
                }
                transfer_bytes += broad.report.intercontext_payload_bytes;
                cases += 1;
                // Original native inputs remain immutable.
                for (rank, buf) in &inputs {
                    assert_eq!(rank_sessions[*rank].download(buf).unwrap(), values[*rank]);
                }
            }
        }
    }
    println!("W21 native rank groups: {cases} cases, {exact} exact scalar outputs, {dispatches} native add dispatches, {transfer_bytes} directed logical transfer bytes, actual adapter {:?}",sessions[0].info().kind);
}
#[test]
#[ignore = "actual native rank group validation"]
fn rank_order_cancellation_and_admission_no_traffic() {
    let s = sessions();
    let route = NativeCollectiveRoute::ExplicitHostStaged;
    let group = NativeRankGroup::new(&s, route, limits()).unwrap();
    let inputs = [
        (2, s[2].upload(&[1., 1.]).unwrap()),
        (0, s[0].upload(&[1e10, 1e10]).unwrap()),
        (1, s[1].upload(&[-1e10, -1e10]).unwrap()),
    ];
    for root in 0..3 {
        let r = group.all_reduce_sum(&inputs, root, || false).unwrap();
        for (rank, o) in r.rank_outputs.iter().enumerate() {
            assert_eq!(s[rank].download(o).unwrap(), [1., 1.]);
        }
    }
    let before = s.iter().map(|d| d.stats()).collect::<Vec<_>>();
    let duplicate = [
        (0, inputs[1].1.clone()),
        (0, inputs[1].1.clone()),
        (2, inputs[0].1.clone()),
    ];
    assert!(group.all_reduce_sum(&duplicate, 0, || false).is_err());
    assert!(group.all_reduce_sum(&inputs, 3, || false).is_err());
    assert!(group
        .reduce_scatter_sum(&inputs, &[1, 1, 1], || false)
        .is_err());
    assert!(group.broadcast(0, &inputs[0].1, || false).is_err());
    assert!(NativeRankGroup::new(&[s[0].clone(), s[0].clone()], route, limits()).is_err());
    let tiny = NativeRankGroup::new(
        &s,
        route,
        NativeCollectiveLimits {
            max_transfer_bytes: 1,
            ..limits()
        },
    )
    .unwrap();
    assert!(matches!(
        tiny.all_reduce_sum(&inputs, 0, || false),
        Err(Error::Limit { .. })
    ));
    let tiny = NativeRankGroup::new(
        &s,
        route,
        NativeCollectiveLimits {
            max_compute_dispatches: 1,
            ..limits()
        },
    )
    .unwrap();
    assert!(matches!(
        tiny.all_reduce_sum(&inputs, 0, || false),
        Err(Error::Limit { .. })
    ));
    assert!(matches!(
        group.all_reduce_sum(&inputs, 0, || true),
        Err(Error::AsyncCancelled)
    ));
    assert_eq!(s.iter().map(|d| d.stats()).collect::<Vec<_>>(), before);
    // Cancellation after one native transfer/compute phase, never return
    // partial rank outputs; every executed native fence is drained.
    let mut polls = 0;
    assert!(matches!(
        group.all_reduce_sum(&inputs, 0, || {
            polls += 1;
            polls >= 4
        }),
        Err(Error::AsyncCancelled)
    ));
    for (rank, buffer) in &inputs {
        let expected = match rank {
            0 => 1e10,
            1 => -1e10,
            _ => 1.,
        };
        assert_eq!(s[*rank].download(buffer).unwrap(), [expected, expected]);
    }
    let recovered = group.all_reduce_sum(&inputs, 0, || false).unwrap();
    assert_eq!(s[0].download(&recovered.rank_outputs[0]).unwrap(), [1., 1.]);
    println!("W21 native collective strict rank order independent of root, duplicate/shape/quota/pre-cancel no traffic, cancellation drain/recovery exact");
}
