//! Actual signed Vulkan command DAGs with native integer exactness.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, AsyncLimits, Error,
    MemoryBudget, SignedFenceStatus as S, SignedFenceValues as V, StagingPoolConfig,
    SuballocationConfig, TypedArithmetic as A, TypedOverflow as P, TypedReduction as R,
    TypedUnary as U, VulkanBackend,
};
use std::time::Duration;

fn gpu(shared: bool) -> VulkanBackend {
    let info = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|i| i.kind == AdapterKind::SoftwareCpu)
        .expect("actual software ICD required");
    assert!(info.shader_int64);
    if shared {
        VulkanBackend::open_with_suballocation(
            AdapterSelector::ExpectedUuid {
                index: info.index,
                uuid: info.uuid,
            },
            AdapterPolicy::AnyVulkan,
            MemoryBudget::UNLIMITED,
            StagingPoolConfig::DISABLED,
            SuballocationConfig {
                block_bytes: 4096,
                max_blocks: 64,
                max_idle_blocks: 4,
                max_live_slices: 512,
            },
        )
        .unwrap()
    } else {
        VulkanBackend::new_expected_uuid(info.index, info.uuid, AdapterPolicy::AnyVulkan).unwrap()
    }
}
fn purge(g: &VulkanBackend) {
    g.purge_staging_pool();
    g.purge_device_pool();
    g.purge_suballocation();
    assert_eq!(g.memory_usage().total.live_allocations, 0);
    assert_eq!(g.memory_usage().total.pending_allocations, 0);
}
fn wait(q: &mut aixr_vulkan::SignedFenceExecution) -> S {
    let start = std::time::Instant::now();
    loop {
        let s = q.wait(Duration::from_millis(20));
        if s.is_terminal() {
            return s;
        }
        assert!(start.elapsed() < Duration::from_secs(30));
    }
}
fn narrow(x: i128, wide: bool, policy: P) -> i128 {
    let (lo, hi) = if wide {
        (i64::MIN as i128, i64::MAX as i128)
    } else {
        (i32::MIN as i128, i32::MAX as i128)
    };
    match policy {
        P::Checked => {
            assert!((lo..=hi).contains(&x));
            x
        }
        P::Saturating => x.clamp(lo, hi),
        P::Wrapping => (x - lo).rem_euclid(hi - lo + 1) + lo,
    }
}
fn vals(wide: bool, v: &[i128]) -> V {
    if wide {
        V::I64(v.iter().map(|&x| x as i64).collect())
    } else {
        V::I32(v.iter().map(|&x| x as i32).collect())
    }
}
#[test]
#[ignore = "requires actual software Vulkan native signed shaders"]
fn signed_native_fork_join_exact_all_three_policies_and_both_widths() {
    let mut exact = 0;
    for shared in [false, true] {
        let g = gpu(shared);
        for wide in [false, true] {
            for policy in [P::Checked, P::Saturating, P::Wrapping] {
                let mut q = g.signed_fence_execution(AsyncLimits::default()).unwrap();
                // Checked uses bounded inputs; wrap/sat exercise actual extrema.
                let hi = if wide {
                    i64::MAX as i128
                } else {
                    i32::MAX as i128
                };
                let lo = if wide {
                    i64::MIN as i128
                } else {
                    i32::MIN as i128
                };
                let base = if wide {
                    (1i128 << 53) + 1
                } else {
                    (1i128 << 24) + 1
                };
                let x: Vec<_> = (0..19)
                    .map(|i| {
                        if policy == P::Checked {
                            if i % 2 == 0 {
                                base + i as i128
                            } else {
                                -base + i as i128
                            }
                        } else {
                            match i % 4 {
                                0 => hi,
                                1 => lo,
                                2 => base,
                                _ => -base,
                            }
                        }
                    })
                    .collect();
                let y: Vec<_> = [-3i128, -2, -1, 0, 1, 2, 3].into();
                let a = q.upload(&vals(wide, &x), &[19, 1]).unwrap();
                let b = q.upload(&vals(wide, &y), &[1, 7]).unwrap();
                let sum = q.binary(A::Add, policy, a, b).unwrap();
                let neg = q.unary(U::Neg, policy, sum).unwrap();
                let copy = q.reshape(sum, &[19, 7]).unwrap();
                let difference = q.binary(A::Sub, policy, copy, neg).unwrap();
                let d = q.download(difference).unwrap();
                let d2 = q.download(sum).unwrap();
                let submitted = q.stats();
                assert_eq!(submitted.native_submissions, 7);
                assert_eq!(submitted.native_dispatches_submitted, 3);
                assert_eq!((submitted.fence_waits, submitted.fence_polls), (0, 0));
                assert_eq!(submitted.unobserved_submissions, 7);
                assert!(matches!(q.result(d), Err(Error::AsyncPending)));
                let trace = q.events();
                assert_eq!(trace[3].dependencies, vec![sum]);
                let mut sums = vec![];
                let mut diff = vec![];
                for &a in &x {
                    for &b in &y {
                        let s = narrow(a + b, wide, policy);
                        let n = narrow(-s, wide, policy);
                        sums.push(s);
                        diff.push(narrow(s - n, wide, policy));
                    }
                }
                assert_eq!(wait(&mut q), S::Ready);
                assert_eq!(q.result(d).unwrap(), &vals(wide, &diff));
                assert_eq!(q.result(d2).unwrap(), &vals(wide, &sums));
                assert_eq!(q.stats().released_events, 6);
                assert_eq!(q.stats().live_events, 2);
                assert_eq!(q.stats().native_fences_completed, 7);
                assert_eq!(q.stats().unobserved_submissions, 0);
                assert!(q.binary(A::Add, policy, a, a).is_err());
                exact += sums.len() + diff.len();
                drop(q);
                purge(&g);
            }
        }
    }
    eprintln!("signed native exact fork/join outputs={exact}");
}
#[test]
#[ignore = "requires actual software Vulkan native signed shaders"]
fn checked_hidden_error_discards_descendants_and_independent_results() {
    let g = gpu(true);
    for bad_divisor in [false, true] {
        let mut q = g.signed_fence_execution(AsyncLimits::default()).unwrap();
        let a = q
            .upload(&V::I64(vec![i64::MAX, 9007199254740993]), &[2])
            .unwrap();
        let b = q
            .upload(&V::I64(vec![if bad_divisor { 0 } else { 1 }]), &[])
            .unwrap();
        let bad = q
            .binary(if bad_divisor { A::Div } else { A::Add }, P::Checked, a, b)
            .unwrap();
        let descendant = q.binary(A::Mul, P::Wrapping, bad, b).unwrap();
        let independently_valid = q.unary(U::Abs, P::Wrapping, a).unwrap();
        let dw = q.download(descendant).unwrap();
        let iw = q.download(independently_valid).unwrap();
        assert!(q.stats().native_submissions >= 7);
        assert_eq!(q.stats().fence_waits, 0);
        assert_eq!(wait(&mut q), S::Failed);
        for event in [dw, iw] {
            assert!(matches!(
                q.result(event),
                Err(Error::TypedIntegerOverflow | Error::TypedZeroDivisor)
            ));
        }
        assert_eq!(q.stats().unobserved_submissions, 0);
        assert_eq!(q.stats().retained_readback_bytes, 0);
        drop(q);
        purge(&g);
    }
    // An early cancellation still drains already issued commands and releases
    // shared allocation backing. Foreign events cannot enter a native DAG.
    let mut a = g.signed_fence_execution(AsyncLimits::default()).unwrap();
    let mut b = g.signed_fence_execution(AsyncLimits::default()).unwrap();
    let z = a.upload(&V::I32(vec![1, 2, 3]), &[3]).unwrap();
    assert!(matches!(b.download(z), Err(Error::ForeignEvent)));
    let d = a.download(z).unwrap();
    g.purge_suballocation();
    assert!(g.memory_usage().total.live_allocations > 0);
    a.cancel();
    assert_eq!(wait(&mut a), S::Cancelled);
    assert!(matches!(a.result(d), Err(Error::AsyncCancelled)));
    drop(a);
    drop(b);
    purge(&g);
}
#[test]
#[ignore = "requires actual software Vulkan native signed shaders"]
fn native_signed_tiled_matrix_and_axis_reduction_and_empty_identities() {
    let g = gpu(false);
    let mut total = 0;
    for wide in [false, true] {
        let mut q = g.signed_fence_execution(AsyncLimits::default()).unwrap();
        let (m, k, n) = (11, 13, 9);
        let a: Vec<_> = (0..m * k).map(|i| i as i128 % 19 - 9).collect();
        let b: Vec<_> = (0..k * n).map(|i| i as i128 % 11 - 5).collect();
        let x = q.upload(&vals(wide, &a), &[m, k]).unwrap();
        let y = q.upload(&vals(wide, &b), &[k, n]).unwrap();
        let mm = q.matmul(x, y, P::Checked).unwrap();
        let rows = q.reduce(mm, &[1], false, R::Sum, P::Checked).unwrap();
        let cols = q.reduce(mm, &[0], true, R::Max, P::Wrapping).unwrap();
        let d = q.download(mm).unwrap();
        let rd = q.download(rows).unwrap();
        let cd = q.download(cols).unwrap();
        let empty = q.upload(&vals(wide, &[]), &[2, 0, 3]).unwrap();
        let z = q
            .reduce(empty, &[1], false, R::Product, P::Checked)
            .unwrap();
        let zd = q.download(z).unwrap();
        let oracle: Vec<_> = (0..m * n)
            .map(|idx| {
                (0..k)
                    .map(|j| a[idx / n * k + j] * b[j * n + idx % n])
                    .sum::<i128>()
            })
            .collect();
        let row: Vec<_> = (0..m)
            .map(|i| oracle[i * n..(i + 1) * n].iter().sum())
            .collect();
        let col: Vec<_> = (0..n)
            .map(|j| (0..m).map(|i| oracle[i * n + j]).max().unwrap())
            .collect();
        assert_eq!(q.stats().fence_waits, 0);
        assert_eq!(wait(&mut q), S::Ready);
        assert_eq!(q.result(d).unwrap(), &vals(wide, &oracle));
        assert_eq!(q.result(rd).unwrap(), &vals(wide, &row));
        assert_eq!(q.result(cd).unwrap(), &vals(wide, &col));
        assert_eq!(q.result(zd).unwrap(), &vals(wide, &[1; 6]));
        total += oracle.len() + row.len() + col.len() + 6;
        drop(q);
        purge(&g);
    }
    eprintln!("native signed matmul+reduction exact values={total}");
}

#[test]
#[ignore = "requires actual software Vulkan native signed shaders"]
fn open_window_observation_retire_preserves_inflight_leases_and_readback_seal() {
    let gpu = gpu(true);
    let limits = AsyncLimits {
        max_events: 16,
        max_pending_submissions: 2,
        max_retained_readback_bytes: 1024,
    };
    let mut q = gpu.signed_fence_execution(limits).unwrap();
    let a = q.upload(&V::I32(vec![7, -2, 11]), &[3]).unwrap();
    assert!(matches!(q.retire_value(a), Err(Error::AsyncPending)));
    let b = q.unary(U::Neg, P::Checked, a).unwrap();
    assert!(
        q.unary(U::Neg, P::Checked, b).is_err(),
        "native pending cap required"
    );
    while q.stats().unobserved_submissions > 0 {
        q.observe_for_issue(Duration::from_millis(20)).unwrap();
    }
    q.retire_value(a).unwrap();
    assert!(q.retire_value(a).is_err());
    assert!(q.unary(U::Neg, P::Checked, a).is_err());
    let c = q.unary(U::Abs, P::Checked, b).unwrap();
    // Even though b's own fence has completed, a later submitted consumer
    // still pins the actual native backing after logical retirement.
    q.retire_value(b).unwrap();
    let out = q.download(c).unwrap();
    assert!(
        q.result(out).is_err(),
        "open transaction publishes no ready output"
    );
    while q.stats().unobserved_submissions > 0 {
        q.observe_for_issue(Duration::from_millis(20)).unwrap();
    }
    assert!(
        q.result(out).is_err(),
        "observed readback still private until seal"
    );
    let mut foreign = gpu.signed_fence_execution(limits).unwrap();
    assert!(matches!(foreign.retire_value(c), Err(Error::ForeignEvent)));
    q.retire_value(c).unwrap();
    assert_eq!(q.events().len(), 4);
    assert_eq!(q.stats().released_events, 3);
    assert_eq!(wait(&mut q), S::Ready);
    assert_eq!(q.result(out).unwrap(), &V::I32(vec![7, 2, 11]));
    drop(foreign);
    drop(q);
    purge(&gpu);
}
