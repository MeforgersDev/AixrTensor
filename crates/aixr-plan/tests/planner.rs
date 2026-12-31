use aixr_plan::memory::*;
use aixr_plan::oracle::{exhaustive, OracleLimits};
use aixr_plan::schedule::*;
use aixr_plan::topology::*;
use aixr_plan::{DeviceId, Error, TaskId, ValueId};
use std::collections::BTreeSet;

const HOST: DeviceId = DeviceId(0);
const A: DeviceId = DeviceId(1);
const B: DeviceId = DeviceId(2);
fn key(op: &str) -> KernelKey {
    KernelKey {
        op: op.into(),
        dtype: DType::F32,
        layout: Layout::Contiguous,
        input_shapes: vec![vec![16]],
        variant: "scalar".into(),
    }
}
fn kernel(ns: u64, scratch: u64) -> KernelProfile {
    KernelProfile {
        evidence: Evidence::Synthetic,
        warm_p50_ns: ns,
        warm_p95_ns: ns + 2,
        cold_p50_ns: ns + 5,
        cold_p95_ns: ns + 7,
        scratch_bytes: scratch,
        conversion_ns: 0,
    }
}
fn device(
    id: DeviceId,
    host: bool,
    budget: u64,
    staging: u64,
    kernels: Vec<(KernelKey, KernelProfile)>,
) -> DeviceProfile {
    DeviceProfile {
        id,
        backend: if host { Backend::Cpu } else { Backend::Vulkan },
        fingerprint: format!("fixture-{}", id.0),
        memory_budget: budget,
        staging_budget: staging,
        allocation_alignment: 1,
        queue_busy_until_ns: 0,
        host,
        kernels: kernels.into_iter().collect(),
    }
}
fn link(from: DeviceId, to: DeviceId, kind: LinkKind, latency_ns: u64, bw: u64) -> LinkProfile {
    LinkProfile {
        from,
        to,
        kind,
        evidence: Evidence::Synthetic,
        buckets: vec![TransferBucket {
            max_bytes: u64::MAX,
            latency_ns,
            bandwidth_bytes_per_s: bw,
        }],
    }
}
fn topology(budget: u64) -> Topology {
    let mut t = Topology::new();
    t.add_device(device(
        HOST,
        true,
        4096,
        1024,
        vec![(key("op"), kernel(50, 4))],
    ))
    .unwrap();
    t.add_device(device(
        A,
        false,
        budget,
        0,
        vec![(key("op"), kernel(10, 4))],
    ))
    .unwrap();
    t.add_device(device(B, false, budget, 0, vec![(key("op"), kernel(2, 4))]))
        .unwrap();
    for (x, y) in [(HOST, A), (A, HOST), (HOST, B), (B, HOST)] {
        t.add_link(link(x, y, LinkKind::HostCopy, 5, 1_000_000_000))
            .unwrap();
    }
    t.add_link(link(A, B, LinkKind::PeerUnverified, 1, 1_000_000_000_000))
        .unwrap();
    t
}
fn task(id: u32, inputs: Vec<u32>, out: u32, bytes: u64, allowed: &[DeviceId]) -> Task {
    Task {
        id: TaskId(id),
        kernel: key("op"),
        inputs: inputs.into_iter().map(ValueId).collect(),
        output: ValueId(out),
        output_bytes: bytes,
        permitted_devices: allowed.iter().copied().collect(),
    }
}
fn initial() -> Input {
    Input {
        id: ValueId(0),
        bytes: 64,
        device: A,
    }
}
#[test]
fn admission_alignment_reservation_cancel_and_event_retiring() {
    let mut l = MemoryLedger::new(A, 128, 32);
    let a = l.reserve(MemoryClass::Resident, 49, 16).unwrap();
    assert_eq!(l.usage().reserved, 64);
    assert_eq!(l.available(), 64);
    assert!(matches!(
        l.reserve(MemoryClass::Scratch, 65, 1),
        Err(Error::OutOfBudget { .. })
    ));
    l.activate(a).unwrap();
    l.depend_on(a, EventId(1)).unwrap();
    l.depend_on(a, EventId(2)).unwrap();
    l.retire(a).unwrap();
    assert_eq!(l.usage().retiring, 64);
    assert_eq!(l.available(), 64);
    l.complete(EventId(1));
    assert!(l.lease(a).is_some());
    l.complete(EventId(2));
    assert_eq!(l.available(), 128);
    assert!(l.lease(a).is_none());
    let b = l.reserve(MemoryClass::Staging, 25, 8).unwrap();
    assert!(l.reserve(MemoryClass::Staging, 1, 1).is_err());
    l.cancel(b).unwrap();
    assert_eq!(l.available(), 128);
}
#[test]
fn cache_purge_never_reclaims_busy_or_authoritative() {
    let mut l = MemoryLedger::new(A, 128, 32);
    let a = l.reserve(MemoryClass::Resident, 24, 1).unwrap();
    l.activate(a).unwrap();
    let b = l.reserve(MemoryClass::Cached, 16, 1).unwrap();
    l.activate(b).unwrap();
    let c = l.reserve(MemoryClass::Cached, 8, 1).unwrap();
    l.activate(c).unwrap();
    l.depend_on(c, EventId(4)).unwrap();
    assert_eq!(l.purge_idle_cache(), 16);
    assert!(l.lease(a).is_some());
    assert!(l.lease(c).is_some());
    l.complete(EventId(4));
    assert_eq!(l.purge_idle_cache(), 8);
    assert_eq!(l.usage().total, 24);
}
#[test]
fn overflow_alignment_and_effective_budget() {
    assert_eq!(aligned_bytes(u64::MAX, 2), Err(Error::Overflow));
    assert_eq!(
        aligned_bytes(0, 0),
        Err(Error::Invalid(
            "alignment must be a nonzero power of two".into()
        ))
    );
    assert_eq!(effective_budget(100, Some(70), 10).unwrap(), 60);
    assert!(effective_budget(100, Some(70), 71).is_err());
    assert!(interval_peak(&[
        Interval {
            start: 0,
            end: None,
            bytes: u64::MAX,
            class: MemoryClass::Resident
        },
        Interval {
            start: 0,
            end: None,
            bytes: 1,
            class: MemoryClass::Scratch
        }
    ])
    .is_err());
}
#[test]
fn interval_half_open_and_pending_retention() {
    let i = |start, end, bytes, class| Interval {
        start,
        end,
        bytes,
        class,
    };
    let intervals = [
        i(0, Some(5), 64, MemoryClass::Resident),
        i(5, None, 80, MemoryClass::Resident),
        i(3, Some(8), 12, MemoryClass::Staging),
        i(0, Some(0), u64::MAX, MemoryClass::Scratch),
    ];
    assert_eq!(
        interval_peak(&intervals).unwrap(),
        IntervalPeak {
            total: 92,
            staging: 12
        }
    );
}
#[test]
fn directional_route_uses_host_and_counts_both_hops() {
    let t = topology(512);
    let r = t
        .fastest_route(A, B, 64, ProfilePolicy::AllowSynthetic)
        .unwrap();
    assert_eq!(r.staging, Some(HOST));
    assert_eq!(r.hops.len(), 2);
    assert_eq!(r.total_predicted_ns, 138);
    assert_eq!(r.traffic_bytes().unwrap(), 128);
    // An unverified peer declaration does not override host staging.
    assert_eq!(
        t.fastest_route(B, A, 64, ProfilePolicy::AllowSynthetic)
            .unwrap()
            .total_predicted_ns,
        138
    );
    assert!(t
        .fastest_route(A, B, 2048, ProfilePolicy::AllowSynthetic)
        .is_err());
    assert!(t
        .fastest_route(
            A,
            B,
            64,
            ProfilePolicy::MeasurementRequired {
                now_unix_s: 10,
                max_age_s: 10
            }
        )
        .is_err());
}
#[test]
fn directed_profiles_and_provenance() {
    let mut t = Topology::new();
    t.add_device(device(A, false, 1000, 0, vec![])).unwrap();
    t.add_device(device(B, false, 1000, 0, vec![])).unwrap();
    let mut p = link(A, B, LinkKind::PeerVerified, 3, 2_000_000_000);
    assert!(t.add_link(p.clone()).is_err());
    let fp = t.link_fingerprint(A, B).unwrap();
    p.evidence = Evidence::Measured {
        captured_unix_s: 100,
        samples: 30,
        fingerprint: fp,
    };
    p.buckets[0].max_bytes = 100;
    t.add_link(p).unwrap();
    let fresh = ProfilePolicy::MeasurementRequired {
        now_unix_s: 105,
        max_age_s: 10,
    };
    assert_eq!(
        t.fastest_route(A, B, 5, fresh).unwrap().total_predicted_ns,
        6
    );
    assert!(t.fastest_route(B, A, 5, fresh).is_err());
    assert!(t.fastest_route(A, B, 101, fresh).is_err());
    assert!(t
        .fastest_route(
            A,
            B,
            5,
            ProfilePolicy::MeasurementRequired {
                now_unix_s: 111,
                max_age_s: 10
            }
        )
        .is_err());
}
#[test]
fn placement_prefers_data_locality_over_faster_kernel() {
    let t = topology(512);
    let g = Graph {
        inputs: vec![initial()],
        tasks: vec![task(0, vec![0], 1, 64, &[])],
        retain: BTreeSet::from([ValueId(1)]),
    };
    let p = schedule(&g, &t, PlanOptions::default()).unwrap();
    assert_eq!(p.steps[0].device, A);
    assert_eq!(p.objective(), (10, 0));
    assert_eq!(p.peak_memory[&A].total, 132);
    assert_eq!(p.estimate_kind, EstimateKind::SyntheticPermitted);
    assert!(p.steps[0].alternatives.iter().any(|d| d.device == B
        && matches!(&d.outcome,AlternativeOutcome::Eligible(x) if x.finish_ns==140)));
    let o = exhaustive(&g, &t, PlanOptions::default(), OracleLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(o.objective(), p.objective());
}
#[test]
fn forced_remote_placement_reports_route_and_staging() {
    let t = topology(512);
    let g = Graph {
        inputs: vec![initial()],
        tasks: vec![task(0, vec![0], 1, 64, &[B])],
        retain: BTreeSet::from([ValueId(1)]),
    };
    let p = schedule(&g, &t, PlanOptions::default()).unwrap();
    assert_eq!(p.objective(), (140, 128));
    assert_eq!(p.peak_memory[&HOST].staging, 64);
    assert_eq!(p.steps[0].transfers[0].route.staging, Some(HOST));
    assert_eq!(p.retained_values[&ValueId(1)], B);
}
#[test]
fn memory_budget_liveness_and_duplicate_input_are_deduplicated() {
    let t = topology(132);
    let g = Graph {
        inputs: vec![initial()],
        tasks: vec![
            task(0, vec![0, 0], 1, 64, &[A]),
            task(1, vec![1], 2, 64, &[A]),
        ],
        retain: BTreeSet::from([ValueId(2)]),
    };
    let p = schedule(&g, &t, PlanOptions::default()).unwrap();
    assert_eq!(p.peak_memory[&A].total, 132);
    assert_eq!(p.objective(), (20, 0));
    let mut retained = g.clone();
    retained.retain.insert(ValueId(0));
    assert!(schedule(&retained, &t, PlanOptions::default()).is_err());
    assert!(exhaustive(
        &retained,
        &t,
        PlanOptions::default(),
        OracleLimits::default()
    )
    .unwrap()
    .is_none());
    let low = topology(131);
    let err = schedule(&g, &low, PlanOptions::default()).unwrap_err();
    assert!(matches!(err, PlanFailure::NoFeasibleReadyTask { .. }));
}
#[test]
fn independent_tasks_parallel_and_dependency_checked() {
    let t = topology(300);
    let g = Graph {
        inputs: vec![
            initial(),
            Input {
                id: ValueId(9),
                bytes: 32,
                device: B,
            },
        ],
        tasks: vec![
            task(2, vec![0], 1, 64, &[A]),
            task(0, vec![9], 10, 32, &[B]),
            task(1, vec![1], 2, 64, &[A]),
        ],
        retain: BTreeSet::from([ValueId(2), ValueId(10)]),
    };
    let p = schedule(&g, &t, PlanOptions::default()).unwrap();
    assert_eq!(
        p.steps
            .iter()
            .find(|s| s.task == TaskId(0))
            .unwrap()
            .estimate
            .kernel_start_ns,
        0
    );
    assert_eq!(
        p.steps
            .iter()
            .find(|s| s.task == TaskId(2))
            .unwrap()
            .estimate
            .kernel_start_ns,
        0
    );
    assert_eq!(
        p.steps
            .iter()
            .find(|s| s.task == TaskId(1))
            .unwrap()
            .estimate
            .kernel_start_ns,
        10
    );
    assert_eq!(p.makespan_ns, 20);
    let o = exhaustive(&g, &t, PlanOptions::default(), OracleLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(o.objective(), p.objective());
}
#[test]
fn malformed_graph_rejected() {
    let t = topology(100);
    let cycle = Graph {
        inputs: vec![],
        tasks: vec![task(0, vec![2], 1, 8, &[]), task(1, vec![1], 2, 8, &[])],
        retain: BTreeSet::new(),
    };
    assert!(matches!(cycle.validate(&t), Err(Error::Invalid(_))));
    let unknown = Graph {
        inputs: vec![],
        tasks: vec![task(0, vec![2], 1, 8, &[])],
        retain: BTreeSet::new(),
    };
    assert!(unknown.validate(&t).is_err());
    let dup = Graph {
        inputs: vec![initial()],
        tasks: vec![task(0, vec![0], 0, 8, &[])],
        retain: BTreeSet::new(),
    };
    assert!(dup.validate(&t).is_err());
}
#[test]
fn exact_kernel_profile_required_and_explain_errors() {
    let t = topology(300);
    let mut x = task(0, vec![0], 1, 32, &[]);
    x.kernel.dtype = DType::F64;
    let g = Graph {
        inputs: vec![initial()],
        tasks: vec![x],
        retain: BTreeSet::new(),
    };
    let err = schedule(&g, &t, PlanOptions::default()).unwrap_err();
    let PlanFailure::NoFeasibleReadyTask { alternatives, .. } = err else {
        panic!("expected unsupported alternatives")
    };
    assert_eq!(alternatives[&TaskId(0)].len(), 3);
    assert!(alternatives[&TaskId(0)].iter().all(|a| matches!(
        a.outcome,
        AlternativeOutcome::Rejected(Error::Unsupported(_))
    )));
}
#[test]
fn exhaustive_oracle_dominates_greedy_on_small_graph_family() {
    let t = topology(512);
    for n in [16, 32, 64, 128] {
        let g = Graph {
            inputs: vec![Input {
                id: ValueId(0),
                bytes: n,
                device: A,
            }],
            tasks: vec![
                task(1, vec![0], 1, n, &[]),
                task(2, vec![0], 2, n, &[]),
                task(3, vec![1, 2], 3, n, &[]),
            ],
            retain: BTreeSet::from([ValueId(3)]),
        };
        let greedy = schedule(&g, &t, PlanOptions::default()).unwrap();
        let oracle = exhaustive(&g, &t, PlanOptions::default(), OracleLimits::default())
            .unwrap()
            .unwrap();
        assert!(oracle.objective() <= greedy.objective(), "n={n}");
        assert!(oracle.explored_states > 1);
        assert_eq!(greedy, schedule(&g, &t, PlanOptions::default()).unwrap());
    }
}
#[test]
fn oracle_reports_search_bounds_and_no_false_optimum() {
    let t = topology(512);
    let g = Graph {
        inputs: vec![initial()],
        tasks: vec![task(1, vec![0], 1, 16, &[])],
        retain: BTreeSet::new(),
    };
    assert!(exhaustive(
        &g,
        &t,
        PlanOptions::default(),
        OracleLimits {
            max_tasks: 0,
            max_states: 100
        }
    )
    .is_err());
    assert!(exhaustive(
        &g,
        &t,
        PlanOptions::default(),
        OracleLimits {
            max_tasks: 4,
            max_states: 1
        }
    )
    .is_err());
}
#[test]
fn stress_lease_lifecycle_and_quota() {
    let mut l = MemoryLedger::new(A, 1024, 128);
    for cycle in 0..1000 {
        let a = l.reserve(MemoryClass::Resident, 130, 16).unwrap();
        let b = l.reserve(MemoryClass::Staging, 64, 16).unwrap();
        l.activate(a).unwrap();
        l.activate(b).unwrap();
        l.depend_on(a, EventId(cycle)).unwrap();
        l.retire(a).unwrap();
        l.retire(b).unwrap();
        assert_eq!(l.usage().total, 144);
        l.complete(EventId(cycle));
        assert_eq!(l.usage().total, 0);
    }
    assert_eq!(l.usage().peak, 208);
}
#[test]
fn range_arena_alignment_fragmentation_coalescing() {
    let mut a = RangeArena::new(64);
    let (a1, b1) = a.allocate(8, 1).unwrap().unwrap();
    let (a2, b2) = a.allocate(16, 16).unwrap().unwrap();
    let (a3, b3) = a.allocate(24, 8).unwrap().unwrap();
    assert_eq!((b1.offset, b2.offset, b3.offset), (0, 16, 32));
    assert_eq!(a.stats().free_bytes, 16);
    assert_eq!(a.stats().max_free_span, 8);
    assert!(a.allocate(12, 1).unwrap().is_none());
    a.release(a1).unwrap();
    a.release(a2).unwrap();
    assert_eq!(a.stats().max_free_span, 32);
    assert!(a.allocate(32, 16).unwrap().is_some());
    a.release(a3).unwrap();
    assert_eq!(a.stats().max_free_span, 32);
}
#[test]
fn pool_alias_lifetime_not_double_charged_and_no_early_reuse() {
    let mut p = BudgetPool::new(A, 64, 16);
    let a = p.reserve(MemoryClass::Resident, 32, 8).unwrap();
    p.activate(a.lease).unwrap();
    let alias = p.add_alias(a.lease).unwrap();
    assert_eq!(alias, a);
    assert_eq!(p.usage().total, 32);
    assert_eq!(p.arena_stats().allocated_bytes, 32);
    p.depend_on(a.lease, EventId(8)).unwrap();
    p.release_ref(a.lease).unwrap();
    assert_eq!(p.usage().resident, 32);
    p.release_ref(alias.lease).unwrap();
    assert_eq!(p.usage().retiring, 32);
    let b = p.reserve(MemoryClass::Resident, 32, 8).unwrap();
    assert_eq!(b.span.offset, 32);
    assert!(p.reserve(MemoryClass::Scratch, 1, 1).is_err());
    p.complete(EventId(8)).unwrap();
    let c = p.reserve(MemoryClass::Scratch, 32, 8).unwrap();
    assert_eq!(c.span.offset, 0);
    p.cancel(b.lease).unwrap();
    p.cancel(c.lease).unwrap();
    assert_eq!(p.usage().total, 0);
    assert_eq!(p.arena_stats().max_free_span, 64);
}
#[test]
fn failed_fragmentation_reservation_rolls_back() {
    let mut p = BudgetPool::new(A, 64, 16);
    let a = p.reserve(MemoryClass::Resident, 16, 1).unwrap();
    p.activate(a.lease).unwrap();
    let b = p.reserve(MemoryClass::Resident, 16, 1).unwrap();
    p.activate(b.lease).unwrap();
    let c = p.reserve(MemoryClass::Resident, 16, 1).unwrap();
    p.activate(c.lease).unwrap();
    p.release_ref(b.lease).unwrap();
    assert_eq!(p.usage().total, 32);
    assert!(matches!(
        p.reserve(MemoryClass::Scratch, 24, 1),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(p.usage().total, 32);
    assert_eq!(p.usage().reserved, 0);
    p.release_ref(a.lease).unwrap();
    p.release_ref(c.lease).unwrap();
    assert_eq!(p.arena_stats().max_free_span, 64);
}
#[test]
fn versioned_replicas_commit_only_success_and_current_generation() {
    use aixr_plan::replicas::*;
    let mut r = ReplicaRegistry::default();
    let storage = StorageId(0);
    let a = Allocation {
        device: A,
        lease: LeaseId(0),
    };
    let b = Allocation {
        device: B,
        lease: LeaseId(0),
    };
    let h = Allocation {
        device: HOST,
        lease: LeaseId(0),
    };
    r.register(storage, a).unwrap();
    assert_eq!(r.authoritative(storage).unwrap(), a);
    let c = r.begin_copy(storage, a, b).unwrap();
    assert!(r.replica(storage, B).unwrap().is_none());
    assert_eq!(r.complete_copy(c.id, false).unwrap(), Completion::Failed);
    assert_eq!(r.authoritative(storage).unwrap(), a);
    let c = r.begin_copy(storage, a, b).unwrap();
    assert_eq!(r.complete_copy(c.id, true).unwrap(), Completion::Committed);
    let pending = r.begin_copy(storage, b, h).unwrap();
    assert_eq!(r.commit_write(storage, a).unwrap(), vec![b]);
    assert_eq!(r.version(storage).unwrap(), 1);
    assert_eq!(
        r.complete_copy(pending.id, true).unwrap(),
        Completion::Stale
    );
    assert!(r.replica(storage, HOST).unwrap().is_none());
    assert!(r.replica(storage, B).unwrap().is_none());
    assert!(r.evict_replica(storage, a).is_err());
    let c = r.begin_copy(storage, a, b).unwrap();
    r.complete_copy(c.id, true).unwrap();
    r.promote(storage, b).unwrap();
    r.evict_replica(storage, a).unwrap();
    assert_eq!(r.authoritative(storage).unwrap(), b);
}
#[test]
fn compare_baselines_and_replay_trace() {
    let t = topology(512);
    let g = Graph {
        inputs: vec![initial()],
        tasks: vec![task(0, vec![0], 1, 64, &[])],
        retain: BTreeSet::from([ValueId(1)]),
    };
    let greedy = schedule(&g, &t, PlanOptions::default()).unwrap();
    let compute =
        schedule_with_policy(&g, &t, PlanOptions::default(), PlacementPolicy::ComputeOnly).unwrap();
    let round =
        schedule_with_policy(&g, &t, PlanOptions::default(), PlacementPolicy::RoundRobin).unwrap();
    let fixed =
        schedule_with_policy(&g, &t, PlanOptions::default(), PlacementPolicy::Fixed(A)).unwrap();
    assert_eq!(greedy.objective(), (10, 0));
    assert_eq!(compute.objective(), (140, 128));
    assert_eq!(round.steps[0].device, HOST);
    assert_eq!(fixed.objective(), greedy.objective());
    replay(&g, &t, PlanOptions::default(), &compute).unwrap();
    let mut changed = compute;
    changed.transfer_bytes = 0;
    assert!(replay(&g, &t, PlanOptions::default(), &changed).is_err());
}
