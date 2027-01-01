#![cfg(feature = "vulkan")]
//! Independent signed arithmetic and real native fence/physical allocation
//! qualification. The software adapter must be explicitly selected.
use aixr_typed_graph::{
    execute_vulkan_fence, execute_vulkan_fence_windowed, validate, validate_vulkan_fence_windowed,
    CancellationToken, DType, Data, Graph, Input, IntegerBinary, IntegerUnary, Limits, Literal,
    Node, Op, Overflow, TensorSet,
};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, AsyncLimits, MemoryBudget,
    StagingPoolConfig, SuballocationConfig, VulkanBackend,
};
use std::time::{Duration, Instant};

fn gpu(cap: u64) -> VulkanBackend {
    let info = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .expect("actual software Vulkan required");
    VulkanBackend::open_with_suballocation(
        AdapterSelector::ExpectedUuid {
            index: info.index,
            uuid: info.uuid,
        },
        AdapterPolicy::AnyVulkan,
        MemoryBudget {
            max_device_bytes: cap,
            max_staging_bytes: cap,
            max_total_bytes: cap * 2,
            max_allocations: 128,
        },
        StagingPoolConfig::DISABLED,
        SuballocationConfig {
            block_bytes: 8192,
            max_blocks: 64,
            max_idle_blocks: 2,
            max_live_slices: 256,
        },
    )
    .unwrap()
}
fn purge(gpu: &VulkanBackend) {
    gpu.purge_staging_pool();
    gpu.purge_device_pool();
    gpu.purge_suballocation();
    let mem = gpu.memory_usage();
    assert_eq!(mem.total.live_allocations, 0);
    assert_eq!(mem.total.pending_allocations, 0);
}
fn limits(pending: usize) -> AsyncLimits {
    AsyncLimits {
        max_events: 128,
        max_pending_submissions: pending,
        max_retained_readback_bytes: 64 * 1024,
    }
}
fn payload(dt: DType, v: &[i128]) -> Data {
    match dt {
        DType::I32 => Data::I32(v.iter().map(|&x| x as i32).collect()),
        DType::I64 => Data::I64(v.iter().map(|&x| x as i64).collect()),
        _ => unreachable!(),
    }
}
fn narrow(dt: DType, v: i128, p: Overflow) -> i128 {
    let (lo, hi) = match dt {
        DType::I32 => (i32::MIN as i128, i32::MAX as i128),
        DType::I64 => (i64::MIN as i128, i64::MAX as i128),
        _ => unreachable!(),
    };
    match p {
        Overflow::Checked => {
            assert!((lo..=hi).contains(&v));
            v
        }
        Overflow::Wrapping => (v - lo).rem_euclid(hi - lo + 1) + lo,
        Overflow::Saturating => v.clamp(lo, hi),
    }
}
fn node(id: String, args: &[&str], op: Op) -> Node {
    Node {
        id,
        inputs: args.iter().map(|s| (*s).to_owned()).collect(),
        op,
    }
}
fn chain(dt: DType, p: Overflow, size: usize) -> (Graph, TensorSet, Vec<i128>, Vec<i128>) {
    let a = (0..size).map(|i| (i as i128 % 71) - 35).collect::<Vec<_>>();
    let b = (0..size).map(|i| (i as i128 % 11) - 5).collect::<Vec<_>>();
    let external = TensorSet::from([(
        "a".into(),
        Literal {
            shape: vec![size],
            data: payload(dt, &a),
        },
    )]);
    let mut branch = vec![];
    for v in &a {
        branch.push(narrow(dt, v * v, p));
    }
    let mut nodes = vec![node(
        "branch".into(),
        &["a", "a"],
        Op::IntegerBinary {
            op: IntegerBinary::Mul,
            overflow: p,
        },
    )];
    let mut prev = "a".to_owned();
    let mut oracle = a;
    for i in 0..48usize {
        let id = format!("v{i:03}");
        let args: Vec<&str> = if i % 2 == 0 {
            for v in &mut oracle {
                *v = narrow(dt, -*v, p);
            }
            vec![&prev]
        } else {
            for (v, d) in oracle.iter_mut().zip(&b) {
                *v = narrow(dt, *v + d, p);
            }
            vec![&prev, "b"]
        };
        let op = if i % 2 == 0 {
            Op::IntegerUnary {
                op: IntegerUnary::Neg,
                overflow: p,
            }
        } else {
            Op::IntegerBinary {
                op: IntegerBinary::Add,
                overflow: p,
            }
        };
        nodes.push(node(id.clone(), &args, op));
        prev = id;
        // Material-free aliases across window boundaries, with a named
        // alias of a branch plus duplicate operand uses.
        if i % 5 == 0 {
            let alias = format!("view{i:03}");
            nodes.push(node(
                alias.clone(),
                &[&prev],
                Op::Reshape {
                    shape: vec![size / 2, 2],
                },
            ));
            let flat = format!("flat{i:03}");
            nodes.push(node(
                flat.clone(),
                &[&alias],
                Op::Reshape { shape: vec![size] },
            ));
            prev = flat;
        }
    }
    nodes.push(node(
        "result".into(),
        &[&prev, "branch"],
        Op::IntegerBinary {
            op: IntegerBinary::Add,
            overflow: p,
        },
    ));
    nodes.push(node(
        "branch_alias".into(),
        &["branch"],
        Op::Reshape {
            shape: vec![2, size / 2],
        },
    ));
    for (v, b) in oracle.iter_mut().zip(&branch) {
        *v = narrow(dt, *v + b, p);
    }
    // Acyclic reverse declaration order, forcing validated dependency order.
    nodes.reverse();
    (
        Graph {
            version: 1,
            inputs: vec![
                Input {
                    id: "a".into(),
                    shape: vec![size],
                    dtype: dt,
                    constant: None,
                },
                Input {
                    id: "b".into(),
                    shape: vec![size],
                    dtype: dt,
                    constant: Some(payload(dt, &b)),
                },
            ],
            nodes,
            outputs: vec!["result".into(), "branch_alias".into()],
        },
        external,
        oracle,
        branch,
    )
}
fn ints(data: &Data) -> Vec<i128> {
    match data {
        Data::I32(v) => v.iter().map(|&x| i128::from(x)).collect(),
        Data::I64(v) => v.iter().map(|&x| i128::from(x)).collect(),
        _ => panic!("signed output dtype"),
    }
}

#[test]
#[ignore = "requires actual software Vulkan signed arithmetic"]
fn physical_windowed_alias_liveness_exact_and_same_cap() {
    let n = 1024usize;
    let mut exact = 0usize;
    for dt in [DType::I32, DType::I64] {
        for policy in [Overflow::Checked, Overflow::Wrapping, Overflow::Saturating] {
            let (graph, input, want, branch) = chain(dt, policy, n);
            let plan = validate(&graph, &Limits::default()).unwrap();
            let base = gpu(64 * 1024);
            let full = execute_vulkan_fence(
                &plan,
                &input,
                &base,
                u64::MAX,
                limits(128),
                &CancellationToken::default(),
            );
            assert!(full.is_err(), "complete graph must exhaust same native cap");
            assert!(base.memory_usage().denied_reservations > 0);
            let rejected = base.memory_usage().total.peak_reserved_bytes;
            purge(&base);
            let backend = gpu(64 * 1024);
            let w = validate_vulkan_fence_windowed(&plan, &backend, u64::MAX, limits(2)).unwrap();
            assert!(w.peak_tensor_payload_bytes < w.cumulative_tensor_payload_bytes / 3);
            assert!(validate_vulkan_fence_windowed(
                &plan,
                &backend,
                w.peak_tensor_payload_bytes - 1,
                limits(2)
            )
            .is_err());
            assert_eq!(backend.stats().submissions, 0);
            let r = execute_vulkan_fence_windowed(
                &plan,
                &input,
                &backend,
                w.peak_tensor_payload_bytes,
                limits(2),
                &CancellationToken::default(),
            )
            .unwrap();
            assert_eq!(ints(&r.outputs["result"].data), want);
            assert_eq!(ints(&r.outputs["branch_alias"].data), branch);
            assert_eq!(r.outputs["branch_alias"].shape, vec![2, n / 2]);
            assert!(!r.fallback_used);
            let evidence = r.native_fence.as_ref().unwrap();
            assert_eq!(evidence.issue_mode, "windowed");
            assert_eq!(evidence.window_plan.as_ref().unwrap(), &w);
            assert!(evidence.submitted.peak_unobserved_submissions <= 2);
            assert!(evidence.submitted.released_events > 40);
            assert_eq!(evidence.completed.native_fences_completed, 54);
            assert_eq!(evidence.completed.live_events, 2);
            assert_eq!(evidence.completed.unobserved_submissions, 0);
            for event in &evidence.events {
                assert!(event.dependencies.iter().all(|x| *x < event.event));
            }
            let m = backend.memory_usage();
            assert_eq!(m.denied_reservations, 0);
            let pool = backend.suballocation_usage().unwrap();
            assert!(pool.slices_from_existing_blocks > 80);
            assert!(m.total.peak_reserved_bytes < rejected);
            exact += 2 * n;
            eprintln!("{dt:?} {policy:?} peak tensor/cumulative={} / {}, actual native peak/rejected={} / {}, retired={}, reuses={}",
                w.peak_tensor_payload_bytes,w.cumulative_tensor_payload_bytes,m.total.peak_reserved_bytes,rejected,
                evidence.submitted.released_events,pool.slices_from_existing_blocks);
            purge(&backend);
        }
    }
    assert_eq!(exact, 12_288);
}

#[test]
#[ignore = "requires actual software Vulkan signed arithmetic"]
fn windowed_checked_failure_and_actual_running_cancel_drain() {
    let (mut graph, input, _, _) = chain(DType::I64, Overflow::Checked, 1024);
    // Deliberately dead checked division should still be issued. It is
    // placed first in topological-ready order and fails prior to subsequent
    // windows. Valid branch output may never escape the transaction.
    graph.inputs.push(Input {
        id: "zero".into(),
        shape: vec![],
        dtype: DType::I64,
        constant: Some(Data::I64(vec![0])),
    });
    graph.nodes.insert(
        0,
        node(
            "bad".into(),
            &["a", "zero"],
            Op::IntegerBinary {
                op: IntegerBinary::Div,
                overflow: Overflow::Checked,
            },
        ),
    );
    let g = validate(&graph, &Limits::default()).unwrap();
    let backend = gpu(128 * 1024);
    let err = execute_vulkan_fence_windowed(
        &g,
        &input,
        &backend,
        u64::MAX,
        limits(1),
        &CancellationToken::default(),
    )
    .unwrap_err();
    eprintln!("hidden native checked failure: {err}");
    assert!(err.to_string().contains("zero") || err.to_string().contains("divisor"));
    purge(&backend);

    let (good, input, want, _) = chain(DType::I64, Overflow::Wrapping, 1024);
    let validated = validate(&good, &Limits::default()).unwrap();
    // Cancellation from a separate host thread after at least one actual
    // new window's fence has completed. No timing guess or fake dispatch.
    let before = backend.stats().dispatches;
    let cancel = CancellationToken::default();
    let watch = cancel.clone();
    let monitor = backend.clone();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let start = Instant::now();
            while monitor.stats().dispatches <= before {
                if start.elapsed() > Duration::from_secs(20) {
                    panic!("no native command completed");
                }
                std::thread::yield_now();
            }
            watch.cancel();
        });
        let failure = execute_vulkan_fence_windowed(
            &validated,
            &input,
            &backend,
            u64::MAX,
            limits(1),
            &cancel,
        )
        .unwrap_err();
        assert!(failure.to_string().contains("cancelled"));
    });
    assert!(backend.stats().dispatches > before);
    purge(&backend);
    let replay = execute_vulkan_fence_windowed(
        &validated,
        &input,
        &backend,
        u64::MAX,
        limits(2),
        &CancellationToken::default(),
    )
    .unwrap();
    assert_eq!(ints(&replay.outputs["result"].data), want);
    purge(&backend);
}
