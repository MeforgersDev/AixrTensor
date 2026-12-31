#![cfg(feature = "vulkan")]
//! Same graph/math and physical allocation cap, complete issue vs explicit
//! bounded-window native issue. No CPU fallback or simulated memory counter.
use aixr_graph::{
    schema::{Attributes, FloatType, Graph, Input, Limits, Node, Operation, Scalar, TensorSet},
    vulkan::native_async::{submit_native_graph, submit_native_graph_windowed, NativeGraphStatus},
};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, AsyncLimits, MemoryBudget,
    StagingPoolConfig, SuballocationConfig, VulkanBackend,
};
use std::time::Duration;
fn backend() -> VulkanBackend {
    let info = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|a| a.kind == AdapterKind::SoftwareCpu)
        .expect("actual software Vulkan");
    VulkanBackend::open_with_suballocation(
        AdapterSelector::ExpectedUuid {
            index: info.index,
            uuid: info.uuid,
        },
        AdapterPolicy::AnyVulkan,
        MemoryBudget {
            max_device_bytes: 65536,
            max_staging_bytes: 65536,
            max_total_bytes: 98304,
            max_allocations: 128,
        },
        StagingPoolConfig::DISABLED,
        SuballocationConfig {
            block_bytes: 8192,
            max_blocks: 64,
            max_idle_blocks: 2,
            max_live_slices: 128,
        },
    )
    .unwrap()
}
fn chain() -> (Graph, Vec<f64>) {
    let n = 1024;
    let a: Vec<_> = (0..n).map(|i| ((i % 13) as f64 - 6.) / 4.).collect();
    let b: Vec<_> = (0..n).map(|i| ((i % 7) as f64 - 3.) / 4.).collect();
    let input = |id: &str, d: &[f64]| Input {
        id: id.into(),
        shape: vec![n],
        dtype: FloatType::F32,
        data: Some(d.iter().copied().map(Scalar::from_value).collect()),
    };
    let node = |id: String, op, inputs: Vec<String>| Node {
        id,
        op,
        inputs,
        attrs: Attributes::default(),
    };
    // One retained branch and a repeated input, fan-out and join; no graph
    // mutation is assumed safe or reordered. All values immutable.
    let mut nodes = vec![node(
        "branch".into(),
        Operation::Mul,
        vec!["a".into(), "a".into()],
    )];
    let mut prev = "a".to_string();
    let mut oracle = a.clone();
    for i in 0..48 {
        let id = format!("v{i}");
        let (op, args) = if i % 2 == 0 {
            for x in &mut oracle {
                *x = -*x;
            }
            (Operation::Neg, vec![prev])
        } else {
            for (x, y) in oracle.iter_mut().zip(&b) {
                *x += y;
            }
            (Operation::Add, vec![prev, "b".into()])
        };
        nodes.push(node(id.clone(), op, args));
        prev = id;
    }
    nodes.push(node(
        "z".into(),
        Operation::Add,
        vec![prev, "branch".into()],
    ));
    for (x, y) in oracle.iter_mut().zip(&a) {
        *x += y * y;
    }
    // The file order is deliberately not dependency order. Validation
    // must reorder producers before consumers before native issuance.
    nodes.reverse();
    (
        Graph {
            version: 1,
            inputs: vec![input("a", &a), input("b", &b)],
            nodes,
            outputs: vec!["z".into()],
        },
        oracle,
    )
}
fn purge(g: &VulkanBackend) {
    g.purge_staging_pool();
    g.purge_suballocation();
    assert_eq!(g.memory_usage().total.live_allocations, 0);
    assert_eq!(g.memory_usage().total.pending_allocations, 0);
}
#[test]
#[ignore = "requires actual software Vulkan"]
fn explicit_windowed_liveness_reuses_actual_physical_blocks_under_same_cap() {
    let (graph, oracle) = chain();
    let limits = Limits::default();
    let complete = backend();
    let caps = AsyncLimits {
        max_events: 128,
        max_pending_submissions: 128,
        max_retained_readback_bytes: 4096,
    };
    // Complete issue can't retain this graph's all intermediate backing
    // within the physical native allocation budget. All partial native work
    // is safely drained on failed issue.
    let r = submit_native_graph(&complete, &graph, &TensorSet::new(), &limits, caps);
    assert!(r.is_err());
    eprintln!("complete issue error: {}", r.as_ref().err().unwrap());
    drop(r);
    assert!(complete.memory_usage().denied_reservations > 0);
    let rejected_peak = complete.memory_usage().total.peak_reserved_bytes;
    purge(&complete);
    let gpu = backend();
    let window = AsyncLimits {
        max_events: 128,
        max_pending_submissions: 3,
        max_retained_readback_bytes: 4096,
    };
    let mut job =
        submit_native_graph_windowed(&gpu, &graph, &TensorSet::new(), &limits, window).unwrap();
    let issued = job.submitted();
    assert_eq!(issued.native_submissions, 53); // inputs2 + nodes50 + readback1
    assert_eq!(issued.native_dispatches_submitted, 50);
    assert!(issued.fence_polls + issued.fence_waits > 0);
    assert!(issued.peak_unobserved_submissions <= 3);
    assert!(issued.released_events > 40);
    loop {
        let s = job.wait(Duration::from_secs(1)).unwrap();
        if s == NativeGraphStatus::Ready {
            break;
        }
        assert_eq!(s, NativeGraphStatus::Pending);
    }
    let report = job.report().unwrap();
    assert_eq!(report.issue_mode, "windowed");
    assert_eq!(
        report.output["z"]
            .data
            .iter()
            .map(|v| v.value())
            .collect::<Vec<_>>(),
        oracle
    );
    assert_eq!(report.completed.native_fences_completed, 53);
    assert_eq!(report.completed.released_events, 52);
    assert_eq!(report.completed.live_events, 1);
    let mem = gpu.memory_usage();
    let pool = gpu.suballocation_usage().unwrap();
    assert!(pool.slices_from_existing_blocks > 70);
    assert!(pool.native_blocks_allocated <= 8);
    assert!(mem.total.peak_reserved_bytes < rejected_peak);
    assert_eq!(mem.denied_reservations, 0);
    eprintln!("native window: 1024 exact outputs, commands=53, retired during issue={}, native blocks={}, reused slices={}, peak={} vs complete rejected peak={}",
        issued.released_events,pool.native_blocks_allocated,pool.slices_from_existing_blocks,mem.total.peak_reserved_bytes,rejected_peak);
    drop(job);
    purge(&gpu);
}
