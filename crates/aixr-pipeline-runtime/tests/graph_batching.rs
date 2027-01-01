use aixr_pipeline_runtime::{
    graph_batching::{lift_graph, BatchConfig, GraphBatcher, RequestResult},
    typed_provider::{Policy, ProviderLimits, Session},
};
use aixr_typed_graph as tg;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};
fn graph() -> tg::Graph {
    serde_json::from_str(r#"{"version":1,"inputs":[{"id":"A","shape":[2,3],"dtype":"f64"},{"id":"C","shape":[2,3],"dtype":"f64","constant":{"dtype":"f64","values":[1,2,3,4,5,6]}}],"nodes":[{"id":"B","inputs":["A","C"],"op":{"kind":"float_binary","op":"add"}},{"id":"R","inputs":["B"],"op":{"kind":"float_reduce","op":"sum","axis":1}},{"id":"P","inputs":["B"],"op":{"kind":"permute","axes":[1,0]}}],"outputs":["R","P"]}"#).unwrap()
}
fn f64_literal(shape: Vec<usize>, x: &[f64]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape,
        dtype: tg::DType::F64,
        bytes: x.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}
fn feed(k: usize) -> tg::BinaryTensorSet {
    BTreeMap::from([(
        "A".into(),
        f64_literal(
            vec![2, 3],
            &(0..6).map(|j| (k * 10 + j) as f64).collect::<Vec<_>>(),
        ),
    )])
}
fn oracle(k: usize) -> tg::BinaryTensorSet {
    let vals = (0..6)
        .map(|j| (k * 10 + 2 * j + 1) as f64)
        .collect::<Vec<_>>();
    BTreeMap::from([
        (
            "R".into(),
            f64_literal(
                vec![2],
                &[vals[0] + vals[1] + vals[2], vals[3] + vals[4] + vals[5]],
            ),
        ),
        (
            "P".into(),
            f64_literal(
                vec![3, 2],
                &[vals[0], vals[3], vals[1], vals[4], vals[2], vals[5]],
            ),
        ),
    ])
}
fn cfg() -> BatchConfig {
    BatchConfig {
        max_batch: 4,
        max_pending: 16,
        max_pending_bytes: 768,
        max_wait: Duration::from_millis(20),
    }
}
#[test]
fn actual_native_batch_wave_math_cancel_deadline_and_partial_flush() {
    let l = ProviderLimits::default();
    let s = Session::cpu(l.clone());
    let now = Instant::now();
    let mut b = GraphBatcher::new(&s, graph(), Policy::CpuOnly, l, cfg()).unwrap();
    let mut total = 0;
    for w in 0..25 {
        let t = now + Duration::from_millis((w * 100) as u64);
        let d = t + Duration::from_secs(30);
        for i in 0..4 {
            b.admit(t, d, feed(w * 4 + i), tg::CancellationToken::new())
                .unwrap();
        }
        assert_eq!(b.pending_bytes(), 4 * 48);
        let wave = b.flush_ready(t).unwrap().unwrap();
        assert_eq!(wave.executed_requests, 4);
        assert_eq!(wave.gathered_bytes, 192);
        assert_eq!(wave.scattered_bytes, 256);
        // Actual provider trace for one lifted graph, not four invocations.
        let trace = wave.trace.unwrap();
        assert_eq!(
            trace
                .regions
                .iter()
                .map(|r| r.executed_nodes)
                .sum::<usize>(),
            3
        );
        for (id, v) in wave.results {
            let RequestResult::Completed(data) = v else {
                panic!("did not complete {id}")
            };
            assert_eq!(data, oracle(id as usize));
            total += 8;
        }
        assert_eq!(b.pending(), 0);
    }
    let t = now + Duration::from_secs(3);
    let c = tg::CancellationToken::new();
    let cancelled = b
        .admit(t, t + Duration::from_secs(5), feed(100), c.clone())
        .unwrap();
    c.cancel();
    let expired = b
        .admit(
            t,
            t + Duration::from_millis(5),
            feed(101),
            tg::CancellationToken::new(),
        )
        .unwrap();
    let kept = b
        .admit(
            t,
            t + Duration::from_secs(30),
            feed(102),
            tg::CancellationToken::new(),
        )
        .unwrap();
    let wave = b
        .flush_ready(t + Duration::from_millis(10))
        .unwrap()
        .unwrap();
    assert!(matches!(wave.results[&cancelled], RequestResult::Cancelled));
    assert!(matches!(wave.results[&expired], RequestResult::Expired));
    assert_eq!(wave.executed_requests, 0);
    assert_eq!(b.next_flush(), Some(t + Duration::from_millis(20)));
    let wave = b
        .flush_ready(t + Duration::from_millis(20))
        .unwrap()
        .unwrap();
    assert_eq!(wave.executed_requests, 1);
    let RequestResult::Completed(data) = &wave.results[&kept] else {
        panic!("missing partial batch")
    };
    assert_eq!(*data, oracle(102));
    assert_eq!(b.pending_bytes(), 0);
    let near = t + Duration::from_millis(40);
    let urgent = b
        .admit(
            near,
            near + Duration::from_millis(10),
            feed(103),
            tg::CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(b.next_flush(), Some(near));
    let urgent_wave = b.flush_ready(near).unwrap().unwrap();
    let RequestResult::Completed(values) = &urgent_wave.results[&urgent] else {
        panic!("near-deadline partial wave was not dispatched")
    };
    assert_eq!(*values, oracle(103));
    println!("{total} exact independent F64 scalar outputs across 100 native batched requests and one partial wave");
}
#[test]
fn reject_incompatible_graph_feed_caps_and_nonmonotonic_clock() {
    let mut l = ProviderLimits::default();
    let s = Session::cpu(l.clone());
    let g = graph();
    let mut invalid = g.clone();
    invalid.nodes[1].op = tg::Op::FloatReduce {
        op: tg::FloatReduce::Sum,
        axis: None,
    };
    assert!(lift_graph(&invalid, 4, &l.graph).is_err());
    let mut b = GraphBatcher::new(&s, g.clone(), Policy::CpuOnly, l.clone(), cfg()).unwrap();
    let now = Instant::now();
    let d = now + Duration::from_secs(10);
    let mut wrong = feed(0);
    wrong.get_mut("A").unwrap().shape = vec![3, 2];
    assert!(b
        .admit(now, d, wrong, tg::CancellationToken::new())
        .is_err());
    let mut wrong = feed(0);
    wrong.get_mut("A").unwrap().bytes.pop();
    assert!(b
        .admit(now, d, wrong, tg::CancellationToken::new())
        .is_err());
    for k in 0..16 {
        b.admit(now, d, feed(k), tg::CancellationToken::new())
            .unwrap();
    }
    assert!(b
        .admit(now, d, feed(17), tg::CancellationToken::new())
        .is_err());
    assert!(b.flush_ready(now - Duration::from_millis(1)).is_err());
    l.graph.max_logical_bytes = 1;
    assert!(lift_graph(&g, 4, &l.graph).is_err());
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual native Vulkan device"]
fn actual_strict_vulkan_batched_f32_graph() {
    use aixr_vulkan::{AdapterKind, AdapterPolicy, VulkanBackend};
    fn f32set(x: tg::BinaryTensorSet) -> tg::BinaryTensorSet {
        x.into_iter()
            .map(|(id, v)| {
                (
                    id,
                    tg::BinaryLiteral {
                        shape: v.shape,
                        dtype: tg::DType::F32,
                        bytes: v
                            .bytes
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .flat_map(|x| (f64::from_le_bytes(*x) as f32).to_le_bytes())
                            .collect(),
                    },
                )
            })
            .collect()
    }
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let l = ProviderLimits::default();
    let session = Session::with_vulkan(l.clone(), gpu);
    let mut g = graph();
    for input in &mut g.inputs {
        input.dtype = tg::DType::F32;
        if let Some(tg::Data::F64(v)) = input.constant.take() {
            input.constant = Some(tg::Data::F32(v));
        }
    }
    // This uses an actual native compatible subgraph of the tested CPU graph.
    g.nodes.truncate(1);
    g.outputs = vec!["B".into()];
    let mut b = GraphBatcher::new(&session, g, Policy::StrictVulkan, l, cfg()).unwrap();
    let t = Instant::now();
    for i in 0..4 {
        b.admit(
            t,
            t + Duration::from_secs(30),
            f32set(feed(i)),
            tg::CancellationToken::new(),
        )
        .unwrap();
    }
    let wave = b.flush_ready(t).unwrap().unwrap();
    assert_eq!(wave.executed_requests, 4);
    let trace = wave.trace.unwrap();
    assert!(trace
        .regions
        .iter()
        .all(|r| r.provider == aixr_pipeline_runtime::typed_provider::Provider::Vulkan));
    let dispatches = trace
        .regions
        .iter()
        .map(|r| r.native_dispatches)
        .sum::<u64>();
    assert_eq!(dispatches, 1);
    for (id, v) in wave.results {
        let RequestResult::Completed(data) = v else {
            panic!("native GPU wave failed {id}")
        };
        let expected = f32set(BTreeMap::from([(
            "B".into(),
            f64_literal(
                vec![2, 3],
                &(0..6)
                    .map(|j| (id as usize * 10 + 2 * j + 1) as f64)
                    .collect::<Vec<_>>(),
            ),
        )]));
        assert_eq!(data, expected);
    }
    println!("actual native Vulkan batch: 4 requests, 24 exact F32 scalars, {dispatches} dispatch");
}
#[test]
fn native_batch_broadcast_matmul_with_distinct_request_data() {
    let l = ProviderLimits::default();
    let s = Session::cpu(l.clone());
    let g:tg::Graph=serde_json::from_str(r#"{"version":1,"inputs":[{"id":"A","shape":[2,3],"dtype":"f64"},{"id":"B","shape":[3,2],"dtype":"f64"},{"id":"C","shape":[1,2],"dtype":"f64"}],"nodes":[{"id":"M","inputs":["A","B"],"op":{"kind":"float_matmul"}},{"id":"Y","inputs":["M","C"],"op":{"kind":"float_binary","op":"add"}}],"outputs":["Y"]}"#).unwrap();
    let mut batch = GraphBatcher::new(
        &s,
        g,
        Policy::CpuOnly,
        l,
        BatchConfig {
            max_pending_bytes: 4096,
            ..cfg()
        },
    )
    .unwrap();
    let start = Instant::now();
    for k in 0..4 {
        let a = (0..6).map(|i| i as f64 + k as f64 * 2.).collect::<Vec<_>>();
        let b = (0..6).map(|i| i as f64 - k as f64).collect::<Vec<_>>();
        let c = [k as f64, -(k as f64)];
        batch
            .admit(
                start + Duration::from_millis(k as u64),
                start + Duration::from_secs(5),
                BTreeMap::from([
                    ("A".into(), f64_literal(vec![2, 3], &a)),
                    ("B".into(), f64_literal(vec![3, 2], &b)),
                    ("C".into(), f64_literal(vec![1, 2], &c)),
                ]),
                tg::CancellationToken::new(),
            )
            .unwrap();
    }
    let wave = batch
        .flush_ready(start + Duration::from_millis(3))
        .unwrap()
        .unwrap();
    assert_eq!(wave.executed_requests, 4);
    for (k, v) in wave.results {
        let k = k as usize;
        let RequestResult::Completed(data) = v else {
            panic!("batch failed {k}")
        };
        let mut expected = vec![0.; 4];
        for i in 0..2 {
            for j in 0..2 {
                for p in 0..3 {
                    expected[i * 2 + j] +=
                        ((i * 3 + p + 2 * k) as f64) * ((p * 2 + j) as f64 - k as f64);
                }
                expected[i * 2 + j] += if j == 0 { k as f64 } else { -(k as f64) };
            }
        }
        assert_eq!(data["Y"], f64_literal(vec![2, 2], &expected));
    }
}

#[test]
fn actual_ragged_router_fairness_global_budget_and_native_dispatch() {
    use aixr_pipeline_runtime::graph_batching::BatchRouter;
    let limits = ProviderLimits::default();
    let session = Session::cpu(limits.clone());
    let mut router = BatchRouter::new(
        &session,
        limits,
        BatchConfig {
            max_batch: 4,
            max_pending: 48,
            max_pending_bytes: 8192,
            max_wait: Duration::from_millis(10),
        },
        4,
    )
    .unwrap();
    let groups=[2,3,5].map(|n|router.register(serde_json::from_value(serde_json::json!({"version":1,"inputs":[{"id":"A","shape":[n],"dtype":"f64"}],"nodes":[{"id":"B","inputs":["A","A"],"op":{"kind":"float_binary","op":"add"}}],"outputs":["B"]})).unwrap(),Policy::CpuOnly).unwrap());
    let duplicate=serde_json::from_value(serde_json::json!({"version":1,"inputs":[{"id":"A","shape":[3],"dtype":"f64"}],"nodes":[{"id":"B","inputs":["A","A"],"op":{"kind":"float_binary","op":"add"}}],"outputs":["B"]})).unwrap();
    assert_eq!(
        router.register(duplicate, Policy::CpuOnly).unwrap(),
        groups[1]
    );
    let start = Instant::now();
    let mut checks = 0;
    let mut waves = 0;
    let mut time_ns = 0u128;
    let mut gathered = 0;
    let mut scattered = 0;
    for cycle in 0..12 {
        let t = start + Duration::from_millis(cycle * 100);
        // Cold/ragged groups get four requests each; hot group has 12.
        let mut expected = BTreeMap::new();
        for (j, n) in [2, 3, 5].into_iter().enumerate() {
            for k in 0..if j == 0 { 12 } else { 4 } {
                let vals = (0..n).map(|i| (100 * k + i) as f64).collect::<Vec<_>>();
                let id = router
                    .admit(
                        groups[j],
                        t,
                        t + Duration::from_secs(10),
                        BTreeMap::from([("A".into(), f64_literal(vec![n], &vals))]),
                        tg::CancellationToken::new(),
                    )
                    .unwrap();
                expected.insert(id, vals.iter().map(|x| x * 2.).collect::<Vec<_>>());
            }
        }
        let mut sequence = Vec::new();
        while let Some(w) = router.flush_one(t).unwrap() {
            sequence.push(w.group);
            waves += 1;
            time_ns += w.wave.wall_time.as_nanos();
            gathered += w.wave.gathered_bytes;
            scattered += w.wave.scattered_bytes;
            assert_eq!(w.wave.executed_requests, 4);
            assert_eq!(
                w.wave
                    .trace
                    .unwrap()
                    .regions
                    .iter()
                    .map(|r| r.executed_nodes)
                    .sum::<usize>(),
                1
            );
            for (id, result) in w.wave.results {
                let RequestResult::Completed(out) = result else {
                    panic!("native wave failed")
                };
                let wanted = expected
                    .remove(&aixr_pipeline_runtime::graph_batching::RoutedId {
                        group: w.group,
                        request: id,
                    })
                    .unwrap();
                assert_eq!(out["B"], f64_literal(vec![wanted.len()], &wanted));
                checks += wanted.len();
            }
        }
        assert!(expected.is_empty());
        assert_eq!(router.pending_bytes(), 0);
        assert_ne!(sequence[0], sequence[1]);
        assert_ne!(sequence[1], sequence[2]);
        assert_ne!(sequence[0], sequence[2]);
    }
    let t = start + Duration::from_secs(4);
    let c = tg::CancellationToken::new();
    router
        .admit(
            groups[0],
            t,
            t + Duration::from_millis(5),
            BTreeMap::from([("A".into(), f64_literal(vec![2], &[1., 2.]))]),
            c.clone(),
        )
        .unwrap();
    assert!(router.remove(groups[0]).is_err());
    c.cancel();
    let w = router.flush_one(t).unwrap().unwrap();
    assert!(matches!(
        w.wave.results.values().next().unwrap(),
        RequestResult::Cancelled
    ));
    router.remove(groups[0]).unwrap();
    assert_eq!((waves, checks), (60, 672));
    assert_eq!((gathered, scattered), (5376, 5376));
    println!("240 requests/60 actual graph waves, 672 exact scalar outputs; {gathered} gathered, {scattered} scattered bytes, {time_ns} total measured execution/scatter ns");
}

#[test]
fn router_global_admission_rejects_cross_group_overload() {
    use aixr_pipeline_runtime::graph_batching::BatchRouter;
    let l = ProviderLimits::default();
    let s = Session::cpu(l.clone());
    let mut router = BatchRouter::new(
        &s,
        l,
        BatchConfig {
            max_batch: 2,
            max_pending: 4,
            max_pending_bytes: 120,
            max_wait: Duration::from_millis(5),
        },
        3,
    )
    .unwrap();
    let a = router.register(graph(), Policy::CpuOnly).unwrap();
    let mut g = graph();
    g.inputs[1].constant = Some(tg::Data::F64(vec![tg::FloatScalar::from_value(0.); 6]));
    let b = router.register(g, Policy::CpuOnly).unwrap();
    let now = Instant::now();
    let end = now + Duration::from_secs(5);
    let c = tg::CancellationToken::new();
    router.admit(a, now, end, feed(0), c.clone()).unwrap();
    router
        .admit(b, now, end, feed(1), tg::CancellationToken::new())
        .unwrap();
    assert!(router
        .admit(a, now, end, feed(2), tg::CancellationToken::new())
        .is_err());
    assert_eq!(router.pending_bytes(), 96);
    c.cancel();
    router.flush_one(now).unwrap().unwrap();
    assert_eq!(router.pending_bytes(), 48);
    router
        .admit(a, now, end, feed(2), tg::CancellationToken::new())
        .unwrap();
    assert!(router
        .admit(b, now, end, feed(3), tg::CancellationToken::new())
        .is_err());
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "actual Vulkan backend required"]
fn actual_routed_vulkan_ragged_specializations() {
    use aixr_pipeline_runtime::{graph_batching::BatchRouter, typed_provider::Provider};
    use aixr_vulkan::{AdapterKind, AdapterPolicy, VulkanBackend};
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let l = ProviderLimits::default();
    let session = Session::with_vulkan(l.clone(), gpu);
    let mut router = BatchRouter::new(
        &session,
        l,
        BatchConfig {
            max_batch: 4,
            max_pending: 64,
            max_pending_bytes: 8192,
            max_wait: Duration::from_millis(10),
        },
        4,
    )
    .unwrap();
    let sizes = [3usize, 17, 65];
    let groups=sizes.map(|n|router.register(serde_json::from_value(serde_json::json!({"version":1,"inputs":[{"id":"X","shape":[n],"dtype":"f32"}],"nodes":[{"id":"Y","inputs":["X","X"],"op":{"kind":"float_binary","op":"add"}}],"outputs":["Y"]})).unwrap(),Policy::StrictVulkan).unwrap());
    let start = Instant::now();
    let mut checks = 0;
    let mut waves = 0;
    let mut uploads = 0;
    let mut downloads = 0;
    for cycle in 0..5 {
        let t = start + Duration::from_secs(cycle);
        let mut expected = BTreeMap::new();
        for (g, n) in groups.into_iter().zip(sizes) {
            for k in 0..4 {
                let values = (0..n).map(|i| (i + k * 5) as f32).collect::<Vec<_>>();
                let id = router
                    .admit(
                        g,
                        t,
                        t + Duration::from_secs(30),
                        BTreeMap::from([(
                            "X".into(),
                            tg::BinaryLiteral {
                                shape: vec![n],
                                dtype: tg::DType::F32,
                                bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
                            },
                        )]),
                        tg::CancellationToken::new(),
                    )
                    .unwrap();
                expected.insert(
                    id,
                    values
                        .into_iter()
                        .flat_map(|x| (2. * x).to_le_bytes())
                        .collect::<Vec<_>>(),
                );
            }
        }
        while let Some(r) = router.flush_one(t).unwrap() {
            let trace = r.wave.trace.unwrap();
            assert_eq!(r.wave.executed_requests, 4);
            assert!(trace
                .regions
                .iter()
                .all(|reg| reg.provider == Provider::Vulkan));
            assert_eq!(
                trace
                    .regions
                    .iter()
                    .map(|reg| reg.native_dispatches)
                    .sum::<u64>(),
                1
            );
            uploads += trace
                .transfers
                .iter()
                .map(|x| x.actual_upload_bytes)
                .sum::<u64>();
            downloads += trace
                .transfers
                .iter()
                .map(|x| x.actual_download_bytes)
                .sum::<u64>();
            waves += 1;
            for (id, value) in r.wave.results {
                let RequestResult::Completed(out) = value else {
                    panic!("routed strict GPU request failed")
                };
                let bytes = expected
                    .remove(&aixr_pipeline_runtime::graph_batching::RoutedId {
                        group: r.group,
                        request: id,
                    })
                    .unwrap();
                assert_eq!(out["Y"].bytes, bytes);
                checks += bytes.len() / 4;
            }
        }
        assert!(expected.is_empty());
    }
    assert_eq!((checks, waves), (1700, 15));
    println!("60 actual ragged strict GPU requests; 1700 exact, 15 native dispatches, {uploads} actual upload bytes, {downloads} actual download bytes");
}

#[test]
fn routed_partial_deadline_and_independent_cancel() {
    use aixr_pipeline_runtime::graph_batching::BatchRouter;
    let l = ProviderLimits::default();
    let s = Session::cpu(l.clone());
    let mut router = BatchRouter::new(
        &s,
        l,
        BatchConfig {
            max_batch: 4,
            max_pending: 12,
            max_pending_bytes: 4096,
            max_wait: Duration::from_millis(50),
        },
        3,
    )
    .unwrap();
    let hot = router.register(graph(), Policy::CpuOnly).unwrap();
    let mut g = graph();
    g.outputs = vec!["R".into()];
    let cold = router.register(g, Policy::CpuOnly).unwrap();
    let t = Instant::now() + Duration::from_secs(30);
    let c = tg::CancellationToken::new();
    let a = router
        .admit(hot, t, t + Duration::from_secs(1), feed(3), c.clone())
        .unwrap();
    let b = router
        .admit(
            cold,
            t,
            t + Duration::from_millis(20),
            feed(4),
            tg::CancellationToken::new(),
        )
        .unwrap();
    let x = router
        .admit(
            hot,
            t,
            t + Duration::from_secs(1),
            feed(5),
            tg::CancellationToken::new(),
        )
        .unwrap();
    c.cancel();
    let first = router.flush_one(t).unwrap().unwrap();
    assert_eq!(first.group, hot);
    assert_eq!(first.wave.executed_requests, 0);
    assert!(matches!(
        first.wave.results[&a.request],
        RequestResult::Cancelled
    ));
    let next = router.flush_one(t).unwrap().unwrap();
    assert_eq!(next.group, cold);
    assert_eq!(next.wave.executed_requests, 1);
    let RequestResult::Completed(out) = &next.wave.results[&b.request] else {
        panic!("urgent partial dropped")
    };
    assert_eq!(out["R"], oracle(4)["R"]);
    assert_eq!(router.pending(), 1);
    let last = router
        .flush_one(t + Duration::from_millis(50))
        .unwrap()
        .unwrap();
    assert_eq!(last.group, hot);
    let RequestResult::Completed(out) = &last.wave.results[&x.request] else {
        panic!("unrelated request dropped")
    };
    assert_eq!(*out, oracle(5));
}
