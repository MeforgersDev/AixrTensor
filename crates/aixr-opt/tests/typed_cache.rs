use aixr_opt::{typed::TypedOptimizationOptions, typed_cache::*};
use aixr_typed_graph as t;
use std::{
    collections::BTreeMap,
    sync::{Arc, Barrier},
    thread,
};

fn graph(shape: &[usize], dtype: t::DType) -> t::Graph {
    use t::{Binary, IntegerBinary, Logical, Op, Overflow};
    let op = match dtype {
        t::DType::F32 | t::DType::F64 => Op::FloatBinary { op: Binary::Add },
        t::DType::I32 | t::DType::I64 | t::DType::U8 => Op::IntegerBinary {
            op: IntegerBinary::Add,
            overflow: Overflow::Wrapping,
        },
        t::DType::Bool => Op::Logical { op: Logical::Xor },
    };
    t::Graph {
        version: 1,
        inputs: vec![t::Input {
            id: "x".into(),
            shape: shape.to_vec(),
            dtype,
            constant: None,
        }],
        nodes: vec![
            t::Node {
                id: "d1".into(),
                inputs: vec!["x".into(), "x".into()],
                op: op.clone(),
            },
            t::Node {
                id: "d2".into(),
                inputs: vec!["x".into(), "x".into()],
                op: op.clone(),
            },
            t::Node {
                id: "result".into(),
                inputs: vec!["d1".into(), "d2".into()],
                op,
            },
        ],
        outputs: vec!["result".into()],
    }
}
fn dense(shape: &[usize]) -> FeedLayouts {
    BTreeMap::from([("x".into(), FeedLayout::dense(shape).unwrap())])
}
fn config(n: usize, bytes: usize) -> CacheCapacity {
    CacheCapacity {
        max_entries: n,
        max_charged_bytes: bytes,
        max_key_bytes: 128 * 1024,
    }
}
fn physical(bytes: Vec<u8>) -> PhysicalFeeds {
    BTreeMap::from([("x".into(), bytes)])
}
fn f64bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f32bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i64bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn get(
    cache: &TypedPlanCache,
    g: &t::Graph,
    layout: &FeedLayouts,
    l: &t::Limits,
    options: &TypedOptimizationOptions,
) -> Arc<CachedPlan> {
    cache
        .specialize(g, layout, PlanProvider::CpuNative, l, options)
        .unwrap()
}
#[test]
fn cache_leases_reuse_actual_execution_and_specialize_all_contracts() {
    let c = TypedPlanCache::new(config(12, 1_000_000)).unwrap();
    let l = t::Limits::default();
    let o = TypedOptimizationOptions::default();
    let g = graph(&[2, 3], t::DType::F64);
    let dense_layout = dense(&[2, 3]);
    let p = get(&c, &g, &dense_layout, &l, &o);
    let hit = get(&c, &g, &dense_layout, &l, &o);
    assert!(Arc::ptr_eq(&p, &hit));
    assert_eq!(p.report().cse_aliases["d2"], "d1");
    let old = p
        .execute(&physical(f64bytes(&[1., 2., 3., 4., 5., 6.])))
        .unwrap();
    assert_eq!(old["result"].bytes, f64bytes(&[4., 8., 12., 16., 20., 24.]));
    let other = hit
        .execute(&physical(f64bytes(&[-1., -2., 3., 0., 5., 7.])))
        .unwrap();
    assert_eq!(
        other["result"].bytes,
        f64bytes(&[-4., -8., 12., 0., 20., 28.])
    );
    assert_eq!(old["result"].bytes, f64bytes(&[4., 8., 12., 16., 20., 24.]));
    // Same graph dtype and shape, but native strided read-only external
    // materialization is a different executable contract; padding holes
    // and a reversed inner axis are handled using checked signed offsets.
    let reverse = BTreeMap::from([(
        "x".into(),
        FeedLayout {
            strides: vec![4, -1],
            offset: 2,
            storage_elements: 8,
        },
    )]);
    let strided = get(&c, &g, &reverse, &l, &o);
    assert!(!Arc::ptr_eq(&p, &strided));
    assert_eq!(strided.physical_input_bytes(), 64);
    assert_eq!(strided.materialized_input_bytes(), 48);
    let output = strided
        .execute(&physical(f64bytes(&[1., 2., 3., 999., 4., 5., 6., 999.])))
        .unwrap();
    assert_eq!(
        output["result"].bytes,
        f64bytes(&[12., 8., 4., 24., 20., 16.])
    );
    // Zero-stride alias is a read-only materialized contract, not a
    // writable pointer view; each row repeats the same backing scalars.
    let broadcast = BTreeMap::from([(
        "x".into(),
        FeedLayout {
            strides: vec![0, 1],
            offset: 0,
            storage_elements: 3,
        },
    )]);
    let shared = get(&c, &g, &broadcast, &l, &o);
    assert_eq!(
        shared.execute(&physical(f64bytes(&[1., 2., 3.]))).unwrap()["result"].bytes,
        f64bytes(&[4., 8., 12., 4., 8., 12.])
    );
    let mut l2 = l.clone();
    l2.max_nodes -= 1;
    let limits_changed = get(&c, &g, &dense_layout, &l2, &o);
    assert!(!Arc::ptr_eq(&p, &limits_changed));
    let mixed = get(&c, &graph(&[2, 3], t::DType::I64), &dense_layout, &l, &o);
    assert_eq!(
        mixed
            .execute(&physical(i64bytes(&[1, 2, -3, i64::MAX, i64::MIN, 7])))
            .unwrap()["result"]
            .bytes,
        i64bytes(&[4, 8, -12, -4, 0, 28])
    );
    let float32 = get(&c, &graph(&[2, 3], t::DType::F32), &dense_layout, &l, &o);
    assert_eq!(
        float32
            .execute(&physical(f32bytes(&[1., 2., 3., 4., 5., 6.])))
            .unwrap()["result"]
            .bytes,
        f32bytes(&[4., 8., 12., 16., 20., 24.])
    );
    let reordered = get(&c, &graph(&[3, 2], t::DType::F64), &dense(&[3, 2]), &l, &o);
    assert_eq!(
        reordered
            .execute(&physical(f64bytes(&[1., 2., 3., 4., 5., 6.])))
            .unwrap()["result"]
            .shape,
        [3, 2]
    );
    let opts_changed = get(
        &c,
        &g,
        &dense_layout,
        &l,
        &TypedOptimizationOptions {
            structural_cse: false,
            ..o.clone()
        },
    );
    assert!(!Arc::ptr_eq(&p, &opts_changed));
    assert_eq!(opts_changed.report().executable_nodes, 3);
    assert_eq!(c.stats().unwrap().hits, 1);
    assert_eq!(c.stats().unwrap().entries, 8);
    assert_eq!(c.stats().unwrap().compilations, 8);
    assert_eq!(c.stats().unwrap().leased_entries, 8);
    assert!(c
        .specialize(&g, &dense_layout, PlanProvider::VulkanStrict, &l, &o)
        .unwrap_err()
        .to_string()
        .contains("CPU fallback forbidden"));
}
#[test]
fn pressure_respects_lru_pinned_leases_and_failed_misses_are_atomic() {
    let c = TypedPlanCache::new(config(2, 1_000_000)).unwrap();
    let l = t::Limits::default();
    let o = TypedOptimizationOptions::default();
    let p1 = get(&c, &graph(&[2], t::DType::I64), &dense(&[2]), &l, &o);
    let p2 = get(&c, &graph(&[3], t::DType::I64), &dense(&[3]), &l, &o);
    let third = graph(&[4], t::DType::I64);
    let bytes = c.stats().unwrap().charged_bytes;
    assert!(c
        .specialize(&third, &dense(&[4]), PlanProvider::CpuNative, &l, &o)
        .unwrap_err()
        .to_string()
        .contains("leases"));
    let stats = c.stats().unwrap();
    assert_eq!(stats.entries, 2);
    assert_eq!(stats.evictions, 0);
    assert_eq!(stats.charged_bytes, bytes);
    assert_eq!(stats.rejections, 1);
    drop(p2);
    let p3 = get(&c, &third, &dense(&[4]), &l, &o);
    assert_eq!(c.stats().unwrap().evictions, 1);
    assert_eq!(
        p1.execute(&physical(i64bytes(&[2, 4]))).unwrap()["result"].bytes,
        i64bytes(&[8, 16])
    );
    let hg = graph(&[2], t::DType::I64);
    let hit = get(&c, &hg, &dense(&[2]), &l, &o);
    assert!(Arc::ptr_eq(&p1, &hit));
    drop(hit);
    drop(p1);
    drop(p3);
    let fourth = get(&c, &graph(&[5], t::DType::I64), &dense(&[5]), &l, &o);
    // p1 was touched last, so the idle 4-element plan is evicted.
    let p1_again = get(&c, &hg, &dense(&[2]), &l, &o);
    assert_eq!(c.stats().unwrap().hits, 2);
    let old_bytes = c.stats().unwrap().charged_bytes;
    assert_eq!(c.clear_idle().unwrap(), 0);
    assert_eq!(c.stats().unwrap().charged_bytes, old_bytes);
    drop(fourth);
    drop(p1_again);
    assert_eq!(c.clear_idle().unwrap(), 2);
    assert_eq!(c.stats().unwrap().charged_bytes, 0);
}
#[test]
fn concurrent_compilation_once_and_fresh_independent_native_feeds() {
    let c = Arc::new(TypedPlanCache::new(config(4, 1_000_000)).unwrap());
    let b = Arc::new(Barrier::new(8));
    let workers = (0..8)
        .map(|rank| {
            let c = Arc::clone(&c);
            let b = Arc::clone(&b);
            thread::spawn(move || {
                let g = graph(&[32], t::DType::I64);
                b.wait();
                let p = get(
                    &c,
                    &g,
                    &dense(&[32]),
                    &Default::default(),
                    &Default::default(),
                );
                let mut n = 0;
                for round in 0..17 {
                    let x: Vec<_> = (0..32)
                        .map(|i| (rank * 1000 + round * 32 + i) as i64)
                        .collect();
                    let expected = i64bytes(&x.iter().map(|x| x * 4).collect::<Vec<_>>());
                    let actual = p.execute(&physical(i64bytes(&x))).unwrap();
                    assert_eq!(actual["result"].bytes, expected);
                    n += 32;
                }
                n
            })
        })
        .collect::<Vec<_>>();
    let n: usize = workers.into_iter().map(|w| w.join().unwrap()).sum();
    let stats = c.stats().unwrap();
    assert_eq!(stats.compilations, 1);
    assert_eq!(stats.hits, 7);
    assert_eq!(stats.leased_entries, 0);
    println!(
        "concurrent immutable plan cache: {} native exact scalar outputs, 8 clients, 1 compilation",
        n
    );
}
#[test]
fn invalid_layout_key_and_input_rejections_do_not_reuse_stale_plans() {
    let c = TypedPlanCache::new(config(2, 1_000_000)).unwrap();
    let l = t::Limits::default();
    let o = TypedOptimizationOptions::default();
    let g = graph(&[2, 3], t::DType::Bool);
    let p = get(&c, &g, &dense(&[2, 3]), &l, &o);
    for invalid in [
        FeedLayout {
            strides: vec![3, -1],
            offset: 0,
            storage_elements: 6,
        },
        FeedLayout {
            strides: vec![i64::MAX, 1],
            offset: 0,
            storage_elements: 6,
        },
        FeedLayout {
            strides: vec![3],
            offset: 0,
            storage_elements: 6,
        },
        FeedLayout {
            strides: vec![3, 1],
            offset: usize::MAX,
            storage_elements: 6,
        },
    ] {
        assert!(c
            .specialize(
                &g,
                &BTreeMap::from([("x".into(), invalid)]),
                PlanProvider::CpuNative,
                &l,
                &o
            )
            .is_err());
    }
    assert!(p.execute(&physical(vec![0, 1, 0, 1, 2, 0])).is_err());
    assert!(p.execute(&physical(vec![0])).is_err());
    assert!(p.execute(&PhysicalFeeds::new()).is_err());
    assert_eq!(
        p.execute(&physical(vec![0, 1, 0, 1, 1, 0])).unwrap()["result"].bytes,
        [0; 6]
    );
    let mut malformed = g.clone();
    malformed.nodes[0].id = malformed.nodes[1].id.clone();
    assert!(c
        .specialize(&malformed, &dense(&[2, 3]), PlanProvider::CpuNative, &l, &o)
        .is_err());
    let empty = graph(&[4, 0], t::DType::F32);
    let e = get(&c, &empty, &dense(&[4, 0]), &l, &o);
    assert!(e.execute(&physical(vec![])).unwrap()["result"]
        .bytes
        .is_empty());
    assert_eq!(c.stats().unwrap().entries, 2);
    let small = TypedPlanCache::new(CacheCapacity {
        max_entries: 2,
        max_charged_bytes: 1_000_000,
        max_key_bytes: 32,
    })
    .unwrap();
    assert!(small
        .specialize(&g, &dense(&[2, 3]), PlanProvider::CpuNative, &l, &o)
        .is_err());
    assert_eq!(small.stats().unwrap().entries, 0);
}
