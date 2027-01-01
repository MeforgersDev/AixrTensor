use aixr_cpu_opt::{
    CpuTopology, HierarchicalConfig, KernelPolicy, TopologyPolicy, WeightSource, WorkerPlacement,
};
use aixr_runtime::mixed_cpu::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Barrier,
};
fn values(n: usize, mut seed: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) % 32767) as f32 / 8192. - 2.
        })
        .collect()
}
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn graph(width: usize) -> MixedGraph {
    let weight = GraphWeight {
        k: width,
        n: width,
        format: WeightFormat::F32,
    };
    let post_ops = vec![
        LinearPostOp::Bias(vec![-0.125]),
        LinearPostOp::Relu,
        LinearPostOp::Scale(vec![0.5]),
    ];
    MixedGraph {
        inputs: vec![GraphValue {
            width,
            storage: GraphStorage::F32,
        }],
        weights: vec![weight, weight],
        nodes: vec![
            MixedOp::Linear {
                input: 0,
                weight: 0,
                post_ops: post_ops.clone(),
            },
            MixedOp::Linear {
                input: 0,
                weight: 1,
                post_ops,
            },
            MixedOp::Add { left: 1, right: 2 },
            MixedOp::Alias { input: 3 },
        ],
        outputs: vec![1, 2, 4],
    }
}
fn oracle(a: &[f32], b: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    (0..rows * n)
        .map(|q| {
            let r = q / n;
            let c = q % n;
            let mut out = 0f32;
            for p in 0..k {
                out += a[r * k + p] * b[p * n + c]
            }
            out -= 0.125;
            if out <= 0. {
                out = 0.
            }
            out * 0.5
        })
        .collect()
}
fn config() -> MixedHostConfig {
    MixedHostConfig {
        owned_payload_bytes: 2 << 20,
        weight_cache: WeightCacheLimits {
            payload_bytes: 1 << 16,
            max_packs: 4,
            ..Default::default()
        },
        max_sessions: 8,
        max_inflight_jobs: 8,
        max_retained_results: 8,
    }
}
fn limits() -> MixedLimits {
    MixedLimits {
        arena_capacity_bytes: 1 << 15,
        output_capacity_bytes: 1 << 14,
        max_rows: 80,
        tile_elements: 257,
        ..Default::default()
    }
}
fn native(workers: usize) -> NativeHostConfig {
    NativeHostConfig {
        primitive_capacity_bytes: 1 << 15,
        max_primitives: 16,
        workers,
        hierarchy: HierarchicalConfig {
            outer_k: 31,
            inner_k: 7,
            vectors_per_n_panel: 2,
        },
        max_worker_scratch_bytes: 31 * 4 * 12,
        ..Default::default()
    }
}
#[test]
fn bound_shared_native_packs_and_compilation_across_sessions_nodes_runs() {
    let width = 23;
    let weights = values(width * width, 4);
    let runtime = Arc::new(MixedHostRuntime::new_with_primitives(config(), native(3)).unwrap());
    let h = runtime
        .publish_weight(
            5,
            1,
            WeightSource::F32 {
                k: width,
                n: width,
                values: &weights,
            },
            KernelPolicy::Auto,
        )
        .unwrap();
    let a = runtime
        .open_bound_session(graph(width), limits(), &[h, h])
        .unwrap();
    let b = runtime
        .open_bound_session(graph(width), limits(), &[h, h])
        .unwrap();
    assert_eq!(runtime.purge_idle_weights().unwrap(), 0);
    let initial = runtime.stats().unwrap();
    assert_eq!(initial.actual_weight_cache.unwrap().retained_packs, 1);
    assert_eq!(initial.actual_weight_cache.unwrap().leased_packs, 1);
    assert_eq!(initial.actual_weight_cache.unwrap().repacks, 1);
    let barrier = Arc::new(Barrier::new(2));
    let rows = 11;
    let mut tasks = Vec::new();
    for (session, seed) in [(a, 11), (b, 29)] {
        let r = runtime.clone();
        let gate = barrier.clone();
        let input = values(rows * width, seed);
        let reference = oracle(&input, &weights, rows, width, width);
        tasks.push(std::thread::spawn(move || {
            let x = bytes(&input);
            gate.wait();
            let result = r
                .run_bound(session, rows, &[&x], &AtomicBool::new(false))
                .unwrap();
            for index in [0, 1] {
                assert_eq!(result.outputs()[index].f32_values().unwrap(), reference);
            }
            assert_eq!(
                result.outputs()[2].f32_values().unwrap(),
                reference.iter().map(|x| x + x).collect::<Vec<_>>()
            );
            let e = result.evidence();
            assert_eq!(e.node_dispatches, 3);
            assert_eq!(e.compiled_workers, 6);
            assert_eq!(e.compiled_linear_hits + e.compiled_linear_misses, 2);
            assert!(e.compiled_inner_k_panels > e.compiled_outer_k_panels);
            assert!(e.compiled_decoded_left_scalars > 0);
            assert_eq!(
                e.worker_scratch_capacity_bytes,
                native(3).scratch_reservation_bytes().unwrap()
            );
            assert_eq!(e.dense_conversion_bytes, 0);
            assert_eq!(e.fused_post_ops, rows * width * 2 * 3);
            e
        }));
    }
    let e = tasks
        .into_iter()
        .map(|t| t.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(e.iter().map(|x| x.compiled_linear_misses).sum::<usize>(), 1);
    assert_eq!(e.iter().map(|x| x.compiled_linear_hits).sum::<usize>(), 3);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.actual_primitives.unwrap().compilations, 1);
    assert_eq!(stats.actual_weight_cache.unwrap().repacks, 1);
    assert_eq!(stats.reserved_worker_scratch_bytes, 0);
    assert_eq!(stats.actual_worker_scratch_bytes, 0);
    assert!(
        stats.peak_actual_worker_scratch_bytes >= native(3).scratch_reservation_bytes().unwrap()
    );
    assert!(stats.peak_worker_scratch_bytes >= native(3).scratch_reservation_bytes().unwrap());
    assert_eq!(
        stats.current_reserved_bytes,
        config().weight_cache.payload_bytes
            + native(3).primitive_capacity_bytes
            + 2 * limits().arena_capacity_bytes
    );
    let x = values(7 * width, 5);
    let x_bytes = bytes(&x);
    let res = runtime
        .run_bound(a, 7, &[&x_bytes], &AtomicBool::new(false))
        .unwrap();
    assert_eq!(res.evidence().compiled_linear_misses, 1);
    assert_eq!(res.evidence().compiled_linear_hits, 1);
    assert_eq!(
        res.outputs()[0].f32_values().unwrap(),
        oracle(&x, &weights, 7, width, width)
    );
    assert!(runtime
        .run(a, 7, &[&x_bytes], &[h, h], &AtomicBool::new(false))
        .is_err());
    runtime.invalidate_primitives().unwrap();
    let again = runtime
        .run_bound(a, 7, &[&x_bytes], &AtomicBool::new(false))
        .unwrap();
    assert_eq!(again.evidence().compiled_linear_misses, 1);
    assert_eq!(again.outputs()[0].bytes, res.outputs()[0].bytes);
    let changed = values(width * width, 29);
    let newer = runtime
        .publish_weight(
            5,
            2,
            WeightSource::F32 {
                k: width,
                n: width,
                values: &changed,
            },
            KernelPolicy::Auto,
        )
        .unwrap();
    assert!(runtime
        .run_bound(a, 7, &[&x_bytes], &AtomicBool::new(false))
        .is_err());
    assert_eq!(
        runtime
            .stats()
            .unwrap()
            .actual_weight_cache
            .unwrap()
            .retired_packs,
        1
    );
    let c = runtime
        .open_bound_session(graph(width), limits(), &[newer, newer])
        .unwrap();
    let changed_result = runtime
        .run_bound(c, 7, &[&x_bytes], &AtomicBool::new(false))
        .unwrap();
    assert_eq!(
        changed_result.outputs()[0].f32_values().unwrap(),
        oracle(&x, &changed, 7, width, width)
    );
    runtime.close_session(a).unwrap();
    runtime.close_session(b).unwrap();
    assert_eq!(runtime.purge_idle_weights().unwrap(), 1);
    runtime.close_session(c).unwrap();
    assert_eq!(runtime.purge_idle_weights().unwrap(), 1);
    assert_eq!(
        runtime
            .stats()
            .unwrap()
            .actual_weight_cache
            .unwrap()
            .retained_packs,
        0
    );
    drop(res);
    drop(again);
    drop(changed_result);
    assert_eq!(runtime.stats().unwrap().result_count, 0);
    println!("duplicate weight slots across two scoped jobs: 1 pack, 1 primitive compilation, 3 cloned cache hits; pinned old generation released on final session close; exact {} values",rows*width*3*2+7*width*3*3);
}
#[test]
fn shared_scratch_pressure_rejects_before_dispatch_and_recovers_cleanly() {
    let width = 9;
    let w = values(width * width, 7);
    let native_cfg = native(2);
    let small_limits = MixedLimits {
        arena_capacity_bytes: 2048,
        output_capacity_bytes: 512,
        max_rows: 8,
        ..limits()
    };
    let cap = config().weight_cache.payload_bytes
        + native_cfg.primitive_capacity_bytes
        + small_limits.arena_capacity_bytes
        + small_limits.output_capacity_bytes;
    let r = MixedHostRuntime::new_with_primitives(
        MixedHostConfig {
            owned_payload_bytes: cap,
            ..config()
        },
        native_cfg.clone(),
    )
    .unwrap();
    let h = r
        .publish_weight(
            1,
            1,
            WeightSource::F32 {
                k: width,
                n: width,
                values: &w,
            },
            KernelPolicy::Scalar,
        )
        .unwrap();
    let session = r
        .open_bound_session(graph(width), small_limits, &[h, h])
        .unwrap();
    let a = bytes(&values(width, 9));
    let cancel = AtomicBool::new(false);
    assert!(r.run_bound(session, 1, &[&a], &cancel).is_err());
    let s = r.stats().unwrap();
    assert_eq!(s.result_count, 0);
    assert_eq!(s.inflight_jobs, 0);
    assert_eq!(s.reserved_worker_scratch_bytes, 0);
    assert_eq!(s.actual_primitives.unwrap().compilations, 0);
    let good = MixedHostRuntime::new_with_primitives(
        MixedHostConfig {
            owned_payload_bytes: cap + native_cfg.scratch_reservation_bytes().unwrap(),
            ..config()
        },
        native_cfg,
    )
    .unwrap();
    let h = good
        .publish_weight(
            1,
            1,
            WeightSource::F32 {
                k: width,
                n: width,
                values: &w,
            },
            KernelPolicy::Scalar,
        )
        .unwrap();
    let session = good
        .open_bound_session(graph(width), small_limits, &[h, h])
        .unwrap();
    cancel.store(true, Ordering::Release);
    assert!(good.run_bound(session, 1, &[&a], &cancel).is_err());
    cancel.store(false, Ordering::Release);
    assert!(good.run_bound(session, 1, &[&[]], &cancel).is_err());
    let actual = good.run_bound(session, 1, &[&a], &cancel).unwrap();
    assert_eq!(
        actual.outputs()[0].f32_values().unwrap(),
        oracle(&values(width, 9), &w, 1, width, width)
    );
    assert_eq!(good.stats().unwrap().reserved_worker_scratch_bytes, 0);
    assert_eq!(good.stats().unwrap().inflight_jobs, 0);
    good.close_session(session).unwrap();
    drop(good);
    let after = actual.retained_budget().unwrap();
    assert_eq!(after.current_reserved_bytes, 3 * width * 4);
    assert_eq!(after.reserved_primitive_capacity_bytes, 0);
    assert_eq!(after.reserved_worker_scratch_bytes, 0);
    assert_eq!(after.actual_worker_scratch_bytes, 0);
}
#[test]
fn real_compiled_workers_verify_cpu_placement_where_supported() {
    let top = match CpuTopology::discover() {
        Ok(x) => x,
        Err(_) => {
            let unsupported = NativeHostConfig {
                placement: WorkerPlacement::Pinned(vec![0]),
                ..native(1)
            };
            assert!(MixedHostRuntime::new_with_primitives(config(), unsupported).is_err());
            return;
        }
    };
    let workers = top.allowed.len().min(3);
    let selected = top
        .select_workers(workers, TopologyPolicy::FirstAllowed)
        .unwrap();
    let native = native(workers)
        .with_topology(TopologyPolicy::FirstAllowed)
        .unwrap();
    let width = 17;
    let rows = 7;
    let w = values(width * width, 7);
    let x = values(rows * width, 9);
    let r = MixedHostRuntime::new_with_primitives(config(), native).unwrap();
    let h = r
        .publish_weight(
            1,
            1,
            WeightSource::F32 {
                k: width,
                n: width,
                values: &w,
            },
            KernelPolicy::Auto,
        )
        .unwrap();
    let session = r
        .open_bound_session(graph(width), limits(), &[h, h])
        .unwrap();
    let result = r
        .run_bound(session, rows, &[&bytes(&x)], &AtomicBool::new(false))
        .unwrap();
    assert_eq!(
        result.evidence().compiled_verified_pinned_workers,
        2 * workers
    );
    assert_eq!(
        result.outputs()[0].f32_values().unwrap(),
        oracle(&x, &w, rows, width, width)
    );
    // Caller affinity was not changed by any worker.
    assert_eq!(CpuTopology::discover().unwrap(), top);
    println!(
        "verified CPU workers {selected:?}, exact {} values",
        rows * width * 3
    );
}
