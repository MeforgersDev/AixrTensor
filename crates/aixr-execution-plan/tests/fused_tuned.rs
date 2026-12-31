use aixr_execution_plan::{
    fusion_constant_ids, CancellationToken, KernelPolicy, PackedExecutionOptions, ParallelConfig,
    PreparedExecution, PreparedPackedConfig, ResidentAlgorithm, ResidentTuneConfig, WorkerConfig,
};
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{FloatType, Graph, Limits, Scalar, TensorData, TensorSet},
};
use serde_json::json;

fn data(count: usize, seed: usize) -> Vec<f64> {
    (0..count)
        .map(|i| ((i * 13 + seed * 7) % 67) as f64 / 32. - 1.)
        .collect()
}

fn graph(dt: FloatType, m: usize, k: usize, n: usize, retained: bool) -> Graph {
    let outputs = if retained { vec!["z", "p"] } else { vec!["z"] };
    serde_json::from_value(json!({
        "version":1,"inputs":[
            {"id":"a","shape":[m,k],"dtype":dt},
            {"id":"w","shape":[k,n],"dtype":dt,"data":data(k*n,9)},
            {"id":"bias","shape":[n],"dtype":dt,"data":data(n,2)},
            {"id":"scale","shape":[],"dtype":dt,"data":[-1.375]}
        ],"nodes":[
            {"id":"z","op":"relu","inputs":["s"]},
            {"id":"p","op":"matmul","inputs":["a","w"]},
            {"id":"q","op":"add","inputs":["bias","p"]},
            {"id":"s","op":"mul","inputs":["q","scale"]}
        ],"outputs":outputs
    }))
    .unwrap()
}
fn inputs(dt: FloatType, m: usize, k: usize, seed: usize) -> TensorSet {
    [(
        "a".into(),
        TensorData {
            shape: vec![m, k],
            dtype: dt,
            data: data(m * k, seed).into_iter().map(Scalar::Number).collect(),
        },
    )]
    .into_iter()
    .collect()
}
fn cfg(tile: usize) -> ParallelConfig {
    ParallelConfig {
        arena_budget: 1 << 20,
        scratch_budget: 1 << 17,
        tile_elements: tile,
        workers: WorkerConfig {
            workers: 2,
            queue_capacity: 4,
        },
    }
}
fn pack() -> PreparedPackedConfig {
    PreparedPackedConfig {
        max_cache_bytes: 1 << 20,
        kernel: KernelPolicy::Auto,
    }
}
fn exact(a: &TensorSet, b: &TensorSet) {
    assert_eq!(a.len(), b.len());
    for (id, x) in a {
        let y = &b[id];
        assert_eq!(x.shape, y.shape);
        assert_eq!(x.dtype, y.dtype);
        for (a, b) in x.data.iter().zip(&y.data) {
            let a = a.value();
            let b = b.value();
            assert!(
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                "{id} actual={a} expected={b}"
            );
        }
    }
}

#[test]
fn optimized_single_dispatch_exact_oracle_reuse_and_resource_reduction() {
    let l = Limits::default();
    let mut total = 0;
    for dt in [FloatType::F32, FloatType::F64] {
        for (m, k, n) in [
            (11, 129, 19),
            (7, 33, 17),
            (1, 1, 1),
            (0, 5, 19),
            (3, 0, 17),
            (3, 5, 0),
        ] {
            let g = graph(dt, m, k, n, false);
            assert_eq!(fusion_constant_ids(&g, &l).unwrap().len(), 2);
            for tile in [3, 32, 127, 999] {
                let mut p = PreparedExecution::new_packed_optimized(
                    &g,
                    &l,
                    cfg(tile),
                    pack(),
                    PackedExecutionOptions {
                        algorithm: ResidentAlgorithm::Blocked { block_k: 32 },
                        fuse_epilogues: true,
                        tuning: None,
                    },
                )
                .unwrap();
                let mut baseline =
                    PreparedExecution::new_packed(&g, &l, cfg(tile), pack()).unwrap();
                for run in 1..=3 {
                    let input = inputs(dt, m, k, run);
                    let result = p.execute(&input, &CancellationToken::new()).unwrap();
                    let old = baseline.execute(&input, &CancellationToken::new()).unwrap();
                    exact(&result.outputs, &old.outputs);
                    let reference = reference_outputs(&g, &input, &l).unwrap();
                    assert!(
                        compare_outputs(&result.outputs, &reference, None)
                            .unwrap()
                            .passed
                    );
                    assert_eq!(result.trace.len(), 1);
                    assert_eq!(result.trace[0].id, "z");
                    assert_eq!(result.trace[0].route, "resident_rhs_fused_epilogue");
                    assert_eq!(result.evidence.fused_post_ops, 3);
                    assert_eq!(result.evidence.fused_post_op_values, m * n * 3);
                    assert_eq!(
                        result.evidence.epilogue_constant_capacity_bytes,
                        (n + 1) * 8
                    );
                    assert_eq!(result.evidence.arena_new_allocations_this_run, 0);
                    assert_eq!(result.run_index, run);
                    assert_eq!(
                        result.evidence.workers.tiles_executed,
                        (m * n).div_ceil(tile)
                    );
                    assert_eq!(
                        old.evidence.workers.tiles_executed,
                        4 * (m * n).div_ceil(tile)
                    );
                    assert!(
                        result.evidence.arena_physical_capacity_bytes
                            <= old.evidence.arena_physical_capacity_bytes
                    );
                    assert!(
                        result.evidence.scratch_peak_capacity_bytes
                            <= result.evidence.scratch_preflight_bound_bytes
                    );
                    total += m * n;
                }
            }
        }
    }
    println!("fused graph exact native outputs={total}");
}

#[test]
fn retained_or_multiuse_values_are_not_eliminated() {
    let l = Limits::default();
    let mut g = graph(FloatType::F32, 3, 5, 9, true);
    let inputs = inputs(FloatType::F32, 3, 5, 4);
    let mut p = PreparedExecution::new_packed_optimized(
        &g,
        &l,
        cfg(8),
        pack(),
        PackedExecutionOptions {
            fuse_epilogues: true,
            ..PackedExecutionOptions::default()
        },
    )
    .unwrap();
    let result = p.execute(&inputs, &CancellationToken::new()).unwrap();
    assert_eq!(result.trace.len(), 4);
    assert_eq!(result.evidence.fused_post_ops, 0);
    assert!(result.outputs.contains_key("p"));
    g.outputs = vec!["z".into()];
    // Additional unobserved consumer still prevents elimination.
    g.nodes
        .push(serde_json::from_value(json!({"id":"other","op":"neg","inputs":["p"]})).unwrap());
    let mut p = PreparedExecution::new_packed_optimized(
        &g,
        &l,
        cfg(8),
        pack(),
        PackedExecutionOptions {
            fuse_epilogues: true,
            ..PackedExecutionOptions::default()
        },
    )
    .unwrap();
    let result = p.execute(&inputs, &CancellationToken::new()).unwrap();
    assert_eq!(result.trace.len(), 5);
    assert_eq!(result.evidence.fused_post_ops, 0);
}

#[test]
fn tuner_reused_real_worker_tiles_multiple_runs_and_budget_rejection() {
    let l = Limits::default();
    let (m, k, n) = (7, 33, 19);
    let dt = FloatType::F32;
    let g = graph(dt, m, k, n, false);
    let options = PackedExecutionOptions {
        algorithm: ResidentAlgorithm::MultiRow,
        fuse_epilogues: true,
        tuning: Some(ResidentTuneConfig {
            max_entries: 16,
            max_tuning_scalar_terms: 1_000_000,
            max_trial_scratch_bytes: 4096,
            warmups: 1,
            samples: 3,
        }),
    };
    let mut p = PreparedExecution::new_packed_optimized(&g, &l, cfg(37), pack(), options).unwrap();
    let mut baseline = PreparedExecution::new_packed(&g, &l, cfg(37), pack()).unwrap();
    for run in 1..=2 {
        let input = inputs(dt, m, k, run);
        let result = p.execute(&input, &CancellationToken::new()).unwrap();
        exact(
            &result.outputs,
            &baseline
                .execute(&input, &CancellationToken::new())
                .unwrap()
                .outputs,
        );
        let tiles = (m * n).div_ceil(37);
        assert_eq!(result.evidence.tuner_hits, if run == 1 { 0 } else { tiles });
        assert_eq!(
            result.evidence.tuner_misses,
            if run == 1 { tiles } else { 0 }
        );
        assert_eq!(result.evidence.tuner_scratch_reservation_bytes, 4096);
    }
    let mut tiny = cfg(37);
    tiny.scratch_budget = 4095;
    assert!(PreparedExecution::new_packed_optimized(&g, &l, tiny, pack(), options).is_err());
    let mut too_small = pack();
    too_small.max_cache_bytes = 8;
    assert!(PreparedExecution::new_packed_optimized(&g, &l, cfg(37), too_small, options).is_err());
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(p.execute(&inputs(dt, m, k, 9), &cancel).is_err());
    let result = p
        .execute(&inputs(dt, m, k, 10), &CancellationToken::new())
        .unwrap();
    assert_eq!(result.run_index, 3);
    assert_eq!(result.evidence.tuner_misses, 0);
}
