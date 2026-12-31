use aixr_execution_plan::{CancellationToken, ParallelConfig, PreparedExecution, WorkerConfig};
use aixr_graph::{
    execute,
    oracle::{compare_outputs, reference_outputs},
    schema::{FloatType, Graph, Limits, Scalar, TensorData, TensorSet},
};
fn cfg(workers: usize, tile_elements: usize) -> ParallelConfig {
    ParallelConfig {
        arena_budget: 1 << 20,
        scratch_budget: 1 << 16,
        tile_elements,
        workers: WorkerConfig {
            workers,
            queue_capacity: 2,
        },
    }
}
fn fixture() -> Graph {
    serde_json::from_slice(include_bytes!("../fixtures/reuse.axt.json")).unwrap()
}
fn exact(a: &TensorSet, b: &TensorSet) {
    assert_eq!(a.len(), b.len());
    for (id, x) in a {
        let y = &b[id];
        assert_eq!(x.shape, y.shape);
        assert_eq!(x.dtype, y.dtype);
        assert_eq!(x.data.len(), y.data.len());
        for (x, y) in x.data.iter().zip(&y.data) {
            let (x, y) = (x.value(), y.value());
            assert!(
                x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                "{id}: {x} != {y}"
            );
        }
    }
}
#[test]
fn reuse_three_runs_and_distinct_capacity() {
    let g = fixture();
    let l = Limits::default();
    let token = CancellationToken::new();
    let inputs = TensorSet::new();
    let mut p = PreparedExecution::new(&g, &l, cfg(3, 1)).unwrap();
    let mut d = PreparedExecution::new_distinct(&g, &l, cfg(3, 1)).unwrap();
    let distinct = d.execute(&inputs, &token).unwrap();
    let baseline = aixr_execution_plan::run(&g, &inputs, &l, 4096).unwrap();
    let native = execute(&g, &inputs, &l).unwrap();
    let oracle = reference_outputs(&g, &inputs, &l).unwrap();
    let mut ids = Vec::new();
    for run in 1..=3 {
        let r = p.execute(&inputs, &token).unwrap();
        exact(&r.outputs, &baseline.outputs);
        exact(&r.outputs, &native.outputs);
        assert!(compare_outputs(&r.outputs, &oracle, None).unwrap().passed);
        exact(&r.outputs, &distinct.outputs);
        assert_eq!(r.run_index, run);
        assert_eq!(r.evidence.arena_new_allocations_this_run, 0);
        assert_eq!(
            r.evidence.arena_lifetime_new_allocations,
            p.plan().slots.len() as u64
        );
        assert!(
            r.evidence.arena_physical_capacity_bytes
                < distinct.evidence.arena_physical_capacity_bytes
        );
        assert!(r.evidence.physical_slot_reassignments > 0);
        assert_eq!(distinct.evidence.physical_slot_reassignments, 0);
        assert!(r.evidence.scratch_peak_capacity_bytes > 0);
        assert!(r.evidence.scratch_peak_capacity_bytes <= r.evidence.scratch_preflight_bound_bytes);
        assert!(
            r.evidence.workers.distinct_workers_used > 0
                && r.evidence.workers.distinct_workers_used <= 3
        );
        assert_eq!(r.evidence.workers.tiles_executed, 20);
        assert_eq!(r.evidence.workers.lifetime_submitted, run * 20);
        assert!(r.evidence.workers.lifetime_peak_queued <= 2);
        assert!(!r.fallback_used);
        let allocs: Vec<_> = r.trace.iter().map(|t| t.allocation_id).collect();
        if run == 1 {
            ids = allocs;
        } else {
            assert_eq!(ids, allocs);
        }
        for t in &r.trace {
            assert_eq!(t.tiles_executed, if t.alias { 0 } else { 4 });
        }
    }
}
#[test]
fn input_refresh_after_failure_and_precancel() {
    let mut g = fixture();
    g.inputs[0].data = None;
    let l = Limits::default();
    let mut p = PreparedExecution::new(&g, &l, cfg(2, 3)).unwrap();
    let token = CancellationToken::new();
    assert!(p.execute(&TensorSet::new(), &token).is_err());
    let mut inputs = TensorSet::new();
    let mut prior = None;
    for offset in [0., 1., 3.] {
        inputs.insert(
            "A".into(),
            TensorData {
                shape: vec![2, 3],
                dtype: FloatType::F32,
                data: (0..6)
                    .map(|i| Scalar::from_value(i as f64 + offset))
                    .collect(),
            },
        );
        let r = p.execute(&inputs, &token).unwrap();
        exact(&r.outputs, &execute(&g, &inputs, &l).unwrap().outputs);
        if let Some(old) = prior {
            assert_ne!(
                old,
                r.outputs["V"]
                    .data
                    .iter()
                    .map(|s| s.value())
                    .collect::<Vec<_>>()
            );
        }
        prior = Some(
            r.outputs["V"]
                .data
                .iter()
                .map(|s| s.value())
                .collect::<Vec<_>>(),
        );
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(p
            .execute(&inputs, &cancelled)
            .unwrap_err()
            .to_string()
            .contains("cancelled"));
    }
}
#[test]
fn budget_validation_and_unsupported() {
    let g = fixture();
    let l = Limits::default();
    let mut c = cfg(3, 2);
    c.tile_elements = 0;
    assert!(PreparedExecution::new(&g, &l, c).is_err());
    let mut c = cfg(3, 2);
    c.arena_budget = 1;
    assert!(PreparedExecution::new(&g, &l, c).is_err());
    let mut c = cfg(3, 2);
    c.scratch_budget = 15;
    assert!(PreparedExecution::new(&g, &l, c).is_err());
    c.scratch_budget = 16;
    let mut p = PreparedExecution::new(&g, &l, c).unwrap();
    let r = p
        .execute(&TensorSet::new(), &CancellationToken::new())
        .unwrap();
    assert_eq!(r.evidence.scratch_preflight_bound_bytes, 16);
    let mut bad = g.clone();
    bad.nodes[0].op = aixr_graph::schema::Operation::Exp;
    assert!(PreparedExecution::new(&bad, &l, c).is_err());
}
fn custom(dt: &str, m: usize, k: usize, n: usize) -> (Graph, Vec<f64>, Vec<f64>) {
    let av: Vec<_> = (0..m * k)
        .map(|i| ((i * 17) % 19) as f64 / 4. - 2.)
        .collect();
    let bv: Vec<_> = (0..k * n)
        .map(|i| ((i * 13) % 23) as f64 / 8. - 1.)
        .collect();
    let g=serde_json::from_value(serde_json::json!({"version":1,
        "inputs":[{"id":"a","shape":[m,k],"dtype":dt,"data":av},{"id":"b","shape":[k,n],"dtype":dt,"data":bv},
        {"id":"scale","shape":[],"dtype":dt,"data":[2.]},{"id":"bias","shape":[n],"dtype":dt,"data":vec![1.;n]}],
        "nodes":[{"id":"p","op":"matmul","inputs":["a","b"]},{"id":"s","op":"sub","inputs":["p","bias"]},{"id":"m","op":"mul","inputs":["s","scale"]},{"id":"d","op":"div","inputs":["m","scale"]},{"id":"r","op":"relu","inputs":["d"]},{"id":"out","op":"cast","inputs":["r"],"attrs":{"dtype":if dt=="f32"{"f64"}else{"f32"}}}],"outputs":["out","p"]})).unwrap();
    (g, av, bv)
}
#[test]
fn independent_math_odd_dims_zero_k_and_workers() {
    let l = Limits::default();
    let inputs = TensorSet::new();
    let token = CancellationToken::new();
    for dt in ["f32", "f64"] {
        for (m, k, n) in [(1, 3, 7), (7, 11, 9), (9, 0, 5), (0, 7, 5)] {
            let (g, av, bv) = custom(dt, m, k, n);
            let mut expected = Vec::new();
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.;
                    for p in 0..k {
                        acc += av[i * k + p] * bv[p * n + j];
                    }
                    expected.push(acc);
                }
            }
            let native = execute(&g, &inputs, &l).unwrap();
            for workers in [1, 3] {
                for tile in [1, 13] {
                    let mut p = PreparedExecution::new(&g, &l, cfg(workers, tile)).unwrap();
                    let r = p.execute(&inputs, &token).unwrap();
                    exact(&r.outputs, &native.outputs);
                    assert_eq!(
                        r.outputs["p"]
                            .data
                            .iter()
                            .map(|s| s.value())
                            .collect::<Vec<_>>(),
                        expected
                    );
                    assert_eq!(
                        r.outputs["out"]
                            .data
                            .iter()
                            .map(|s| s.value())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|&x| (x - 1.).max(0.))
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}
#[test]
fn cancellation_during_large_execution_and_recovery() {
    let (g, _, _) = custom("f32", 64, 127, 65);
    let l = Limits::default();
    let mut p = PreparedExecution::new(&g, &l, cfg(2, 32)).unwrap();
    let t = CancellationToken::new();
    let t2 = t.clone();
    let h = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(1));
        t2.cancel();
    });
    let r = p.execute(&TensorSet::new(), &t);
    h.join().unwrap();
    assert!(r.unwrap_err().to_string().contains("cancelled"));
    let r = p
        .execute(&TensorSet::new(), &CancellationToken::new())
        .unwrap();
    assert_eq!(r.run_index, 1);
    assert_eq!(r.evidence.arena_new_allocations_this_run, 0);
    exact(
        &r.outputs,
        &execute(&g, &TensorSet::new(), &l).unwrap().outputs,
    );
}

#[test]
fn actual_parallel_cli() {
    let binary = env!("CARGO_BIN_EXE_aixr-execution-plan");
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/reuse.axt.json");
    let output = std::process::Command::new(binary)
        .args(["run-parallel", path, "4096", "512", "2", "1"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let r: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(r["device"], "cpu:parallel_host_arena");
    assert_eq!(r["fallback_used"], false);
    assert_eq!(r["evidence"]["workers"]["tiles_executed"], 20);
    let output = std::process::Command::new(binary)
        .args(["verify-parallel", path, "4096", "512", "2", "1"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let r: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(r["passed"], true);
}

#[test]
fn duplicate_input_alias_and_ieee_categories() {
    let g:Graph=serde_json::from_str(r#"{"version":1,"inputs":[{"id":"a","shape":[2,3],"dtype":"f32","data":["nan","+inf","-inf",-0.0,0.0,-2.0]}],"nodes":[{"id":"view","op":"reshape","inputs":["a"],"attrs":{"shape":[6]}},{"id":"d","op":"add","inputs":["a","a"]},{"id":"r","op":"relu","inputs":["d"]},{"id":"c","op":"contiguous","inputs":["r"]}],"outputs":["a","view","r","c"]}"#).unwrap();
    let l = Limits::default();
    let mut p = PreparedExecution::new(&g, &l, cfg(3, 1)).unwrap();
    let r = p
        .execute(&TensorSet::new(), &CancellationToken::new())
        .unwrap();
    exact(
        &r.outputs,
        &aixr_execution_plan::run(&g, &TensorSet::new(), &l, 4096)
            .unwrap()
            .outputs,
    );
    exact(
        &r.outputs,
        &execute(&g, &TensorSet::new(), &l).unwrap().outputs,
    );
    assert_eq!(p.plan().values["a"].slot, p.plan().values["view"].slot);
    assert_ne!(p.plan().values["a"].slot, p.plan().values["r"].slot);
    assert_eq!(p.plan().values["r"].slot, p.plan().values["c"].slot);
    assert_eq!(r.outputs["a"].data[3].value().to_bits(), (-0_f64).to_bits());
    assert_eq!(r.outputs["r"].data[3].value().to_bits(), 0);
}
