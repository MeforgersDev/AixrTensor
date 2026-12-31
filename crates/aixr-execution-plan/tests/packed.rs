use aixr_execution_plan::{
    CancellationToken, KernelPolicy, ParallelConfig, PreparedExecution, PreparedPackedConfig,
    WorkerConfig,
};
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{FloatType, Graph, Limits, Scalar, TensorData, TensorSet},
};
use serde_json::json;

fn data(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 17 + seed * 11) % 31) as f64 / 16. - 1.)
        .collect()
}
fn fixture(m: usize, k: usize, n: usize, dt: FloatType) -> Graph {
    serde_json::from_value(json!({"version":1,"inputs":[
        {"id":"a","shape":[m,k],"dtype":dt},
        {"id":"w","shape":[k,n],"dtype":dt,"data":data(k*n,7)},
        {"id":"bias","shape":[n],"dtype":dt,"data":data(n,2)},
        {"id":"external","shape":[k,n],"dtype":dt}
    ],"nodes":[
        {"id":"p","op":"matmul","inputs":["a","w"]},
        {"id":"q","op":"matmul","inputs":["a","w"]},
        {"id":"d","op":"matmul","inputs":["a","external"]},
        {"id":"s","op":"add","inputs":["p","bias"]},
        {"id":"z","op":"relu","inputs":["s"]}
    ],"outputs":["p","q","d","z","w"]}))
    .unwrap()
}
fn inputs(m: usize, k: usize, n: usize, dt: FloatType, seed: usize) -> TensorSet {
    [("a", [m, k]), ("external", [k, n])]
        .into_iter()
        .map(|(id, shape)| {
            (
                id.into(),
                TensorData {
                    shape: shape.to_vec(),
                    dtype: dt,
                    data: data(shape[0] * shape[1], seed)
                        .into_iter()
                        .map(Scalar::Number)
                        .collect(),
                },
            )
        })
        .collect()
}
fn cfg(tile: usize, workers: usize) -> ParallelConfig {
    ParallelConfig {
        arena_budget: 1 << 20,
        scratch_budget: 1 << 16,
        tile_elements: tile,
        workers: WorkerConfig {
            workers,
            queue_capacity: workers * 2,
        },
    }
}
fn packed(bytes: usize, policy: KernelPolicy) -> PreparedPackedConfig {
    PreparedPackedConfig {
        max_cache_bytes: bytes,
        kernel: policy,
    }
}
fn exact(a: &TensorSet, b: &TensorSet) {
    assert_eq!(a.len(), b.len());
    for (id, x) in a {
        let y = &b[id];
        assert_eq!(x.shape, y.shape);
        assert_eq!(x.dtype, y.dtype);
        for (x, y) in x.data.iter().zip(&y.data) {
            assert_eq!(x.value().to_bits(), y.value().to_bits(), "{id}");
        }
    }
}
#[test]
fn shared_weight_cache_owned_once_and_reused_on_real_graph_with_external_refresh() {
    let limits = Limits::default();
    for dt in [FloatType::F32, FloatType::F64] {
        for (m, k, n) in [(2, 5, 17), (7, 33, 19), (2, 0, 16), (0, 5, 16), (3, 5, 0)] {
            let graph = fixture(m, k, n, dt);
            for (tile, workers) in [(1, 1), (3, 2), (32, 3), (127, 2)] {
                let mut p = PreparedExecution::new_packed(
                    &graph,
                    &limits,
                    cfg(tile, workers),
                    packed(1 << 20, KernelPolicy::Auto),
                )
                .unwrap();
                let mut scalar =
                    PreparedExecution::new(&graph, &limits, cfg(tile, workers)).unwrap();
                for run in 1..=3 {
                    let ins = inputs(m, k, n, dt, run + 11);
                    let r = p.execute(&ins, &CancellationToken::new()).unwrap();
                    let old = scalar.execute(&ins, &CancellationToken::new()).unwrap();
                    exact(&r.outputs, &old.outputs);
                    assert!(
                        compare_outputs(
                            &r.outputs,
                            &reference_outputs(&graph, &ins, &limits).unwrap(),
                            None
                        )
                        .unwrap()
                        .passed
                    );
                    assert_eq!(r.run_index, run);
                    assert_eq!(r.evidence.resident_rhs_count, 1);
                    assert_eq!(
                        r.evidence.resident_rhs_allocations,
                        usize::from(k != 0 && n != 0)
                    );
                    assert_eq!(r.evidence.resident_rhs_cache_allocations_this_run, 0);
                    assert_eq!(r.evidence.arena_new_allocations_this_run, 0);
                    let width = if dt == FloatType::F32 { 8 } else { 4 };
                    assert_eq!(
                        r.evidence.resident_rhs_capacity_bytes,
                        n.div_ceil(width) * k * width * dt.byte_size()
                    );
                    assert_eq!(
                        r.evidence.packed_simd_groups * width + r.evidence.packed_scalar_elements,
                        2 * m * n
                    );
                    assert!(
                        r.evidence.scratch_peak_capacity_bytes
                            <= r.evidence.scratch_preflight_bound_bytes
                    );
                    assert_eq!(
                        r.trace.iter().find(|t| t.id == "d").unwrap().route,
                        "arena_scalar"
                    );
                    assert!(r
                        .trace
                        .iter()
                        .find(|t| t.id == "p")
                        .unwrap()
                        .route
                        .starts_with("resident_rhs_"));
                    assert!(!r.fallback_used);
                }
            }
        }
    }
}
#[test]
fn budgets_policy_validation_and_no_override_or_partial_publish() {
    let graph = fixture(3, 9, 17, FloatType::F32);
    let limits = Limits::default();
    let bytes = 9 * 24 * 4;
    assert!(PreparedExecution::new_packed(
        &graph,
        &limits,
        cfg(32, 2),
        packed(bytes - 1, KernelPolicy::Auto)
    )
    .is_err());
    assert!(PreparedExecution::new_packed(
        &graph,
        &limits,
        cfg(32, 2),
        packed(bytes, KernelPolicy::Avx2Fma)
    )
    .is_err());
    let mut p = PreparedExecution::new_packed(
        &graph,
        &limits,
        cfg(32, 2),
        packed(bytes, KernelPolicy::Scalar),
    )
    .unwrap();
    let mut ins = inputs(3, 9, 17, FloatType::F32, 1);
    ins.insert(
        "w".into(),
        TensorData {
            shape: vec![9, 17],
            dtype: FloatType::F32,
            data: vec![Scalar::Number(0.); 9 * 17],
        },
    );
    assert!(p.execute(&ins, &CancellationToken::new()).is_err());
    ins.remove("w");
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(p.execute(&ins, &cancel).is_err());
    let r = p.execute(&ins, &CancellationToken::new()).unwrap();
    assert_eq!(r.run_index, 1);
    assert_eq!(r.evidence.packed_simd_groups, 0);
    assert_eq!(r.evidence.packed_scalar_elements, 102);
    assert_eq!(r.evidence.resident_rhs_capacity_bytes, bytes);
    let mut no = graph.clone();
    no.inputs.iter_mut().find(|i| i.id == "w").unwrap().data = None;
    assert!(PreparedExecution::new_packed(
        &no,
        &limits,
        cfg(32, 2),
        packed(bytes, KernelPolicy::Auto)
    )
    .is_err());
    let mut low = limits.clone();
    low.max_scalar_work = 1;
    assert!(PreparedExecution::new_packed(
        &graph,
        &low,
        cfg(32, 2),
        packed(bytes, KernelPolicy::Auto)
    )
    .is_err());
}
#[test]
fn actual_cli_packed_verification() {
    let graph = fixture(2, 3, 9, FloatType::F32);
    let path =
        std::env::temp_dir().join(format!("aixr-packed-{}-fixture.json", std::process::id()));
    let ipath = path.with_extension("inputs.json");
    std::fs::write(&path, serde_json::to_vec(&graph).unwrap()).unwrap();
    std::fs::write(
        &ipath,
        serde_json::to_vec(&inputs(2, 3, 9, FloatType::F32, 5)).unwrap(),
    )
    .unwrap();
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-execution-plan"))
        .args([
            "verify-packed",
            path.to_str().unwrap(),
            "65536",
            "4096",
            "2",
            "16",
            "65536",
            ipath.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(ipath);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(json["passed"], true);
}

#[test]
fn invariant_rank_two_rhs_folds_vector_and_multi_batch_without_expansion() {
    let limits = Limits::default();
    for dt in [FloatType::F32, FloatType::F64] {
        for a_shape in [
            vec![5],
            vec![2, 3, 5],
            vec![2, 1, 3, 5],
            vec![0, 3, 5],
            vec![2, 3, 0],
        ] {
            let k = *a_shape.last().unwrap();
            let n = 17;
            let graph: Graph = serde_json::from_value(json!({"version":1,
                "inputs":[{"id":"a","shape":a_shape,"dtype":dt,"data":data(a_shape.iter().product(),4)},
                {"id":"b","shape":[k,n],"dtype":dt,"data":data(k*n,7)}],
                "nodes":[{"id":"c","op":"matmul","inputs":["a","b"]}],"outputs":["c"]})).unwrap();
            let mut p = PreparedExecution::new_packed(
                &graph,
                &limits,
                cfg(32, 2),
                packed(1 << 16, KernelPolicy::Auto),
            )
            .unwrap();
            let r = p
                .execute(&TensorSet::new(), &CancellationToken::new())
                .unwrap();
            let old =
                aixr_execution_plan::run(&graph, &TensorSet::new(), &limits, 1 << 20).unwrap();
            exact(&r.outputs, &old.outputs);
            assert!(
                compare_outputs(
                    &r.outputs,
                    &reference_outputs(&graph, &TensorSet::new(), &limits).unwrap(),
                    None
                )
                .unwrap()
                .passed
            );
            let width = if dt == FloatType::F32 { 8 } else { 4 };
            assert_eq!(
                r.evidence.resident_rhs_capacity_bytes,
                n.div_ceil(width) * k * width * dt.byte_size()
            );
            assert_eq!(
                r.evidence.packed_simd_groups * width + r.evidence.packed_scalar_elements,
                r.outputs["c"].data.len()
            );
        }
    }
}
