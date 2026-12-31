//! Same-shape reproducible prepared arena comparison. The independent
//! native oracle is validated before timing; cold packing is separate.
use aixr_execution_plan::{
    CancellationToken, KernelPolicy, ParallelConfig, PreparedExecution, PreparedPackedConfig,
    WorkerConfig,
};
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{FloatType, Graph, Limits, Scalar, TensorData, TensorSet},
};
use serde_json::json;
use std::time::Instant;

fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((x >> 33) % 2049) as f64 / 1024. - 1.
        })
        .collect()
}
fn ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}
fn stats(values: &[u64]) -> (f64, f64) {
    let mut v = values.to_vec();
    v.sort_unstable();
    (
        v[v.len() / 2] as f64 / 1e6,
        v[(95 * v.len()).div_ceil(100) - 1] as f64 / 1e6,
    )
}
fn exact(a: &TensorSet, b: &TensorSet) {
    for (id, x) in a {
        let y = &b[id];
        assert_eq!(x.shape, y.shape);
        assert_eq!(x.dtype, y.dtype);
        for (a, b) in x.data.iter().zip(&y.data) {
            assert_eq!(a.value().to_bits(), b.value().to_bits());
        }
    }
}
fn bench(m: usize, k: usize, n: usize, dt: FloatType) -> Result<(), Box<dyn std::error::Error>> {
    let graph: Graph = serde_json::from_value(
        json!({"version":1,"inputs":[{"id":"a","shape":[m,k],"dtype":dt},{"id":"b","shape":[k,n],"dtype":dt,"data":values(k*n,2)}],"nodes":[{"id":"c","op":"matmul","inputs":["a","b"]}],"outputs":["c"]}),
    )?;
    let input: TensorSet = [(
        "a".into(),
        TensorData {
            shape: vec![m, k],
            dtype: dt,
            data: values(m * k, 1).into_iter().map(Scalar::Number).collect(),
        },
    )]
    .into_iter()
    .collect();
    let limits = Limits::default();
    let cfg = ParallelConfig {
        arena_budget: 4 << 20,
        scratch_budget: 1 << 16,
        tile_elements: 1024,
        workers: WorkerConfig {
            workers: 1,
            queue_capacity: 2,
        },
    };
    let t = Instant::now();
    let mut basic = PreparedExecution::new(&graph, &limits, cfg)?;
    let cold_basic = ns(t);
    let t = Instant::now();
    let mut packed = PreparedExecution::new_packed(
        &graph,
        &limits,
        cfg,
        PreparedPackedConfig {
            max_cache_bytes: 1 << 20,
            kernel: KernelPolicy::Auto,
        },
    )?;
    let cold_packed = ns(t);
    let token = CancellationToken::new();
    let a = basic.execute(&input, &token)?;
    let b = packed.execute(&input, &token)?;
    exact(&a.outputs, &b.outputs);
    assert!(
        compare_outputs(
            &b.outputs,
            &reference_outputs(&graph, &input, &limits)?,
            None
        )?
        .passed
    );
    println!("PARITY PASS dtype={dt:?} m={m} k={k} n={n} exact={}", m * n);
    for _ in 0..5 {
        std::hint::black_box(basic.execute(&input, &token)?);
        std::hint::black_box(packed.execute(&input, &token)?);
    }
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..31 {
        if i % 2 == 0 {
            let t = Instant::now();
            let r = std::hint::black_box(basic.execute(&input, &token)?);
            x.push(ns(t));
            drop(r);
            let t = Instant::now();
            let r = std::hint::black_box(packed.execute(&input, &token)?);
            y.push(ns(t));
            drop(r);
        } else {
            let t = Instant::now();
            let r = std::hint::black_box(packed.execute(&input, &token)?);
            y.push(ns(t));
            drop(r);
            let t = Instant::now();
            let r = std::hint::black_box(basic.execute(&input, &token)?);
            x.push(ns(t));
            drop(r);
        }
    }
    let (xm, xp) = stats(&x);
    let (ym, yp) = stats(&y);
    println!("TIMING dtype={dt:?} {m}x{k}x{n} scope=prepared_graph_execute samples=31 warmups=5 basic_ms={xm:.6} basic_p95_ms={xp:.6} packed_ms={ym:.6} packed_p95_ms={yp:.6} cold_prepare_basic_ns={cold_basic} cold_prepare_packed_ns={cold_packed} retained_rhs_bytes={} arena_physical_bytes={} tile_scratch_peak={} simd_groups={} multirow_blocks={} scalar_elements={} per_run_cache_allocations={}",b.evidence.resident_rhs_capacity_bytes,b.evidence.arena_physical_capacity_bytes,b.evidence.scratch_peak_capacity_bytes,b.evidence.packed_simd_groups,b.evidence.packed_multirow_blocks,b.evidence.packed_scalar_elements,b.evidence.resident_rhs_cache_allocations_this_run);
    println!("SAMPLE_NS basic={x:?}");
    println!("SAMPLE_NS packed={y:?}");
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    for dt in [FloatType::F32, FloatType::F64] {
        for (m, k, n) in [(192, 192, 192), (257, 251, 259)] {
            bench(m, k, n, dt)?;
        }
    }
    Ok(())
}
