use aixr_execution_plan::{
    run, CancellationToken, ParallelConfig, PreparedExecution, WorkerConfig,
};
use aixr_graph::{
    execute,
    oracle::{compare_outputs, reference_outputs},
    schema::{Graph, Limits, TensorSet},
};
use serde_json::json;

fn cfg(workers: usize, tile: usize) -> ParallelConfig {
    ParallelConfig {
        arena_budget: 16 << 20,
        scratch_budget: 1 << 16,
        tile_elements: tile,
        workers: WorkerConfig {
            workers,
            queue_capacity: 2,
        },
    }
}
fn numel(v: &[usize]) -> usize {
    v.iter().product()
}
fn values(shape: &[usize], seed: usize) -> Vec<f64> {
    (0..numel(shape))
        .map(|i| ((i * 17 + seed) % 31) as f64 / 7. - 2.)
        .collect()
}
fn coords(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut v = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        v[i] = flat % shape[i];
        flat /= shape[i];
    }
    v
}
fn flatten(coords: &[usize], shape: &[usize]) -> usize {
    coords.iter().zip(shape).fold(0, |a, (&c, &d)| a * d + c)
}
fn rounded(x: f64, f32: bool) -> f64 {
    if f32 {
        f64::from(x as f32)
    } else {
        x
    }
}
fn equal(a: f64, b: f64) {
    assert!(
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
        "{a:?} != {b:?}"
    );
}
// Independent explicit coordinates and promoted vector shape. No executor
// layout helper or graph shape oracle used in this expected result.
fn matmul_reference(
    a: &[usize],
    b: &[usize],
    av: &[f64],
    bv: &[f64],
    f32: bool,
) -> (Vec<usize>, Vec<f64>) {
    let va = a.len() == 1;
    let vb = b.len() == 1;
    let mut aa = a.to_vec();
    let mut bb = b.to_vec();
    if va {
        aa.insert(0, 1);
    }
    if vb {
        bb.push(1);
    }
    let m = aa[aa.len() - 2];
    let k = aa[aa.len() - 1];
    let n = bb[bb.len() - 1];
    let rank = (aa.len() - 2).max(bb.len() - 2);
    while aa.len() < rank + 2 {
        aa.insert(0, 1);
    }
    while bb.len() < rank + 2 {
        bb.insert(0, 1);
    }
    let batch = (0..rank)
        .map(|i| if aa[i] == 1 { bb[i] } else { aa[i] })
        .collect::<Vec<_>>();
    let mut o = Vec::new();
    for flat in 0..numel(&batch) {
        let bc = coords(flat, &batch);
        let mut ac = (0..rank)
            .map(|i| if aa[i] == 1 { 0 } else { bc[i] })
            .collect::<Vec<_>>();
        let mut bc = (0..rank)
            .map(|i| if bb[i] == 1 { 0 } else { bc[i] })
            .collect::<Vec<_>>();
        ac.extend([0, 0]);
        bc.extend([0, 0]);
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.;
                ac[rank] = r;
                bc[rank + 1] = c;
                for p in 0..k {
                    ac[rank + 1] = p;
                    bc[rank] = p;
                    let x = rounded(av[flatten(&ac, &aa)], f32);
                    let y = rounded(bv[flatten(&bc, &bb)], f32);
                    sum = rounded(sum + rounded(x * y, f32), f32);
                }
                o.push(sum);
            }
        }
    }
    let mut shape = batch;
    if !va {
        shape.push(m);
    }
    if !vb {
        shape.push(n);
    }
    (shape, o)
}
fn matmul_graph(a: &[usize], b: &[usize], dt: &str) -> (Graph, Vec<usize>, Vec<f64>) {
    let av = values(a, 3);
    let bv = values(b, 9);
    let (shape, out) = matmul_reference(a, b, &av, &bv, dt == "f32");
    let g=serde_json::from_value(json!({"version":1,"inputs":[{"id":"a","shape":a,"dtype":dt,"data":av},{"id":"b","shape":b,"dtype":dt,"data":bv}],"nodes":[{"id":"p","op":"matmul","inputs":["a","b"]}],"outputs":["p"]})).unwrap();
    (g, shape, out)
}
#[test]
fn vector_and_two_sided_broadcast_matmul_native_arena() {
    let l = Limits::default();
    let input = TensorSet::new();
    let token = CancellationToken::new();
    let shapes: &[(&[usize], &[usize])] = &[
        (&[3], &[3]),
        (&[3], &[3, 2]),
        (&[2, 3], &[3]),
        (&[2, 3], &[3, 4]),
        (&[2, 1, 3, 4], &[1, 5, 4, 2]),
        (&[4], &[2, 3, 4, 5]),
        (&[2, 3, 5, 4], &[4]),
        (&[0], &[0]),
        (&[2, 1, 3, 0], &[1, 4, 0, 5]),
        (&[0, 3, 4], &[1, 4, 2]),
        (&[2, 3, 4], &[4, 0]),
        (&[1, 4, 2], &[2, 1, 2, 3]),
    ];
    let mut checked = 0;
    for dt in ["f32", "f64"] {
        for &(a, b) in shapes {
            let (g, shape, expected) = matmul_graph(a, b, dt);
            let serial = run(&g, &input, &l, 1 << 20).unwrap();
            let native = execute(&g, &input, &l).unwrap();
            for (workers, tile) in [(1, 1), (3, 7)] {
                let mut p = PreparedExecution::new(&g, &l, cfg(workers, tile)).unwrap();
                for run in 1..=2 {
                    let report = p.execute(&input, &token).unwrap();
                    let out = &report.outputs["p"];
                    assert_eq!(out.shape, shape);
                    assert_eq!(out.data.len(), expected.len());
                    for (i, &value) in expected.iter().enumerate() {
                        equal(out.data[i].value(), value);
                        equal(serial.outputs["p"].data[i].value(), value);
                        equal(native.outputs["p"].data[i].value(), value);
                        checked += 1;
                    }
                    assert_eq!(report.run_index, run);
                    assert_eq!(report.evidence.arena_new_allocations_this_run, 0);
                    assert_eq!(
                        report.trace[0].tiles_executed,
                        expected.len().div_ceil(tile)
                    );
                    assert!(
                        report.evidence.scratch_peak_capacity_bytes
                            <= report.evidence.scratch_preflight_bound_bytes
                    );
                    assert!(!report.fallback_used);
                }
            }
        }
    }
    println!("24 matmul dtype/shape cases, {checked} exact prepared output values across repeated worker/tile layouts");
}
fn reduce_graph(shape: &[usize], axes: &[usize], keep: bool, dt: &str, ops: &[&str]) -> Graph {
    let data = values(shape, 1);
    serde_json::from_value(json!({"version":1,"inputs":[{"id":"a","shape":shape,"dtype":dt,"data":data}],
        "nodes":ops.iter().map(|op|json!({"id":op,"op":op,"inputs":["a"],"attrs":{"axes":axes,"keepdim":keep}})).collect::<Vec<_>>(),"outputs":ops})).unwrap()
}
fn reduced_reference(
    shape: &[usize],
    axes: &[usize],
    keep: bool,
    dt: &str,
    op: &str,
) -> (Vec<usize>, Vec<f64>) {
    let output = shape
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| {
            if axes.contains(&i) {
                keep.then_some(1)
            } else {
                Some(d)
            }
        })
        .collect::<Vec<_>>();
    let f32 = dt == "f32";
    let mut lanes = vec![Vec::<f64>::new(); numel(&output)];
    for (flat, x) in values(shape, 1).into_iter().enumerate() {
        let c = coords(flat, shape);
        let dest = c
            .into_iter()
            .enumerate()
            .filter_map(|(i, c)| {
                if axes.contains(&i) {
                    keep.then_some(0)
                } else {
                    Some(c)
                }
            })
            .collect::<Vec<_>>();
        lanes[flatten(&dest, &output)].push(rounded(x, f32));
    }
    let v = lanes
        .into_iter()
        .map(|lane| {
            if axes.is_empty() {
                return lane[0];
            }
            match op {
                "sum" | "mean" => {
                    let sum = lane.iter().fold(0., |acc, &v| rounded(acc + v, f32));
                    if op == "sum" {
                        sum
                    } else if lane.is_empty() {
                        f64::NAN
                    } else {
                        rounded(sum / rounded(lane.len() as f64, f32), f32)
                    }
                }
                "max" => lane.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                "min" => lane.iter().copied().fold(f64::INFINITY, f64::min),
                "logsumexp" => {
                    // Independent stable lane oracle: max and exp accumulation
                    // with native f32 transcendental operations when required.
                    let max = lane.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    if !max.is_finite() {
                        return max;
                    }
                    if f32 {
                        let max = max as f32;
                        f64::from(
                            max + lane
                                .iter()
                                .fold(0_f32, |acc, &x| acc + (x as f32 - max).exp())
                                .ln(),
                        )
                    } else {
                        max + lane.iter().fold(0., |acc, &x| acc + (x - max).exp()).ln()
                    }
                }
                _ => unreachable!(),
            }
        })
        .collect();
    (output, v)
}
#[test]
fn multi_axis_reductions_preserve_order_and_empty_semantics() {
    let l = Limits::default();
    let input = TensorSet::new();
    let cases: &[(&[usize], &[usize])] = &[
        (&[2, 3, 4], &[2, 0]),
        (&[2, 3, 4], &[1]),
        (&[2, 3, 4], &[0, 1, 2]),
        (&[2, 3, 4], &[]),
        (&[], &[]),
        (&[2, 0, 3], &[1]),
        (&[0, 3, 2], &[2]),
    ];
    let mut checked = 0;
    for dt in ["f32", "f64"] {
        for &(shape, axes) in cases {
            for keep in [false, true] {
                let ops: &[&str] = if shape == [2, 0, 3] {
                    &["sum", "mean", "logsumexp"]
                } else {
                    &["sum", "mean", "max", "min", "logsumexp"]
                };
                let g = reduce_graph(shape, axes, keep, dt, ops);
                let serial = run(&g, &input, &l, 1 << 20).unwrap();
                let native = execute(&g, &input, &l).unwrap();
                for (workers, tile) in [(1, 1), (3, 5)] {
                    let mut p = PreparedExecution::new(&g, &l, cfg(workers, tile)).unwrap();
                    let report = p.execute(&input, &CancellationToken::new()).unwrap();
                    for op in ops {
                        let (expected_shape, expected) =
                            reduced_reference(shape, axes, keep, dt, op);
                        let o = &report.outputs[*op];
                        assert_eq!(o.shape, expected_shape);
                        for (i, &x) in expected.iter().enumerate() {
                            equal(o.data[i].value(), x);
                            equal(serial.outputs[*op].data[i].value(), x);
                            equal(native.outputs[*op].data[i].value(), x);
                            checked += 1;
                        }
                    }
                    assert!(!report.fallback_used);
                }
            }
        }
    }
    println!("28 reduction shape/dtype/keepdim cases, {checked} exact prepared output values");
}
#[test]
fn cli_verify_parallel_and_reject_unsupported_views() {
    let mut g = reduce_graph(
        &[2, 3, 4],
        &[0, 2],
        false,
        "f32",
        &["sum", "mean", "max", "min", "logsumexp"],
    );
    let token = CancellationToken::new();
    let l = Limits::default();
    let input = TensorSet::new();
    let path =
        std::env::temp_dir().join(format!("aixr-prepared-indexed-{}.json", std::process::id()));
    std::fs::write(&path, serde_json::to_vec(&g).unwrap()).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-execution-plan"))
        .arg("verify-parallel")
        .arg(&path)
        .args(["1048576", "65536", "3", "2"])
        .output()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["passed"], true);
    let mut p = PreparedExecution::new(&g, &l, cfg(2, 3)).unwrap();
    let report = p.execute(&input, &token).unwrap();
    assert!(
        compare_outputs(
            &report.outputs,
            &reference_outputs(&g, &input, &l).unwrap(),
            None
        )
        .unwrap()
        .passed
    );
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    assert!(p
        .execute(&input, &cancelled)
        .unwrap_err()
        .to_string()
        .contains("cancelled"));
    assert_eq!(p.execute(&input, &token).unwrap().run_index, 2);
    g.nodes[0].attrs.axes = Some(vec![1, 1]);
    assert!(PreparedExecution::new(&g, &l, cfg(2, 3)).is_err());
    let bad = reduce_graph(&[2, 0, 3], &[1], false, "f64", &["max"]);
    assert!(PreparedExecution::new(&bad, &l, cfg(2, 3)).is_err());
    let graph:Graph=serde_json::from_value(json!({"version":1,
        "inputs":[{"id":"a","shape":[2,3],"dtype":"f32","data":[1,2,3,4,5,6]}],
        "nodes":[{"id":"v","op":"transpose","inputs":["a"],"attrs":{"axes":[0,1]}},{"id":"r","op":"sum","inputs":["v"],"attrs":{"axes":[1]}}],"outputs":["r"]})).unwrap();
    assert!(PreparedExecution::new(&graph, &l, cfg(2, 3)).is_err());
}
