//! Actual same-host compiled graph placement experiment. One serial and one
//! multi-worker Runtime execute identical bound input/constant/native policy
//! with separate scratch reservations. No assumed speedup.
use aixr_cpu_opt::{CpuTopology, HierarchicalConfig, KernelPolicy, WeightSource, WorkerPlacement};
use aixr_runtime::mixed_cpu::*;
use std::{sync::atomic::AtomicBool, time::Instant};

fn make_runtime(
    rows: usize,
    k: usize,
    n: usize,
    w: &[f32],
    cpus: Option<Vec<usize>>,
    workers: usize,
) -> (MixedHostRuntime, MixedSessionHandle) {
    let native = NativeHostConfig {
        workers,
        placement: cpus.map_or(WorkerPlacement::Unpinned, WorkerPlacement::Pinned),
        max_worker_scratch_bytes: HierarchicalConfig::default().scratch_bytes().unwrap(),
        ..Default::default()
    };
    let runtime =
        MixedHostRuntime::new_with_primitives(MixedHostConfig::default(), native).unwrap();
    let h = runtime
        .publish_weight(
            1,
            1,
            WeightSource::F32 { k, n, values: w },
            KernelPolicy::Auto,
        )
        .unwrap();
    let graph = MixedGraph {
        inputs: vec![GraphValue {
            width: k,
            storage: GraphStorage::F32,
        }],
        weights: vec![GraphWeight {
            k,
            n,
            format: WeightFormat::F32,
        }],
        nodes: vec![MixedOp::Linear {
            input: 0,
            weight: 0,
            post_ops: Vec::new(),
        }],
        outputs: vec![1],
    };
    let h = runtime
        .open_bound_session(
            graph,
            MixedLimits {
                max_rows: rows,
                arena_capacity_bytes: rows * n * 4,
                output_capacity_bytes: rows * n * 4,
                tile_elements: rows * n,
                ..Default::default()
            },
            &[h],
        )
        .unwrap();
    (runtime, h)
}
fn summary(name: &str, data: &[u128]) {
    let mut s = data.to_vec();
    s.sort_unstable();
    println!(
        "{name}: median_ns={} p95_ns={} raw_ns={data:?}",
        s[s.len() / 2],
        s[(s.len() * 95).div_ceil(100) - 1]
    );
}
fn main() {
    let (m, k, n) = (97usize, 257usize, 129usize);
    let input: Vec<f32> = (0..m * k)
        .map(|i| ((i * 19 % 31) as f32 - 15.) / 16.)
        .collect();
    let weights: Vec<f32> = (0..k * n)
        .map(|i| ((i * 31 % 41) as f32 - 20.) / 32.)
        .collect();
    let expected: Vec<f32> = (0..m * n)
        .map(|q| {
            let row = q / n;
            let col = q % n;
            (0..k)
                .map(|p| f64::from(input[row * k + p]) * f64::from(weights[p * n + col]))
                .sum::<f64>() as f32
        })
        .collect();
    let x: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let topology = CpuTopology::discover().ok();
    let cpus = topology.as_ref().map(|t| {
        t.allowed
            .iter()
            .take(4)
            .map(|c| c.logical_cpu)
            .collect::<Vec<_>>()
    });
    let workers = cpus.as_ref().map_or(4, Vec::len);
    let (one, h1) = make_runtime(
        m,
        k,
        n,
        &weights,
        cpus.as_ref().map(|ids| ids[..1].to_vec()),
        1,
    );
    let (multi, h2) = make_runtime(m, k, n, &weights, cpus.clone(), workers);
    println!(
        "shape={m}x{k}x{n} selected_affinity_cpus={cpus:?} actual_topology={:?}",
        topology
            .as_ref()
            .map(|t| t.allowed.iter().take(workers).collect::<Vec<_>>())
    );
    let cancel = AtomicBool::new(false);
    let run = |(r, h): (&MixedHostRuntime, MixedSessionHandle)| {
        let now = Instant::now();
        let result = r.run_bound(h, m, &[&x], &cancel).unwrap();
        let elapsed = now.elapsed().as_nanos();
        assert_eq!(result.outputs()[0].f32_values().unwrap(), expected);
        (elapsed, result.evidence())
    };
    let (cold1, e1) = run((&one, h1));
    let (cold2, e2) = run((&multi, h2));
    assert_eq!(e1.compiled_linear_misses, 1);
    assert_eq!(e2.compiled_linear_misses, 1);
    assert_eq!(e1.compiled_workers, 1);
    assert_eq!(e2.compiled_workers, workers);
    if cpus.is_some() {
        assert_eq!(e1.compiled_verified_pinned_workers, 1);
        assert_eq!(e2.compiled_verified_pinned_workers, workers);
    }
    let mut first = Vec::new();
    let mut second = Vec::new();
    for i in 0..13 {
        for route in [i % 2, (i + 1) % 2] {
            let (t, e) = if route == 0 {
                run((&one, h1))
            } else {
                run((&multi, h2))
            };
            assert_eq!(e.compiled_linear_hits, 1);
            assert!(e.arena_reused);
            if i >= 2 {
                if route == 0 {
                    first.push(t);
                } else {
                    second.push(t);
                }
            }
        }
    }
    println!("independent exact {} values per route; cold_ns={cold1}/{cold2}, scratch={}B/{}B, actual pinned workers={}/{}",expected.len(),e1.worker_scratch_capacity_bytes,e2.worker_scratch_capacity_bytes,e1.compiled_verified_pinned_workers,e2.compiled_verified_pinned_workers);
    println!(
        "one_stats={:?}\nmulti_stats={:?}",
        one.stats().unwrap(),
        multi.stats().unwrap()
    );
    summary("compiled one worker", &first);
    summary("compiled multiple workers", &second);
    one.close_session(h1).unwrap();
    multi.close_session(h2).unwrap();
    assert_eq!(one.purge_idle_weights().unwrap(), 1);
    assert_eq!(multi.purge_idle_weights().unwrap(), 1);
    if let Some(before) = topology {
        assert_eq!(CpuTopology::discover().unwrap(), before);
    }
}
