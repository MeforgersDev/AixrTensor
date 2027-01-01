//! External actual ORT same-model constant binding conformance. The C
//! companion creates one real ORT prepacked container for both sessions.
//! This program compares every generated output bit to that binary result
//! and to an independent mathematical oracle.
use aixr_cpu_opt::{KernelPolicy, WeightSource};
use aixr_runtime::mixed_cpu::*;
use std::sync::atomic::AtomicBool;
const M: usize = 7;
const K: usize = 19;
const N: usize = 13;
fn main() {
    let path = std::env::args_os().nth(1).expect("actual ORT output file");
    let expected = std::fs::read(path).unwrap();
    assert_eq!(expected.len(), 2 * 3 * M * N * 4);
    let b: Vec<f32> = (0..K * N)
        .map(|i| ((i * 17 % 31) as f32 - 15.) / 16.)
        .collect();
    let runtime = MixedHostRuntime::new_with_primitives(
        MixedHostConfig::default(),
        NativeHostConfig {
            workers: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let h = runtime
        .publish_weight(
            1,
            1,
            WeightSource::F32 {
                k: K,
                n: N,
                values: &b,
            },
            KernelPolicy::Auto,
        )
        .unwrap();
    let g = MixedGraph {
        inputs: vec![GraphValue {
            width: K,
            storage: GraphStorage::F32,
        }],
        weights: vec![
            GraphWeight {
                k: K,
                n: N,
                format: WeightFormat::F32
            };
            2
        ],
        nodes: vec![
            MixedOp::Linear {
                input: 0,
                weight: 0,
                post_ops: Vec::new(),
            },
            MixedOp::Linear {
                input: 0,
                weight: 1,
                post_ops: Vec::new(),
            },
            MixedOp::Add { left: 1, right: 2 },
        ],
        outputs: vec![3],
    };
    let limits = MixedLimits {
        max_rows: M,
        arena_capacity_bytes: 3 * M * N * 4,
        output_capacity_bytes: M * N * 4,
        ..Default::default()
    };
    let sessions = [
        runtime
            .open_bound_session(g.clone(), limits, &[h, h])
            .unwrap(),
        runtime.open_bound_session(g, limits, &[h, h]).unwrap(),
    ];
    let cancel = AtomicBool::new(false);
    let mut hits = 0;
    let mut misses = 0;
    for run in 0..3 {
        for (s, session) in sessions.into_iter().enumerate() {
            let x: Vec<f32> = (0..M * K)
                .map(|i| (((i * 13 + s * 11 + run * 7) % 29) as f32 - 14.) / 16.)
                .collect();
            let input: Vec<u8> = x.iter().flat_map(|x| x.to_le_bytes()).collect();
            let result = runtime.run_bound(session, M, &[&input], &cancel).unwrap();
            let begin = (run * 2 + s) * M * N * 4;
            assert_eq!(
                result.outputs()[0].bytes,
                expected[begin..begin + M * N * 4]
            );
            for (q, y) in result.outputs()[0]
                .f32_values()
                .unwrap()
                .into_iter()
                .enumerate()
            {
                let c = q % N;
                let r = q / N;
                let sum = (0..K)
                    .map(|p| f64::from(x[r * K + p]) * f64::from(b[p * N + c]))
                    .sum::<f64>();
                assert_eq!(y, (2. * sum) as f32);
            }
            hits += result.evidence().compiled_linear_hits;
            misses += result.evidence().compiled_linear_misses;
        }
    }
    assert_eq!(hits, 11);
    assert_eq!(misses, 1);
    let stats = runtime.stats().unwrap();
    let pack = stats.actual_weight_cache.unwrap();
    assert_eq!(pack.repacks, 1);
    assert_eq!(pack.retained_packs, 1);
    assert_eq!(pack.leased_packs, 1);
    assert_eq!(stats.actual_primitives.unwrap().compilations, 1);
    println!("actual ORT shared prepacked API vs native bound constant sessions: {} exact same-model values; {}B retained actual native RHS; 1 pack and 1 primitive, {} cache hits",2*3*M*N,pack.retained_bytes,hits);
    for s in sessions {
        runtime.close_session(s).unwrap();
    }
    assert_eq!(runtime.purge_idle_weights().unwrap(), 1);
}
