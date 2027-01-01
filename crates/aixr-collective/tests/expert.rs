use aixr_collective::*;
use aixr_core::Tensor;
use std::time::Duration;
const WAIT: Duration = Duration::from_secs(5);
fn key(expert: usize, replica: usize) -> ExpertReplica {
    ExpertReplica { expert, replica }
}
fn weights(expert: usize, width: usize, hidden: usize) -> ExpertWeights {
    let matrix = |n: usize, phase: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + expert * 11 + phase) % 31) as f32 - 15.) / 24.)
            .collect()
    };
    ExpertWeights {
        gate: Tensor::from_f32(matrix(width * hidden, 1), &[hidden, width]).unwrap(),
        up: Tensor::from_f32(matrix(width * hidden, 5), &[hidden, width]).unwrap(),
        down: Tensor::from_f32(matrix(width * hidden, 13), &[width, hidden]).unwrap(),
    }
}
fn placement() -> Vec<ExpertPlacement> {
    vec![
        ExpertPlacement {
            replica: key(0, 0),
            rank: 0,
        },
        ExpertPlacement {
            replica: key(0, 1),
            rank: 2,
        },
        ExpertPlacement {
            replica: key(1, 0),
            rank: 1,
        },
        ExpertPlacement {
            replica: key(2, 0),
            rank: 2,
        },
        ExpertPlacement {
            replica: key(3, 0),
            rank: 0,
        },
    ]
}
fn fixture(width: usize, n: [usize; 4], seed: usize) -> Vec<ExpertRankInput> {
    let mut input = Vec::new();
    for (rank, &rows) in n.iter().enumerate() {
        let values = (0..rows * width)
            .map(|i| (((i * 17 + rank * 9 + seed * 3) % 47) as f32 - 23.) / 17.)
            .collect();
        let routes = (0..rows)
            .map(|i| {
                let e = (i + rank + seed) % 4;
                vec![
                    ExpertRoute {
                        expert: e,
                        replica: None,
                        weight: 0.7,
                    },
                    ExpertRoute {
                        expert: (e + 1) % 4,
                        replica: None,
                        weight: 0.3,
                    },
                ]
            })
            .collect();
        let local = placement()
            .into_iter()
            .filter(|p| p.rank == rank)
            .map(|p| {
                (
                    p.replica,
                    weights(p.replica.expert, width, 3 + p.replica.expert),
                )
            })
            .collect();
        input.push(ExpertRankInput {
            tokens: Tensor::from_f32(values, &[rows, width]).unwrap(),
            routes,
            weights: local,
        });
    }
    input
}
// Separate row-major scalar oracle: recompute each expert/token alone
// rather than the implementation's weight-major grouped dot schedule.
fn oracle(input: &[ExpertRankInput], width: usize) -> Vec<Vec<f32>> {
    let mut result = Vec::new();
    for rank in input {
        let x = rank.tokens.to_vec_f32().unwrap();
        let mut y = Vec::new();
        for (row, routes) in x.chunks_exact(width).zip(&rank.routes) {
            let mut accum = vec![0f64; width];
            for route in routes {
                let w = weights(route.expert, width, 3 + route.expert);
                let h = w.gate.shape()[0];
                let g = w.gate.to_vec_f32().unwrap();
                let u = w.up.to_vec_f32().unwrap();
                let d = w.down.to_vec_f32().unwrap();
                let activated: Vec<_> = (0..h)
                    .map(|i| {
                        let gate = (0..width)
                            .map(|j| f64::from(row[j]) * f64::from(g[i * width + j]))
                            .sum::<f64>();
                        let up = (0..width)
                            .map(|j| f64::from(row[j]) * f64::from(u[i * width + j]))
                            .sum::<f64>();
                        gate / (1. + (-gate).exp()) * up
                    })
                    .collect();
                for j in 0..width {
                    let z = (0..h)
                        .map(|k| f64::from(d[j * h + k]) * activated[k])
                        .sum::<f64>() as f32;
                    accum[j] += f64::from(z) * f64::from(route.weight);
                }
            }
            y.extend(accum.into_iter().map(|v| v as f32));
        }
        result.push(y);
    }
    result
}
#[test]
fn native_expert_placement_actual_scatter_gather_and_replica_parity() {
    let mut total = 0usize;
    let mut messages = 0u64;
    let mut bytes = 0usize;
    let mut peak = 0;
    let mut terms = 0;
    let mut batches = 0;
    let mut loads = 0;
    for seed in 0..36 {
        let width = 2 + seed % 9;
        let n = [1 + seed % 4, seed % 5, (seed + 2) % 6, 3 + seed % 3];
        let input = fixture(width, n, seed);
        let reference = oracle(&input, width);
        let out =
            execute_expert_parallel(&placement(), input, ExpertLimits::default(), WAIT).unwrap();
        for (t, want) in out.ranks.iter().zip(reference) {
            let vals = t.to_vec_f32().unwrap();
            assert_eq!(vals.len(), want.len());
            for (a, b) in vals.iter().zip(want) {
                assert!((a - b).abs() < 2e-7, "{a} {b}");
                total += 1;
            }
        }
        assert_eq!(out.rank_stats[3].expert_batches, 0);
        assert_eq!(out.rank_stats[3].received_route_rows, 0);
        assert_eq!(
            out.rank_stats
                .iter()
                .map(|s| s.received_route_rows)
                .sum::<usize>(),
            out.assignment.len()
        );
        let dr: std::collections::BTreeSet<_> = out
            .assignment
            .iter()
            .filter(|r| r.rank != r.source_rank)
            .map(|r| (r.rank, r.source_rank))
            .collect();
        assert_eq!(out.peer_stats.delivered_messages, 2 * dr.len() as u64);
        let remote = out
            .assignment
            .iter()
            .filter(|r| r.rank != r.source_rank)
            .count();
        let input_bytes = out
            .rank_stats
            .iter()
            .map(|s| s.input_sent_bytes)
            .sum::<usize>();
        let output_bytes = out
            .rank_stats
            .iter()
            .map(|s| s.output_sent_bytes)
            .sum::<usize>();
        assert_eq!(input_bytes, remote * width * 4);
        assert_eq!(output_bytes, input_bytes);
        assert_eq!(out.peer_stats.pending_backing_bytes, 0);
        assert_eq!(out.peer_stats.pending_messages, 0);
        for r in &out.assignment {
            assert!(placement()
                .iter()
                .any(|p| p.replica == r.replica && p.rank == r.rank));
            if r.replica.expert == 0 && [0, 2].contains(&r.source_rank) {
                assert_eq!(r.rank, r.source_rank);
            }
        }
        messages += out.peer_stats.delivered_messages;
        bytes += input_bytes + output_bytes;
        peak = peak.max(out.peer_stats.peak_pending_backing_bytes);
        terms += out
            .rank_stats
            .iter()
            .map(|s| s.actual_dot_terms)
            .sum::<usize>();
        batches += out
            .rank_stats
            .iter()
            .map(|s| s.expert_batches)
            .sum::<usize>();
        loads += out
            .rank_stats
            .iter()
            .map(|s| s.actual_weight_scalar_loads)
            .sum::<usize>();
    }
    assert!(messages > 0 && loads < terms);
    println!("36 actual rank batches: {total} independent scalar results, {messages} targeted tensor transfers, {bytes} payload bytes, peak mailbox {peak}B, {batches} expert groups, {terms} terms, {loads} scalar weight loads");
}
#[test]
fn explicit_replica_empty_rank_and_limits_are_checked() {
    let width = 3;
    let mut inp = fixture(width, [1, 0, 0, 0], 0);
    inp[0].routes[0] = vec![ExpertRoute {
        expert: 0,
        replica: Some(1),
        weight: 1.,
    }];
    let want = oracle(&inp, width);
    let out = execute_expert_parallel(&placement(), inp, ExpertLimits::default(), WAIT).unwrap();
    assert_eq!(out.assignment[0].rank, 2);
    assert_eq!(out.peer_stats.delivered_messages, 2);
    assert_eq!(out.ranks[0].to_vec_f32().unwrap(), want[0]);
    assert_eq!(out.ranks[1].shape(), &[0, width]);
    let empty = execute_expert_parallel(
        &placement(),
        fixture(width, [0, 0, 0, 0], 0),
        ExpertLimits::default(),
        WAIT,
    )
    .unwrap();
    assert_eq!(empty.assignment.len(), 0);
    assert_eq!(empty.peer_stats.delivered_messages, 0);
    for case in 0..9 {
        let mut inp = fixture(width, [2, 1, 0, 1], 0);
        let mut p = placement();
        let mut limits = ExpertLimits::default();
        match case {
            0 => inp[0].routes[0].clear(),
            1 => inp[0].routes[0][1] = inp[0].routes[0][0],
            2 => inp[0].routes[0][0].weight = f32::NAN,
            3 => p.push(p[0]),
            4 => {
                inp[2].weights.insert(key(0, 1), weights(3, width, 3));
            }
            5 => limits.max_routes_per_replica = 1,
            6 => limits.max_workspace_bytes = 1,
            7 => limits.peer.max_pending_backing_bytes = 1,
            8 => {
                inp[1].weights.remove(&key(1, 0));
            }
            _ => unreachable!(),
        }
        assert!(
            execute_expert_parallel(&p, inp, limits, WAIT).is_err(),
            "case {case}"
        );
    }
}
#[test]
fn nonfinite_worker_cancels_instead_of_partial_publish() {
    let mut inp = fixture(2, [1, 1, 0, 1], 0);
    let huge = ExpertWeights {
        gate: Tensor::from_f32(vec![f32::MAX; 6], &[3, 2]).unwrap(),
        up: Tensor::from_f32(vec![f32::MAX; 6], &[3, 2]).unwrap(),
        down: Tensor::from_f32(vec![f32::MAX; 6], &[2, 3]).unwrap(),
    };
    inp[0].weights.insert(key(0, 0), huge.clone());
    inp[2].weights.insert(key(0, 1), huge);
    inp[0].tokens = Tensor::from_f32(vec![f32::MAX; 2], &[1, 2]).unwrap();
    inp[0].routes[0] = vec![ExpertRoute {
        expert: 0,
        replica: Some(1),
        weight: 1.,
    }];
    let error =
        execute_expert_parallel(&placement(), inp, ExpertLimits::default(), WAIT).unwrap_err();
    assert_eq!(error, Error::NonFinite);
}
#[test]
fn deterministic_replica_capacity_redirect_and_rank_local_weight_only() {
    let mut input = fixture(4, [2, 0, 0, 0], 0);
    for group in &mut input[0].routes {
        *group = vec![ExpertRoute {
            expert: 0,
            replica: None,
            weight: 1.,
        }];
    }
    let want = oracle(&input, 4);
    let output = execute_expert_parallel(
        &placement(),
        input,
        ExpertLimits {
            max_routes_per_replica: 1,
            ..Default::default()
        },
        WAIT,
    )
    .unwrap();
    assert_eq!(
        output.assignment.iter().map(|r| r.rank).collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert_eq!(
        output
            .assignment
            .iter()
            .map(|r| r.replica)
            .collect::<Vec<_>>(),
        vec![key(0, 0), key(0, 1)]
    );
    assert_eq!(output.rank_stats[0].local_route_rows, 1);
    assert_eq!(output.rank_stats[1].expert_batches, 0);
    assert_eq!(output.rank_stats[2].received_route_rows, 1);
    assert_eq!(output.peer_stats.delivered_messages, 2);
    assert_eq!(output.rank_stats[0].input_sent_bytes, 16);
    assert_eq!(output.rank_stats[2].output_sent_bytes, 16);
    assert_eq!(output.ranks[0].to_vec_f32().unwrap(), want[0]);
}
