use aixr_collective::{
    tensor_parallel::*, Limits, LoopbackConfig, LoopbackCoordinator, LoopbackRank,
};
use std::{
    process::{Command, Stdio},
    time::Duration,
};
const WAIT: Duration = Duration::from_secs(20);
const TOKEN: [u8; 16] = [103; 16];
fn values(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * 17 + seed * 11) % 37) as f64 - 18.) / 39.)
        .collect()
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < 1e-12 * (1. + y.abs()), "{i}: {x} != {y}");
    }
}
fn objective(
    g: ParallelGeometry,
    w1: &[f64],
    w2: &[f64],
    x: &[f64],
    target: &[f64],
) -> (f64, Vec<f64>) {
    let mut y = vec![];
    for r in 0..g.rows {
        let z: Vec<_> = (0..g.hidden)
            .map(|j| {
                x[r * g.input..(r + 1) * g.input]
                    .iter()
                    .enumerate()
                    .map(|(k, v)| v * w1[j * g.input + k])
                    .sum::<f64>()
                    .tanh()
            })
            .collect();
        for o in 0..g.output {
            y.push(
                z.iter()
                    .enumerate()
                    .map(|(j, v)| v * w2[j * g.output + o])
                    .sum::<f64>(),
            );
        }
    }
    (
        y.iter()
            .zip(target)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / (g.rows * g.output) as f64,
        y,
    )
}
fn fd(mut v: Vec<f64>, mut f: impl FnMut(&[f64]) -> f64) -> Vec<f64> {
    let e = 1e-5;
    let mut out = vec![];
    for i in 0..v.len() {
        let old = v[i];
        v[i] = old + e;
        let a = f(&v);
        v[i] = old - e;
        let b = f(&v);
        v[i] = old;
        out.push((a - b) / (2. * e));
    }
    out
}
#[test]
#[ignore = "real rank child"]
fn rank_child() {
    let addr = std::env::var("TP_ADDR").unwrap().parse().unwrap();
    let world = std::env::var("TP_WORLD").unwrap().parse().unwrap();
    let id = std::env::var("TP_ID").unwrap().parse().unwrap();
    let mut rank = LoopbackRank::connect(addr, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let mut checks = 0;
    for (rows, hidden, input, output) in [
        (7, 5, 3, 2),
        (2, 1, 4, 3),
        (9, 7, 5, 4),
        (world * 2, world * 2, 3, 4),
    ] {
        let g = ParallelGeometry {
            rows,
            hidden,
            input,
            output,
            world,
        };
        let hr = g.hidden_range(id).unwrap();
        let rr = g.row_range(id).unwrap();
        let w1r = hr.start * input..hr.end * input;
        let w2r = hr.start * output..hr.end * output;
        let xr = rr.start * input..rr.end * input;
        let yr = rr.start * output..rr.end * output;
        let mut w1 = values(hidden * input, 3);
        let mut w2 = values(hidden * output, 7);
        let mut model = if rows == world * 2 && hidden == world * 2 {
            use aixr_core::Tensor;
            let plan =
                CompiledParallelMlp::compile(g, Default::default(), Default::default()).unwrap();
            let conventional: Vec<_> = (0..input)
                .flat_map(|i| hr.clone().map(move |j| (i, j)))
                .map(|(i, j)| w1[j * input + i])
                .collect();
            let local1 = Tensor::from_f64(conventional, &[input, hr.len()]).unwrap();
            let local2 = Tensor::from_f64(w2[w2r.clone()].to_vec(), &[hr.len(), output]).unwrap();
            plan.bind_rank(id, &local1, &local2).unwrap()
        } else {
            TensorParallelMlp::new(
                g,
                id,
                w1[w1r.clone()].to_vec(),
                w2[w2r.clone()].to_vec(),
                ParallelLimits::default(),
            )
            .unwrap()
        };
        let lr = 0.05;
        for step in 0..5 {
            let x = values(rows * input, step + 4);
            let t = values(rows * output, step + 15);
            let (loss, y) = objective(g, &w1, &w2, &x, &t);
            let d1 = fd(w1.clone(), |v| objective(g, v, &w2, &x, &t).0);
            let d2 = fd(w2.clone(), |v| objective(g, &w1, v, &x, &t).0);
            let dx = fd(x.clone(), |v| objective(g, &w1, &w2, v, &t).0);
            let result = model
                .train_step(&mut rank, &x[xr.clone()], &t[yr.clone()], lr, WAIT)
                .unwrap();
            assert!((result.loss - loss).abs() < 1e-12);
            close(&result.local_predictions, &y[yr.clone()]);
            for (&a, &b) in result.local_input_gradients.iter().zip(&dx[xr.clone()]) {
                assert!((a - b).abs() < 1e-8);
            }
            // Advance independent reference with central differences. The actual
            // trainable state remains split and has no replicated full weights.
            for (w, d) in w1.iter_mut().zip(&d1) {
                *w -= lr * d;
            }
            for (w, d) in w2.iter_mut().zip(&d2) {
                *w -= lr * d;
            }
            let (a, b) = model.weights();
            for (&a, &b) in a
                .iter()
                .zip(&w1[w1r.clone()])
                .chain(b.iter().zip(&w2[w2r.clone()]))
            {
                assert!((a - b).abs() < 1e-8);
            }
            checks += 1
                + result.local_predictions.len()
                + result.local_input_gradients.len()
                + a.len()
                + b.len();
            // Reconstruct reference from the rank's actual updated weights on
            // owned channels only, preserving exact local predictions next step.
            let mut padded = vec![0.; hidden * (input + output)];
            padded[w1r.clone()].copy_from_slice(a);
            padded[hidden * input + w2r.start..hidden * input + w2r.end].copy_from_slice(b);
            let dense = rank
                .all_reduce(aixr_collective::Reduction::Sum, &padded, WAIT)
                .unwrap();
            w1.copy_from_slice(&dense[..hidden * input]);
            w2.copy_from_slice(&dense[hidden * input..]);
            assert_eq!(result.applied_step, step as u64 + 1);
        }
    }
    rank.finish(WAIT).unwrap();
    println!("rank {id}: {checks} scalar comparisons");
}
#[test]
fn actual_tensor_sequence_parallel() {
    for world in [2, 3, 4] {
        let srv = LoopbackCoordinator::bind(
            world,
            TOKEN,
            LoopbackConfig {
                startup_timeout: WAIT,
                generation_timeout: WAIT,
                ..Default::default()
            },
        )
        .unwrap();
        let addr = srv.address().unwrap();
        let server = std::thread::spawn(move || srv.run());
        let children: Vec<_> = (0..world)
            .map(|i| {
                Command::new(std::env::current_exe().unwrap())
                    .args(["--ignored", "--exact", "rank_child", "--nocapture"])
                    .env("TP_ADDR", addr.to_string())
                    .env("TP_WORLD", world.to_string())
                    .env("TP_ID", i.to_string())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for c in children {
            let r = c.wait_with_output().unwrap();
            assert!(
                r.status.success(),
                "{} {}",
                String::from_utf8_lossy(&r.stdout),
                String::from_utf8_lossy(&r.stderr)
            );
            println!("{}", String::from_utf8_lossy(&r.stdout));
        }
        println!("transport {:?}", server.join().unwrap().unwrap());
    }
}

#[test]
fn compiled_mlp_forward_matches_dense_and_process_placement() {
    use aixr_collective::spmd::Instruction;
    use aixr_core::Tensor;
    for world in [2, 3, 4] {
        let g = ParallelGeometry {
            input: 3,
            hidden: world * 2,
            output: 4,
            rows: world * 2,
            world,
        };
        let plan = CompiledParallelMlp::compile(g, Default::default(), Default::default()).unwrap();
        let p = plan.program();
        let instructions = p.instructions();
        assert!(matches!(
            instructions,
            [
                Instruction::Gather { .. },
                Instruction::Matmul { .. },
                Instruction::Tanh { .. },
                Instruction::Matmul { .. },
                Instruction::SumReduce { .. },
                Instruction::Slice { .. }
            ]
        ));
        let w1 = values(g.hidden * g.input, 3);
        let w2 = values(g.hidden * g.output, 7);
        let x = values(g.rows * g.input, 4);
        let conventional: Vec<_> = (0..g.input)
            .flat_map(|i| (0..g.hidden).map(move |j| (i, j)))
            .map(|(i, j)| w1[j * g.input + i])
            .collect();
        let global = vec![
            Tensor::from_f64(x.clone(), &[g.rows, g.input]).unwrap(),
            Tensor::from_f64(conventional, &[g.input, g.hidden]).unwrap(),
            Tensor::from_f64(w2.clone(), &[g.hidden, g.output]).unwrap(),
        ];
        let local = p.shard_inputs(&global).unwrap();
        for (id, rank) in local.iter().enumerate() {
            let model = plan.bind_rank(id, &rank[1], &rank[2]).unwrap();
            let h = g.hidden_range(id).unwrap();
            close(model.weights().0, &w1[h.start * g.input..h.end * g.input]);
            close(model.weights().1, &w2[h.start * g.output..h.end * g.output]);
        }
        let (_, y) = objective(g, &w1, &w2, &x, &vec![0.; g.rows * g.output]);
        let results = p.execute(local, Limits::default(), WAIT).unwrap();
        for (id, result) in results.iter().enumerate() {
            let rows = g.row_range(id).unwrap();
            close(
                &result.tensors[0].to_vec_f64().unwrap(),
                &y[rows.start * g.output..rows.end * g.output],
            );
            assert_eq!(result.metrics.collectives, 2);
        }
    }
}
