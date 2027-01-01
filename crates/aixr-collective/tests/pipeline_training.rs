use aixr_collective::{
    pipeline_training::*, Limits, LoopbackConfig, LoopbackCoordinator, LoopbackRank,
};
use std::{
    process::{Command, Stdio},
    time::Duration,
};
const TOKEN: [u8; 16] = [117; 16];
const WAIT: Duration = Duration::from_secs(15);
fn values(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * 17 + seed * 13) % 31) as f64 - 15.) / 27.)
        .collect()
}
fn eval(
    w: usize,
    weights: &[Vec<f64>],
    xs: &[Vec<f64>],
    targets: &[Vec<f64>],
) -> (f64, Vec<Vec<f64>>) {
    let outputs: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| {
            let mut y = x.clone();
            for layer in weights {
                y = y
                    .chunks_exact(w)
                    .flat_map(|r| {
                        (0..w).map(move |o| {
                            (0..w).map(|k| r[k] * layer[k * w + o]).sum::<f64>().tanh()
                        })
                    })
                    .collect();
            }
            y
        })
        .collect();
    let cells = outputs.iter().map(Vec::len).sum::<usize>();
    let loss = outputs
        .iter()
        .zip(targets)
        .flat_map(|(y, t)| y.iter().zip(t))
        .map(|(&y, &t)| (y - t).powi(2))
        .sum::<f64>()
        / cells as f64;
    (loss, outputs)
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol * (1. + b.abs()), "{a} vs {b}")
}
#[test]
#[ignore = "actual OS pipeline rank"]
fn child() {
    let world: usize = std::env::var("PP_WORLD").unwrap().parse().unwrap();
    let id: usize = std::env::var("PP_ID").unwrap().parse().unwrap();
    let addr = std::env::var("PP_ADDR").unwrap().parse().unwrap();
    let mut rank = LoopbackRank::connect(addr, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let mut checks = 0;
    let mut sent = 0;
    let mut received = 0;
    for rows in [vec![2], vec![2, 1, 3, 1, 2], vec![1, 2, 1, 3, 2, 1, 2]] {
        let w = 3;
        let mut weights: Vec<_> = (0..world).map(|r| values(w * w, r + 7)).collect();
        let mut stage =
            PipelineStage::new(w, weights[id].clone(), PipelineLimits::default()).unwrap();
        for step in 0..4 {
            let mut x: Vec<_> = rows
                .iter()
                .enumerate()
                .map(|(i, &r)| values(r * w, step * 3 + i + 1))
                .collect();
            let target: Vec<_> = rows
                .iter()
                .enumerate()
                .map(|(i, &r)| values(r * w, step * 7 + i + 12))
                .collect();
            let (loss, y) = eval(w, &weights, &x, &target);
            let report = stage
                .train_step(
                    &mut rank,
                    &rows,
                    (id == 0).then_some(x.as_slice()),
                    (id + 1 == world).then_some(target.as_slice()),
                    0.03,
                    WAIT,
                )
                .unwrap();
            close(report.loss, loss, 1e-12);
            checks += 1;
            let warm = (world - id - 1).min(rows.len());
            let mut expected = vec![];
            for mb in 0..warm {
                expected.push(PipelineEvent::Forward(mb));
            }
            for mb in warm..rows.len() {
                expected.push(PipelineEvent::Forward(mb));
                expected.push(PipelineEvent::Backward(mb - warm));
            }
            for mb in rows.len() - warm..rows.len() {
                expected.push(PipelineEvent::Backward(mb));
            }
            assert_eq!(report.events, expected);
            assert_eq!(report.peak_activation_slots, (warm + 1).min(rows.len()));
            sent += report.sent_payload_elements;
            received += report.received_payload_elements;
            if id + 1 == world {
                for (&a, &b) in report
                    .local_predictions
                    .iter()
                    .flatten()
                    .zip(y.iter().flatten())
                {
                    close(a, b, 1e-12);
                    checks += 1;
                }
            }
            let e = 1e-5;
            if id == 0 {
                for mb in 0..x.len() {
                    for k in 0..x[mb].len() {
                        let old = x[mb][k];
                        x[mb][k] = old + e;
                        let hi = eval(w, &weights, &x, &target).0;
                        x[mb][k] = old - e;
                        let lo = eval(w, &weights, &x, &target).0;
                        x[mb][k] = old;
                        close(
                            report.local_input_gradients[mb][k],
                            (hi - lo) / (2. * e),
                            1e-8,
                        );
                        checks += 1;
                    }
                }
            }
            let mut expected_weights = weights.clone();
            for r in 0..world {
                for k in 0..w * w {
                    let old = weights[r][k];
                    weights[r][k] = old + e;
                    let hi = eval(w, &weights, &x, &target).0;
                    weights[r][k] = old - e;
                    let lo = eval(w, &weights, &x, &target).0;
                    weights[r][k] = old;
                    expected_weights[r][k] = old - 0.03 * (hi - lo) / (2. * e);
                }
            }
            for (&a, &b) in stage.weights().iter().zip(&expected_weights[id]) {
                close(a, b, 1e-8);
                checks += 1;
            }
            let actual = rank.all_gather(stage.weights(), WAIT).unwrap();
            weights = actual.chunks_exact(w * w).map(<[f64]>::to_vec).collect();
            assert_eq!(report.applied_step, step as u64 + 1);
        }
        // All ranks agree on a malformed global microbatch shape. A failing
        // call cannot publish changes; tested separately in caller fault path.
    }
    rank.finish(WAIT).unwrap();
    println!("rank {id}: {checks} scalar comparisons; sent {sent}, received {received} direct payload elements");
}
#[test]
fn native_pipeline_1f1b() {
    for world in [2, 3, 4] {
        let coordinator = LoopbackCoordinator::bind(
            world,
            TOKEN,
            LoopbackConfig {
                startup_timeout: WAIT,
                generation_timeout: WAIT,
                ..Default::default()
            },
        )
        .unwrap();
        let addr = coordinator.address().unwrap();
        let server = std::thread::spawn(move || coordinator.run());
        let children: Vec<_> = (0..world)
            .map(|id| {
                Command::new(std::env::current_exe().unwrap())
                    .args(["--ignored", "--exact", "child", "--nocapture"])
                    .env("PP_WORLD", world.to_string())
                    .env("PP_ID", id.to_string())
                    .env("PP_ADDR", addr.to_string())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for child in children {
            let r = child.wait_with_output().unwrap();
            assert!(
                r.status.success(),
                "{} {}",
                String::from_utf8_lossy(&r.stdout),
                String::from_utf8_lossy(&r.stderr)
            );
            println!("{}", String::from_utf8_lossy(&r.stdout));
        }
        server.join().unwrap().unwrap();
    }
}
#[test]
#[ignore = "real rank fault child"]
fn fault_child() {
    let id: usize = std::env::var("PP_ID").unwrap().parse().unwrap();
    let addr = std::env::var("PP_ADDR").unwrap().parse().unwrap();
    let mut rank = LoopbackRank::connect(addr, id, 2, TOKEN, Limits::default(), WAIT).unwrap();
    let weights = values(9, id + 7);
    let mut stage = PipelineStage::new(3, weights.clone(), PipelineLimits::default()).unwrap();
    let bad = vec![vec![0.; 5]];
    let good = vec![vec![0.; 6]];
    let result = stage.train_step(
        &mut rank,
        &[2],
        (id == 0).then_some(bad.as_slice()),
        (id == 1).then_some(good.as_slice()),
        0.01,
        WAIT,
    );
    assert!(result.is_err());
    assert_eq!(stage.weights(), &weights);
    assert_eq!(stage.step_count(), 0);
}
#[test]
fn pipeline_cancel_before_publication() {
    let coordinator = LoopbackCoordinator::bind(
        2,
        TOKEN,
        LoopbackConfig {
            startup_timeout: WAIT,
            generation_timeout: WAIT,
            ..Default::default()
        },
    )
    .unwrap();
    let addr = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    let children: Vec<_> = (0..2)
        .map(|id| {
            Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "fault_child", "--nocapture"])
                .env("PP_ID", id.to_string())
                .env("PP_ADDR", addr.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for child in children {
        let r = child.wait_with_output().unwrap();
        assert!(
            r.status.success(),
            "{} {}",
            String::from_utf8_lossy(&r.stdout),
            String::from_utf8_lossy(&r.stderr)
        );
    }
    assert!(server.join().unwrap().is_err());
}

#[test]
#[ignore = "real rank abrupt exit child"]
fn crash_child() {
    let id: usize = std::env::var("PP_ID").unwrap().parse().unwrap();
    let addr = std::env::var("PP_ADDR").unwrap().parse().unwrap();
    let mut rank = LoopbackRank::connect(addr, id, 2, TOKEN, Limits::default(), WAIT).unwrap();
    let weights = values(9, id + 7);
    let mut stage = PipelineStage::new(3, weights.clone(), PipelineLimits::default()).unwrap();
    let x = vec![vec![0.2; 6]];
    if id == 1 {
        // Accept exactly the same step metadata then exit without running
        // destructors: the other OS rank must not publish an update.
        let lr = 0.01_f64.to_bits();
        rank.all_gather(
            &[
                3.,
                1.,
                1.,
                0.,
                f64::from(lr as u32),
                f64::from((lr >> 32) as u32),
                2.,
            ],
            WAIT,
        )
        .unwrap();
        std::process::exit(77);
    }
    assert!(stage
        .train_step(&mut rank, &[2], Some(&x), None, 0.01, WAIT)
        .is_err());
    assert_eq!(stage.weights(), &weights);
    assert_eq!(stage.step_count(), 0);
}
#[test]
fn pipeline_abrupt_peer_exit_before_update() {
    let coordinator = LoopbackCoordinator::bind(
        2,
        TOKEN,
        LoopbackConfig {
            startup_timeout: WAIT,
            generation_timeout: WAIT,
            ..Default::default()
        },
    )
    .unwrap();
    let addr = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    let children: Vec<_> = (0..2)
        .map(|id| {
            Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "crash_child", "--nocapture"])
                .env("PP_ID", id.to_string())
                .env("PP_ADDR", addr.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for (id, child) in children.into_iter().enumerate() {
        let r = child.wait_with_output().unwrap();
        if id == 1 {
            assert_eq!(r.status.code(), Some(77));
        } else {
            assert!(
                r.status.success(),
                "{} {}",
                String::from_utf8_lossy(&r.stdout),
                String::from_utf8_lossy(&r.stderr)
            );
        }
    }
    assert!(server.join().unwrap().is_err());
}
