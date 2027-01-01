use aixr_collective::{
    fsdp_model::{DenseShape, ModelLimits, ShardedMlp},
    FsdpConfig, FsdpLayer, FsdpLimits, FsdpStep, Limits, LoopbackConfig, LoopbackCoordinator,
    LoopbackRank, Partition,
};
use std::{
    process::{Command, Stdio},
    time::Duration,
};
const WAIT: Duration = Duration::from_secs(30);
const TOKEN: [u8; 16] = [73; 16];
const SHAPES: [DenseShape; 4] = [
    DenseShape {
        input: 2,
        output: 3,
    },
    DenseShape {
        input: 3,
        output: 4,
    },
    DenseShape {
        input: 4,
        output: 3,
    },
    DenseShape {
        input: 3,
        output: 1,
    },
];
fn config() -> FsdpConfig {
    FsdpConfig {
        learning_rate: 0.025,
        beta1: 0.83,
        beta2: 0.94,
        epsilon: 1e-8,
        weight_decay: 0.02,
    }
}
fn weights() -> Vec<Vec<f64>> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(l, s)| {
            (0..s.elements().unwrap())
                .map(|i| (((l * 13 + i * 7) % 29) as f64 - 14.) / 31.)
                .collect()
        })
        .collect()
}
fn examples(rank: usize, step: usize) -> (Vec<f64>, Vec<f64>) {
    let n = (rank + step) % 4;
    (
        (0..n * 2)
            .map(|i| ((rank * 11 + step * 3 + i * 5) % 31) as f64 / 15. - 1.)
            .collect(),
        (0..n)
            .map(|i| ((rank * 7 + step + i * 3) % 11) as f64 / 5. - 1.)
            .collect(),
    )
}
fn oracle(w: &[Vec<f64>], xs: &[f64], ts: &[f64]) -> f64 {
    xs.as_chunks::<2>()
        .0
        .iter()
        .zip(ts)
        .map(|(x, t)| {
            let mut a = x.to_vec();
            for (l, s) in SHAPES.iter().enumerate() {
                a = (0..s.output)
                    .map(|j| {
                        let z = (0..s.input)
                            .map(|i| a[i] * w[l][i * s.output + j])
                            .sum::<f64>()
                            + w[l][s.input * s.output + j];
                        if l + 1 < SHAPES.len() {
                            z.tanh()
                        } else {
                            z
                        }
                    })
                    .collect();
            }
            (a[0] - t).powi(2) / 2.
        })
        .sum()
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol * (1. + y.abs()), "{x} != {y}");
}
#[test]
#[ignore = "actual worker subprocess"]
fn child() {
    let addr = std::env::var("MODEL_ADDR").unwrap().parse().unwrap();
    let id = std::env::var("MODEL_ID").unwrap().parse::<usize>().unwrap();
    let world = std::env::var("MODEL_WORLD")
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let mut rank = LoopbackRank::connect(addr, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let mut w = weights();
    let mut m = w.iter().map(|v| vec![0.; v.len()]).collect::<Vec<_>>();
    let mut v = m.clone();
    let c = config();
    let shards = w
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let p = Partition::new(w.len(), world, 100).unwrap();
            FsdpLayer::new_shard(
                i as u64,
                w.len(),
                world,
                id,
                w[p.actual_range(id).unwrap()].to_vec(),
                c,
                FsdpLimits::default(),
            )
            .unwrap()
            .shard()
            .clone()
        })
        .collect();
    let mut model = ShardedMlp::restore(
        SHAPES.to_vec(),
        shards,
        FsdpLimits::default(),
        ModelLimits::default(),
    )
    .unwrap();
    let mut checked = 0;
    for step in 1..=8 {
        let (x, t) = examples(id, step);
        let all = (0..world).map(|r| examples(r, step)).collect::<Vec<_>>();
        let total = all.iter().map(|(_, t)| t.len()).sum::<usize>();
        let loss = oracle(&w, &x, &t);
        let report = if step % 2 == 0 {
            let path = std::env::temp_dir()
                .join(format!("aixr-fsdp-offload-{}-{step}", std::process::id()));
            let worker = aixr_collective::OptimizerOffload::open(
                &path,
                aixr_collective::OffloadLimits {
                    max_host_elements: 0,
                    ..Default::default()
                },
            )
            .unwrap();
            let r = model
                .train_offloaded(&mut rank, &x, &t, 8., WAIT, &worker)
                .unwrap();
            assert_eq!(r.staged_offload_shards, 4);
            let stats = worker.stats().unwrap().wait().unwrap();
            assert_eq!(stats.host_elements, 0);
            assert_eq!(stats.read_bytes, stats.written_bytes);
            assert_eq!(
                r.staged_offload_bytes,
                416 + r.persistent_shard_bytes as u64
            );
            drop(worker);
            std::fs::remove_dir_all(path).unwrap();
            r
        } else {
            model.train(&mut rank, &x, &t, 16., WAIT).unwrap()
        };
        assert_eq!(report.outcome, FsdpStep::Applied(step as u64));
        assert_eq!(report.parameter_gathers, 8);
        assert_eq!(report.gradient_ready_workers, 3);
        assert_eq!(report.worker_prefetches, 5);
        assert!(report.peak_full_parameter_elements < 43);
        close(report.local_loss_sum, loss, 2e-8);
        let mut grad = w.iter().map(|v| vec![0.; v.len()]).collect::<Vec<_>>();
        for l in 0..w.len() {
            for i in 0..w[l].len() {
                let old = w[l][i];
                let eps = 1e-5;
                w[l][i] = old + eps;
                let plus = all.iter().map(|(x, t)| oracle(&w, x, t)).sum::<f64>();
                w[l][i] = old - eps;
                let minus = all.iter().map(|(x, t)| oracle(&w, x, t)).sum::<f64>();
                w[l][i] = old;
                grad[l][i] = (plus - minus) / (2. * eps * total as f64);
            }
        }
        for l in 0..w.len() {
            for i in 0..w[l].len() {
                let g = grad[l][i];
                m[l][i] = c.beta1 * m[l][i] + (1. - c.beta1) * g;
                v[l][i] = c.beta2 * v[l][i] + (1. - c.beta2) * g * g;
                w[l][i] = w[l][i] * (1. - c.learning_rate * c.weight_decay)
                    - c.learning_rate * m[l][i]
                        / (1. - c.beta1.powi(step as i32))
                        / ((v[l][i] / (1. - c.beta2.powi(step as i32))).sqrt() + c.epsilon);
            }
        }
        for (l, s) in model.shards().enumerate() {
            for (j, i) in Partition::new(w[l].len(), world, 100)
                .unwrap()
                .actual_range(id)
                .unwrap()
                .enumerate()
            {
                close(s.parameters[j], w[l][i], 2e-8);
                close(s.first[j], m[l][i], 2e-8);
                close(s.second[j], v[l][i], 2e-8);
                checked += 3;
            }
        }
    }
    let old = model.shards().cloned().collect::<Vec<_>>();
    let r = model.train(&mut rank, &[], &[], 8., WAIT).unwrap();
    assert_eq!(r.outcome, FsdpStep::EmptyBatch);
    let target = if id == 0 { f64::MAX } else { 0. };
    let r = model
        .train(&mut rank, &[0.3, 0.2], &[target], 8., WAIT)
        .unwrap();
    assert_eq!(r.outcome, FsdpStep::SkippedOverflow);
    assert_eq!(model.shards().cloned().collect::<Vec<_>>(), old);
    let path =
        std::env::temp_dir().join(format!("aixr-fsdp-offload-failure-{}", std::process::id()));
    let worker = aixr_collective::OptimizerOffload::open(
        &path,
        aixr_collective::OffloadLimits {
            max_file_bytes: if id == 0 { 1 } else { 1 << 20 },
            max_host_elements: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(model
        .train_offloaded(&mut rank, &[0.1, 0.2], &[0.3], 8., WAIT, &worker)
        .is_err());
    assert_eq!(model.shards().cloned().collect::<Vec<_>>(), old);
    drop(worker);
    std::fs::remove_dir_all(path).unwrap();
    let initial = (0..6).map(|i| i as f64 / 10. - 0.2).collect::<Vec<_>>();
    let owned = Partition::new(6, world, 100)
        .unwrap()
        .actual_range(id)
        .unwrap();
    let mut tied = FsdpLayer::new_shard(
        101,
        6,
        world,
        id,
        initial[owned.clone()].to_vec(),
        c,
        FsdpLimits::default(),
    )
    .unwrap();
    let samples = [0.3 + id as f64 * 0.1, 0.2 - id as f64 * 0.05];
    assert_eq!(
        aixr_collective::fsdp_model::train_tied_dense(
            &mut tied,
            &mut rank,
            2,
            &samples,
            &[0.4, -0.3],
            8.,
            ModelLimits::default(),
            WAIT
        )
        .unwrap(),
        FsdpStep::Applied(1)
    );
    let loss = |w: &[f64]| {
        (0..world)
            .map(|r| {
                let x = [0.3 + r as f64 * 0.1, 0.2 - r as f64 * 0.05];
                let h = [
                    (x[0] * w[0] + x[1] * w[2] + w[4]).tanh(),
                    (x[0] * w[1] + x[1] * w[3] + w[5]).tanh(),
                ];
                let y = [
                    h[0] * w[0] + h[1] * w[2] + w[4],
                    h[0] * w[1] + h[1] * w[3] + w[5],
                ];
                (y[0] - 0.4).powi(2) / 2. + (y[1] + 0.3).powi(2) / 2.
            })
            .sum::<f64>()
            / world as f64
    };
    for (j, i) in owned.enumerate() {
        let mut p = initial.clone();
        let mut n = initial.clone();
        p[i] += 1e-5;
        n[i] -= 1e-5;
        let g = (loss(&p) - loss(&n)) / 2e-5;
        close(tied.shard().first[j], (1. - c.beta1) * g, 2e-9);
        close(tied.shard().second[j], (1. - c.beta2) * g * g, 2e-9);
        close(
            tied.shard().parameters[j],
            initial[i] * (1. - c.learning_rate * c.weight_decay)
                - c.learning_rate * g / (g.abs() + c.epsilon),
            2e-8,
        );
    }
    rank.finish(WAIT).unwrap();
    println!("rank {id}: {checked} independent finite difference optimizer values");
}
#[test]
fn actual_multilayer_fsdp() {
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
        let exe = std::env::current_exe().unwrap();
        let children = (0..world)
            .map(|id| {
                Command::new(&exe)
                    .args(["--ignored", "--exact", "child", "--nocapture"])
                    .env("MODEL_ADDR", addr.to_string())
                    .env("MODEL_ID", id.to_string())
                    .env("MODEL_WORLD", world.to_string())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        for child in children {
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "{} {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            print!("{}", String::from_utf8_lossy(&out.stdout));
        }
        let stats = server.join().unwrap().unwrap();
        println!(
            "world {world}: {} generations, {} bytes sent, {} bytes received",
            stats.generations, stats.sent_payload_bytes, stats.received_payload_bytes
        );
    }
}

#[cfg(unix)]
#[test]
#[ignore = "actual checkpoint worker subprocess"]
fn checkpoint_child() {
    use aixr_collective::{
        elastic_checkpoint::{ElasticCursor, ElasticGeneration, ElasticLimits, PublishPhase},
        fsdp_model::checkpoint,
        DynamicLossScaler, GlobalSampler, SamplerConfig, SamplerLimits,
    };
    let addr = std::env::var("MODEL_ADDR").unwrap().parse().unwrap();
    let id = std::env::var("MODEL_ID").unwrap().parse::<usize>().unwrap();
    let world = std::env::var("MODEL_WORLD")
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let path = std::path::PathBuf::from(std::env::var("MODEL_PATH").unwrap());
    let attempt = std::env::var("MODEL_ATTEMPT")
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let kill = std::env::var("MODEL_KILL").unwrap();
    let mut rank = LoopbackRank::connect(addr, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let limits = ElasticLimits::default();
    if attempt == 4 {
        let offload = path.join(format!("swap-{}-{}", attempt, id));
        let r = checkpoint::advance_file_backed(
            &path,
            &mut rank,
            attempt,
            911,
            &offload,
            aixr_collective::OffloadLimits {
                max_host_elements: 0,
                ..Default::default()
            },
            limits,
            ModelLimits::default(),
            WAIT,
            |ids| {
                let mut x = Vec::new();
                let mut t = Vec::new();
                for i in ids {
                    x.extend([*i as f64 / 13., 1. - *i as f64 / 11.]);
                    t.push((*i % 7) as f64 / 3. - 1.);
                }
                Ok((x, t))
            },
        )
        .unwrap();
        assert_eq!(r.outcome, FsdpStep::Applied(3));
        assert_eq!(r.staged_offload_shards, 4);
        rank.finish(WAIT).unwrap();
        return;
    }
    let (mut model, mut scaler, mut sampler, prior) =
        match checkpoint::recover(&path, world, id, limits, ModelLimits::default()).unwrap() {
            Some(r) => (
                r.model,
                r.scaler,
                GlobalSampler::restore(r.cursor.sampler, limits.sampler).unwrap(),
                r.generation.generation,
            ),
            None => {
                let w = weights();
                let c = config();
                let shards = w
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        let p = Partition::new(w.len(), world, 100).unwrap();
                        FsdpLayer::new_shard(
                            i as u64,
                            w.len(),
                            world,
                            id,
                            w[p.actual_range(id).unwrap()].to_vec(),
                            c,
                            FsdpLimits::default(),
                        )
                        .unwrap()
                        .shard()
                        .clone()
                    })
                    .collect();
                (
                    ShardedMlp::restore(
                        SHAPES.to_vec(),
                        shards,
                        limits.fsdp,
                        ModelLimits::default(),
                    )
                    .unwrap(),
                    DynamicLossScaler::new(8., 1., 64., 2., 0.5, 2).unwrap(),
                    GlobalSampler::new(
                        SamplerConfig {
                            rows: 13,
                            global_batch_size: 5,
                            seed: 77,
                            shuffle: true,
                        },
                        SamplerLimits::default(),
                    )
                    .unwrap(),
                    0,
                )
            }
        };
    let batch = sampler.prepare(world).unwrap();
    let ids = batch.rank_ids(id).unwrap();
    let mut x = Vec::new();
    let mut t = Vec::new();
    for i in ids {
        x.extend([*i as f64 / 13., 1. - *i as f64 / 11.]);
        t.push((*i % 7) as f64 / 3. - 1.);
    }
    // Real coordinated overflow; no batch commit, scaler backoff persists.
    if prior == 1 {
        let mut invalid = t.clone();
        if id == 0 && !invalid.is_empty() {
            invalid[0] = f64::MAX;
        }
        assert_eq!(
            model
                .train_scaled(&mut rank, &x, &invalid, &mut scaler, WAIT)
                .unwrap()
                .outcome,
            FsdpStep::SkippedOverflow
        );
    }
    assert_eq!(
        model
            .train_scaled(&mut rank, &x, &t, &mut scaler, WAIT)
            .unwrap()
            .outcome,
        FsdpStep::Applied(prior + 1)
    );
    let cursor = ElasticCursor {
        sampler: sampler.commit(&batch).unwrap(),
        dataset_id: 911,
        rng_key: 81,
        rng_counter: prior + 1,
    };
    checkpoint::publish(
        &path,
        ElasticGeneration {
            generation: prior + 1,
            attempt,
            prior,
        },
        &mut rank,
        &model,
        cursor,
        scaler,
        limits,
        WAIT,
        |phase| {
            if id == 0
                && ((kill == "before" && phase == PublishPhase::BeforeCommit)
                    || (kill == "after" && phase == PublishPhase::AfterCommitBeforeAck))
            {
                std::process::exit(77);
            }
        },
    )
    .unwrap();
    rank.finish(WAIT).unwrap();
}
#[cfg(unix)]
#[test]
fn durable_multilayer_restart_and_scaler() {
    use aixr_collective::{elastic_checkpoint::ElasticLimits, fsdp_model::checkpoint};
    let root = std::env::temp_dir().join(format!("aixr-ml-fsdp-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let split = root.join("split");
    let continuous = root.join("continuous");
    std::fs::create_dir(&split).unwrap();
    std::fs::create_dir(&continuous).unwrap();
    let exec = |path: &std::path::Path, world: usize, attempt: u64, kill: &str| {
        let co = LoopbackCoordinator::bind(
            world,
            TOKEN,
            LoopbackConfig {
                startup_timeout: WAIT,
                generation_timeout: WAIT,
                ..Default::default()
            },
        )
        .unwrap();
        let addr = co.address().unwrap();
        let server = std::thread::spawn(move || co.run());
        let exe = std::env::current_exe().unwrap();
        let children = (0..world)
            .map(|id| {
                Command::new(&exe)
                    .args(["--ignored", "--exact", "checkpoint_child", "--nocapture"])
                    .env("MODEL_ADDR", addr.to_string())
                    .env("MODEL_ID", id.to_string())
                    .env("MODEL_WORLD", world.to_string())
                    .env("MODEL_PATH", path)
                    .env("MODEL_ATTEMPT", attempt.to_string())
                    .env("MODEL_KILL", kill)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        for (id, child) in children.into_iter().enumerate() {
            let out = child.wait_with_output().unwrap();
            if kill == "none" {
                assert!(
                    out.status.success(),
                    "{} {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            } else if id == 0 {
                assert_eq!(out.status.code(), Some(77));
            }
        }
        let r = server.join().unwrap();
        if kill == "none" {
            r.unwrap();
        }
    };
    exec(&split, 2, 1, "none");
    exec(&split, 3, 2, "before");
    let r = checkpoint::recover(
        &split,
        1,
        0,
        ElasticLimits::default(),
        ModelLimits::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(r.generation.generation, 1);
    exec(&split, 4, 3, "after");
    let r = checkpoint::recover(
        &split,
        1,
        0,
        ElasticLimits::default(),
        ModelLimits::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(r.generation.generation, 2);
    exec(&split, 1, 4, "none");
    for i in 1..=3 {
        exec(&continuous, 1, i, "none");
    }
    let expected = checkpoint::recover(
        &continuous,
        1,
        0,
        ElasticLimits::default(),
        ModelLimits::default(),
    )
    .unwrap()
    .unwrap();
    let actual = checkpoint::recover(
        &split,
        1,
        0,
        ElasticLimits::default(),
        ModelLimits::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(actual.cursor, expected.cursor);
    assert_eq!(actual.scaler, expected.scaler);
    assert_eq!(actual.scaler.scale(), 8.);
    let mut checked = 0;
    for (a, b) in actual.model.shards().zip(expected.model.shards()) {
        assert_eq!(a.step, 3);
        for (a, b) in a
            .parameters
            .iter()
            .chain(&a.first)
            .chain(&a.second)
            .zip(b.parameters.iter().chain(&b.first).chain(&b.second))
        {
            close(*a, *b, 1e-12);
            checked += 1;
        }
    }
    println!("actual 13 OS rank processes, 2→3 precommit abort→4 postcommit abort→1, {checked} parameter/moment comparisons, exact sampler/scaler");
    std::fs::remove_dir_all(root).unwrap();
}
