#![cfg(unix)]
use aixr_collective::{
    elastic_checkpoint::*, FsdpConfig, FsdpLayer, FsdpLimits, FsdpStep, GlobalSampler, Limits,
    LoopbackConfig, LoopbackCoordinator, LoopbackRank, Partition, SamplerConfig, SamplerLimits,
};
use std::{
    path::Path,
    process::{Command, Stdio},
    time::Duration,
};
const TOKEN: [u8; 16] = [190; 16];
const WAIT: Duration = Duration::from_secs(10);
const N: usize = 13;
const DATASET: u64 = 0x987654321;
const KEY: u64 = 0x1234567890ab;
fn cfg() -> FsdpConfig {
    FsdpConfig {
        learning_rate: 0.0125,
        beta1: 0.8,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.02,
    }
}
fn sampler() -> GlobalSampler {
    GlobalSampler::new(
        SamplerConfig {
            rows: 10,
            global_batch_size: 4,
            seed: 887,
            shuffle: true,
        },
        SamplerLimits::default(),
    )
    .unwrap()
}
// Counter-keyed, world-independent exact dyadic derivative of a linear
// objective. Each sample contributes a deterministic stochastic term.
fn derivative(sample: usize, counter: u64, j: usize) -> f64 {
    let z = (sample as u64).wrapping_mul(0x9e3779b97f4a7c15)
        ^ KEY
        ^ counter.wrapping_mul(472669)
        ^ j as u64;
    ((z % 31) as f64 - 15.) / 32.
}
fn initial() -> Vec<f64> {
    (0..N).map(|j| (j as f64 - 6.) / 8.).collect()
}
fn reference(steps: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, ElasticCursor) {
    let mut s = sampler();
    let mut p = initial();
    let mut m = vec![0.; N];
    let mut v = vec![0.; N];
    let mut rng = 0;
    let c = cfg();
    for step in 1..=steps {
        let b = s.prepare(1).unwrap();
        let count = b.global_samples();
        for j in 0..N {
            let g = b
                .ids()
                .iter()
                .enumerate()
                .map(|(i, &sample)| derivative(sample, rng + i as u64, j))
                .sum::<f64>()
                / count as f64;
            m[j] = c.beta1 * m[j] + (1. - c.beta1) * g;
            v[j] = c.beta2 * v[j] + (1. - c.beta2) * g * g;
            p[j] = p[j] * (1. - c.learning_rate * c.weight_decay)
                - c.learning_rate * (m[j] / (1. - c.beta1.powf(step as f64)))
                    / ((v[j] / (1. - c.beta2.powf(step as f64))).sqrt() + c.epsilon);
        }
        rng += count as u64;
        s.commit(&b).unwrap();
    }
    (
        p,
        m,
        v,
        ElasticCursor {
            sampler: s.checkpoint(),
            dataset_id: DATASET,
            rng_key: KEY,
            rng_counter: rng,
        },
    )
}
fn verify(layer: &FsdpLayer, cur: ElasticCursor, world: usize, id: usize) {
    let (p, m, v, c) = reference(layer.shard().step);
    assert_eq!(cur, c);
    let range = Partition::new(N, world, 100)
        .unwrap()
        .actual_range(id)
        .unwrap();
    for (actual, expect) in [
        (&layer.shard().parameters, &p[range.clone()]),
        (&layer.shard().first, &m[range.clone()]),
        (&layer.shard().second, &v[range]),
    ] {
        assert_eq!(actual, expect);
    }
}
#[test]
#[ignore = "independent elastic rank"]
fn child() {
    let root = std::env::var("EL_ROOT").unwrap();
    let root = Path::new(&root);
    let world: usize = std::env::var("EL_WORLD").unwrap().parse().unwrap();
    let id: usize = std::env::var("EL_ID").unwrap().parse().unwrap();
    let generation: u64 = std::env::var("EL_GENERATION").unwrap().parse().unwrap();
    let prior: u64 = std::env::var("EL_PRIOR").unwrap().parse().unwrap();
    let attempt: u64 = std::env::var("EL_ATTEMPT").unwrap().parse().unwrap();
    let mode = std::env::var("EL_MODE").unwrap();
    let addr = std::env::var("EL_ADDR").unwrap().parse().unwrap();
    let mut rank = LoopbackRank::connect(addr, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let limits = ElasticLimits::default();
    let (mut layer, mut s, mut rng) =
        if let Some(r) = recover_latest(root, world, id, limits).unwrap() {
            assert_eq!(r.generation.generation, prior);
            let layer = FsdpLayer::restore(r.state, FsdpLimits::default()).unwrap();
            verify(&layer, r.cursor, world, id);
            (
                layer,
                GlobalSampler::restore(r.cursor.sampler, SamplerLimits::default()).unwrap(),
                r.cursor.rng_counter,
            )
        } else {
            assert_eq!(prior, 0);
            let owned = Partition::new(N, world, 100)
                .unwrap()
                .actual_range(id)
                .unwrap();
            (
                FsdpLayer::new_shard(
                    1,
                    N,
                    world,
                    id,
                    initial()[owned].to_vec(),
                    cfg(),
                    FsdpLimits::default(),
                )
                .unwrap(),
                sampler(),
                0,
            )
        };
    let b = s.prepare(world).unwrap();
    let samples = b.rank_range(id).unwrap();
    let mut grad = vec![0.; N];
    for i in samples.clone() {
        for (j, d) in grad.iter_mut().enumerate() {
            *d += derivative(b.ids()[i], rng + i as u64, j);
        }
    }
    let state = layer
        .train_step(&mut rank, &grad, samples.len() as u64, WAIT)
        .unwrap();
    assert_eq!(state, FsdpStep::Applied(generation));
    rng += b.global_samples() as u64;
    s.commit(&b).unwrap();
    let cur = ElasticCursor {
        sampler: s.checkpoint(),
        dataset_id: DATASET,
        rng_key: KEY,
        rng_counter: rng,
    };
    verify(&layer, cur, world, id);
    let res = publish_rank(
        root,
        ElasticGeneration {
            generation,
            attempt,
            prior,
        },
        &mut rank,
        &layer,
        cur,
        limits,
        WAIT,
        |phase| {
            if (mode == "rank" && id == world - 1 && phase == PublishPhase::RankSynced)
                || (mode == "before" && id == 0 && phase == PublishPhase::BeforeCommit)
                || (mode == "after" && id == 0 && phase == PublishPhase::AfterCommitBeforeAck)
            {
                std::process::exit(77);
            }
        },
    );
    if mode == "ok" {
        res.unwrap();
        rank.finish(WAIT).unwrap();
    } else {
        assert!(res.is_err());
    }
    println!(
        "rank {id} recovered and verified {} local parameter/moment scalars",
        layer.shard().parameters.len() * 3
    );
}
fn run(root: &Path, world: usize, generation: u64, prior: u64, attempt: u64, mode: &str) {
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
                .env("EL_ROOT", root)
                .env("EL_WORLD", world.to_string())
                .env("EL_ID", id.to_string())
                .env("EL_GENERATION", generation.to_string())
                .env("EL_PRIOR", prior.to_string())
                .env("EL_ATTEMPT", attempt.to_string())
                .env("EL_MODE", mode)
                .env("EL_ADDR", addr.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for (id, child) in children.into_iter().enumerate() {
        let r = child.wait_with_output().unwrap();
        if (mode == "rank" && id == world - 1) || ((mode == "before" || mode == "after") && id == 0)
        {
            assert_eq!(r.status.code(), Some(77));
        } else {
            assert!(
                r.status.success(),
                "{} {}",
                String::from_utf8_lossy(&r.stdout),
                String::from_utf8_lossy(&r.stderr)
            );
        }
        println!("{}", String::from_utf8_lossy(&r.stdout));
    }
    assert_eq!(server.join().unwrap().is_ok(), mode == "ok");
}
#[test]
fn elastic_rank_restart_and_ambiguous_commit() {
    let root = std::env::temp_dir().join(format!("aixr-elastic-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let limits = ElasticLimits::default();
    assert!(recover_latest(&root, 1, 0, limits).unwrap().is_none());
    run(&root, 2, 1, 0, 1, "ok");
    run(&root, 3, 2, 1, 2, "rank");
    assert_eq!(
        recover_latest(&root, 4, 0, limits)
            .unwrap()
            .unwrap()
            .generation
            .generation,
        1
    );
    run(&root, 4, 2, 1, 3, "before");
    assert_eq!(
        recover_latest(&root, 1, 0, limits)
            .unwrap()
            .unwrap()
            .generation
            .generation,
        1
    );
    run(&root, 3, 2, 1, 4, "ok");
    // Rank zero exits after atomic commit but before collective ACK. All
    // surviving processes see an error; recovered epoch is nevertheless 3.
    run(&root, 4, 3, 2, 5, "after");
    let r = recover_latest(&root, 1, 0, limits).unwrap().unwrap();
    assert_eq!(r.generation.generation, 3);
    verify(
        &FsdpLayer::restore(r.state, FsdpLimits::default()).unwrap(),
        r.cursor,
        1,
        0,
    );
    run(&root, 2, 4, 3, 6, "ok");
    run(&root, 1, 5, 4, 7, "ok");
    for world in [1, 2, 3, 4, 9] {
        for id in 0..world {
            let r = recover_latest(&root, world, id, limits).unwrap().unwrap();
            assert_eq!(r.generation.generation, 5);
            verify(
                &FsdpLayer::restore(r.state, FsdpLimits::default()).unwrap(),
                r.cursor,
                world,
                id,
            );
        }
    }
    // A visible committed generation with corrupted payload is a hard
    // failure, not permission to roll back and duplicate a committed batch.
    let path = root.join("attempt-5-7/rank-0.bin");
    let mut b = std::fs::read(&path).unwrap();
    b[7] ^= 1;
    std::fs::write(&path, b).unwrap();
    assert!(recover_latest(&root, 1, 0, limits).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
