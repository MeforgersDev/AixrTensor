use aixr_collective::{
    reshard_layer, FsdpConfig, FsdpLayer, FsdpLimits, FsdpStep, Limits, LoopbackConfig,
    LoopbackCoordinator, LoopbackRank, Partition,
};
use std::{
    process::{Command, Stdio},
    time::Duration,
};
const WAIT: Duration = Duration::from_secs(20);
const TOKEN: [u8; 16] = [61; 16];
fn config() -> FsdpConfig {
    FsdpConfig {
        learning_rate: 0.015,
        beta1: 0.82,
        beta2: 0.96,
        epsilon: 1e-8,
        weight_decay: 0.02,
    }
}
fn fixture(n: usize) -> Vec<f64> {
    (0..n).map(|i| i as f64 * 0.08 - 0.4).collect()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12 * (1. + a.abs()), "{a} != {b}")
}
#[test]
#[ignore = "actual OS rank child"]
fn child() {
    let addr = std::env::var("FSDP_ADDR").unwrap().parse().unwrap();
    let world: usize = std::env::var("FSDP_WORLD").unwrap().parse().unwrap();
    let id: usize = std::env::var("FSDP_RANK").unwrap().parse().unwrap();
    let mut rank = LoopbackRank::connect(addr, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let mut compared = 0;
    for n in [17, 2] {
        let p = Partition::new(n, world, 100).unwrap();
        let owned = p.actual_range(id).unwrap();
        let mut reference = fixture(n);
        let mut m = vec![0.; n];
        let mut v = vec![0.; n];
        let c = config();
        let mut layer = FsdpLayer::new_shard(
            n as u64,
            n,
            world,
            id,
            reference[owned.clone()].to_vec(),
            c,
            FsdpLimits::default(),
        )
        .unwrap();
        for step in 1..=12 {
            let counts: Vec<_> = (0..world).map(|r| (r + step) % 4).collect();
            let total = counts.iter().sum::<usize>();
            // Local quadratic loss, evaluated against actual temporary gather.
            let local = layer
                .with_parameters(&mut rank, WAIT, |weights| {
                    for (&x, &y) in weights.iter().zip(&reference) {
                        close(x, y);
                        compared += 1;
                    }
                    Ok(weights
                        .iter()
                        .enumerate()
                        .map(|(j, w)| counts[id] as f64 * (w - (id * 3 + j) as f64 * 0.11))
                        .collect::<Vec<_>>())
                })
                .unwrap();
            assert_eq!(layer.memory().local_parameter_elements, owned.len());
            assert_eq!(layer.memory().persistent_capacity_bytes, 24 * owned.len());
            let outcome = layer
                .train_step(&mut rank, &local, counts[id] as u64, WAIT)
                .unwrap();
            if total == 0 {
                assert_eq!(outcome, FsdpStep::EmptyBatch);
                continue;
            }
            assert_eq!(outcome, FsdpStep::Applied(step as u64));
            for j in 0..n {
                let g = (0..world)
                    .map(|r| counts[r] as f64 * (reference[j] - (r * 3 + j) as f64 * 0.11))
                    .sum::<f64>()
                    / total as f64;
                m[j] = c.beta1 * m[j] + (1. - c.beta1) * g;
                v[j] = c.beta2 * v[j] + (1. - c.beta2) * g * g;
                reference[j] = reference[j] * (1. - c.learning_rate * c.weight_decay)
                    - c.learning_rate * (m[j] / (1. - c.beta1.powf(step as f64)))
                        / ((v[j] / (1. - c.beta2.powf(step as f64))).sqrt() + c.epsilon);
            }
            for (i, j) in owned.clone().enumerate() {
                close(layer.shard().parameters[i], reference[j]);
                close(layer.shard().first[i], m[j]);
                close(layer.shard().second[i], v[j]);
                compared += 3;
            }
        }
        let old = layer.shard().clone();
        let mut invalid = vec![0.; n];
        if id == 0 {
            invalid[0] = f64::NAN;
        }
        assert_eq!(
            layer.train_step(&mut rank, &invalid, 1, WAIT).unwrap(),
            FsdpStep::SkippedOverflow
        );
        assert_eq!(layer.shard(), &old);
        assert_eq!(
            layer.train_step(&mut rank, &[], 0, WAIT).unwrap(),
            FsdpStep::EmptyBatch
        );
        assert_eq!(layer.shard(), &old);
    }
    rank.finish(WAIT).unwrap();
    println!("rank {id} compared {compared}");
}
#[test]
fn actual_fsdp_ranks() {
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
        let children: Vec<_> = (0..world)
            .map(|id| {
                Command::new(&exe)
                    .args(["--ignored", "--exact", "child", "--nocapture"])
                    .env("FSDP_ADDR", addr.to_string())
                    .env("FSDP_WORLD", world.to_string())
                    .env("FSDP_RANK", id.to_string())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for child in children {
            let result = child.wait_with_output().unwrap();
            assert!(
                result.status.success(),
                "{} {}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
            println!("{}", String::from_utf8_lossy(&result.stdout));
        }
        let stats = server.join().unwrap().unwrap();
        println!(
            "world {world}: {} generations, received {} bytes, sent {}",
            stats.generations, stats.received_payload_bytes, stats.sent_payload_bytes
        );
    }
}
#[test]
fn checkpoint_overlap_reshard() {
    for n in [1, 2, 17, 61] {
        for from in [1, 2, 3, 7] {
            let p = Partition::new(n, from, 1000).unwrap();
            let f = fixture(n);
            let shards: Vec<_> = (0..from)
                .map(|r| {
                    let a = p.actual_range(r).unwrap();
                    let mut s = FsdpLayer::new_shard(
                        123,
                        n,
                        from,
                        r,
                        f[a.clone()].to_vec(),
                        config(),
                        FsdpLimits::default(),
                    )
                    .unwrap()
                    .shard()
                    .clone();
                    s.step = 23;
                    s.first = a.clone().map(|i| i as f64 * 2.).collect();
                    s.second = a.map(|i| i as f64 * 3.).collect();
                    s
                })
                .collect();
            for to in [1, 2, 4, 9] {
                let dest = Partition::new(n, to, 1000).unwrap();
                for id in 0..to {
                    let s = reshard_layer(&shards, to, id, FsdpLimits::default()).unwrap();
                    let a = dest.actual_range(id).unwrap();
                    assert_eq!(s.parameters, &f[a.clone()]);
                    assert_eq!(
                        s.first,
                        a.clone().map(|i| i as f64 * 2.).collect::<Vec<_>>()
                    );
                    assert_eq!(s.second, a.map(|i| i as f64 * 3.).collect::<Vec<_>>());
                    assert_eq!(s.step, 23);
                    FsdpLayer::restore(s, FsdpLimits::default()).unwrap();
                }
            }
            let mut malformed = shards.clone();
            malformed[0].step += 1;
            if from > 1 {
                assert!(reshard_layer(&malformed, 1, 0, FsdpLimits::default()).is_err());
            }
        }
    }
}

#[test]
fn durable_manifest_roundtrip_and_corruption() {
    use aixr_collective::{load_fsdp_checkpoint, save_fsdp_checkpoint};
    let root = std::env::temp_dir().join(format!("aixr-fsdp-checkpoint-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir(&root).unwrap();
    let dir = root.join("complete");
    let values = fixture(17);
    let p = Partition::new(17, 3, 100).unwrap();
    let shards: Vec<_> = (0..3)
        .map(|rank| {
            let r = p.actual_range(rank).unwrap();
            let mut shard = FsdpLayer::new_shard(
                93,
                17,
                3,
                rank,
                values[r.clone()].to_vec(),
                config(),
                FsdpLimits::default(),
            )
            .unwrap()
            .shard()
            .clone();
            shard.step = 12;
            shard.first = r.clone().map(|i| i as f64 * 0.02).collect();
            shard.second = r.map(|i| i as f64 * 0.03).collect();
            shard
        })
        .collect();
    save_fsdp_checkpoint(&dir, &shards, FsdpLimits::default()).unwrap();
    assert!(save_fsdp_checkpoint(&dir, &shards, FsdpLimits::default()).is_err());
    for world in [1, 2, 4, 9] {
        for rank in 0..world {
            assert_eq!(
                load_fsdp_checkpoint(&dir, world, rank, FsdpLimits::default()).unwrap(),
                reshard_layer(&shards, world, rank, FsdpLimits::default()).unwrap()
            );
        }
    }
    let manifest = dir.join("manifest.bin");
    let original = std::fs::read(&manifest).unwrap();
    let mut changed = original.clone();
    changed[32] ^= 1;
    std::fs::write(&manifest, changed).unwrap();
    assert!(load_fsdp_checkpoint(&dir, 2, 0, FsdpLimits::default()).is_err());
    std::fs::write(&manifest, original).unwrap();
    let payload = dir.join("rank-2.bin");
    let mut data = std::fs::read(&payload).unwrap();
    data[0] ^= 1;
    std::fs::write(&payload, data).unwrap();
    assert!(load_fsdp_checkpoint(&dir, 2, 0, FsdpLimits::default()).is_err());
    std::fs::create_dir(root.join("incomplete")).unwrap();
    assert!(load_fsdp_checkpoint(&root.join("incomplete"), 2, 0, FsdpLimits::default()).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
