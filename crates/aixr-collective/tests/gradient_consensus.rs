use aixr_collective::{
    global_gradient_clip, sharded_sgd_step, DynamicLossScaler, Error, GradientClip,
    GradientConsensus, Limits, LoopbackConfig, LoopbackCoordinator, LoopbackRank, ShardedSgdConfig,
    ShardedStep,
};
use std::{
    net::SocketAddr,
    process::{Command, Stdio},
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(15);
const TOKEN: [u8; 16] = [137; 16];

fn shard_len(i: usize, world: usize) -> usize {
    if world > 2 && i == 1 {
        0
    } else {
        i * 11 + 13
    }
}
fn gradients(i: usize, world: usize, step: usize) -> Vec<f64> {
    (0..shard_len(i, world))
        .map(|j| ((i * 17 + j * 7 + step * 5) % 31) as f64 / 7. - 2.)
        .collect()
}
fn expected_norm(world: usize, step: usize) -> f64 {
    (0..world)
        .flat_map(|i| gradients(i, world, step))
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt()
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 2e-13 * (1. + a.abs().max(b.abs())),
        "{a} vs {b}"
    );
}
fn cfg(scale: f64, max_norm: Option<f64>, lr: f64, decay: f64) -> ShardedSgdConfig {
    ShardedSgdConfig {
        gradient: GradientClip {
            loss_scale: scale,
            max_norm,
        },
        learning_rate: lr,
        weight_decay: decay,
    }
}

#[test]
#[ignore = "child test runs in independently spawned native rank processes"]
fn rank_process() {
    let address: SocketAddr = std::env::var("AIXR_GRAD_RANK_ADDR")
        .unwrap()
        .parse()
        .unwrap();
    let world: usize = std::env::var("AIXR_GRAD_RANK_WORLD")
        .unwrap()
        .parse()
        .unwrap();
    let id: usize = std::env::var("AIXR_GRAD_RANK_ID").unwrap().parse().unwrap();
    let mut rank =
        LoopbackRank::connect(address, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let mut p = vec![0.75; shard_len(id, world)];
    let mut expected = p.clone();
    let mut scaler = DynamicLossScaler::new(64., 1., 512., 2., 0.5, 2).unwrap();
    for step in 0..10 {
        let local = gradients(id, world, step);
        let scale = scaler.scale();
        let scaled: Vec<_> = local.iter().map(|x| x * scale).collect();
        let decision = sharded_sgd_step(
            &mut rank,
            &mut p,
            &scaled,
            cfg(scale, Some(2.5), 0.05, 0.01),
            WAIT,
        )
        .unwrap();
        let ShardedStep::Applied(clip) = decision else {
            panic!("finite update skipped")
        };
        let norm = expected_norm(world, step);
        let factor = (2.5 / norm).min(1.);
        close(clip.unclipped_norm, norm);
        close(clip.clip_factor, factor);
        for ((expected, &g), &actual) in expected.iter_mut().zip(&local).zip(&p) {
            *expected = *expected * (1. - 0.05 * 0.01) - 0.05 * g * factor;
            close(*expected, actual);
        }
        scaler.observe(decision).unwrap();
    }
    assert_eq!(scaler.scale(), 512.);
    let before = p.clone();
    let scale = scaler.scale();
    let mut g = vec![scale; p.len()];
    if id == 0 {
        g[0] = f64::NAN;
    }
    let skipped =
        sharded_sgd_step(&mut rank, &mut p, &g, cfg(scale, Some(1.), 0.2, 0.), WAIT).unwrap();
    assert_eq!(skipped, ShardedStep::SkippedOverflow);
    assert_eq!(p, before);
    scaler.observe(skipped).unwrap();
    assert_eq!(scaler.scale(), 256.);
    // A finite scaled gradient may overflow while being unscaled.
    g.fill(1.);
    if id == world - 1 {
        g[0] = f64::MAX;
    }
    assert_eq!(
        sharded_sgd_step(&mut rank, &mut p, &g, cfg(0.5, Some(1.), 0.2, 0.), WAIT).unwrap(),
        ShardedStep::SkippedOverflow
    );
    assert_eq!(p, before);
    // Local optimizer candidate overflow, even though all gradient shards
    // were finite: collective prepare ensures no healthy rank commits.
    g.fill(if id == world - 1 { 4. } else { 0. });
    assert_eq!(
        sharded_sgd_step(&mut rank, &mut p, &g, cfg(1., None, f64::MAX, 0.), WAIT).unwrap(),
        ShardedStep::SkippedOverflow
    );
    assert_eq!(p, before);
    // One mismatched clipping request rejects on all ranks, no stale update.
    let m = if id == 0 { 2. } else { 3. };
    assert!(matches!(
        global_gradient_clip(
            &mut rank,
            &g,
            GradientClip {
                loss_scale: 1.,
                max_norm: Some(m)
            },
            WAIT
        ),
        Err(Error::Mismatch)
    ));
    assert_eq!(p, before);
    // Invalid local shape must participate in the global prepare vote.
    let bad_shape = if id == 0 {
        &g[..g.len() - 1]
    } else {
        g.as_slice()
    };
    assert!(matches!(
        sharded_sgd_step(
            &mut rank,
            &mut p,
            bad_shape,
            cfg(1., Some(2.), 0.1, 0.),
            WAIT
        ),
        Err(Error::Invalid(_))
    ));
    assert_eq!(p, before);
    // Mismatched optimizer configuration, same gradients and clipping.
    let lr = if id == 0 { 0.1 } else { 0.2 };
    assert!(matches!(
        sharded_sgd_step(&mut rank, &mut p, &g, cfg(1., Some(2.), lr, 0.), WAIT),
        Err(Error::Mismatch)
    ));
    assert_eq!(p, before);
    // Reuse group after globally agreed failures; no all-gather needed.
    let valid: Vec<_> = gradients(id, world, 10)
        .into_iter()
        .map(|v| v * scaler.scale())
        .collect();
    let result = sharded_sgd_step(
        &mut rank,
        &mut p,
        &valid,
        cfg(scaler.scale(), Some(0.75), 0.1, 0.),
        WAIT,
    )
    .unwrap();
    let ShardedStep::Applied(result_clip) = result else {
        panic!("retry skipped")
    };
    for ((&old, &g), &new) in before.iter().zip(&valid).zip(&p) {
        close(
            new,
            old - 0.1 * g / scaler.scale() * result_clip.clip_factor,
        );
    }
    scaler.observe(result).unwrap();
    assert_eq!(scaler.consecutive_successes(), 1);
    // Stable global normalization across extreme finite values plus empty
    // participants. Unclipped norm exceeds F64::MAX; clipped values remain finite.
    let extreme = if id == 0 || id == world - 1 {
        vec![f64::MAX]
    } else {
        Vec::new()
    };
    let decision = global_gradient_clip(
        &mut rank,
        &extreme,
        GradientClip {
            loss_scale: 1.,
            max_norm: Some(1e150),
        },
        WAIT,
    )
    .unwrap();
    let GradientConsensus::Ready(clip) = decision else {
        panic!("extreme valid clip skipped")
    };
    assert!(clip.unclipped_norm.is_infinite());
    for value in extreme {
        let g = clip.unscale_clip(value).unwrap();
        close(g / 1e150, 2f64.sqrt().recip());
    }
    rank.finish(WAIT).unwrap();
}

#[test]
fn actual_independent_native_process_2_3_4_rank_global_gradient_consensus() {
    let mut totals = (0u64, 0u64, 0usize);
    for world in [2usize, 3, 4] {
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
        let address = coordinator.address().unwrap();
        let server = std::thread::spawn(move || coordinator.run());
        let executable = std::env::current_exe().unwrap();
        let children: Vec<_> = (0..world)
            .map(|id| {
                Command::new(&executable)
                    .args(["--ignored", "--exact", "rank_process", "--nocapture"])
                    .env("AIXR_GRAD_RANK_ADDR", address.to_string())
                    .env("AIXR_GRAD_RANK_WORLD", world.to_string())
                    .env("AIXR_GRAD_RANK_ID", id.to_string())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for child in children {
            let output = child.wait_with_output().unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
        let stats = server.join().unwrap().unwrap();
        // 10 finite + one retry + one candidate-overflow + two bad
        // configuration/shape updates execute three reductions (7+1+7).
        // Two immediate overflow votes and mismatch execute one (7).
        // Extreme finite direct clip executes two (7+1).
        let expected_scalars = 14 * 15 + 3 * 7 + 8;
        let expected_bytes = world as u64 * expected_scalars * 8;
        assert_eq!(stats.generations, 14 * 3 + 3 + 2);
        assert_eq!(stats.received_payload_bytes, expected_bytes);
        assert_eq!(stats.sent_payload_bytes, expected_bytes);
        totals.0 += stats.received_payload_bytes;
        totals.1 += stats.sent_payload_bytes;
        totals.2 += (0..world).map(|id| shard_len(id, world)).sum::<usize>() * 11;
        println!("{world} actual native rank processes, {} generations, {} inbound and {} outbound scalar payload bytes",stats.generations,stats.received_payload_bytes,stats.sent_payload_bytes);
    }
    println!("actual sharded SGD local updates {} scalars, {} rank transport bytes received / {} sent; overflow and config failures unchanged",totals.2,totals.0,totals.1);
}
