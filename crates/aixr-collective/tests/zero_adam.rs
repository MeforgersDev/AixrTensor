use aixr_collective::{
    Error, GlobalSampler, Limits, LoopbackConfig, LoopbackCoordinator, LoopbackRank, Partition,
    SamplerConfig, SamplerLimits, ZeroAdam, ZeroAdamConfig, ZeroLimits, ZeroStage, ZeroStep,
};
use std::{
    net::SocketAddr,
    process::{Command, Stdio},
    time::Duration,
};
const WAIT: Duration = Duration::from_secs(20);
const TOKEN: [u8; 16] = [145; 16];
const N: usize = 17;
const STEPS: usize = 12;
fn config(stage: ZeroStage) -> ZeroAdamConfig {
    ZeroAdamConfig {
        stage,
        learning_rate: 0.013,
        beta1: 0.83,
        beta2: 0.97,
        epsilon: 1e-7,
        weight_decay: 0.02,
        clip_global_norm: Some(1.3),
    }
}
fn fixture(n: usize) -> Vec<f64> {
    (0..n).map(|i| i as f64 * 0.07 - 0.5).collect()
}
fn target(row: usize, parameter: usize) -> f64 {
    ((row * 19 + parameter * 13) % 47) as f64 / 9. - 2.4
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 3e-13 * (1. + a.abs().max(b.abs())),
        "{a:.16e} != {b:.16e}"
    );
}
fn snapshot(z: &ZeroAdam) -> (Vec<f64>, Vec<f64>, Vec<f64>, u64) {
    (
        z.parameters().to_vec(),
        z.moments().0.to_vec(),
        z.moments().1.to_vec(),
        z.step_count(),
    )
}
#[test]
#[ignore = "child executable for actual zero optimizer rank transport"]
fn zero_rank_child() {
    let addr: SocketAddr = std::env::var("AIXR_ZERO_ADDR").unwrap().parse().unwrap();
    let world: usize = std::env::var("AIXR_ZERO_WORLD").unwrap().parse().unwrap();
    let id: usize = std::env::var("AIXR_ZERO_RANK").unwrap().parse().unwrap();
    let stage = match std::env::var("AIXR_ZERO_STAGE").unwrap().as_str() {
        "1" => ZeroStage::One,
        "2" => ZeroStage::Two,
        _ => panic!(),
    };
    let mut rank = LoopbackRank::connect(addr, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let c = config(stage);
    let limits = ZeroLimits::default();
    let mut optimizer = ZeroAdam::new(fixture(N), id, world, c, limits).unwrap();
    let mut p = fixture(N);
    let mut m = [0.; N];
    let mut v = [0.; N];
    let mut sampler = GlobalSampler::new(
        SamplerConfig {
            rows: 23,
            global_batch_size: 5,
            seed: 947,
            shuffle: true,
        },
        SamplerLimits::default(),
    )
    .unwrap();
    let mut sample_history = Vec::new();
    for step in 1..=STEPS {
        let batch = sampler.prepare(world).unwrap();
        let ids = batch.rank_ids(id).unwrap();
        let mut local = if ids.is_empty() {
            Vec::new()
        } else {
            vec![0.; N]
        };
        for &row in ids {
            for (j, g) in local.iter_mut().enumerate() {
                *g += p[j] - target(row, j);
            }
        }
        let result = optimizer
            .train_step(&mut rank, &local, ids.len() as u64, WAIT)
            .unwrap();
        let ZeroStep::Applied(report) = result else {
            panic!("valid step skipped")
        };
        assert_eq!(report.step, step as u64);
        assert_eq!(report.global_samples, batch.global_samples() as u64);
        // Independent full-vector scalar AdamW oracle from the actual global
        // sample IDs. Never allgather gradients in the tested optimizer.
        let grad: Vec<f64> = (0..N)
            .map(|j| {
                batch
                    .ids()
                    .iter()
                    .map(|&row| p[j] - target(row, j))
                    .sum::<f64>()
                    / batch.ids().len() as f64
            })
            .collect();
        let norm = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
        let factor = (1.3 / norm).min(1.);
        close(report.clip.unclipped_norm, norm);
        close(report.clip.clip_factor, factor);
        let range = optimizer.partition().actual_range(id).unwrap();
        assert_eq!(report.owned_range, range);
        assert_eq!(report.owned_reduced_gradient.len(), range.len());
        for (&actual, &want) in report
            .owned_reduced_gradient
            .iter()
            .zip(&grad[range.clone()])
        {
            close(actual, want);
        }
        for j in 0..N {
            let g = grad[j] * factor;
            m[j] = 0.83 * m[j] + 0.17 * g;
            v[j] = 0.97 * v[j] + 0.03 * g * g;
            let mhat = m[j] / (1. - 0.83f64.powi(step as i32));
            let vhat = v[j] / (1. - 0.97f64.powi(step as i32));
            p[j] = p[j] * (1. - 0.013 * 0.02) - 0.013 * mhat / (vhat.sqrt() + 1e-7);
            close(optimizer.parameters()[j], p[j]);
        }
        assert_eq!(optimizer.moments().0.len(), range.len());
        assert_eq!(optimizer.moments().1.len(), range.len());
        for ((&actual_m, &actual_v), (&want_m, &want_v)) in optimizer
            .moments()
            .0
            .iter()
            .zip(optimizer.moments().1)
            .zip(m[range.clone()].iter().zip(&v[range.clone()]))
        {
            close(actual_m, want_m);
            close(actual_v, want_v);
        }
        let memory = report.memory;
        assert_eq!(memory.owned_first_moment_elements, range.len());
        assert_eq!(memory.owned_second_moment_elements, range.len());
        assert_eq!(memory.owned_moment_capacity_elements, 2 * range.len());
        assert_eq!(
            memory.persistent_capacity_bytes,
            8 * (memory.replicated_parameter_capacity_elements + 2 * range.len())
        );
        assert_eq!(
            memory.reduced_gradient_wire_elements,
            match stage {
                ZeroStage::One => optimizer.partition().padded_elements(),
                ZeroStage::Two => optimizer.partition().wire_chunk_elements(),
            }
        );
        assert_eq!(
            memory.parameter_allgather_wire_elements,
            optimizer.partition().padded_elements()
        );
        sample_history.extend_from_slice(batch.ids());
        let checkpoint = sampler.commit(&batch).unwrap();
        if step == 7 {
            sampler = GlobalSampler::restore(checkpoint, SamplerLimits::default()).unwrap();
        }
    }
    for epoch in sample_history.as_chunks::<23>().0.iter() {
        let mut sorted = epoch.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..23).collect::<Vec<_>>());
    }
    let memory = optimizer.memory();
    println!(
        "rank {id} owned {:?}, persistent capacity {} bytes (params {} F64, moments {} F64)",
        optimizer.owned_range(),
        memory.persistent_capacity_bytes,
        memory.replicated_parameter_capacity_elements,
        memory.owned_moment_capacity_elements
    );
    let before = snapshot(&optimizer);
    assert_eq!(
        optimizer.train_step(&mut rank, &[], 0, WAIT).unwrap(),
        ZeroStep::EmptyBatch
    );
    assert_eq!(before, snapshot(&optimizer));
    let mut bad = vec![0.1; N];
    if id == world - 1 {
        bad[0] = f64::NAN;
    }
    assert_eq!(
        optimizer.train_step(&mut rank, &bad, 1, WAIT).unwrap(),
        ZeroStep::SkippedOverflow
    );
    assert_eq!(before, snapshot(&optimizer));
    if id == 0 {
        bad = vec![0.1; N - 1];
    } else {
        bad = vec![0.1; N];
    }
    assert!(matches!(
        optimizer.train_step(&mut rank, &bad, 1, WAIT),
        Err(Error::Invalid(_))
    ));
    assert_eq!(before, snapshot(&optimizer));
    // Initial replica checksum disagreement and stage mismatch: both are
    // caught in metadata consensus before differently shaped collectives.
    let mut bad_params = fixture(N);
    if id == 0 {
        bad_params[0] += 1.;
    }
    let mut divergent = ZeroAdam::new(bad_params, id, world, c, limits).unwrap();
    assert!(matches!(
        divergent.train_step(&mut rank, &[1.; N], 1, WAIT),
        Err(Error::Mismatch)
    ));
    assert_eq!(divergent.step_count(), 0);
    let mut other = c;
    if id == 0 {
        other.stage = match c.stage {
            ZeroStage::One => ZeroStage::Two,
            ZeroStage::Two => ZeroStage::One,
        };
    }
    let mut mismatch = ZeroAdam::new(fixture(N), id, world, other, limits).unwrap();
    assert!(matches!(
        mismatch.train_step(&mut rank, &[1.; N], 1, WAIT),
        Err(Error::Mismatch)
    ));
    assert_eq!(mismatch.step_count(), 0);
    // All ranks locally overflow second moment although input and norm are
    // finite. Global candidate voting prevents any parameter publication.
    let mut unclipped = c;
    unclipped.clip_global_norm = None;
    let mut huge = ZeroAdam::new(fixture(N), id, world, unclipped, limits).unwrap();
    let huge_before = snapshot(&huge);
    assert_eq!(
        huge.train_step(&mut rank, &[1e200; N], 1, WAIT).unwrap(),
        ZeroStep::SkippedOverflow
    );
    assert_eq!(huge_before, snapshot(&huge));
    // A two-element model exercises empty optimizer ownership when world>2.
    // A single data-owning rank contributes; every rank gets updated params.
    let mut tiny = ZeroAdam::new(vec![0.3, -0.7], id, world, c, limits).unwrap();
    let mut small_p = [0.3, -0.7];
    let mut small_m = [0.; 2];
    let mut small_v = [0.; 2];
    for step in 1..=2 {
        let grad = if id == 0 { &[2., -3.][..] } else { &[][..] };
        let result = tiny
            .train_step(&mut rank, grad, u64::from(id == 0), WAIT)
            .unwrap();
        let ZeroStep::Applied(metrics) = result else {
            panic!()
        };
        let factor = 1.3 / (13f64).sqrt();
        for j in 0..2 {
            let g = [2., -3.][j] * factor;
            small_m[j] = 0.83 * small_m[j] + 0.17 * g;
            small_v[j] = 0.97 * small_v[j] + 0.03 * g * g;
            let a = small_m[j] / (1. - 0.83f64.powi(step));
            let b = small_v[j] / (1. - 0.97f64.powi(step));
            small_p[j] = small_p[j] * (1. - 0.013 * 0.02) - 0.013 * a / (b.sqrt() + 1e-7);
            close(tiny.parameters()[j], small_p[j]);
        }
        assert_eq!(metrics.owned_range.len(), usize::from(id < 2));
        assert_eq!(
            metrics.memory.owned_moment_capacity_elements,
            2 * usize::from(id < 2)
        );
    }
    rank.finish(WAIT).unwrap();
}
#[test]
fn actual_zero_one_and_two_2_3_4_os_rank_adamw_weighted_updates() {
    let mut total_in = 0;
    let mut total_out = 0;
    for stage in [ZeroStage::One, ZeroStage::Two] {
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
            let addr = coordinator.address().unwrap();
            let server = std::thread::spawn(move || coordinator.run());
            let exe = std::env::current_exe().unwrap();
            let stage_id = match stage {
                ZeroStage::One => "1",
                ZeroStage::Two => "2",
            };
            let children: Vec<_> = (0..world)
                .map(|id| {
                    Command::new(&exe)
                        .args(["--ignored", "--exact", "zero_rank_child", "--nocapture"])
                        .env("AIXR_ZERO_ADDR", addr.to_string())
                        .env("AIXR_ZERO_WORLD", world.to_string())
                        .env("AIXR_ZERO_RANK", id.to_string())
                        .env("AIXR_ZERO_STAGE", stage_id)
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
                for line in String::from_utf8_lossy(&output.stdout)
                    .lines()
                    .filter(|l| l.starts_with("rank ") && l.contains("persistent capacity"))
                {
                    println!("stage {stage_id}, world {world}: {line}");
                }
            }
            let stats = server.join().unwrap().unwrap();
            let p = Partition::new(N, world, 100).unwrap();
            let s = Partition::new(2, world, 100).unwrap();
            let reduced = |p: Partition| match stage {
                ZeroStage::One => p.padded_elements(),
                ZeroStage::Two => p.wire_chunk_elements(),
            };
            // 12 regular, 2 tiny successes; empty-batch two reductions (34
            // scalar payload), four preflight-only failures (33 each),
            // and one candidate-overflow attempt which stops before gather.
            let per_in = STEPS * (44 + p.padded_elements() + p.wire_chunk_elements())
                + 2 * (44 + s.padded_elements() + s.wire_chunk_elements())
                + 34
                + 4 * 33
                + 44
                + p.padded_elements();
            let per_out = STEPS * (44 + reduced(p) + p.padded_elements())
                + 2 * (44 + reduced(s) + s.padded_elements())
                + 34
                + 4 * 33
                + 44
                + reduced(p);
            assert_eq!(stats.generations, (STEPS * 8 + 2 * 8 + 2 + 4 + 7) as u64);
            assert_eq!(stats.received_payload_bytes, (per_in * world * 8) as u64);
            assert_eq!(stats.sent_payload_bytes, (per_out * world * 8) as u64);
            total_in += stats.received_payload_bytes;
            total_out += stats.sent_payload_bytes;
            println!("stage {stage_id}, {world} actual OS ranks, {} generations, {} inbound / {} outbound scalar payload bytes; {} owned optimizer scalars globally vs {} replicated; gradient receive {} vs padded {} per rank",
                stats.generations,stats.received_payload_bytes,stats.sent_payload_bytes,2*N,2*N*world,reduced(p),p.padded_elements());
        }
    }
    println!("ZeRO1/2 six actual native process groups, {} replicated parameter oracle comparisons, {} aggregate inbound / {} outbound payload bytes; no optimizer moment allgather",
        (2+3+4)*2*(STEPS*N+2*2),total_in,total_out);
}
#[test]
fn partition_geometry_and_limits() {
    for elements in 1..100 {
        for ranks in 1..16 {
            let p = Partition::new(elements, ranks, 1000).unwrap();
            let concatenated: Vec<_> = (0..ranks)
                .flat_map(|r| p.actual_range(r).unwrap())
                .collect();
            assert_eq!(concatenated, (0..elements).collect::<Vec<_>>());
            assert!(p.padded_elements() - elements < ranks);
            assert!(p.actual_range(ranks).is_err());
        }
    }
    assert!(Partition::new(0, 2, 10).is_err());
    assert!(Partition::new(10, 0, 10).is_err());
    assert!(Partition::new(usize::MAX, 2, usize::MAX).is_err());
    assert!(ZeroAdam::new(
        fixture(N),
        0,
        3,
        config(ZeroStage::Two),
        ZeroLimits {
            max_workspace_elements: 1,
            ..Default::default()
        }
    )
    .is_err());
}
#[test]
fn deterministic_sampler_no_duplicate_padding_reshard_resume_or_stale_commit() {
    for rows in [1usize, 2, 3, 5, 7, 11, 23, 100] {
        for batch_size in [1, 3, 8, 25] {
            for shuffle in [false, true] {
                let config = SamplerConfig {
                    rows,
                    global_batch_size: batch_size,
                    seed: 71,
                    shuffle,
                };
                let mut sampler = GlobalSampler::new(config, SamplerLimits::default()).unwrap();
                for epoch in 0..3 {
                    let mut seen = Vec::new();
                    for step in 0..rows.div_ceil(batch_size) {
                        let world = 1 + (step * 7 + epoch) % 13;
                        let plan = sampler.prepare(world).unwrap();
                        assert_eq!(plan.epoch(), epoch as u64);
                        let resumed =
                            GlobalSampler::restore(sampler.checkpoint(), SamplerLimits::default())
                                .unwrap();
                        let reshard = resumed.prepare(world + 1).unwrap();
                        assert_eq!(plan.ids(), reshard.ids());
                        let all: Vec<_> = (0..world)
                            .flat_map(|r| plan.rank_ids(r).unwrap())
                            .copied()
                            .collect();
                        assert_eq!(all, plan.ids());
                        seen.extend_from_slice(&all);
                        assert!(
                            ((0..world)
                                .map(|r| plan.rank_weight(r).unwrap())
                                .sum::<f64>()
                                - 1.)
                                .abs()
                                < 1e-12
                        );
                        let before = sampler.checkpoint();
                        assert_eq!(plan, sampler.prepare(world).unwrap());
                        assert_eq!(before, sampler.checkpoint());
                        sampler.commit(&plan).unwrap();
                        let after = sampler.checkpoint();
                        assert!(sampler.commit(&plan).is_err());
                        assert_eq!(after, sampler.checkpoint());
                    }
                    if !shuffle {
                        assert_eq!(seen, (0..rows).collect::<Vec<_>>());
                    }
                    seen.sort_unstable();
                    assert_eq!(seen, (0..rows).collect::<Vec<_>>());
                }
                let mut corrupted = sampler.checkpoint();
                corrupted.order_checksum ^= 1;
                assert!(GlobalSampler::restore(corrupted, SamplerLimits::default()).is_err());
            }
        }
    }
}
