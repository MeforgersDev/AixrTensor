use aixr_core::DType;
use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{
    AccumulationLimits, CheckpointPolicy, CheckpointRanking, CheckpointVault, GraphGrad,
    GroupAlgorithm, LearningRateSchedule, Limits, ParameterGroup, TrainingCancellation,
    WindowConfig, WindowTrainer,
};
use serde_json::json;

fn plan() -> GraphGrad {
    let graph: Graph = serde_json::from_value(json!({"version":1,"inputs":[
        {"id":"x","shape":[],"dtype":"f64"},
        {"id":"y","shape":[],"dtype":"f64"},
        {"id":"a","shape":[],"dtype":"f64"},
        {"id":"b","shape":[],"dtype":"f64"},
        {"id":"c","shape":[],"dtype":"f64"},
        {"id":"d","shape":[],"dtype":"f64"},
        {"id":"constant","shape":[],"dtype":"f64","data":[0]}
    ],"nodes":[
        {"id":"ax","op":"mul","inputs":["a","x"]},
        {"id":"pred","op":"add","inputs":["ax","b"]},
        {"id":"pred2","op":"add","inputs":["pred","d"]},
        {"id":"diff","op":"sub","inputs":["pred2","y"]},
        {"id":"loss","op":"mul","inputs":["diff","diff"]},
        {"id":"other","op":"mul","inputs":["c","c"]},
        {"id":"zero","op":"mul","inputs":["b","constant"]}
    ],"outputs":["loss","other","zero"]}))
    .unwrap();
    GraphGrad::compile(
        graph,
        &["a".into(), "b".into(), "c".into(), "d".into()],
        Limits::default(),
    )
    .unwrap()
}
fn scalar(v: f64) -> TensorData {
    TensorData {
        shape: vec![],
        dtype: FloatType::F64,
        data: vec![Scalar::Number(v)],
    }
}
fn params() -> TensorSet {
    [
        ("a".into(), scalar(0.3)),
        ("b".into(), scalar(-0.2)),
        ("c".into(), scalar(0.5)),
        ("d".into(), scalar(0.4)),
    ]
    .into()
}
fn feed(x: f64, y: f64) -> TensorSet {
    [("x".into(), scalar(x)), ("y".into(), scalar(y))].into()
}
fn cfg() -> WindowConfig {
    WindowConfig {
        groups: vec![
            ParameterGroup {
                id: "momentum".into(),
                parameters: vec!["a".into(), "d".into()],
                learning_rate: 0.07,
                weight_decay: 0.12,
                schedule: LearningRateSchedule::StepDecay {
                    every_updates: 4,
                    factor: 0.5,
                },
                algorithm: GroupAlgorithm::MomentumSgd {
                    momentum: 0.6,
                    dampening: 0.15,
                    nesterov: false,
                },
                moment_dtype: DType::F64,
            },
            ParameterGroup {
                id: "adam".into(),
                parameters: vec!["b".into(), "c".into()],
                learning_rate: 0.04,
                weight_decay: 0.03,
                schedule: LearningRateSchedule::Constant,
                algorithm: GroupAlgorithm::AdamW {
                    beta1: 0.75,
                    beta2: 0.85,
                    epsilon: 0.002,
                    amsgrad: true,
                },
                moment_dtype: DType::F64,
            },
        ],
        clip_global_norm: None,
        limits: AccumulationLimits::default(),
    }
}
fn value(t: &WindowTrainer, id: &str) -> f64 {
    t.parameters()[id].data[0].value()
}
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t * (1. + b.abs()), "{a:.17e} vs {b:.17e}")
}
fn train() -> WindowTrainer {
    WindowTrainer::new(plan(), params(), cfg()).unwrap()
}
#[test]
fn online_windows_actual_native_vjp_and_independent_group_recurrence() {
    let cancel = TrainingCancellation::default();
    let mut t = train();
    t.set_frozen("d", true).unwrap();
    let (mut a, mut b, d) = (0.3, -0.2, 0.4);
    let (mut buffer, mut m, mut v, mut vmax) = (0., 0., 0., 0_f64);
    let xs = [1.5, -2.25, 0.625, 3.];
    let ys = [0.1, -1., 0.75, -0.3];
    let weights = [1., 3., 2., 4.];
    let mut max_grad_error = 0_f64;
    for step in 0..24 {
        t.begin("loss").unwrap();
        let before = t.parameters().clone();
        let mut ga = 0.;
        let mut gb = 0.;
        let mut loss = 0.;
        for i in 0..4 {
            let y = ys[i] + step as f64 * 0.008;
            let diff = a * xs[i] + b + d - y;
            ga += weights[i] / 10. * 2. * diff * xs[i];
            gb += weights[i] / 10. * 2. * diff;
            loss += weights[i] / 10. * diff * diff;
            let progress = t.append(&feed(xs[i], y), weights[i], &cancel).unwrap();
            assert_eq!(progress.microbatches, i + 1);
            assert_eq!(
                serde_json::to_vec(t.parameters()).unwrap(),
                serde_json::to_vec(&before).unwrap()
            );
            if i == 1 {
                let bytes = t.to_bytes().unwrap();
                t = WindowTrainer::from_bytes(plan(), cfg(), &bytes).unwrap();
                assert_eq!(t.to_bytes().unwrap(), bytes);
                assert!(t.set_frozen("d", false).is_err());
            }
        }
        let pending = t.pending_gradients().unwrap();
        assert!(pending["c"].is_none() && pending["d"].is_none());
        max_grad_error = max_grad_error
            .max((pending["a"].as_ref().unwrap().to_vec_f64().unwrap()[0] - ga).abs());
        close(
            pending["a"].as_ref().unwrap().to_vec_f64().unwrap()[0],
            ga,
            1e-13,
        );
        close(
            pending["b"].as_ref().unwrap().to_vec_f64().unwrap()[0],
            gb,
            1e-13,
        );
        let fd = |aa: f64, bb: f64| {
            xs.iter()
                .zip(&ys)
                .zip(&weights)
                .map(|((&x, &y), &w)| w / 10. * (aa * x + bb + d - y - step as f64 * 0.008).powi(2))
                .sum::<f64>()
        };
        close((fd(a + 1e-6, b) - fd(a - 1e-6, b)) / 2e-6, ga, 2e-9);
        close((fd(a, b + 1e-6) - fd(a, b - 1e-6)) / 2e-6, gb, 2e-9);
        let update = t.commit(&cancel).unwrap();
        close(update.loss, loss, 1e-13);
        let effective = ga + 0.12 * a;
        buffer = if step == 0 {
            effective
        } else {
            0.6 * buffer + 0.85 * effective
        };
        let lr = 0.07 * 0.5_f64.powi(step / 4);
        a -= lr * buffer;
        m = 0.75 * m + 0.25 * gb;
        v = 0.85 * v + 0.15 * gb * gb;
        vmax = vmax.max(v);
        let corr1 = 1. - 0.75_f64.powi(step + 1);
        let corr2 = 1. - 0.85_f64.powi(step + 1);
        b = b * (1. - 0.04 * 0.03) - 0.04 * (m / corr1) / ((vmax / corr2).sqrt() + 0.002);
        close(value(&t, "a"), a, 5e-14);
        close(value(&t, "b"), b, 5e-14);
        assert_eq!(value(&t, "d").to_bits(), d.to_bits());
        assert_eq!(value(&t, "c"), 0.5);
        assert!(t.slot("c").is_none() && t.slot("d").is_none());
        assert_eq!(
            t.slot("a").unwrap().step(),
            u64::try_from(step + 1).unwrap()
        );
        close(
            t.slot("b")
                .unwrap()
                .maximum()
                .unwrap()
                .to_vec_f64()
                .unwrap()[0],
            vmax,
            1e-13,
        );
        assert_eq!(update.statistics.optimizer_state_elements, 4);
    }
    println!(
        "24 heterogenous native logical updates, 96 actual VJP microbatches, 48 independent finite-difference directions, max gradient error={max_grad_error:e}"
    );
}
#[test]
fn defined_zero_unknown_and_frozen_steps_have_distinct_state() {
    let mut t = train();
    let c = TrainingCancellation::default();
    t.begin("other").unwrap();
    t.append(&feed(0., 0.), 1., &c).unwrap();
    t.commit(&c).unwrap();
    assert_eq!(t.slot("c").unwrap().step(), 1);
    assert!(t.slot("a").is_none());
    assert!(t.slot("b").is_none());
    let b = value(&t, "b");
    t.begin("zero").unwrap();
    t.append(&feed(0., 0.), 1., &c).unwrap();
    t.commit(&c).unwrap();
    assert_eq!(t.slot("b").unwrap().step(), 1);
    assert_ne!(value(&t, "b"), b);
    t.set_frozen("b", true).unwrap();
    let before = t.to_bytes().unwrap();
    t.begin("zero").unwrap();
    t.append(&feed(0., 0.), 1., &c).unwrap();
    assert!(t.commit(&c).is_err());
    assert!(t.abort());
    assert_eq!(t.to_bytes().unwrap(), before);
    t.set_frozen("b", false).unwrap();
    t.begin("zero").unwrap();
    t.append(&feed(0., 0.), 1., &c).unwrap();
    t.commit(&c).unwrap();
    assert_eq!(t.slot("b").unwrap().step(), 2);
    assert_eq!(t.slot("c").unwrap().step(), 1);
}

#[test]
fn exact_checkpoint_and_transactional_append_commit_failures() {
    let mut t = train();
    let c = TrainingCancellation::default();
    t.begin("loss").unwrap();
    t.append(&feed(1., 0.), f64::MAX, &c).unwrap();
    let before = t.to_bytes().unwrap();
    assert!(t.append(&feed(1., 0.), f64::MIN_POSITIVE, &c).is_err());
    assert!(t.append(&feed(f64::MAX, f64::MAX), f64::MAX, &c).is_err());
    assert_eq!(t.to_bytes().unwrap(), before);
    let cancelled = TrainingCancellation::default();
    cancelled.cancel();
    assert!(t.append(&feed(1., 0.), f64::MAX, &cancelled).is_err());
    assert!(t.commit(&cancelled).is_err());
    assert_eq!(t.to_bytes().unwrap(), before);
    let mut resumed = WindowTrainer::from_bytes(plan(), cfg(), &before).unwrap();
    let mut bad = before.clone();
    bad[20] ^= 1;
    assert!(WindowTrainer::from_bytes(plan(), cfg(), &bad).is_err());
    let mut different = cfg();
    different.groups[0].learning_rate *= 2.;
    assert!(WindowTrainer::from_bytes(plan(), different, &before).is_err());
    for t in [&mut t, &mut resumed] {
        t.append(&feed(-0.5, 1.), f64::MAX, &c).unwrap();
        t.commit(&c).unwrap();
    }
    assert_eq!(t.to_bytes().unwrap(), resumed.to_bytes().unwrap());
    let mut too_small = cfg();
    too_small.limits.max_microbatches = 1;
    let mut t = WindowTrainer::new(plan(), params(), too_small).unwrap();
    t.begin("loss").unwrap();
    t.append(&feed(1., 0.), 1., &c).unwrap();
    let left = t.to_bytes().unwrap();
    assert!(t.append(&feed(2., 0.), 1., &c).is_err());
    assert_eq!(t.to_bytes().unwrap(), left);
}

#[test]
fn invalid_group_identity_and_independent_moment_storage() {
    let mut invalid = cfg();
    invalid.groups[1].parameters.push("a".into());
    assert!(WindowTrainer::new(plan(), params(), invalid).is_err());
    let mut invalid = cfg();
    invalid.groups[0].algorithm = GroupAlgorithm::MomentumSgd {
        momentum: 0.,
        dampening: 0.,
        nesterov: true,
    };
    assert!(WindowTrainer::new(plan(), params(), invalid).is_err());
    let mut config = cfg();
    config.groups[0].moment_dtype = DType::F32;
    config.groups[0].algorithm = GroupAlgorithm::MomentumSgd {
        momentum: 0.75,
        dampening: 0.,
        nesterov: true,
    };
    let mut t = WindowTrainer::new(plan(), params(), config.clone()).unwrap();
    let c = TrainingCancellation::default();
    t.set_frozen("d", true).unwrap();
    let mut a = 0.3;
    let mut b = 0.;
    for i in 0..8 {
        let gb = value(&t, "b");
        let grad = 2. * (a + gb + 0.4 - 0.1);
        let eff = grad + 0.12 * a;
        b = f64::from((if i == 0 { eff } else { 0.75 * b + eff }) as f32);
        a -= 0.07 * 0.5_f64.powi(i / 4) * (eff + 0.75 * b);
        t.begin("loss").unwrap();
        t.append(&feed(1., 0.1), 1., &c).unwrap();
        t.commit(&c).unwrap();
        assert_eq!(t.slot("a").unwrap().first().unwrap().dtype(), DType::F32);
        close(value(&t, "a"), a, 1e-14);
    }
    let bytes = t.to_bytes().unwrap();
    let restored = WindowTrainer::from_bytes(plan(), config, &bytes).unwrap();
    assert_eq!(restored.to_bytes().unwrap(), bytes);
}

#[test]
fn durable_retention_is_explicit_deterministic_and_ignores_unrelated_files() {
    let directory = std::env::temp_dir().join(format!(
        "aixr-vault-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let policy = CheckpointPolicy {
        keep_last: 2,
        keep_best: 2,
        ranking: CheckpointRanking::Minimize,
        max_checkpoint_bytes: 1 << 16,
    };
    let mut vault = CheckpointVault::create(&directory, policy).unwrap();
    let mut t = train();
    let c = TrainingCancellation::default();
    for metric in [1., 0.5, 0.5, 2., 3., 4.] {
        t.begin("loss").unwrap();
        t.append(&feed(1., 0.), 1., &c).unwrap();
        t.commit(&c).unwrap();
        vault.record(&t, metric).unwrap();
    }
    assert_eq!(
        vault
            .entries()
            .iter()
            .map(|e| e.sequence)
            .collect::<Vec<_>>(),
        vec![2, 3, 5, 6]
    );
    let unknown = directory.join("unrelated-checkpoint.axwin");
    std::fs::write(&unknown, b"not owned").unwrap();
    let mut vault = CheckpointVault::open(&directory, policy).unwrap();
    assert!(CheckpointVault::create(&directory, policy).is_err());
    let restored = vault.restore(6, plan(), cfg()).unwrap();
    assert_eq!(t.to_bytes().unwrap(), restored.to_bytes().unwrap());
    assert!(vault.restore(1, plan(), cfg()).is_err());
    // Active window checkpoints resume without the original feeds.
    t.begin("loss").unwrap();
    t.append(&feed(1., 1.), 2., &c).unwrap();
    let seq = vault.record(&t, 0.).unwrap();
    assert_eq!(seq, 7);
    let rest = vault.restore(7, plan(), cfg()).unwrap();
    assert_eq!(rest.to_bytes().unwrap(), t.to_bytes().unwrap());
    assert_eq!(std::fs::read(unknown).unwrap(), b"not owned");
    let path = directory.join(format!("checkpoint-{seq:020}.axwin"));
    std::fs::write(&path, b"corrupt").unwrap();
    assert!(vault.restore(seq, plan(), cfg()).is_err());
    assert!(CheckpointVault::open(&directory, policy).is_err());
    // This is our unique test directory, no caller directory deletion.
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn distributed_actual_rank_buckets_converge_restore_and_match_single_window() {
    use aixr_collective::{CpuGroup, Limits as CollectiveLimits};
    use aixr_graph_grad::DistributedConfig;
    let (_, ranks) = CpuGroup::new(3, CollectiveLimits::default()).unwrap();
    let mut single = train();
    let c = TrainingCancellation::default();
    let mut expected = Vec::new();
    let inputs = |step: usize, rank: usize| {
        let r = rank as f64;
        let s = step as f64;
        [
            (0.3 + r, 0.1 + s * 0.005, 1. + r),
            (-0.25 - r, s * 0.012 - 0.4, 2. + r),
        ]
    };
    single.set_frozen("d", true).unwrap();
    for step in 0..16 {
        single.begin("loss").unwrap();
        for rank in 0..3 {
            for (x, y, w) in inputs(step, rank) {
                single.append(&feed(x, y), w, &c).unwrap();
            }
        }
        single.commit(&c).unwrap();
        expected.push([value(&single, "a"), value(&single, "b")]);
    }
    let results = std::thread::scope(|scope| {
        ranks
            .into_iter()
            .map(|mut rank| {
                let expected = &expected;
                scope.spawn(move || {
                    let mut t = train();
                    t.set_frozen("d", true).unwrap();
                    let c = TrainingCancellation::default();
                    let config = DistributedConfig {
                        max_bucket_elements: 2,
                        ..Default::default()
                    };
                    let mut calls = 0;
                    for (step, expected) in expected.iter().enumerate() {
                        t.begin("loss").unwrap();
                        for (x, y, w) in inputs(step, rank.id()) {
                            t.append(&feed(x, y), w, &c).unwrap();
                        }
                        let report = t.commit_distributed(&mut rank, config, &c).unwrap();
                        assert_eq!(report.update.statistics.microbatches, 6);
                        assert_eq!(report.distributed.gradient_elements, 2);
                        assert_eq!(report.distributed.gradient_buckets, 1);
                        calls += report.distributed.collective_calls;
                        close(value(&t, "a"), expected[0], 2e-13);
                        close(value(&t, "b"), expected[1], 2e-13);
                        if step == 7 {
                            let bytes = t.to_bytes().unwrap();
                            t = WindowTrainer::from_bytes(plan(), cfg(), &bytes).unwrap();
                        }
                    }
                    (t.to_bytes().unwrap(), calls)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(results.windows(2).all(|v| v[0].0 == v[1].0));
    println!(
        "three actual CPU rank threads, 16 global updates, 96 native local microbatch VJPs, per rank {} collective calls, exact rank checkpoint identity",
        results[0].1
    );
}

#[test]
fn distributed_mismatch_and_cancel_do_not_commit_replica() {
    use aixr_collective::{CpuGroup, Limits as CollectiveLimits};
    use aixr_graph_grad::DistributedConfig;
    let (group, ranks) = CpuGroup::new(2, CollectiveLimits::default()).unwrap();
    std::thread::scope(|scope| {
        let handles = ranks
            .into_iter()
            .map(|mut rank| {
                scope.spawn(move || {
                    let mut p = params();
                    if rank.id() == 1 {
                        p.insert("a".into(), scalar(0.301));
                    }
                    let mut t = WindowTrainer::new(plan(), p, cfg()).unwrap();
                    let cancel = TrainingCancellation::default();
                    t.begin("loss").unwrap();
                    t.append(&feed(1., 0.), 1., &cancel).unwrap();
                    let before = t.to_bytes().unwrap();
                    let result = t.commit_distributed(
                        &mut rank,
                        DistributedConfig {
                            max_bucket_elements: 3,
                            ..Default::default()
                        },
                        &cancel,
                    );
                    assert!(result.is_err());
                    assert_eq!(t.to_bytes().unwrap(), before);
                })
            })
            .collect::<Vec<_>>();
        for h in handles {
            h.join().unwrap();
        }
    });
    assert!(group.terminal_error().unwrap().is_some());
    let (group, ranks) = CpuGroup::new(2, CollectiveLimits::default()).unwrap();
    std::thread::scope(|scope| {
        let handles = ranks
            .into_iter()
            .map(|mut rank| {
                scope.spawn(move || {
                    let mut t = train();
                    let cancel = TrainingCancellation::default();
                    t.begin("loss").unwrap();
                    t.append(&feed(1., 0.), 1., &cancel).unwrap();
                    let before = t.to_bytes().unwrap();
                    if rank.id() == 0 {
                        cancel.cancel();
                    }
                    assert!(
                        t.commit_distributed(&mut rank, DistributedConfig::default(), &cancel)
                            .is_err()
                    );
                    assert_eq!(t.to_bytes().unwrap(), before);
                })
            })
            .collect::<Vec<_>>();
        for h in handles {
            h.join().unwrap();
        }
    });
    assert!(group.terminal_error().unwrap().is_some());
}

#[test]
fn indexed_dataset_midwindow_restore_does_not_reread_committed_or_pending_samples() {
    use aixr_graph_grad::{
        BatchSample, BatchSource, DatasetConfig, DatasetLimits, InMemorySource, Result, TailPolicy,
        WindowDatasetTrainer,
    };
    use std::sync::{Arc, Mutex};
    struct Counted {
        source: InMemorySource,
        reads: Arc<Mutex<Vec<usize>>>,
    }
    impl BatchSource for Counted {
        fn sample_count(&self) -> usize {
            self.source.sample_count()
        }
        fn fingerprint(&self) -> u64 {
            self.source.fingerprint()
        }
        fn read(&mut self, index: usize) -> Result<BatchSample> {
            self.reads.lock().unwrap().push(index);
            self.source.read(index)
        }
    }
    let make = |reads: Arc<Mutex<Vec<usize>>>, offset: f64| Counted {
        source: InMemorySource::new(
            (0..5)
                .map(|i| BatchSample {
                    feed: feed(i as f64 * 0.25, offset - i as f64 * 0.1),
                    weight: i as f64 + 1.,
                })
                .collect(),
        )
        .unwrap(),
        reads,
    };
    let dataset = DatasetConfig {
        microbatches_per_update: 3,
        shuffle_seed: Some(0x123456),
        tail: TailPolicy::Keep,
    };
    let limits = DatasetLimits::default();
    let reads = Arc::new(Mutex::new(Vec::new()));
    let source = make(reads.clone(), 0.7);
    let mut t = WindowDatasetTrainer::new(train(), source, "loss", dataset, limits).unwrap();
    let c = TrainingCancellation::default();
    t.append_next(&c).unwrap();
    t.append_next(&c).unwrap();
    assert_eq!(t.progress().pending_samples, 2);
    assert_eq!(t.progress().committed_cursor, 0);
    let bytes = t.to_bytes().unwrap();
    let continued_reads = Arc::new(Mutex::new(Vec::new()));
    let mut restored = WindowDatasetTrainer::from_bytes(
        plan(),
        cfg(),
        make(continued_reads.clone(), 0.7),
        dataset,
        limits,
        &bytes,
    )
    .unwrap();
    assert_eq!(restored.to_bytes().unwrap(), bytes);
    assert!(
        WindowDatasetTrainer::from_bytes(
            plan(),
            cfg(),
            make(Arc::default(), 0.8),
            dataset,
            limits,
            &bytes
        )
        .is_err()
    );
    let first = t.step_window(&c).unwrap().unwrap();
    let first_restore = restored.step_window(&c).unwrap().unwrap();
    assert_eq!(first.sample_indices, first_restore.sample_indices);
    assert_eq!(
        continued_reads.lock().unwrap().as_slice(),
        &first.sample_indices[2..]
    );
    let tail = t.step_window(&c).unwrap().unwrap();
    let tail_restore = restored.step_window(&c).unwrap().unwrap();
    assert_eq!(tail.sample_indices, tail_restore.sample_indices);
    assert_eq!(tail.end - tail.start, 2);
    assert_eq!(t.to_bytes().unwrap(), restored.to_bytes().unwrap());
    assert!(restored.step_window(&c).unwrap().is_none());
    assert_eq!(reads.lock().unwrap().len(), 5);
    assert_eq!(continued_reads.lock().unwrap().len(), 3);
    t.advance_epoch().unwrap();
    restored.advance_epoch().unwrap();
    assert_eq!(
        t.step_window(&c).unwrap().unwrap().sample_indices,
        restored.step_window(&c).unwrap().unwrap().sample_indices
    );
    assert_eq!(t.to_bytes().unwrap(), restored.to_bytes().unwrap());
    // Corruption with a recomputed checksum still fails semantic cursor validation.
    let mut bad = bytes.clone();
    bad[72..80].copy_from_slice(&1_u64.to_le_bytes());
    let end = bad.len() - 8;
    let hash = bad[..end].iter().fold(0xcbf29ce484222325_u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    bad[end..].copy_from_slice(&hash.to_le_bytes());
    assert!(
        WindowDatasetTrainer::from_bytes(
            plan(),
            cfg(),
            make(Arc::default(), 0.7),
            dataset,
            limits,
            &bad
        )
        .is_err()
    );
}

fn process_inputs(step: usize, rank: usize) -> [(f64, f64, f64); 2] {
    let r = rank as f64;
    let s = step as f64;
    [
        (0.4 + r, 0.1 + s * 0.011, 1. + r),
        (-0.75 - r, s * 0.02 - 0.5, 3. + r),
    ]
}
#[test]
#[ignore = "helper spawned by native loopback process test"]
fn loopback_process_rank_worker() {
    use aixr_collective::{Limits as CollectiveLimits, LoopbackRank};
    use aixr_graph_grad::DistributedConfig;
    use std::time::Duration;
    let Ok(address) = std::env::var("AIXR_W17_RANK_ADDRESS") else {
        return;
    };
    let rank = std::env::var("AIXR_W17_RANK_ID")
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let path = std::env::var("AIXR_W17_RANK_OUTPUT").unwrap();
    let mut rank = LoopbackRank::connect(
        address.parse().unwrap(),
        rank,
        2,
        [42; 16],
        CollectiveLimits::default(),
        Duration::from_secs(20),
    )
    .unwrap();
    let mut t = train();
    t.set_frozen("d", true).unwrap();
    let cancel = TrainingCancellation::default();
    let config = DistributedConfig {
        max_bucket_elements: 32,
        ..Default::default()
    };
    for step in 0..8 {
        t.begin("loss").unwrap();
        for (x, y, w) in process_inputs(step, rank.id()) {
            t.append(&feed(x, y), w, &cancel).unwrap();
        }
        let report = t
            .commit_distributed_loopback(&mut rank, config, &cancel)
            .unwrap();
        assert_eq!(report.update.statistics.microbatches, 4);
        if step == 3 {
            let bytes = t.to_bytes().unwrap();
            t = WindowTrainer::from_bytes(plan(), cfg(), &bytes).unwrap();
        }
    }
    // Actual process-rank split/concat and root-only payload ownership.
    let id = rank.id();
    assert_eq!(
        rank.all_gather(&[id as f64], Duration::from_secs(20))
            .unwrap(),
        vec![0., 1.]
    );
    assert_eq!(
        rank.reduce_scatter(
            aixr_collective::Reduction::Sum,
            &[id as f64, 2., 4. + id as f64, 8.],
            Duration::from_secs(20)
        )
        .unwrap(),
        if id == 0 { vec![1., 4.] } else { vec![9., 16.] }
    );
    let payload = [17., -0.];
    let received = rank
        .broadcast(
            1,
            2,
            (id == 1).then_some(payload.as_slice()),
            Duration::from_secs(20),
        )
        .unwrap();
    assert_eq!(
        received.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        payload.map(f64::to_bits)
    );
    rank.finish(Duration::from_secs(20)).unwrap();
    std::fs::write(path, t.to_bytes().unwrap()).unwrap();
    println!("native rank process pid={}", std::process::id());
}

#[test]
fn actual_independent_process_ranks_train_via_tcp_loopback() {
    use aixr_collective::{LoopbackConfig, LoopbackCoordinator};
    use std::process::{Command, Stdio};
    let coordinator = LoopbackCoordinator::bind(2, [42; 16], LoopbackConfig::default()).unwrap();
    let address = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    let directory = std::env::temp_dir().join(format!(
        "aixr-loopback-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let mut children = Vec::new();
    for rank in 0..2 {
        let child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "loopback_process_rank_worker",
                "--nocapture",
            ])
            .env("AIXR_W17_RANK_ADDRESS", address.to_string())
            .env("AIXR_W17_RANK_ID", rank.to_string())
            .env(
                "AIXR_W17_RANK_OUTPUT",
                directory.join(format!("rank-{rank}")),
            )
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        children.push(child);
    }
    let pids = children
        .iter()
        .map(std::process::Child::id)
        .collect::<Vec<_>>();
    assert_ne!(pids[0], pids[1]);
    assert!(pids.iter().all(|p| *p != std::process::id()));
    for child in children {
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "rank failure: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let stats = server.join().unwrap().unwrap();
    let a = std::fs::read(directory.join("rank-0")).unwrap();
    let b = std::fs::read(directory.join("rank-1")).unwrap();
    assert_eq!(a, b);
    let actual = WindowTrainer::from_bytes(plan(), cfg(), &a).unwrap();
    let mut single = train();
    single.set_frozen("d", true).unwrap();
    let c = TrainingCancellation::default();
    for step in 0..8 {
        single.begin("loss").unwrap();
        for rank in 0..2 {
            for (x, y, w) in process_inputs(step, rank) {
                single.append(&feed(x, y), w, &c).unwrap();
            }
        }
        single.commit(&c).unwrap();
    }
    for id in ["a", "b", "c", "d"] {
        close(value(&actual, id), value(&single, id), 2e-13);
    }
    assert_eq!(actual.steps(), 8);
    assert!(
        stats.generations > 8 && stats.received_payload_bytes > 0 && stats.sent_payload_bytes > 0
    );
    println!(
        "actual OS processes {:?}: {} TCP collective generations, {} B received, {} B sent, native replica checkpoints exact",
        pids, stats.generations, stats.received_payload_bytes, stats.sent_payload_bytes
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn rematerialized_microbatch_window_continuation_and_group_checkpoint_shape_validation() {
    use aixr_graph_grad::RecomputeConfig;
    let mut a = train();
    let mut b = train();
    let c = TrainingCancellation::default();
    for _ in 0..8 {
        a.begin("loss").unwrap();
        b.begin("loss").unwrap();
        a.append(&feed(1., 0.2), 2., &c).unwrap();
        let (_, stats) = b
            .append_recomputed(&feed(1., 0.2), 2., &c, &Default::default())
            .unwrap();
        assert!(stats.recomputed_nodes > 0);
        let saved = b.to_bytes().unwrap();
        b = WindowTrainer::from_bytes(plan(), cfg(), &saved).unwrap();
        assert_eq!(b.to_bytes().unwrap(), saved);
        for t in [&mut a, &mut b] {
            t.append(&feed(-1., 0.4), 1., &c).unwrap();
        }
        let normal = a.commit(&c).unwrap();
        let replay = b.commit(&c).unwrap();
        assert!(replay.statistics.estimated_step_work > normal.statistics.estimated_step_work);
        for id in ["a", "b", "c", "d"] {
            close(value(&a, id), value(&b, id), 2e-14);
        }
    }
    let mut bytes = a.to_bytes().unwrap();
    let config_len = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
    // Lexically first parameter a: frozen tag, F64 value, slot tag, step.
    let counter = 32 + config_len + 1 + 8 + 1;
    bytes[counter..counter + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325_u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
    assert!(WindowTrainer::from_bytes(plan(), cfg(), &bytes).is_err());
    a.begin("loss").unwrap();
    let before = a.to_bytes().unwrap();
    assert!(
        a.append_recomputed(
            &feed(1., 0.2),
            1.,
            &c,
            &RecomputeConfig {
                max_recomputed_nodes: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert_eq!(a.to_bytes().unwrap(), before);
}
