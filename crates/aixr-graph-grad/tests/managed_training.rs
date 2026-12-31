use aixr_autograd::AdamWConfig;
use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{
    AccumulationConfig, AccumulationLimits, Error, GraphGrad, GraphOptimizer, LearningRateSchedule,
    Limits, LossScaleConfig, ManagedStep, ManagedTrainer, Microbatch, ParameterStorage, SgdConfig,
    TrainingCancellation, TrainingPolicy,
};
use serde_json::json;

fn data(dtype: FloatType, x: f64) -> TensorData {
    TensorData {
        dtype,
        shape: vec![],
        data: vec![Scalar::Number(x)],
    }
}
fn graph(dtype: FloatType) -> Graph {
    serde_json::from_value(json!({
        "version":1,
        "inputs":[{"id":"w","shape":[],"dtype":dtype},{"id":"x","shape":[],"dtype":dtype},
                  {"id":"frozen_unused","shape":[],"dtype":dtype}],
        "nodes":[{"id":"loss","op":"mul","inputs":["w","x"]},
                 {"id":"unused_loss","op":"mul","inputs":["frozen_unused","x"]}],
        "outputs":["loss","unused_loss"]
    }))
    .unwrap()
}
fn plan(dtype: FloatType) -> GraphGrad {
    GraphGrad::compile(
        graph(dtype),
        &["w".into(), "frozen_unused".into()],
        Limits::default(),
    )
    .unwrap()
}
fn params(dtype: FloatType, w: f64) -> TensorSet {
    [
        ("w".into(), data(dtype, w)),
        ("frozen_unused".into(), data(dtype, 2.)),
    ]
    .into()
}
fn feed(dtype: FloatType, x: f64) -> TensorSet {
    [("x".into(), data(dtype, x))].into()
}
fn config(lr: f64) -> AccumulationConfig {
    AccumulationConfig {
        optimizer: GraphOptimizer::Sgd(SgdConfig {
            learning_rate: lr,
            weight_decay: 0.,
        }),
        clip_global_norm: None,
    }
}
fn value(t: &ManagedTrainer, id: &str) -> f64 {
    t.parameters()[id].data[0].value()
}
fn train(dtype: FloatType, w: f64, lr: f64, policy: TrainingPolicy) -> ManagedTrainer {
    ManagedTrainer::new(
        plan(dtype),
        params(dtype, w),
        config(lr),
        AccumulationLimits::default(),
        policy,
        4,
    )
    .unwrap()
}
fn scale() -> LossScaleConfig {
    LossScaleConfig {
        initial_exponent: 4,
        min_exponent: 0,
        max_exponent: 8,
        growth_interval: 2,
        growth_exponents: 1,
        backoff_exponents: 2,
    }
}
#[test]
fn schedule_analytic_boundary_and_success_counts() {
    let s = LearningRateSchedule::WarmupCosine {
        warmup_updates: 2,
        decay_updates: 4,
        min_lr_ratio: 0.1,
    };
    for (i, expected) in [
        0.5,
        1.,
        1.,
        0.1 + 0.9 * 0.5 * (1. + std::f64::consts::FRAC_PI_4.cos()),
        0.55,
        0.1 + 0.9 * 0.5 * (1. + (std::f64::consts::PI * 0.75).cos()),
        0.1,
        0.1,
    ]
    .into_iter()
    .enumerate()
    {
        assert!((s.rate(1., i as u64).unwrap() - expected).abs() < 1e-15);
    }
    let decay = LearningRateSchedule::StepDecay {
        every_updates: 3,
        factor: 0.5,
    };
    assert_eq!(
        (0..10)
            .map(|i| decay.rate(2., i).unwrap())
            .collect::<Vec<_>>(),
        vec![2., 2., 2., 1., 1., 1., 0.5, 0.5, 0.5, 0.25]
    );
    assert!(
        LearningRateSchedule::StepDecay {
            every_updates: 0,
            factor: 0.5
        }
        .rate(1., 0)
        .is_err()
    );
    let mut t = train(
        FloatType::F64,
        10.,
        0.5,
        TrainingPolicy {
            schedule: decay,
            ..Default::default()
        },
    );
    let f = feed(FloatType::F64, 1.);
    let b = [
        Microbatch {
            feed: &f,
            weight: 1.,
        },
        Microbatch {
            feed: &f,
            weight: 3.,
        },
    ];
    let cancel = TrainingCancellation::default();
    cancel.cancel();
    let bytes = t.to_bytes().unwrap();
    assert!(matches!(t.step(&b, "loss", &cancel), Err(Error::Cancelled)));
    assert_eq!(bytes, t.to_bytes().unwrap());
    for _ in 0..4 {
        assert!(matches!(
            t.step(&b, "loss", &Default::default()).unwrap(),
            ManagedStep::Committed { .. }
        ));
    }
    assert_eq!(value(&t, "w"), 8.25);
    assert_eq!(t.steps(), 4);
    assert_eq!(value(&t, "frozen_unused"), 2.);
}
#[test]
fn native_scaled_reverse_overflow_skips_entire_batch_and_backoff() {
    let mut t = train(
        FloatType::F32,
        0.,
        1e-39,
        TrainingPolicy {
            loss_scale: Some(scale()),
            schedule: LearningRateSchedule::WarmupCosine {
                warmup_updates: 2,
                decay_updates: 4,
                min_lr_ratio: 0.2,
            },
            ..Default::default()
        },
    );
    let f = feed(FloatType::F32, 1.);
    let huge = feed(FloatType::F32, 1e38);
    let b = [
        Microbatch {
            feed: &f,
            weight: 1.,
        },
        Microbatch {
            feed: &huge,
            weight: 1.,
        },
    ];
    // Forward loss is zero: overflow comes from actual seeded reverse
    // multiplication of x by the scale, not from the forward operation.
    assert_eq!(
        t.forward(&huge)
            .unwrap()
            .output("loss")
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        vec![0.]
    );
    let rate = t.next_learning_rate().unwrap();
    assert!(
        matches!(t.step(&b,"loss",&Default::default()).unwrap(),ManagedStep::SkippedNonfinite{scale_before,scale_after} if scale_before.exponent==4 && scale_after.exponent==2)
    );
    assert_eq!(t.steps(), 0);
    assert_eq!(value(&t, "w"), 0.);
    assert_eq!(t.next_learning_rate().unwrap(), rate);
    assert!(
        matches!(t.step(&b,"loss",&Default::default()).unwrap(),ManagedStep::SkippedNonfinite{scale_after,..} if scale_after.exponent==0)
    );
    let checkpoint = t.to_bytes().unwrap();
    let mut restored = ManagedTrainer::from_bytes(
        plan(FloatType::F32),
        &checkpoint,
        AccumulationLimits::default(),
        4,
    )
    .unwrap();
    let report = match restored.step(&b, "loss", &Default::default()).unwrap() {
        ManagedStep::Committed { report, .. } => report,
        _ => panic!("scale 1 is finite"),
    };
    assert!(
        (report.gradients["w"]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap()[0]
            / 5e37
            - 1.)
            .abs()
            < 1e-6
    );
    assert_eq!(restored.steps(), 1);
    assert!((value(&restored, "w") + 0.025).abs() < 1e-6);
    assert_eq!(restored.scale_state().unwrap().skipped_updates, 2);
    assert_eq!(restored.scale_state().unwrap().consecutive_successes, 1);
    let b = [Microbatch {
        feed: &f,
        weight: 1.,
    }];
    restored.step(&b, "loss", &Default::default()).unwrap();
    assert_eq!(restored.scale_state().unwrap().exponent, 1);
    assert_eq!(restored.scale_state().unwrap().consecutive_successes, 0);
}
#[test]
fn compact_master_projection_exact_words_and_transactional_candidate() {
    for storage in [ParameterStorage::F16, ParameterStorage::Bf16] {
        let mut t = train(
            FloatType::F32,
            1.0002,
            0.00001,
            TrainingPolicy {
                parameter_storage: storage,
                loss_scale: Some(scale()),
                ..Default::default()
            },
        );
        let f = feed(FloatType::F32, 1.);
        let word = match storage {
            ParameterStorage::F16 => 0x3c00,
            ParameterStorage::Bf16 => 0x3f80,
            _ => unreachable!(),
        };
        assert_eq!(t.compact_words("w").unwrap(), &[word]);
        assert_eq!(
            t.forward(&f)
                .unwrap()
                .output("loss")
                .unwrap()
                .to_vec_f64()
                .unwrap(),
            vec![1.]
        );
        let before = value(&t, "w") as f32;
        t.step(
            &[Microbatch {
                feed: &f,
                weight: 1.,
            }],
            "loss",
            &Default::default(),
        )
        .unwrap();
        assert_eq!(value(&t, "w") as f32, before - 0.00001_f32);
        assert_eq!(t.compact_words("w").unwrap(), &[word]);
        let stats = t.precision_statistics().unwrap();
        assert_eq!(stats.master_payload_bytes, 8);
        assert_eq!(stats.compact_word_bytes, 4);
        assert_eq!(stats.projected_tensor_payload_bytes, 8);
        let bytes = t.to_bytes().unwrap();
        assert_eq!(
            bytes,
            ManagedTrainer::from_bytes(
                plan(FloatType::F32),
                &bytes,
                AccumulationLimits::default(),
                4
            )
            .unwrap()
            .to_bytes()
            .unwrap()
        );
        assert!(
            ManagedTrainer::from_bytes(
                plan(FloatType::F32),
                &bytes,
                AccumulationLimits::default(),
                3
            )
            .is_err()
        );
    }
    let mut t = train(
        FloatType::F32,
        1.,
        1.,
        TrainingPolicy {
            parameter_storage: ParameterStorage::F16,
            ..Default::default()
        },
    );
    let f = feed(FloatType::F32, 1e6);
    let before = t.to_bytes().unwrap();
    assert!(matches!(
        t.step(
            &[Microbatch {
                feed: &f,
                weight: 1.
            }],
            "loss",
            &Default::default()
        ),
        Err(Error::NonFinite(_))
    ));
    assert_eq!(t.to_bytes().unwrap(), before);
    assert!(
        ManagedTrainer::new(
            plan(FloatType::F64),
            params(FloatType::F64, 1.),
            config(0.1),
            AccumulationLimits::default(),
            TrainingPolicy {
                parameter_storage: ParameterStorage::F16,
                ..Default::default()
            },
            4
        )
        .is_err()
    );
}
#[test]
fn adamw_checkpoint_replay_and_overflow_preserve_moments() {
    let policy = TrainingPolicy {
        parameter_storage: ParameterStorage::F16,
        schedule: LearningRateSchedule::StepDecay {
            every_updates: 4,
            factor: 0.8,
        },
        loss_scale: Some(scale()),
    };
    let config = AccumulationConfig {
        optimizer: GraphOptimizer::AdamW(AdamWConfig {
            learning_rate: 0.02,
            weight_decay: 0.,
            ..Default::default()
        }),
        clip_global_norm: Some(10.),
    };
    let mut t = ManagedTrainer::new(
        plan(FloatType::F32),
        params(FloatType::F32, 0.25),
        config,
        AccumulationLimits::default(),
        policy,
        4,
    )
    .unwrap();
    let f = feed(FloatType::F32, 0.5);
    let batch = [Microbatch {
        feed: &f,
        weight: 1.,
    }];
    for _ in 0..5 {
        t.step(&batch, "loss", &Default::default()).unwrap();
    }
    let moments = t.adamw_states().unwrap()["w"].clone();
    let old = value(&t, "w");
    let huge = feed(FloatType::F32, 1e38);
    assert!(matches!(
        t.step(
            &[Microbatch {
                feed: &huge,
                weight: 1.
            }],
            "loss",
            &Default::default()
        )
        .unwrap(),
        ManagedStep::SkippedNonfinite { .. }
    ));
    assert_eq!(value(&t, "w"), old);
    let new = &t.adamw_states().unwrap()["w"];
    assert_eq!(new.step_count(), moments.step_count());
    assert_eq!(
        new.first_moment().to_vec_f64().unwrap(),
        moments.first_moment().to_vec_f64().unwrap()
    );
    assert_eq!(
        new.second_moment().to_vec_f64().unwrap(),
        moments.second_moment().to_vec_f64().unwrap()
    );
    let bytes = t.to_bytes().unwrap();
    let mut restored = ManagedTrainer::from_bytes(
        plan(FloatType::F32),
        &bytes,
        AccumulationLimits::default(),
        4,
    )
    .unwrap();
    for _ in 0..40 {
        restored.step(&batch, "loss", &Default::default()).unwrap();
        t.step(&batch, "loss", &Default::default()).unwrap();
        assert_eq!(restored.to_bytes().unwrap(), t.to_bytes().unwrap());
    }
    assert_eq!(t.adamw_states().unwrap()["frozen_unused"].step_count(), 0);
    assert_eq!(value(&t, "frozen_unused"), 2.);
    for i in [0, 8, 80, 152, bytes.len() - 1] {
        let mut corrupt = bytes.clone();
        corrupt[i] ^= 1;
        assert!(
            ManagedTrainer::from_bytes(
                plan(FloatType::F32),
                &corrupt,
                AccumulationLimits::default(),
                4
            )
            .is_err()
        );
    }
    // Valid recomputed checksum still cannot relax graph/scaler constraints.
    let mut corrupt = bytes.clone();
    corrupt[8 + 13 * 8..16 + 13 * 8].copy_from_slice(&999u64.to_le_bytes());
    let end = corrupt.len() - 8;
    let checksum = corrupt[..end].iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    corrupt[end..].copy_from_slice(&checksum.to_le_bytes());
    assert!(
        ManagedTrainer::from_bytes(
            plan(FloatType::F32),
            &corrupt,
            AccumulationLimits::default(),
            4
        )
        .is_err()
    );
}

#[test]
fn actual_mixed_storage_training_parity_scaled_vs_unscaled() {
    let make_plan = || {
        let graph:Graph=serde_json::from_value(json!({
            "version":1,
            "inputs":[{"id":"w","shape":[],"dtype":"f32"},{"id":"x","shape":[],"dtype":"f32"},{"id":"y","shape":[],"dtype":"f32"}],
            "nodes":[{"id":"pred","op":"mul","inputs":["w","x"]},{"id":"err","op":"sub","inputs":["pred","y"]},{"id":"loss","op":"mul","inputs":["err","err"]}],
            "outputs":["loss"]
        })).unwrap();
        GraphGrad::compile(graph, &["w".into()], Limits::default()).unwrap()
    };
    let make = |scaler, storage| {
        ManagedTrainer::new(
            make_plan(),
            [("w".into(), data(FloatType::F32, 0.125))].into(),
            config(0.0625),
            AccumulationLimits::default(),
            TrainingPolicy {
                parameter_storage: storage,
                loss_scale: scaler,
                ..Default::default()
            },
            2,
        )
        .unwrap()
    };
    let a: TensorSet = [
        ("x".into(), data(FloatType::F32, 1.)),
        ("y".into(), data(FloatType::F32, 2.)),
    ]
    .into();
    let b: TensorSet = [
        ("x".into(), data(FloatType::F32, -2.)),
        ("y".into(), data(FloatType::F32, -4.)),
    ]
    .into();
    let batches = [
        Microbatch {
            feed: &a,
            weight: 1.,
        },
        Microbatch {
            feed: &b,
            weight: 2.,
        },
    ];
    for storage in [ParameterStorage::F16, ParameterStorage::Bf16] {
        let mut scaled = make(Some(scale()), storage);
        let mut unscaled = make(None, storage);
        let mut expected = 0.125f32;
        let mut first_loss = 0.;
        let mut final_loss = 0.;
        for step in 0..60 {
            // The two predictions are powers-of-two apart, so each loss
            // and VJP is exact at the compact projected F32 value.
            let pred = scaled
                .forward(&a)
                .unwrap()
                .output("loss")
                .unwrap()
                .to_vec_f64()
                .unwrap()[0];
            let format = match storage {
                ParameterStorage::F16 => aixr_precision::FloatFormat::F16,
                _ => aixr_precision::FloatFormat::Bf16,
            };
            let projected = format.decode_f32(scaled.compact_words("w").unwrap()[0]);
            let d = projected - 2.;
            assert_eq!(pred, f64::from(d * d));
            let ra = match scaled.step(&batches, "loss", &Default::default()).unwrap() {
                ManagedStep::Committed { report, .. } => report,
                _ => panic!("finite scaled loss"),
            };
            let rb = match unscaled
                .step(&batches, "loss", &Default::default())
                .unwrap()
            {
                ManagedStep::Committed { report, .. } => report,
                _ => unreachable!(),
            };
            assert_eq!(ra.loss, rb.loss);
            let gradient = ra.gradients["w"].as_ref().unwrap().to_vec_f64().unwrap()[0];
            // Independent weighted derivative: (2*d*1 + 8*d*2)/3 = 6*d.
            assert!((gradient - f64::from(6. * d)).abs() < 1e-12);
            expected -= 0.0625 * (6. * d);
            assert_eq!(value(&scaled, "w") as f32, expected);
            assert_eq!(
                value(&scaled, "w").to_bits(),
                value(&unscaled, "w").to_bits()
            );
            assert_eq!(scaled.compact_words("w"), unscaled.compact_words("w"));
            if step == 0 {
                first_loss = ra.loss;
            }
            final_loss = ra.loss;
        }
        assert_eq!(first_loss, 3. * 1.875_f64.powi(2));
        assert!(final_loss < 0.001, "{storage:?} final {final_loss}");
        eprintln!(
            "{storage:?}: 60 scaled/unscaled native graph updates, loss {first_loss} -> {final_loss}, exact master parity"
        );
    }
}
