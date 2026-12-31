use aixr_autograd::AdamWConfig;
use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{
    AccumulatingTrainer, AccumulationConfig, AccumulationLimits, Error, GraphGrad, GraphOptimizer,
    Limits, Microbatch, SgdConfig, TrainingCancellation,
};
use serde_json::json;

fn graph(dtype: FloatType, bias: FloatType) -> Graph {
    serde_json::from_value(json!({
        "version":1,
        "inputs":[
            {"id":"x","shape":[2,2],"dtype":dtype},
            {"id":"w","shape":[2,1],"dtype":dtype},
            {"id":"b","shape":[1],"dtype":bias},
            {"id":"y","shape":[2,1],"dtype":bias},
            {"id":"unused","shape":[],"dtype":bias}
        ],
        "nodes":[
            {"id":"mm","op":"matmul","inputs":["x","w"]},
            {"id":"pred","op":"add","inputs":["mm","b"]},
            {"id":"diff","op":"sub","inputs":["pred","y"]},
            {"id":"square","op":"mul","inputs":["diff","diff"]},
            {"id":"loss","op":"mean","inputs":["square"],"attrs":{"axes":[0,1]}},
            {"id":"alternate","op":"mul","inputs":["unused","unused"]}
        ],
        "outputs":["loss","pred","alternate"]
    }))
    .unwrap()
}
fn plan(dtype: FloatType, bias: FloatType, limits: Limits) -> GraphGrad {
    GraphGrad::compile(
        graph(dtype, bias),
        &["w".into(), "unused".into(), "b".into()],
        limits,
    )
    .unwrap()
}
fn data(dtype: FloatType, shape: &[usize], values: &[f64]) -> TensorData {
    TensorData {
        dtype,
        shape: shape.to_vec(),
        data: values.iter().copied().map(Scalar::Number).collect(),
    }
}
fn params(dtype: FloatType, bias: FloatType, v: [f64; 4]) -> TensorSet {
    [
        ("w".into(), data(dtype, &[2, 1], &v[..2])),
        ("b".into(), data(bias, &[1], &v[2..3])),
        ("unused".into(), data(bias, &[], &v[3..])),
    ]
    .into()
}
fn feed(dtype: FloatType, bias: FloatType, x: [f64; 4], y: [f64; 2]) -> TensorSet {
    [
        ("x".into(), data(dtype, &[2, 2], &x)),
        ("y".into(), data(bias, &[2, 1], &y)),
    ]
    .into()
}
fn vals(data: &TensorData) -> Vec<f64> {
    data.data.iter().map(|x| x.value()).collect()
}
fn parameter_vec(trainer: &AccumulatingTrainer) -> [f64; 4] {
    let p = trainer.parameters();
    [
        vals(&p["w"])[0],
        vals(&p["w"])[1],
        vals(&p["b"])[0],
        vals(&p["unused"])[0],
    ]
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance * (1.0 + b.abs()),
        "{a:e} != {b:e}"
    );
}
fn assert_params(a: [f64; 4], b: [f64; 4], tolerance: f64) {
    for (x, y) in a.into_iter().zip(b) {
        close(x, y, tolerance);
    }
}
const F64: FloatType = FloatType::F64;
const F32: FloatType = FloatType::F32;
const INIT: [f64; 4] = [0.25, -0.5, 0.125, 0.75];

fn known_batch(dtype: FloatType, bias: FloatType) -> [TensorSet; 2] {
    [
        feed(dtype, bias, [1., 2., -1., 0.5], [0.5, -1.]),
        feed(dtype, bias, [0.5, 1., 2., -0.5], [1., 0.25]),
    ]
}
fn batches(feeds: &[TensorSet; 2], weights: [f64; 2]) -> [Microbatch<'_>; 2] {
    [
        Microbatch {
            feed: &feeds[0],
            weight: weights[0],
        },
        Microbatch {
            feed: &feeds[1],
            weight: weights[1],
        },
    ]
}
/// Independent scalar forward/backward implementation. The F64 graph's
/// weight and bias contractions and loss gradients are not evaluated with
/// the tensor engine here.
fn independent(p: [f64; 4], feeds: &[TensorSet; 2], weights: [f64; 2]) -> (f64, [f64; 3]) {
    let mut g = [0.; 3];
    let mut loss = 0.;
    for (f, weight) in feeds.iter().zip(weights) {
        let x = vals(&f["x"]);
        let y = vals(&f["y"]);
        for i in 0..2 {
            let d = x[2 * i] * p[0] + x[2 * i + 1] * p[1] + p[2] - y[i];
            loss += weight * d * d / 2.;
            g[0] += weight * d * x[2 * i];
            g[1] += weight * d * x[2 * i + 1];
            g[2] += weight * d;
        }
    }
    (loss, g)
}
fn sgd_config(clip: Option<f64>) -> AccumulationConfig {
    AccumulationConfig {
        optimizer: GraphOptimizer::Sgd(SgdConfig {
            learning_rate: 0.05,
            weight_decay: 0.125,
        }),
        clip_global_norm: clip,
    }
}
fn adam_config() -> AccumulationConfig {
    AccumulationConfig {
        optimizer: GraphOptimizer::AdamW(AdamWConfig {
            learning_rate: 0.07,
            beta1: 0.81,
            beta2: 0.92,
            epsilon: 0.005,
            weight_decay: 0.023,
        }),
        clip_global_norm: Some(0.7),
    }
}
fn trainer(config: AccumulationConfig) -> AccumulatingTrainer {
    AccumulatingTrainer::new(
        plan(F64, F64, Limits::default()),
        params(F64, F64, INIT),
        config,
        AccumulationLimits::default(),
    )
    .unwrap()
}

#[test]
fn native_weighted_mean_global_clip_and_single_sgd_update() {
    let f = known_batch(F64, F64);
    let mut t = trainer(sgd_config(Some(0.2)));
    let report = t
        .step(
            &batches(&f, [1., 3.]),
            "loss",
            &TrainingCancellation::default(),
        )
        .unwrap();
    let (loss, g) = independent(INIT, &f, [0.25, 0.75]);
    let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scale = (0.2 / norm).min(1.);
    close(report.loss, loss, 1e-14);
    close(report.unclipped_gradient_norm, norm, 1e-14);
    close(report.gradient_scale, scale, 1e-14);
    assert_eq!(report.step, 1);
    assert_eq!(report.statistics.microbatches, 2);
    assert_eq!(report.statistics.reverse_passes, 2);
    assert_eq!(report.statistics.parameter_elements, 4);
    assert_eq!(report.statistics.optimizer_state_elements, 0);
    assert_eq!(
        report.statistics.estimated_step_work,
        t.estimate_step_work(2).unwrap()
    );
    let gw = report.gradients["w"]
        .as_ref()
        .unwrap()
        .to_vec_f64()
        .unwrap();
    close(gw[0], g[0], 1e-14);
    close(gw[1], g[1], 1e-14);
    close(
        report.gradients["b"]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap()[0],
        g[2],
        1e-14,
    );
    assert!(report.gradients["unused"].is_none());
    let mut expected = INIT;
    for i in 0..3 {
        expected[i] -= 0.05 * (g[i] * scale + 0.125 * INIT[i]);
    }
    assert_params(parameter_vec(&t), expected, 1e-14);
}

#[test]
fn weighted_gradient_matches_independent_finite_differences_on_real_graph() {
    let f = known_batch(F64, F64);
    let mut t = trainer(sgd_config(None));
    let report = t
        .step(
            &batches(&f, [0.75, 0.25]),
            "loss",
            &TrainingCancellation::default(),
        )
        .unwrap();
    let mut max_error: f64 = 0.;
    let grad = report.gradients["w"]
        .as_ref()
        .unwrap()
        .to_vec_f64()
        .unwrap()
        .into_iter()
        .chain(
            report.gradients["b"]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap(),
        )
        .collect::<Vec<_>>();
    for i in 0..3 {
        let mut plus = INIT;
        let mut minus = INIT;
        plus[i] += 1e-5;
        minus[i] -= 1e-5;
        let expected =
            (independent(plus, &f, [0.75, 0.25]).0 - independent(minus, &f, [0.75, 0.25]).0) / 2e-5;
        max_error = max_error.max((grad[i] - expected).abs());
        close(grad[i], expected, 1e-9);
    }
    eprintln!("independent weighted graph FD max absolute error {max_error:e}");
}

#[test]
fn native_adamw_state_matches_independent_recurrence_and_resume() {
    let f = known_batch(F64, F64);
    let c = adam_config();
    let GraphOptimizer::AdamW(opt) = c.optimizer else {
        unreachable!()
    };
    let token = TrainingCancellation::default();
    let mut t = trainer(c);
    let mut p = INIT;
    let mut m = [0.; 4];
    let mut v = [0.; 4];
    let mut steps = [0i32; 4];
    let mut resumed = None;
    for i in 0..11 {
        let alternate = i == 3 || i == 8;
        let output = if alternate { "alternate" } else { "loss" };
        let (loss, g, active) = if alternate {
            (
                p[3] * p[3],
                [0., 0., 0., 2. * p[3]],
                [false, false, false, true],
            )
        } else {
            let (loss, g) = independent(p, &f, [0.25, 0.75]);
            (loss, [g[0], g[1], g[2], 0.], [true, true, true, false])
        };
        let norm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        let scale = (0.7 / norm).min(1.);
        let r = t.step(&batches(&f, [1., 3.]), output, &token).unwrap();
        close(r.loss, loss, 2e-14);
        for j in 0..4 {
            if !active[j] {
                continue;
            }
            let g = g[j] * scale;
            steps[j] += 1;
            m[j] = opt.beta1 * m[j] + (1. - opt.beta1) * g;
            v[j] = opt.beta2 * v[j] + (1. - opt.beta2) * g * g;
            let corrected_m = m[j] / (1. - opt.beta1.powi(steps[j]));
            let corrected_v = v[j] / (1. - opt.beta2.powi(steps[j]));
            p[j] = p[j] * (1. - opt.learning_rate * opt.weight_decay)
                - opt.learning_rate * corrected_m / (corrected_v.sqrt() + opt.epsilon);
        }
        assert_params(parameter_vec(&t), p, 3e-14);
        let states = t.adamw_states().unwrap();
        for (id, range) in [("w", 0..2), ("b", 2..3), ("unused", 3..4)] {
            let state = &states[id];
            assert_eq!(state.step_count(), steps[range.start] as u64);
            let mm = state.first_moment().to_vec_f64().unwrap();
            let vv = state.second_moment().to_vec_f64().unwrap();
            for (j, idx) in range.enumerate() {
                close(mm[j], m[idx], 2e-14);
                close(vv[j], v[idx], 2e-14);
            }
        }
        if let Some(ref mut other) = resumed {
            let other: &mut AccumulatingTrainer = other;
            other.step(&batches(&f, [1., 3.]), output, &token).unwrap();
            assert_eq!(other.to_bytes().unwrap(), t.to_bytes().unwrap());
        }
        if i == 4 {
            let bytes = t.to_bytes().unwrap();
            let restored = AccumulatingTrainer::from_bytes(
                plan(F64, F64, Limits::default()),
                &bytes,
                AccumulationLimits::default(),
            )
            .unwrap();
            assert_eq!(restored.to_bytes().unwrap(), bytes);
            resumed = Some(restored);
        }
    }
    assert_eq!(t.steps(), 11);
    assert_eq!(t.adamw_states().unwrap()["unused"].step_count(), 2);
}

#[test]
fn mixed_f32_f64_graph_keeps_native_parameter_and_optimizer_dtypes() {
    let f = known_batch(F32, F64);
    let mut t = AccumulatingTrainer::new(
        plan(F32, F64, Limits::default()),
        params(F32, F64, INIT),
        adam_config(),
        AccumulationLimits::default(),
    )
    .unwrap();
    let token = TrainingCancellation::default();
    let report = t.step(&batches(&f, [1., 3.]), "loss", &token).unwrap();
    let expected = independent(INIT, &f, [0.25, 0.75]);
    close(report.loss, expected.0, 1e-7);
    assert_eq!(
        report.gradients["w"].as_ref().unwrap().dtype(),
        aixr_core::DType::F64
    );
    assert_eq!(t.parameters()["w"].dtype, F32);
    assert_eq!(t.parameters()["b"].dtype, F64);
    assert_eq!(
        t.adamw_states().unwrap()["w"].first_moment().dtype(),
        aixr_core::DType::F32
    );
    let checkpoint = t.to_bytes().unwrap();
    let mut other = AccumulatingTrainer::from_bytes(
        plan(F32, F64, Limits::default()),
        &checkpoint,
        AccumulationLimits::default(),
    )
    .unwrap();
    for _ in 0..8 {
        t.step(&batches(&f, [1., 3.]), "loss", &token).unwrap();
        other.step(&batches(&f, [1., 3.]), "loss", &token).unwrap();
        assert_eq!(t.to_bytes().unwrap(), other.to_bytes().unwrap());
    }
}

#[test]
fn weight_scaling_rejects_invalid_or_lost_positive_contributions() {
    let f = known_batch(F64, F64);
    let token = TrainingCancellation::default();
    let mut a = trainer(sgd_config(None));
    let mut b = trainer(sgd_config(None));
    a.step(&batches(&f, [f64::MAX, f64::MAX]), "loss", &token)
        .unwrap();
    b.step(&batches(&f, [1., 1.]), "loss", &token).unwrap();
    assert_eq!(a.to_bytes().unwrap(), b.to_bytes().unwrap());
    let original = a.to_bytes().unwrap();
    for weights in [
        [0., 1.],
        [f64::NAN, 1.],
        [1., -1.],
        [f64::INFINITY, 1.],
        [f64::MIN_POSITIVE, f64::MAX],
    ] {
        assert!(a.step(&batches(&f, weights), "loss", &token).is_err());
        assert_eq!(a.to_bytes().unwrap(), original);
    }
}

#[test]
fn batch_preflight_and_cancel_keep_state_transactional() {
    let f = known_batch(F64, F64);
    let mut t = trainer(adam_config());
    let token = TrainingCancellation::default();
    t.step(&batches(&f, [1., 3.]), "loss", &token).unwrap();
    let saved = t.to_bytes().unwrap();
    let mut wrong = f[1].clone();
    wrong.insert("w".into(), t.parameters()["w"].clone());
    let inputs = [
        Microbatch {
            feed: &f[0],
            weight: 1.,
        },
        Microbatch {
            feed: &wrong,
            weight: 1.,
        },
    ];
    assert!(t.step(&inputs, "loss", &token).is_err());
    assert!(t.step(&batches(&f, [1., 1.]), "pred", &token).is_err());
    assert!(t.step(&[], "loss", &token).is_err());
    let cancelled = token.clone();
    std::thread::spawn(move || cancelled.cancel())
        .join()
        .unwrap();
    assert!(matches!(
        t.step(&batches(&f, [1., 1.]), "loss", &token),
        Err(Error::Cancelled)
    ));
    assert_eq!(t.to_bytes().unwrap(), saved);
    let limited = AccumulationLimits {
        max_microbatches: 1,
        ..AccumulationLimits::default()
    };
    let mut constrained =
        AccumulatingTrainer::from_bytes(plan(F64, F64, Limits::default()), &saved, limited)
            .unwrap();
    assert!(matches!(
        constrained.step(
            &batches(&f, [1., 1.]),
            "loss",
            &TrainingCancellation::default()
        ),
        Err(Error::Limit("microbatch count"))
    ));
    assert_eq!(constrained.to_bytes().unwrap(), saved);
    let cost = t.estimate_step_work(2).unwrap();
    let mut constrained = AccumulatingTrainer::from_bytes(
        plan(F64, F64, Limits::default()),
        &saved,
        AccumulationLimits {
            max_step_work: cost - 1,
            ..AccumulationLimits::default()
        },
    )
    .unwrap();
    assert!(matches!(
        constrained.step(
            &batches(&f, [1., 1.]),
            "loss",
            &TrainingCancellation::default()
        ),
        Err(Error::Limit("logical batch training work"))
    ));
    assert_eq!(constrained.to_bytes().unwrap(), saved);
    assert!(matches!(
        AccumulatingTrainer::from_bytes(
            plan(F64, F64, Limits::default()),
            &saved,
            AccumulationLimits {
                max_optimizer_state_elements: 7,
                ..AccumulationLimits::default()
            }
        ),
        Err(Error::Limit("optimizer state elements"))
    ));
}

#[test]
fn late_nonfinite_optimizer_or_second_microbatch_leaves_entire_update_unchanged() {
    let mut cfg = adam_config();
    cfg.clip_global_norm = None;
    let mut t = AccumulatingTrainer::new(
        plan(F64, F64, Limits::default()),
        params(F64, F64, [0., 0., 0., 0.]),
        cfg,
        AccumulationLimits::default(),
    )
    .unwrap();
    let good = feed(F64, F64, [1., 2., 1., 2.], [1., 1.]);
    // Finite forward loss and gradient; squaring W's ~1e200 gradient
    // inside the native optimizer exceeds F64. B comes first by ID, so
    // this also checks rollback of an earlier successful local slot.
    let bad = feed(F64, F64, [1e200, 1., 1e200, 1.], [1., 1.]);
    let original = t.to_bytes().unwrap();
    let token = TrainingCancellation::default();
    let batches = [
        Microbatch {
            feed: &good,
            weight: 1.,
        },
        Microbatch {
            feed: &bad,
            weight: 1.,
        },
    ];
    assert!(matches!(
        t.step(&batches, "loss", &token),
        Err(Error::NonFinite(_))
    ));
    assert_eq!(t.to_bytes().unwrap(), original);
    let bad = feed(F64, F64, [1., 1., 1., 1.], [1e200, 1e200]);
    let batches = [
        Microbatch {
            feed: &good,
            weight: 1.,
        },
        Microbatch {
            feed: &bad,
            weight: 1.,
        },
    ];
    assert!(matches!(
        t.step(&batches, "loss", &token),
        Err(Error::NonFinite(_))
    ));
    assert_eq!(t.to_bytes().unwrap(), original);
    t.step(
        &[Microbatch {
            feed: &good,
            weight: 1.,
        }],
        "loss",
        &token,
    )
    .unwrap();
    assert_eq!(t.steps(), 1);
}

fn rehash(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}
#[test]
fn bounded_checkpoint_rejects_structural_corruption_and_preserves_sgd() {
    let f = known_batch(F64, F64);
    let mut t = trainer(adam_config());
    let token = TrainingCancellation::default();
    t.step(&batches(&f, [1., 3.]), "loss", &token).unwrap();
    let bytes = t.to_bytes().unwrap();
    for (offset, value) in [
        (8, 0),                     // graph fingerprint
        (24, 3),                    // optimizer tag
        (72, 2),                    // clip tag
        (96, 2),                    // first (b) AdamW counter above step=1
        (104, f64::NAN.to_bits()),  // first moment
        (112, (-1.0f64).to_bits()), // second moment
    ] {
        let mut altered = bytes.clone();
        altered[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        rehash(&mut altered);
        assert!(
            AccumulatingTrainer::from_bytes(
                plan(F64, F64, Limits::default()),
                &altered,
                AccumulationLimits::default()
            )
            .is_err(),
            "offset {offset}"
        );
    }
    let mut altered = bytes.clone();
    altered.truncate(bytes.len() - 8);
    rehash(&mut altered);
    assert!(
        AccumulatingTrainer::from_bytes(
            plan(F64, F64, Limits::default()),
            &altered,
            AccumulationLimits::default()
        )
        .is_err()
    );
    let limits = Limits {
        max_checkpoint_bytes: bytes.len() - 1,
        ..Limits::default()
    };
    assert!(matches!(
        AccumulatingTrainer::from_bytes(
            plan(F64, F64, limits),
            &bytes,
            AccumulationLimits::default()
        ),
        Err(Error::Limit("accumulation checkpoint bytes"))
    ));
    assert!(
        AccumulatingTrainer::from_bytes(
            plan(F32, F64, Limits::default()),
            &bytes,
            AccumulationLimits::default()
        )
        .is_err()
    );
    let mut sgd = trainer(sgd_config(Some(1.)));
    sgd.step(&batches(&f, [1., 2.]), "loss", &token).unwrap();
    let checkpoint = sgd.to_bytes().unwrap();
    let mut restored = AccumulatingTrainer::from_bytes(
        plan(F64, F64, Limits::default()),
        &checkpoint,
        AccumulationLimits::default(),
    )
    .unwrap();
    assert!(restored.adamw_states().is_none());
    assert_eq!(checkpoint, restored.to_bytes().unwrap());
    for _ in 0..4 {
        restored
            .step(&batches(&f, [1., 2.]), "loss", &token)
            .unwrap();
        sgd.step(&batches(&f, [1., 2.]), "loss", &token).unwrap();
        assert_eq!(restored.to_bytes().unwrap(), sgd.to_bytes().unwrap());
    }
}

#[test]
fn global_clip_handles_finite_gradient_norm_overflow_without_losing_direction() {
    let make = |clip| {
        AccumulatingTrainer::new(
            plan(F64, F64, Limits::default()),
            params(F64, F64, [0., 0., 0., 0.]),
            sgd_config(clip),
            AccumulationLimits::default(),
        )
        .unwrap()
    };
    let f = feed(F64, F64, [8e307, 8e307, 8e307, 8e307], [-1., -1.]);
    let batch = [Microbatch {
        feed: &f,
        weight: 1.,
    }];
    let token = TrainingCancellation::default();
    let mut clipped = make(Some(1.));
    let report = clipped.step(&batch, "loss", &token).unwrap();
    assert_eq!(report.unclipped_gradient_norm, f64::INFINITY);
    close(
        report.gradients["w"]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap()[0]
            / 1e308,
        1.6,
        1e-15,
    );
    assert_params(
        parameter_vec(&clipped),
        [-0.05 / 2f64.sqrt(), -0.05 / 2f64.sqrt(), 0., 0.],
        1e-14,
    );
    // No clipping requested: reject the unrepresentable norm before any
    // optimizer state is committed.
    let mut unbounded = make(None);
    let original = unbounded.to_bytes().unwrap();
    assert!(matches!(
        unbounded.step(&batch, "loss", &token),
        Err(Error::NonFinite(_))
    ));
    assert_eq!(unbounded.to_bytes().unwrap(), original);
}
