use aixr_core::DType;
use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{
    AccumulationLimits, GraphGrad, GroupAlgorithm, HalfAppend, HalfExecutionLimits,
    HalfWindowTrainer, LearningRateSchedule, Limits, LossScaleConfig, ParameterGroup,
    TrainingCancellation, WindowConfig,
};
use aixr_precision::FloatFormat;
use serde_json::json;

fn plan() -> GraphGrad {
    let graph: Graph = serde_json::from_value(json!({"version":1,"inputs":[
        {"id":"x","shape":[2,2],"dtype":"f32","data":[1,0,0,1]},
        {"id":"w","shape":[2,1],"dtype":"f32"},
        {"id":"b","shape":[1],"dtype":"f32"},
        {"id":"target","shape":[2,1],"dtype":"f32"}
    ],"nodes":[
        {"id":"mm","op":"matmul","inputs":["x","w"]},
        {"id":"pred","op":"add","inputs":["mm","b"]},
        {"id":"diff","op":"sub","inputs":["pred","target"]},
        {"id":"square","op":"mul","inputs":["diff","diff"]},
        {"id":"loss","op":"mean","inputs":["square"],"attrs":{"axes":[0,1]}}
    ],"outputs":["loss"]}))
    .unwrap();
    GraphGrad::compile(graph, &["w".into(), "b".into()], Limits::default()).unwrap()
}
fn data(shape: &[usize], values: &[f32]) -> TensorData {
    TensorData {
        dtype: FloatType::F32,
        shape: shape.to_vec(),
        data: values
            .iter()
            .map(|v| Scalar::Number(f64::from(*v)))
            .collect(),
    }
}
fn params() -> TensorSet {
    [
        ("w".into(), data(&[2, 1], &[2., -1.])),
        ("b".into(), data(&[1], &[0.])),
    ]
    .into()
}
fn feed(values: &[f32]) -> TensorSet {
    [("target".into(), data(&[2, 1], values))].into()
}
fn config(lr: f64) -> WindowConfig {
    WindowConfig {
        groups: vec![ParameterGroup {
            id: "master".into(),
            parameters: vec!["w".into(), "b".into()],
            learning_rate: lr,
            weight_decay: 0.,
            schedule: LearningRateSchedule::Constant,
            algorithm: GroupAlgorithm::MomentumSgd {
                momentum: 0.,
                dampening: 0.,
                nesterov: false,
            },
            moment_dtype: DType::F32,
        }],
        clip_global_norm: None,
        limits: AccumulationLimits::default(),
    }
}
fn scaler(exp: i16) -> LossScaleConfig {
    LossScaleConfig {
        initial_exponent: exp,
        min_exponent: 0,
        max_exponent: 10,
        growth_interval: 2,
        growth_exponents: 1,
        backoff_exponents: 1,
    }
}
fn master(t: &HalfWindowTrainer, i: usize) -> f32 {
    t.parameters()["w"].data[i].value() as f32
}
// Independent numerical rounding model: binary precision grid, RNE with
// explicit subnormal quantum. Does not call the production compact codec.
fn round(v: f32, format: FloatFormat) -> f32 {
    if v == 0. {
        return v;
    }
    let (fraction, min_normal) = match format {
        FloatFormat::F16 => (10, -14),
        FloatFormat::Bf16 => (7, -126),
    };
    let x = f64::from(v.abs());
    let exponent = (x.log2().floor() as i32).max(min_normal);
    let step = 2_f64.powi(exponent - fraction);
    let result = (x / step).round_ties_even() * step;
    (result as f32).copysign(v)
}
#[test]
fn true_half_activation_and_scaled_adjoint_training_against_independent_rounding() {
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        let mut t = HalfWindowTrainer::new(
            plan(),
            params(),
            config(0.25),
            format,
            HalfExecutionLimits::default(),
            scaler(3),
        )
        .unwrap();
        t.set_frozen("b", true).unwrap();
        let c = TrainingCancellation::default();
        let target = [0.5, -0.5];
        let mut model = [2_f32, -1_f32];
        let mut first_loss = 0.;
        let mut last_loss = 0.;
        for step in 0..20 {
            let scale = t.scale().scale() as f32;
            let mut d = [0_f32; 2];
            let mut sq = [0_f32; 2];
            for i in 0..2 {
                let w = round(model[i], format);
                d[i] = round(round(w + 0., format) - round(target[i], format), format);
                sq[i] = round(d[i] * d[i], format);
            }
            let expected_loss = round((sq[0] + sq[1]) / 2., format);
            let mean_seed = round(scale / 2., format);
            let grad = d.map(|x| {
                // Two explicit edges of square accumulate into the same
                // compact adjoint before the next reverse operation.
                let first = round(mean_seed * x, format);
                round(first + mean_seed * x, format) / scale
            });
            t.begin("loss").unwrap();
            let HalfAppend::Accumulated { statistics, .. } =
                t.append(&feed(&target), 1., &c).unwrap()
            else {
                panic!("unexpected overflow");
            };
            assert_eq!(statistics.forward_nodes, 5);
            assert_eq!(statistics.reverse_nodes, 5);
            assert_eq!(statistics.forward_matmul_nodes, 1);
            assert_eq!(statistics.reverse_matmul_nodes, 1);
            assert_eq!(statistics.peak_activation_backing_bytes, 36);
            assert_eq!(statistics.final_unscaled_gradient_bytes, 12);
            let checkpoint = t.to_bytes().unwrap();
            if step == 7 {
                t = HalfWindowTrainer::from_bytes(
                    plan(),
                    config(0.25),
                    format,
                    HalfExecutionLimits::default(),
                    scaler(3),
                    &checkpoint,
                )
                .unwrap();
                assert_eq!(t.to_bytes().unwrap(), checkpoint);
            }
            let report = t.commit(&c).unwrap();
            assert_eq!(report.loss as f32, expected_loss);
            let actual = report.gradients["w"]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap();
            for i in 0..2 {
                assert_eq!(
                    actual[i],
                    f64::from(grad[i]),
                    "format={format:?} step={step}, index={i}"
                );
                model[i] = (f64::from(model[i]) - 0.25 * f64::from(grad[i])) as f32;
                assert_eq!(master(&t, i).to_bits(), model[i].to_bits());
            }
            if step == 0 {
                first_loss = report.loss;
            }
            last_loss = report.loss;
        }
        assert!(last_loss < first_loss / 1000.);
        println!(
            "{format:?}: 20 actual compact graph VJPs and FP32 master updates, independent rounded gradients exact, loss {first_loss:e} -> {last_loss:e}"
        );
    }
}
#[test]
fn scaled_gradient_overflow_aborts_whole_window_and_resumes_exactly() {
    let format = FloatFormat::F16;
    let mut t = HalfWindowTrainer::new(
        plan(),
        params(),
        config(0.001),
        format,
        HalfExecutionLimits::default(),
        scaler(9),
    )
    .unwrap();
    let c = TrainingCancellation::default();
    t.begin("loss").unwrap();
    assert!(matches!(
        t.append(&feed(&[0.5, -0.5]), 1., &c).unwrap(),
        HalfAppend::Accumulated { .. }
    ));
    let first = [master(&t, 0), master(&t, 1)];
    let HalfAppend::SkippedOverflow { scale } = t.append(&feed(&[150., -0.5]), 1., &c).unwrap()
    else {
        panic!("expected real compact-gradient overflow")
    };
    assert_eq!(scale.exponent, 8);
    assert_eq!(scale.skipped_updates, 1);
    assert!(t.progress().is_none());
    assert_eq!(t.steps(), 0);
    assert_eq!([master(&t, 0), master(&t, 1)], first);
    let bytes = t.to_bytes().unwrap();
    let mut restored = HalfWindowTrainer::from_bytes(
        plan(),
        config(0.001),
        format,
        HalfExecutionLimits::default(),
        scaler(9),
        &bytes,
    )
    .unwrap();
    for t in [&mut restored, &mut t] {
        t.begin("loss").unwrap();
        for target in [[0.5, -0.5], [150., -0.5]] {
            assert!(matches!(
                t.append(&feed(&target), 1., &c).unwrap(),
                HalfAppend::Accumulated { .. }
            ));
        }
        t.commit(&c).unwrap();
    }
    assert_eq!(t.to_bytes().unwrap(), restored.to_bytes().unwrap());
    assert_eq!(t.steps(), 1);
    assert_eq!(t.scale().consecutive_successes, 1);
}
#[test]
fn compact_limits_unsupported_nodes_and_scaler_schema_are_strict() {
    let format = FloatFormat::F16;
    let c = TrainingCancellation::default();
    let mut t = HalfWindowTrainer::new(
        plan(),
        params(),
        config(0.01),
        format,
        HalfExecutionLimits {
            max_f32_workspace_bytes: 4,
            ..Default::default()
        },
        scaler(3),
    )
    .unwrap();
    t.begin("loss").unwrap();
    let before = t.to_bytes().unwrap();
    assert!(t.append(&feed(&[0.5, -0.5]), 1., &c).is_err());
    assert_eq!(t.to_bytes().unwrap(), before);
    assert!(
        HalfWindowTrainer::new(
            plan(),
            params(),
            config(0.01),
            format,
            HalfExecutionLimits {
                max_compact_backing_bytes: 8,
                ..Default::default()
            },
            scaler(3)
        )
        .is_err()
    );
    assert!(
        HalfWindowTrainer::from_bytes(
            plan(),
            config(0.01),
            FloatFormat::Bf16,
            HalfExecutionLimits::default(),
            scaler(3),
            &before
        )
        .is_err()
    );
    let graph:Graph=serde_json::from_value(json!({"version":1,"inputs":[{"id":"p","shape":[2],"dtype":"f32"}],
        "nodes":[{"id":"soft","op":"softmax","inputs":["p"],"attrs":{"axis":0}},{"id":"loss","op":"sum","inputs":["soft"],"attrs":{"axes":[0]}}],"outputs":["loss"]})).unwrap();
    let bad = GraphGrad::compile(graph, &["p".into()], Limits::default()).unwrap();
    let mut cfg = config(0.01);
    cfg.groups[0].parameters = vec!["p".into()];
    assert!(
        HalfWindowTrainer::new(
            bad,
            [("p".into(), data(&[2], &[0., 1.]))].into(),
            cfg,
            format,
            HalfExecutionLimits::default(),
            scaler(3)
        )
        .is_err()
    );
}

#[test]
fn compact_reverse_uses_independent_optimizer_moment_precision_and_master_state() {
    let c = TrainingCancellation::default();
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        let mut cfg = config(0.03);
        cfg.groups[0].algorithm = GroupAlgorithm::AdamW {
            beta1: 0.8,
            beta2: 0.9,
            epsilon: 0.005,
            amsgrad: true,
        };
        cfg.groups[0].moment_dtype = DType::F64;
        cfg.groups[0].weight_decay = 0.02;
        let mut t = HalfWindowTrainer::new(
            plan(),
            params(),
            cfg.clone(),
            format,
            HalfExecutionLimits::default(),
            scaler(3),
        )
        .unwrap();
        t.set_frozen("b", true).unwrap();
        let mut m = [0_f64; 2];
        let mut v = m;
        let mut max = m;
        let mut p = [2_f32, -1.];
        for step in 1..=12 {
            t.begin("loss").unwrap();
            assert!(matches!(
                t.append(&feed(&[0.25, -0.75]), 1., &c).unwrap(),
                HalfAppend::Accumulated { .. }
            ));
            let report = t.commit(&c).unwrap();
            let gradients = report.gradients["w"]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap();
            for i in 0..2 {
                let g = gradients[i];
                m[i] = 0.8 * m[i] + 0.2 * g;
                v[i] = 0.9 * v[i] + 0.1 * g * g;
                max[i] = max[i].max(v[i]);
                p[i] = (f64::from(p[i]) * (1. - 0.03 * 0.02)
                    - 0.03 * (m[i] / (1. - 0.8_f64.powi(step)))
                        / ((max[i] / (1. - 0.9_f64.powi(step))).sqrt() + 0.005))
                    as f32;
                assert_eq!(master(&t, i).to_bits(), p[i].to_bits());
            }
            let actual = t.slot("w").unwrap();
            assert_eq!(actual.first().unwrap().dtype(), DType::F64);
            assert_eq!(actual.step(), step as u64);
            for (a, b) in actual
                .maximum()
                .unwrap()
                .to_vec_f64()
                .unwrap()
                .iter()
                .zip(max)
            {
                assert!((a - b).abs() < 1e-13);
            }
        }
        let bytes = t.to_bytes().unwrap();
        let restored = HalfWindowTrainer::from_bytes(
            plan(),
            cfg,
            format,
            HalfExecutionLimits::default(),
            scaler(3),
            &bytes,
        )
        .unwrap();
        assert_eq!(restored.to_bytes().unwrap(), bytes);
    }
}
