use aixr_core::{DType, Tensor};
use aixr_graph::{
    Graph, execute,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{Error, GraphGrad, Limits, OutputSeed, SgdConfig, Trainer};
use serde_json::{Value, json};

fn graph(inputs: Value, nodes: Value, outputs: Value) -> Graph {
    serde_json::from_value(json!({"version":1,"inputs":inputs,"nodes":nodes,"outputs":outputs}))
        .unwrap()
}
fn ids(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}
fn data(dtype: FloatType, shape: &[usize], values: &[f64]) -> TensorData {
    TensorData {
        dtype,
        shape: shape.to_vec(),
        data: values.iter().copied().map(Scalar::Number).collect(),
    }
}
fn values(t: &TensorData) -> Vec<f64> {
    t.data.iter().map(|v| t.dtype.round(v.value())).collect()
}
fn seed(dtype: FloatType, shape: &[usize], x: &[f64]) -> Tensor {
    match dtype {
        FloatType::F32 => Tensor::from_f32(x.iter().map(|&v| v as f32).collect(), shape).unwrap(),
        FloatType::F64 => Tensor::from_f64(x.to_vec(), shape).unwrap(),
    }
}
fn check(actual: f64, expected: f64, atol: f64, rtol: f64) {
    assert!(
        (actual - expected).abs() <= atol + rtol * expected.abs(),
        "{actual:.17e} != {expected:.17e}"
    );
}
fn exact_forward(g: &Graph, feed: &TensorSet, plan: &GraphGrad) {
    let expected = execute(g, feed, &Limits::default().graph).unwrap().outputs;
    let actual = plan.forward(feed).unwrap().output_data().unwrap();
    for (name, result) in expected {
        let got = &actual[&name];
        assert_eq!(got.shape, result.shape);
        assert_eq!(got.dtype, result.dtype);
        for (a, b) in values(got).into_iter().zip(values(&result)) {
            assert_eq!(a.to_bits(), b.to_bits(), "forward output {name}");
        }
    }
}

// Independent elementary mathematical oracle, deliberately not using the
// production core, Tape, any graph lowering or tensor library.
fn norm_oracle(
    x: &[f64],
    width: usize,
    eps: f64,
    layer: bool,
    gain: Option<&[f64]>,
    bias: Option<&[f64]>,
) -> Vec<f64> {
    let mut result = Vec::new();
    for row in x.chunks_exact(width) {
        let mean = if layer {
            row.iter().sum::<f64>() / width as f64
        } else {
            0.
        };
        let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / width as f64;
        for (i, &v) in row.iter().enumerate() {
            result.push(
                (v - mean) / (var + eps).sqrt() * gain.map_or(1., |s| s[i])
                    + bias.map_or(0., |b| b[i]),
            );
        }
    }
    result
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn numeric_grad(
    feed: &TensorSet,
    name: &str,
    objective: impl Fn(&TensorSet) -> f64,
    h: f64,
) -> Vec<f64> {
    let input = &feed[name];
    let mut candidate = feed.clone();
    let mut result = Vec::new();
    for (i, x) in values(input).into_iter().enumerate() {
        let lo = input.dtype.round(x - h);
        let hi = input.dtype.round(x + h);
        candidate.get_mut(name).unwrap().data[i] = Scalar::Number(hi);
        let up = objective(&candidate);
        candidate.get_mut(name).unwrap().data[i] = Scalar::Number(lo);
        let down = objective(&candidate);
        candidate.get_mut(name).unwrap().data[i] = input.data[i];
        result.push((up - down) / (hi - lo));
    }
    result
}

#[test]
fn graph_extrema_clamp_mixed_broadcast_scalar_loss_and_independent_fd() {
    let mut largest_error = 0_f64;
    for (dtype, other_dtype) in [
        (FloatType::F32, FloatType::F32),
        (FloatType::F64, FloatType::F64),
        (FloatType::F32, FloatType::F64),
    ] {
        let g = graph(
            json!([
                {"id":"a","shape":[2,1],"dtype":dtype},
                {"id":"b","shape":[1,3],"dtype":other_dtype}
            ]),
            json!([
                {"id":"upper","op":"maximum","inputs":["a","b"]},
                {"id":"lower","op":"minimum","inputs":["a","b"]},
                {"id":"combined","op":"sub","inputs":["upper","lower"]},
                {"id":"y","op":"clamp","inputs":["combined"],"attrs":{"lo":0.4,"hi":2.2}}
            ]),
            json!(["upper", "lower", "y"]),
        );
        let feed = TensorSet::from([
            ("a".into(), data(dtype, &[2, 1], &[-0.7, 1.5])),
            ("b".into(), data(other_dtype, &[1, 3], &[0.1, 1.3, 2.6])),
        ]);
        let plan = GraphGrad::compile(g.clone(), &ids(&["a", "b"]), Limits::default()).unwrap();
        exact_forward(&g, &feed, &plan);
        let run = plan.forward(&feed).unwrap();
        let weights = [1., 0.7, -0.8, 0.3, -0.6, 1.4];
        let output_dtype = if dtype == FloatType::F64 || other_dtype == FloatType::F64 {
            FloatType::F64
        } else {
            FloatType::F32
        };
        let s = seed(output_dtype, &[2, 3], &weights);
        let weights = s.to_vec_f64().unwrap();
        let report = run
            .backward(&[OutputSeed {
                id: "y",
                seed: Some(&s),
            }])
            .unwrap();
        let objective = |trial: &TensorSet| {
            let a = values(&trial["a"]);
            let b = values(&trial["b"]);
            let mut y = Vec::new();
            for x in a {
                for &b in &b {
                    y.push((x.max(b) - x.min(b)).clamp(0.4, 2.2));
                }
            }
            dot(&y, &weights)
        };
        for name in ["a", "b"] {
            let grad = report.trainable[name]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap();
            let fd = numeric_grad(&feed, name, objective, 1e-5);
            for (a, e) in grad.into_iter().zip(fd) {
                check(a, e, 2e-7, 2e-7);
                largest_error = largest_error.max((a - e).abs());
            }
        }
        assert_eq!(report.tape_nodes, 6);
    }
    println!("Mixed F32/F64 extrema/clamp graph independent FD max abs {largest_error:.3e}");
}

#[test]
fn affine_norm_f32_f64_and_mixed_promotion_independent_mathematical_and_graph_fd() {
    let mut f64_error = 0_f64;
    let mut f32_error = 0_f64;
    let mut actual_graph_error = 0_f64;
    let mut comparisons = 0;
    for (x_dtype, affine_dtype) in [
        (FloatType::F64, FloatType::F64),
        (FloatType::F32, FloatType::F32),
        (FloatType::F32, FloatType::F64),
    ] {
        for centered in [false, true] {
            let input_values = [
                -1.2, 0.7, 2.4, 0.3, -0.2, 1.1, 0.8, -1.5, 2.1, 0.1, 0.4, -0.9,
            ];
            let gain = [0.5, 0., 1.4, -1.1, 0.9, 0.3];
            let beta = [0.2, -0.5, 0.8, 0.3, -0.6, 1.2];
            let eps = 0.07;
            let mut declarations = vec![
                json!({"id":"x","shape":[2,2,3],"dtype":x_dtype}),
                json!({"id":"gain","shape":[2,3],"dtype":affine_dtype}),
            ];
            let mut operands = vec!["x", "gain"];
            let mut feed = TensorSet::from([
                ("x".into(), data(x_dtype, &[2, 2, 3], &input_values)),
                ("gain".into(), data(affine_dtype, &[2, 3], &gain)),
            ]);
            if centered {
                declarations.push(json!({"id":"beta","shape":[2,3],"dtype":affine_dtype}));
                operands.push("beta");
                feed.insert("beta".into(), data(affine_dtype, &[2, 3], &beta));
            }
            let g = graph(
                json!(declarations),
                json!([{"id":"y","op": if centered{"layer_norm"} else {"rms_norm"},"inputs":operands,"attrs":{"trailing_axes":2,"epsilon":eps}}]),
                json!(["y"]),
            );
            let plan = GraphGrad::compile(g.clone(), &ids(&operands), Limits::default()).unwrap();
            exact_forward(&g, &feed, &plan);
            let run = plan.forward(&feed).unwrap();
            let weight = [
                1., -0.4, 0.3, 0.7, -0.2, 0.5, -0.9, 0.2, 0.6, 1.1, 0.8, -0.3,
            ];
            let output_dtype = if x_dtype == FloatType::F64 || affine_dtype == FloatType::F64 {
                FloatType::F64
            } else {
                FloatType::F32
            };
            let s = seed(output_dtype, &[2, 2, 3], &weight);
            let weights = s.to_vec_f64().unwrap();
            let report = run
                .backward(&[OutputSeed {
                    id: "y",
                    seed: Some(&s),
                }])
                .unwrap();
            let oracle = |trial: &TensorSet| {
                norm_oracle(
                    &values(&trial["x"]),
                    6,
                    eps,
                    centered,
                    Some(&values(&trial["gain"])),
                    trial.get("beta").map(values).as_deref(),
                )
            };
            let expect = oracle(&feed);
            let actual = run.output("y").unwrap().to_vec_f64().unwrap();
            for (a, e) in actual.into_iter().zip(expect) {
                check(
                    a,
                    e,
                    if output_dtype == FloatType::F32 {
                        5e-7
                    } else {
                        2e-14
                    },
                    2e-7,
                );
            }
            for name in operands {
                let t = report.trainable[name].as_ref().unwrap();
                assert_eq!(t.dtype(), feed[name].dtype.core());
                assert_eq!(t.shape(), feed[name].shape);
                let a = t.to_vec_f64().unwrap();
                let fd = numeric_grad(&feed, name, |trial| dot(&oracle(trial), &weights), 1e-5);
                let graph_h = if output_dtype == FloatType::F32 {
                    1e-3
                } else {
                    1e-5
                };
                let graph_fd = numeric_grad(
                    &feed,
                    name,
                    |trial| {
                        dot(
                            &values(
                                &execute(&g, trial, &Limits::default().graph)
                                    .unwrap()
                                    .outputs["y"],
                            ),
                            &weights,
                        )
                    },
                    graph_h,
                );
                for ((a, e), actual) in a.into_iter().zip(fd).zip(graph_fd) {
                    comparisons += 1;
                    let delta = (a - e).abs();
                    if output_dtype == FloatType::F64 && x_dtype == FloatType::F64 {
                        check(a, e, 2e-9, 2e-9);
                        f64_error = f64_error.max(delta);
                    } else {
                        check(a, e, 7e-7, 7e-7);
                        f32_error = f32_error.max(delta);
                    }
                    check(
                        a,
                        actual,
                        if output_dtype == FloatType::F32 {
                            5e-4
                        } else {
                            2e-8
                        },
                        if output_dtype == FloatType::F32 {
                            5e-4
                        } else {
                            2e-8
                        },
                    );
                    actual_graph_error = actual_graph_error.max((a - actual).abs());
                }
            }
            assert_eq!(report.tape_nodes, if centered { 4 } else { 3 });
        }
    }
    println!(
        "{comparisons} independent affine norm partials: F64 max abs {f64_error:.3e}, F32/mixed {f32_error:.3e}, actual core graph FD {actual_graph_error:.3e}"
    );
}

#[test]
fn admission_bounds_and_constant_empty_norm_graph() {
    let g = graph(
        json!([{"id":"x","shape":[0,2,3],"dtype":"f32"},{"id":"gain","shape":[2,3],"dtype":"f64"},{"id":"bias","shape":[2,3],"dtype":"f32"}]),
        json!([{"id":"y","op":"layer_norm","inputs":["x","gain","bias"],"attrs":{"trailing_axes":2,"epsilon":1e-6}}]),
        json!(["y"]),
    );
    let feed = TensorSet::from([
        ("x".into(), data(FloatType::F32, &[0, 2, 3], &[])),
        ("gain".into(), data(FloatType::F64, &[2, 3], &[1.; 6])),
        ("bias".into(), data(FloatType::F32, &[2, 3], &[0.; 6])),
    ]);
    let plan =
        GraphGrad::compile(g.clone(), &ids(&["x", "gain", "bias"]), Limits::default()).unwrap();
    assert_eq!(plan.expansion().tape_nodes, 4);
    exact_forward(&g, &feed, &plan);
    let run = plan.forward(&feed).unwrap();
    let s = Tensor::zeros(&[0, 2, 3], DType::F64).unwrap();
    let grads = run
        .backward(&[OutputSeed {
            id: "y",
            seed: Some(&s),
        }])
        .unwrap();
    for (name, v) in grads.trainable {
        let t = v.unwrap();
        assert_eq!(t.shape(), feed[&name].shape);
        assert!(t.to_vec_f64().unwrap().iter().all(|&x| x == 0.));
    }
    assert!(matches!(
        GraphGrad::compile(
            g.clone(),
            &ids(&["gain"]),
            Limits {
                max_advanced_elements: 47,
                ..Limits::default()
            }
        ),
        Err(Error::Limit(_))
    ));
    assert!(matches!(
        GraphGrad::compile(
            g.clone(),
            &ids(&["gain"]),
            Limits {
                max_expanded_tape_nodes: 3,
                ..Limits::default()
            }
        ),
        Err(Error::Limit(_))
    ));
    let mut invalid = g;
    invalid.nodes[0].attrs.epsilon = Some(-1.);
    assert!(GraphGrad::compile(invalid, &ids(&["gain"]), Limits::default()).is_err());
}

#[test]
fn real_affine_norm_graph_training_and_checkpoint_replay() {
    let g = graph(
        json!([
            {"id":"x","shape":[4,3],"dtype":"f64"},
            {"id":"gain","shape":[3],"dtype":"f64"},
            {"id":"bias","shape":[3],"dtype":"f64"},
            {"id":"target","shape":[4,3],"dtype":"f64"}
        ]),
        json!([
            {"id":"y","op":"layer_norm","inputs":["x","gain","bias"],"attrs":{"trailing_axes":1,"epsilon":0.02}},
            {"id":"err","op":"sub","inputs":["y","target"]},
            {"id":"sq","op":"mul","inputs":["err","err"]},
            {"id":"loss","op":"mean","inputs":["sq"],"attrs":{"axes":[0,1]}}
        ]),
        json!(["loss", "y"]),
    );
    let x = [1., -1., 0., -1., 0., 1., 0., 1., -1., 2., -3., 0.5];
    let target = norm_oracle(
        &x,
        3,
        0.02,
        true,
        Some(&[1.2, -0.6, 0.7]),
        Some(&[-0.1, 0.3, 0.4]),
    );
    let parameters = TensorSet::from([
        ("gain".into(), data(FloatType::F64, &[3], &[0.; 3])),
        ("bias".into(), data(FloatType::F64, &[3], &[0.; 3])),
    ]);
    let feed = TensorSet::from([
        ("x".into(), data(FloatType::F64, &[4, 3], &x)),
        ("target".into(), data(FloatType::F64, &[4, 3], &target)),
    ]);
    let plan =
        || GraphGrad::compile(g.clone(), &ids(&["gain", "bias"]), Limits::default()).unwrap();
    let mut trainer = Trainer::new(
        plan(),
        parameters,
        SgdConfig {
            learning_rate: 0.12,
            weight_decay: 0.,
        },
    )
    .unwrap();
    let loss = |t: &Trainer| {
        t.forward(&feed)
            .unwrap()
            .output("loss")
            .unwrap()
            .to_vec_f64()
            .unwrap()[0]
    };
    let initial = loss(&trainer);
    for _ in 0..100 {
        trainer.step(&feed, "loss").unwrap();
    }
    let mut restored = Trainer::from_bytes(plan(), &trainer.to_bytes().unwrap()).unwrap();
    for _ in 100..350 {
        trainer.step(&feed, "loss").unwrap();
        restored.step(&feed, "loss").unwrap();
        assert_eq!(trainer.to_bytes().unwrap(), restored.to_bytes().unwrap());
    }
    let final_loss = loss(&trainer);
    assert!(final_loss < 1e-15, "final {final_loss}");
    println!(
        "LayerNorm affine SGD 350 actual steps: {initial:.9e} -> {final_loss:.9e}, 250 exact checkpoint replay steps"
    );
}
