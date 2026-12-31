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
fn ids(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| s.to_string()).collect()
}
fn data(dtype: FloatType, shape: &[usize], v: &[f64]) -> TensorData {
    TensorData {
        dtype,
        shape: shape.to_vec(),
        data: v.iter().copied().map(Scalar::Number).collect(),
    }
}
fn vals(t: &TensorData) -> Vec<f64> {
    t.data.iter().map(|v| v.value()).collect()
}
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t * (1. + b.abs()), "{a} != {b} tol {t}");
}
fn vec_close(a: &[f64], b: &[f64], t: f64) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        close(a, b, t);
    }
}
fn exact(a: &TensorSet, b: &TensorSet) {
    assert_eq!(a.len(), b.len());
    for (id, a) in a {
        let b = &b[id];
        assert_eq!(a.dtype, b.dtype);
        assert_eq!(a.shape, b.shape);
        assert!(
            vals(a)
                .iter()
                .zip(vals(b))
                .all(|(&a, b)| a.to_bits() == b.to_bits()),
            "output {id}"
        );
    }
}
fn main_graph(dtype: &str) -> Graph {
    graph(
        json!([
            {"id":"x","shape":[2,3],"dtype":dtype},
            {"id":"w","shape":[3,2],"dtype":dtype},
            {"id":"b","shape":[2],"dtype":dtype},
            {"id":"target","shape":[2,2],"dtype":dtype},
            {"id":"unused","shape":[1],"dtype":dtype},
            {"id":"constant","shape":[],"dtype":dtype,"data":[1.]}
        ]),
        json!([
            {"id":"loss","op":"mean","inputs":["square"],"attrs":{"axes":[0,1]}},
            {"id":"pred","op":"add","inputs":["fan","z"]},
            {"id":"z","op":"add","inputs":["mm","b"]},
            {"id":"mm","op":"matmul","inputs":["x","w"]},
            {"id":"act","op":"tanh","inputs":["z"]},
            {"id":"fan","op":"add","inputs":["act","act"]},
            {"id":"diff","op":"sub","inputs":["pred","target"]},
            {"id":"square","op":"mul","inputs":["diff","diff"]}
        ]),
        json!(["loss", "pred", "constant"]),
    )
}
fn main_params(dtype: FloatType) -> TensorSet {
    [
        (
            "w".into(),
            data(dtype, &[3, 2], &[0.2, -0.3, 0.1, 0.25, 0.15, -0.05]),
        ),
        ("b".into(), data(dtype, &[2], &[0.1, -0.2])),
        ("unused".into(), data(dtype, &[1], &[0.7])),
    ]
    .into()
}
fn main_feed(dtype: FloatType) -> TensorSet {
    [
        (
            "x".into(),
            data(dtype, &[2, 3], &[0.4, -0.7, 0.3, -0.1, 0.5, 0.8]),
        ),
        (
            "target".into(),
            data(dtype, &[2, 2], &[0.8, -0.6, 0.2, 0.3]),
        ),
    ]
    .into()
}
fn combine(a: &TensorSet, b: &TensorSet) -> TensorSet {
    let mut c = a.clone();
    c.extend(b.clone());
    c
}
fn independent_loss(parameters: &[f64], feed: &TensorSet, seed: Option<&[f64]>) -> f64 {
    let x = vals(&feed["x"]);
    let target = vals(&feed["target"]);
    let mut loss = 0.;
    for r in 0..2 {
        for j in 0..2 {
            let z = (0..3)
                .map(|k| x[r * 3 + k] * parameters[2 * k + j])
                .sum::<f64>()
                + parameters[6 + j];
            let pred = 2. * z.tanh() + z;
            loss += (pred - target[2 * r + j]).powi(2) / 4.;
            if let Some(seed) = seed {
                loss += seed[2 * r + j] * pred;
            }
        }
    }
    loss
}
#[test]
fn f64_graph_parity_fanout_broadcast_matmul_and_seed_fd() {
    let g = main_graph("f64");
    let p = main_params(FloatType::F64);
    let feed = main_feed(FloatType::F64);
    let inputs = combine(&p, &feed);
    let plan =
        GraphGrad::compile(g.clone(), &ids(&["w", "b", "unused"]), Limits::default()).unwrap();
    let run = plan.forward(&inputs).unwrap();
    let reference = execute(&g, &inputs, &aixr_graph::Limits::default()).unwrap();
    assert!(!reference.fallback_used);
    exact(&run.output_data().unwrap(), &reference.outputs);
    let single = run.backward_scalar("loss").unwrap();
    assert!(single.trainable["unused"].is_none());
    assert_eq!(single.reverse_passes, 1);
    let seed = [0.2, -0.4, 0.1, 0.7];
    let seed_tensor = Tensor::from_f64(seed.to_vec(), &[2, 2]).unwrap();
    let weighted = run
        .backward(&[
            OutputSeed {
                id: "loss",
                seed: None,
            },
            OutputSeed {
                id: "pred",
                seed: Some(&seed_tensor),
            },
            OutputSeed {
                id: "constant",
                seed: None,
            },
        ])
        .unwrap();
    assert_eq!(weighted.reverse_passes, 2);
    assert_eq!(weighted.tape_nodes, 14);
    let params: Vec<_> = vals(&p["w"]).into_iter().chain(vals(&p["b"])).collect();
    close(
        run.output("loss").unwrap().to_vec_f64().unwrap()[0],
        independent_loss(&params, &feed, None),
        1e-15,
    );
    for (result, s) in [(&single, None), (&weighted, Some(seed.as_slice()))] {
        let grad: Vec<_> = result.trainable["w"]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap()
            .into_iter()
            .chain(
                result.trainable["b"]
                    .as_ref()
                    .unwrap()
                    .to_vec_f64()
                    .unwrap(),
            )
            .collect();
        let mut max_error = 0_f64;
        for (i, &analytic) in grad.iter().enumerate() {
            let h = 1e-5;
            let mut plus = params.clone();
            let mut minus = params.clone();
            plus[i] += h;
            minus[i] -= h;
            let numeric =
                (independent_loss(&plus, &feed, s) - independent_loss(&minus, &feed, s)) / (2. * h);
            close(analytic, numeric, 2e-9);
            max_error = max_error.max((analytic - numeric).abs());
        }
        println!("F64 native graph independent scalar FD max abs {max_error:.3e}");
    }
}
#[test]
fn f32_and_mixed_dtype_seed_and_fd() {
    let g = main_graph("f32");
    let p = main_params(FloatType::F32);
    let feed = main_feed(FloatType::F32);
    let input = combine(&p, &feed);
    let plan = GraphGrad::compile(g.clone(), &ids(&["w", "b"]), Limits::default()).unwrap();
    let run = plan.forward(&input).unwrap();
    exact(
        &run.output_data().unwrap(),
        &execute(&g, &input, &aixr_graph::Limits::default())
            .unwrap()
            .outputs,
    );
    let grads = run.backward_scalar("loss").unwrap();
    assert_eq!(grads.trainable["w"].as_ref().unwrap().dtype(), DType::F32);
    let mut max_error = 0_f64;
    for id in ["w", "b"] {
        for (k, grad) in grads.trainable[id]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap()
            .into_iter()
            .enumerate()
        {
            let mut a = input.clone();
            let mut b = input.clone();
            let h = 1e-3;
            let prior = input[id].data[k].value();
            a.get_mut(id).unwrap().data[k] = Scalar::Number(prior + h);
            b.get_mut(id).unwrap().data[k] = Scalar::Number(prior - h);
            let out = |input: &TensorSet| {
                execute(&g, input, &aixr_graph::Limits::default())
                    .unwrap()
                    .outputs["loss"]
                    .data[0]
                    .value()
            };
            let fd = (out(&a) - out(&b)) / (2. * h);
            close(grad, fd, 2e-4);
            max_error = max_error.max((grad - fd).abs());
        }
    }
    println!("F32 graph executor central FD max abs {max_error:.3e}");
    let g = graph(
        json!([{"id":"x","shape":[2],"dtype":"f32"},{"id":"y","shape":[],"dtype":"f64"}]),
        json!([{"id":"z","op":"mul","inputs":["x","y"]},{"id":"s","op":"sum","inputs":["z"],"attrs":{"axes":[0]}}]),
        json!(["s"]),
    );
    let p = GraphGrad::compile(g.clone(), &ids(&["x", "y"]), Limits::default()).unwrap();
    let ext = [
        ("x".into(), data(FloatType::F32, &[2], &[2., 3.])),
        ("y".into(), data(FloatType::F64, &[], &[1.25])),
    ]
    .into();
    let run = p.forward(&ext).unwrap();
    exact(
        &run.output_data().unwrap(),
        &execute(&g, &ext, &aixr_graph::Limits::default())
            .unwrap()
            .outputs,
    );
    let g = run.backward_scalar("s").unwrap();
    let gx = g.trainable["x"].as_ref().unwrap();
    let gy = g.trainable["y"].as_ref().unwrap();
    assert_eq!(gx.dtype(), DType::F32);
    assert_eq!(gy.dtype(), DType::F64);
    vec_close(&gx.to_vec_f64().unwrap(), &[1.25, 1.25], 0.);
    vec_close(&gy.to_vec_f64().unwrap(), &[5.], 0.);
}
#[test]
fn native_layout_and_indexing_exact_vjp() {
    let g = graph(
        json!([{"id":"a","shape":[2,3],"dtype":"f64"},{"id":"u","shape":[2,2],"dtype":"f64"},{"id":"b","shape":[1,3],"dtype":"f64"}]),
        json!([
            {"id":"concat","op":"concat","inputs":["a","a"],"attrs":{"axis":1}},
            {"id":"stack","op":"stack","inputs":["a","a"],"attrs":{"axis":1}},
            {"id":"select","op":"index_select","inputs":["a"],"attrs":{"axis":1,"indices":[2,0,2]}},
            {"id":"gather","op":"gather","inputs":["a"],"attrs":{"axis":1,"indices":[1,0,2,1],"index_shape":[2,2]}},
            {"id":"scatter","op":"scatter_add","inputs":["a","u"],"attrs":{"axis":1,"indices":[1,1,0,2]}},
            {"id":"trans","op":"transpose","inputs":["a"],"attrs":{"axes":[0,1]}},
            {"id":"perm","op":"permute","inputs":["trans"],"attrs":{"axes":[1,0]}},
            {"id":"slice","op":"slice","inputs":["trans"],"attrs":{"axis":0,"start":0,"end":3,"step":2}},
            {"id":"dense","op":"contiguous","inputs":["slice"]},
            {"id":"flat","op":"reshape","inputs":["dense"],"attrs":{"shape":[4]}},
            {"id":"broadcast","op":"broadcast_to","inputs":["b"],"attrs":{"shape":[2,3]}},
            {"id":"cast","op":"cast","inputs":["a"],"attrs":{"dtype":"f32"}}
        ]),
        json!([
            "concat",
            "stack",
            "select",
            "gather",
            "scatter",
            "perm",
            "flat",
            "broadcast",
            "cast"
        ]),
    );
    let ext = [
        (
            "a".into(),
            data(FloatType::F64, &[2, 3], &[1., 2., 3., 4., 5., 6.]),
        ),
        (
            "u".into(),
            data(FloatType::F64, &[2, 2], &[10., 20., 30., 40.]),
        ),
        ("b".into(), data(FloatType::F64, &[1, 3], &[0.5, 0.2, 0.1])),
    ]
    .into();
    let plan = GraphGrad::compile(g.clone(), &ids(&["a", "u", "b"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    exact(
        &run.output_data().unwrap(),
        &execute(&g, &ext, &aixr_graph::Limits::default())
            .unwrap()
            .outputs,
    );
    let seeds: Vec<_> = g
        .outputs
        .iter()
        .map(|id| {
            let t = run.output(id).unwrap();
            Tensor::ones(t.shape(), t.dtype()).unwrap()
        })
        .collect();
    let seeds: Vec<_> = g
        .outputs
        .iter()
        .zip(&seeds)
        .map(|(id, seed)| OutputSeed {
            id,
            seed: Some(seed),
        })
        .collect();
    let grads = run.backward(&seeds).unwrap();
    // concat+stack=4, scatter base+perm+cast=3, select=[1,0,2] per row,
    // gather=[1,1,0],[0,1,1], flat=[1,0,1] per row.
    vec_close(
        &grads.trainable["a"].as_ref().unwrap().to_vec_f64().unwrap(),
        &[10., 8., 10., 9., 8., 11.],
        0.,
    );
    vec_close(
        &grads.trainable["u"].as_ref().unwrap().to_vec_f64().unwrap(),
        &[1., 1., 1., 1.],
        0.,
    );
    vec_close(
        &grads.trainable["b"].as_ref().unwrap().to_vec_f64().unwrap(),
        &[2., 2., 2.],
        0.,
    );
}
#[test]
fn primitive_arithmetic_reductions_and_activations_native_parity() {
    let mut nodes = Vec::new();
    let mut names = Vec::new();
    for op in ["add", "sub", "mul", "div"] {
        nodes.push(json!({"id":op,"op":op,"inputs":["x","y"]}));
        names.push(op);
    }
    for op in [
        "neg", "abs", "exp", "log", "sqrt", "relu", "sigmoid", "silu", "tanh",
    ] {
        nodes.push(json!({"id":op,"op":op,"inputs":["x"]}));
        names.push(op);
    }
    for op in ["sum", "mean", "max", "min", "logsumexp"] {
        nodes.push(json!({"id":op,"op":op,"inputs":["x"],"attrs":{"axes":[1],"keepdim":true}}));
        names.push(op);
    }
    for op in ["softmax", "log_softmax"] {
        nodes.push(json!({"id":op,"op":op,"inputs":["x"],"attrs":{"axis":1}}));
        names.push(op);
    }
    let g = graph(
        json!([{"id":"x","shape":[2,3],"dtype":"f64"},{"id":"y","shape":[3],"dtype":"f64"}]),
        json!(nodes),
        json!(names),
    );
    let ext = [
        (
            "x".into(),
            data(FloatType::F64, &[2, 3], &[0.2, 0.5, 1.2, 1.3, 0.4, 0.6]),
        ),
        ("y".into(), data(FloatType::F64, &[3], &[0.7, 1.1, 1.5])),
    ]
    .into();
    let plan = GraphGrad::compile(
        g.clone(),
        &ids(&["x", "y"]),
        Limits {
            max_reverse_passes: 32,
            ..Limits::default()
        },
    )
    .unwrap();
    let run = plan.forward(&ext).unwrap();
    exact(
        &run.output_data().unwrap(),
        &execute(&g, &ext, &aixr_graph::Limits::default())
            .unwrap()
            .outputs,
    );
    let seeds: Vec<_> = names
        .iter()
        .map(|id| {
            let t = run.output(id).unwrap();
            Tensor::ones(t.shape(), t.dtype()).unwrap()
        })
        .collect();
    let seeds: Vec<_> = names
        .iter()
        .zip(&seeds)
        .map(|(id, s)| OutputSeed { id, seed: Some(s) })
        .collect();
    let actual = run.backward(&seeds).unwrap();
    let objective = |ext: &TensorSet| {
        execute(&g, ext, &aixr_graph::Limits::default())
            .unwrap()
            .outputs
            .values()
            .flat_map(vals)
            .sum::<f64>()
    };
    let mut max_error = 0_f64;
    for id in ["x", "y"] {
        for (i, grad) in actual.trainable[id]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap()
            .into_iter()
            .enumerate()
        {
            let mut p = ext.clone();
            let mut m = ext.clone();
            let h = 1e-5;
            let v = ext[id].data[i].value();
            p.get_mut(id).unwrap().data[i] = Scalar::Number(v + h);
            m.get_mut(id).unwrap().data[i] = Scalar::Number(v - h);
            let fd = (objective(&p) - objective(&m)) / (2. * h);
            close(grad, fd, 1e-8);
            max_error = max_error.max((fd - grad).abs());
        }
    }
    println!(
        "20 primitive ops graph forward parity + independently perturbed objective FD max abs {max_error:.3e}"
    );
}
#[test]
fn admission_and_invalid_runtime_paths() {
    let g = main_graph("f64");
    for invalid_ids in [
        ids(&[]),
        ids(&["constant"]),
        ids(&["loss"]),
        ids(&["w", "w"]),
    ] {
        assert!(GraphGrad::compile(g.clone(), &invalid_ids, Limits::default()).is_err());
    }
    let mut unsupported = g.clone();
    unsupported.nodes.push(
        serde_json::from_value(json!({"id":"dead","op":"equal","inputs":["w","w"]})).unwrap(),
    );
    assert!(matches!(
        GraphGrad::compile(unsupported, &ids(&["w"]), Limits::default()),
        Err(Error::Unsupported { .. })
    ));
    let vector = graph(
        json!([{"id":"a","shape":[2],"dtype":"f64"},{"id":"b","shape":[2],"dtype":"f64"}]),
        json!([{"id":"out","op":"matmul","inputs":["a","b"]}]),
        json!(["out"]),
    );
    let vector_plan = GraphGrad::compile(vector, &ids(&["a"]), Limits::default()).unwrap();
    let vector_inputs = TensorSet::from([
        ("a".into(), data(FloatType::F64, &[2], &[2., 3.])),
        ("b".into(), data(FloatType::F64, &[2], &[5., 7.])),
    ]);
    let vector_run = vector_plan.forward(&vector_inputs).unwrap();
    assert_eq!(
        vector_run.output("out").unwrap().to_vec_f64().unwrap(),
        [31.]
    );
    assert_eq!(
        vector_run.backward_scalar("out").unwrap().trainable["a"]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        [5., 7.]
    );
    let ext = combine(&main_params(FloatType::F64), &main_feed(FloatType::F64));
    let plan = GraphGrad::compile(
        g,
        &ids(&["w"]),
        Limits {
            max_reverse_passes: 1,
            ..Limits::default()
        },
    )
    .unwrap();
    let run = plan.forward(&ext).unwrap();
    assert!(run.backward_scalar("pred").is_err());
    assert!(run.backward_scalar("mm").is_err());
    assert!(
        run.backward(&[
            OutputSeed {
                id: "loss",
                seed: None
            },
            OutputSeed {
                id: "constant",
                seed: None
            }
        ])
        .is_err()
    );
    let wrong = Tensor::ones(&[2, 2], DType::F32).unwrap();
    assert!(
        run.backward(&[OutputSeed {
            id: "pred",
            seed: Some(&wrong)
        }])
        .is_err()
    );
    let mut invalid = ext.clone();
    invalid.get_mut("w").unwrap().data[0] = Scalar::Number(f64::NAN);
    assert!(plan.forward(&invalid).is_err());
    let mut missing = ext.clone();
    missing.remove("x");
    assert!(plan.forward(&missing).is_err());
    let mut extra = ext;
    extra.insert("extra".into(), data(FloatType::F64, &[], &[1.]));
    assert!(plan.forward(&extra).is_err());
    assert_eq!(run.backward_scalar("constant").unwrap().reverse_passes, 0);
}
fn trainer(dtype: FloatType) -> Trainer {
    let name = match dtype {
        FloatType::F32 => "f32",
        FloatType::F64 => "f64",
    };
    Trainer::new(
        GraphGrad::compile(
            main_graph(name),
            &ids(&["w", "b", "unused"]),
            Limits::default(),
        )
        .unwrap(),
        main_params(dtype),
        SgdConfig {
            learning_rate: 0.03,
            weight_decay: 0.,
        },
    )
    .unwrap()
}
fn resign(bytes: &mut [u8]) {
    let n = bytes.len() - 8;
    let mut h = 0xcbf29ce484222325_u64;
    for &b in &bytes[..n] {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    bytes[n..].copy_from_slice(&h.to_le_bytes());
}
#[test]
fn native_optimizer_training_and_parameter_checkpoint() {
    for dtype in [FloatType::F32, FloatType::F64] {
        let feed = main_feed(dtype);
        let mut t = trainer(dtype);
        let initial = t
            .forward(&feed)
            .unwrap()
            .output("loss")
            .unwrap()
            .to_vec_f64()
            .unwrap()[0];
        let before = t.parameters().clone();
        let step = t.step(&feed, "loss").unwrap();
        for id in ["w", "b"] {
            let actual = vals(&t.parameters()[id]);
            let old = vals(&before[id]);
            let grad = step.gradients.trainable[id]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap();
            for ((&actual, old), grad) in actual.iter().zip(old).zip(grad) {
                let expected = match dtype {
                    FloatType::F64 => old - 0.03 * grad,
                    FloatType::F32 => f64::from(old as f32 - 0.03_f32 * grad as f32),
                };
                close(actual, expected, 1e-15);
            }
        }
        assert_eq!(vals(&t.parameters()["unused"]), vals(&before["unused"]));
        for _ in 1..25 {
            t.step(&feed, "loss").unwrap();
        }
        let bytes = t.to_bytes().unwrap();
        let mut resumed = Trainer::from_bytes(
            GraphGrad::compile(
                t.graph().graph().clone(),
                &ids(&["unused", "w", "b"]),
                Limits::default(),
            )
            .unwrap(),
            &bytes,
        )
        .unwrap();
        assert_eq!(bytes, resumed.to_bytes().unwrap());
        for _ in 25..100 {
            let a = t.step(&feed, "loss").unwrap();
            let b = resumed.step(&feed, "loss").unwrap();
            assert_eq!(a.loss.to_bits(), b.loss.to_bits());
            assert_eq!(t.to_bytes().unwrap(), resumed.to_bytes().unwrap());
        }
        let final_loss = t
            .forward(&feed)
            .unwrap()
            .output("loss")
            .unwrap()
            .to_vec_f64()
            .unwrap()[0];
        assert!(final_loss < initial * 0.02, "{initial} -> {final_loss}");
        println!(
            "{dtype:?} native graph 100 SGD steps loss {initial:.12e} -> {final_loss:.12e}; {}-byte checkpoint, 75 exact resumed steps",
            bytes.len()
        );
    }
}
#[test]
fn checkpoint_malformed_and_transaction_failure() {
    let mut t = trainer(FloatType::F64);
    let bytes = t.to_bytes().unwrap();
    let plan = || {
        GraphGrad::compile(
            main_graph("f64"),
            &ids(&["w", "b", "unused"]),
            Limits::default(),
        )
        .unwrap()
    };
    for n in [0, 7, 47, bytes.len() - 1] {
        assert!(Trainer::from_bytes(plan(), &bytes[..n]).is_err());
    }
    for (offset, v) in [(8, 0), (24, f64::NAN.to_bits()), (40, u64::MAX)] {
        let mut b = bytes.clone();
        b[offset..offset + 8].copy_from_slice(&v.to_le_bytes());
        resign(&mut b);
        assert!(Trainer::from_bytes(plan(), &b).is_err());
    }
    let other =
        GraphGrad::compile(main_graph("f64"), &ids(&["w", "b"]), Limits::default()).unwrap();
    assert!(Trainer::from_bytes(other, &bytes).is_err());
    let small = GraphGrad::compile(
        main_graph("f64"),
        &ids(&["w", "b", "unused"]),
        Limits {
            max_checkpoint_bytes: 32,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(Trainer::from_bytes(small, &bytes).is_err());
    assert!(t.step(&main_feed(FloatType::F32), "loss").is_err());
    assert_eq!(bytes, t.to_bytes().unwrap());
    assert!(t.step(&main_feed(FloatType::F64), "constant").is_err());
    assert_eq!(bytes, t.to_bytes().unwrap());
}
