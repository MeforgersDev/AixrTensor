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
    xs.iter().map(|x| x.to_string()).collect()
}
fn data(dtype: FloatType, shape: &[usize], v: &[f64]) -> TensorData {
    TensorData {
        dtype,
        shape: shape.to_vec(),
        data: v.iter().copied().map(Scalar::Number).collect(),
    }
}
fn vals(t: &TensorData) -> Vec<f64> {
    t.data.iter().map(|x| x.value()).collect()
}
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t * (1. + b.abs()), "{a} != {b} tol {t}");
}
fn eq(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        close(a, b, tol);
    }
}
fn parity(g: &Graph, ext: &TensorSet, run: &aixr_graph_grad::Forward<'_>, tol: f64) -> f64 {
    let reference = execute(g, ext, &aixr_graph::Limits::default()).unwrap();
    assert!(!reference.fallback_used);
    let actual = run.output_data().unwrap();
    let mut max = 0_f64;
    for (id, a) in actual {
        let b = &reference.outputs[&id];
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.dtype, b.dtype);
        let a = vals(&a);
        let b = vals(b);
        eq(&a, &b, tol);
        for (&a, b) in a.iter().zip(b) {
            max = max.max((a - b).abs());
        }
    }
    max
}
fn fd(
    ext: &TensorSet,
    grad: &aixr_graph_grad::GradientReport,
    objective: impl Fn(&TensorSet) -> f64,
    eps: f64,
    tol: f64,
) -> f64 {
    let mut max = 0_f64;
    for (id, g) in &grad.trainable {
        let g = g
            .as_ref()
            .expect("connected trainable")
            .to_vec_f64()
            .unwrap();
        for (i, &a) in g.iter().enumerate() {
            let mut p = ext.clone();
            let mut m = ext.clone();
            let old = ext[id].data[i].value();
            p.get_mut(id).unwrap().data[i] = Scalar::Number(old + eps);
            m.get_mut(id).unwrap().data[i] = Scalar::Number(old - eps);
            let b = (objective(&p) - objective(&m)) / (2. * eps);
            close(a, b, tol);
            max = max.max((a - b).abs());
        }
    }
    max
}
fn conv_graph(dtype: &str, bias: bool) -> Graph {
    let mut inputs = vec![
        json!({"id":"x","shape":[1,4,3,4],"dtype":dtype}),
        json!({"id":"w","shape":[4,2,2,2],"dtype":dtype}),
    ];
    let mut args = vec!["x", "w"];
    if bias {
        inputs.push(json!({"id":"b","shape":[4],"dtype":dtype}));
        args.push("b");
    }
    graph(
        json!(inputs),
        json!([{"id":"c","op":"conv2d","inputs":args,"attrs":{"stride":[1,2],"dilation":[2,1],"padding":[[1,0],[1,1]],"groups":2}}]),
        json!(["c"]),
    )
}
fn conv_values(dtype: FloatType, bias: bool) -> TensorSet {
    let mut ext = TensorSet::from([
        (
            "x".into(),
            data(
                dtype,
                &[1, 4, 3, 4],
                &(0..48)
                    .map(|i| ((i * 13 % 23) as f64 - 11.) / 7.)
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "w".into(),
            data(
                dtype,
                &[4, 2, 2, 2],
                &(0..32)
                    .map(|i| ((i * 7 % 17) as f64 - 8.) / 9.)
                    .collect::<Vec<_>>(),
            ),
        ),
    ]);
    if bias {
        ext.insert("b".into(), data(dtype, &[4], &[0.1, -0.2, 0.3, -0.4]));
    }
    ext
}
/// Independent grouped, dilation-2, asymmetric-pad scalar cross-correlation.
fn reference_conv(ext: &TensorSet) -> Vec<f64> {
    let x = vals(&ext["x"]);
    let w = vals(&ext["w"]);
    let b = ext.get("b").map_or(vec![0.; 4], vals);
    let mut out = Vec::new();
    for (oc, &bias) in b.iter().enumerate() {
        let group = oc / 2;
        for oy in 0..2 {
            for ox in 0..3 {
                let mut s = 0.;
                for ic in 0..2 {
                    for ky in 0..2 {
                        for kx in 0..2 {
                            let iy = oy as isize + 2 * ky as isize - 1;
                            let ix = 2 * ox as isize + kx as isize - 1;
                            if (0..3).contains(&iy) && (0..4).contains(&ix) {
                                let src = ((group * 2 + ic) * 3 + iy as usize) * 4 + ix as usize;
                                let wt = ((oc * 2 + ic) * 2 + ky) * 2 + kx;
                                s += x[src] * w[wt];
                            }
                        }
                    }
                }
                out.push(s + bias);
            }
        }
    }
    out
}
#[test]
fn grouped_dilated_conv_parity_and_all_fd() {
    let g = conv_graph("f64", true);
    let ext = conv_values(FloatType::F64, true);
    let plan = GraphGrad::compile(g.clone(), &ids(&["x", "w", "b"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    let out = run.output("c").unwrap();
    assert_eq!(out.shape(), &[1, 4, 2, 3]);
    assert!(out.is_contiguous());
    eq(&out.to_vec_f64().unwrap(), &reference_conv(&ext), 1e-14);
    let p = parity(&g, &ext, &run, 1e-14);
    let seed: Vec<_> = (0..24).map(|i| ((i * 3 % 11) as f64 - 5.) / 8.).collect();
    let seed_t = Tensor::from_f64(seed.clone(), out.shape()).unwrap();
    let grads = run
        .backward(&[OutputSeed {
            id: "c",
            seed: Some(&seed_t),
        }])
        .unwrap();
    let e = fd(
        &ext,
        &grads,
        |ext| {
            reference_conv(ext)
                .iter()
                .zip(&seed)
                .map(|(a, b)| a * b)
                .sum()
        },
        1e-5,
        1e-9,
    );
    assert!(grads.tape_nodes > g.nodes.len() + g.inputs.len());
    assert!(grads.tape_nodes <= plan.expansion().tape_nodes);
    println!(
        "Grouped/dilated conv parity max {p:.3e}; 84 native element central FD max {e:.3e}; expansion {:?} actual nodes {}",
        plan.expansion(),
        grads.tape_nodes
    );
}
#[test]
fn f32_and_mixed_conv_without_bias_contiguous() {
    let g = conv_graph("f32", false);
    let ext = conv_values(FloatType::F32, false);
    let plan = GraphGrad::compile(g.clone(), &ids(&["x", "w"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    let p = parity(&g, &ext, &run, 2e-6);
    let out = run.output("c").unwrap();
    assert!(out.is_contiguous());
    assert_eq!(out.dtype(), DType::F32);
    let seed = Tensor::ones(out.shape(), DType::F32).unwrap();
    let grads = run
        .backward(&[OutputSeed {
            id: "c",
            seed: Some(&seed),
        }])
        .unwrap();
    for g in grads.trainable.values() {
        assert_eq!(g.as_ref().unwrap().dtype(), DType::F32);
    }
    println!("F32 grouped conv native output parity max {p:.3e}");
    let g = graph(
        json!([{"id":"x","shape":[1,1,2,2],"dtype":"f32"},{"id":"w","shape":[2,1,1,1],"dtype":"f64"}]),
        json!([{"id":"c","op":"conv2d","inputs":["x","w"]}]),
        json!(["c"]),
    );
    let ext = TensorSet::from([
        (
            "x".into(),
            data(FloatType::F32, &[1, 1, 2, 2], &[1., 2., 3., 4.]),
        ),
        (
            "w".into(),
            data(FloatType::F64, &[2, 1, 1, 1], &[0.5, -0.25]),
        ),
    ]);
    let plan = GraphGrad::compile(g.clone(), &ids(&["x", "w"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    parity(&g, &ext, &run, 0.);
    let out = run.output("c").unwrap();
    assert!(out.is_contiguous());
    let seed = Tensor::ones(out.shape(), DType::F64).unwrap();
    let grads = run
        .backward(&[OutputSeed {
            id: "c",
            seed: Some(&seed),
        }])
        .unwrap();
    let gx = grads.trainable["x"].as_ref().unwrap();
    let gw = grads.trainable["w"].as_ref().unwrap();
    assert_eq!(gx.dtype(), DType::F32);
    assert_eq!(gw.dtype(), DType::F64);
    eq(&gx.to_vec_f64().unwrap(), &[0.25; 4], 0.);
    eq(&gw.to_vec_f64().unwrap(), &[10., 10.], 0.);
}
fn pool_graph(dtype: &str) -> Graph {
    let attrs = json!({"kernel":[2,2],"stride":[1,2],"dilation":[2,1],"padding":[[1,0],[1,1]]});
    let mut inc = attrs.clone();
    inc["count_include_pad"] = json!(true);
    graph(
        json!([{"id":"x","shape":[1,1,3,4],"dtype":dtype}]),
        json!([
            {"id":"max","op":"max_pool2d","inputs":["x"],"attrs":attrs},
            {"id":"avg","op":"avg_pool2d","inputs":["x"],"attrs":attrs},
            {"id":"inc","op":"avg_pool2d","inputs":["x"],"attrs":inc}
        ]),
        json!(["max", "avg", "inc"]),
    )
}
fn reference_pool(x: &[f64]) -> [Vec<f64>; 3] {
    let mut out: [Vec<f64>; 3] = Default::default();
    for y in 0..2 {
        for x0 in 0..3 {
            let mut v = Vec::new();
            for ky in 0..2 {
                for kx in 0..2 {
                    let iy = y as isize + 2 * ky as isize - 1;
                    let ix = 2 * x0 as isize + kx as isize - 1;
                    if (0..3).contains(&iy) && (0..4).contains(&ix) {
                        v.push(x[iy as usize * 4 + ix as usize]);
                    }
                }
            }
            let sum: f64 = v.iter().sum();
            out[0].push(v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            out[1].push(sum / v.len() as f64);
            out[2].push(sum / 4.);
        }
    }
    out
}
#[test]
fn pool_padding_dilation_all_gradients_and_max_ties() {
    let g = pool_graph("f64");
    let ext = TensorSet::from([(
        "x".into(),
        data(
            FloatType::F64,
            &[1, 1, 3, 4],
            &[0.1, -2., 3., 4.5, 2., -3.5, 0.5, 9., 5., -1., 7., 8.],
        ),
    )]);
    let plan = GraphGrad::compile(g.clone(), &ids(&["x"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    let p = parity(&g, &ext, &run, 1e-14);
    let ref_out = reference_pool(&vals(&ext["x"]));
    for (id, y) in ["max", "avg", "inc"].iter().zip(ref_out) {
        eq(&run.output(id).unwrap().to_vec_f64().unwrap(), &y, 1e-14);
    }
    let seeds: Vec<_> = (0..3)
        .map(|j| {
            Tensor::from_f64(
                (0..6).map(|i| ((i * 7 + j) % 9) as f64 / 4. - 1.).collect(),
                &[1, 1, 2, 3],
            )
            .unwrap()
        })
        .collect();
    let req: Vec<_> = ["max", "avg", "inc"]
        .iter()
        .zip(&seeds)
        .map(|(id, seed)| OutputSeed {
            id,
            seed: Some(seed),
        })
        .collect();
    let grads = run.backward(&req).unwrap();
    let e = fd(
        &ext,
        &grads,
        |ext| {
            reference_pool(&vals(&ext["x"]))
                .iter()
                .zip(&seeds)
                .map(|(a, b)| {
                    a.iter()
                        .zip(b.to_vec_f64().unwrap())
                        .map(|(x, y)| x * y)
                        .sum::<f64>()
                })
                .sum()
        },
        1e-5,
        1e-9,
    );
    println!("Max/avg pool parity max {p:.3e}; independent scalar FD max {e:.3e}");
    // Max tie subgradient explicitly equal shares, not first-winner.
    let g = graph(
        json!([{"id":"x","shape":[1,1,1,2],"dtype":"f64"}]),
        json!([{"id":"m","op":"max_pool2d","inputs":["x"],"attrs":{"kernel":[1,2],"stride":[1,1]}}]),
        json!(["m"]),
    );
    let ext = TensorSet::from([("x".into(), data(FloatType::F64, &[1, 1, 1, 2], &[3., 3.]))]);
    let plan = GraphGrad::compile(g, &ids(&["x"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    let seed = Tensor::ones(&[1, 1, 1, 1], DType::F64).unwrap();
    let g = run
        .backward(&[OutputSeed {
            id: "m",
            seed: Some(&seed),
        }])
        .unwrap();
    eq(
        &g.trainable["x"].as_ref().unwrap().to_vec_f64().unwrap(),
        &[0.5, 0.5],
        0.,
    );
}
fn attention_graph(mask: Vec<bool>, causal: bool) -> Graph {
    graph(
        json!([{"id":"q","shape":[2,1,2,3],"dtype":"f64"},{"id":"k","shape":[1,3,3,3],"dtype":"f64"},{"id":"v","shape":[3,3,2],"dtype":"f64"}]),
        json!([{"id":"a","op":"attention","inputs":["q","k","v"],"attrs":{"mask":{"shape":[1,3,2,3],"values":mask},"causal":causal,"scale":0.6}}]),
        json!(["a"]),
    )
}
fn mask() -> Vec<bool> {
    vec![
        true, true, false, false, false, false, false, true, true, true, true, false, true, true,
        true, false, true, true,
    ]
}
fn attention_values() -> TensorSet {
    [
        (
            "q".into(),
            data(
                FloatType::F64,
                &[2, 1, 2, 3],
                &(0..12)
                    .map(|i| ((i * 7 % 17) as f64 - 8.) / 8.)
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "k".into(),
            data(
                FloatType::F64,
                &[1, 3, 3, 3],
                &(0..27)
                    .map(|i| ((i * 11 % 19) as f64 - 9.) / 8.)
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "v".into(),
            data(
                FloatType::F64,
                &[3, 3, 2],
                &(0..18)
                    .map(|i| ((i * 13 % 23) as f64 - 11.) / 8.)
                    .collect::<Vec<_>>(),
            ),
        ),
    ]
    .into()
}
fn reference_attention(ext: &TensorSet, mask: &[bool], causal: bool) -> Vec<f64> {
    let q = vals(&ext["q"]);
    let k = vals(&ext["k"]);
    let v = vals(&ext["v"]);
    let mut output = Vec::new();
    for batch in 0..2 {
        for head in 0..3 {
            for qi in 0..2 {
                let valid: Vec<_> = (0..3)
                    .filter(|&j| (!causal || j <= qi) && mask[(head * 2 + qi) * 3 + j])
                    .collect();
                if valid.is_empty() {
                    output.extend([0., 0.]);
                    continue;
                }
                let scores: Vec<_> = valid
                    .iter()
                    .map(|&j| {
                        0.6 * (0..3)
                            .map(|d| q[(batch * 2 + qi) * 3 + d] * k[(head * 3 + j) * 3 + d])
                            .sum::<f64>()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for d in 0..2 {
                    output.push(
                        valid
                            .iter()
                            .zip(&weights)
                            .map(|(&j, w)| w / total * v[(head * 3 + j) * 2 + d])
                            .sum(),
                    );
                }
            }
        }
    }
    output
}
#[test]
fn broadcast_batched_attention_mask_and_independent_fd() {
    let m = mask();
    let ext = attention_values();
    for causal in [false, true] {
        let g = attention_graph(m.clone(), causal);
        let plan =
            GraphGrad::compile(g.clone(), &ids(&["q", "k", "v"]), Limits::default()).unwrap();
        let run = plan.forward(&ext).unwrap();
        let out = run.output("a").unwrap();
        assert_eq!(out.shape(), &[2, 3, 2, 2]);
        let p = parity(&g, &ext, &run, 1e-13);
        eq(
            &out.to_vec_f64().unwrap(),
            &reference_attention(&ext, &m, causal),
            1e-13,
        );
        let weights: Vec<_> = (0..24).map(|i| ((i * 7 % 19) as f64 - 9.) / 11.).collect();
        let seed = Tensor::from_f64(weights.clone(), out.shape()).unwrap();
        let gradients = run
            .backward(&[OutputSeed {
                id: "a",
                seed: Some(&seed),
            }])
            .unwrap();
        let e = fd(
            &ext,
            &gradients,
            |ext| {
                reference_attention(ext, &m, causal)
                    .iter()
                    .zip(&weights)
                    .map(|(a, b)| a * b)
                    .sum()
            },
            1e-5,
            2e-9,
        );
        assert!(gradients.tape_nodes <= plan.expansion().tape_nodes);
        println!(
            "Broadcast masked attention causal={causal}, graph parity {p:.3e}, 57 scalar central FD max {e:.3e}, actual tape nodes {}",
            gradients.tape_nodes
        );
    }
}
#[test]
fn attention_mixed_precision_and_all_masked_zero() {
    let mut g = attention_graph(vec![false; 18], true);
    g.inputs[0].dtype = FloatType::F32;
    g.inputs[2].dtype = FloatType::F32;
    let mut ext = attention_values();
    ext.get_mut("q").unwrap().dtype = FloatType::F32;
    ext.get_mut("v").unwrap().dtype = FloatType::F32;
    let plan = GraphGrad::compile(g.clone(), &ids(&["q", "k", "v"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    parity(&g, &ext, &run, 0.);
    let out = run.output("a").unwrap();
    eq(&out.to_vec_f64().unwrap(), &[0.; 24], 0.);
    let seed = Tensor::ones(out.shape(), DType::F64).unwrap();
    let grads = run
        .backward(&[OutputSeed {
            id: "a",
            seed: Some(&seed),
        }])
        .unwrap();
    for id in ["q", "k", "v"] {
        let g = grads.trainable[id].as_ref().unwrap();
        assert_eq!(g.dtype(), ext[id].dtype.core());
        assert!(g.to_vec_f64().unwrap().iter().all(|&x| x == 0.));
    }
}
#[test]
fn invalid_semantics_and_aggregate_expansion_limits() {
    let g = conv_graph("f64", true);
    for l in [
        Limits {
            max_advanced_elements: 1,
            ..Limits::default()
        },
        Limits {
            max_spatial_groups: 1,
            ..Limits::default()
        },
        Limits {
            max_expanded_tape_nodes: 4,
            ..Limits::default()
        },
    ] {
        assert!(matches!(
            GraphGrad::compile(g.clone(), &ids(&["w"]), l),
            Err(Error::Limit(_))
        ));
    }
    let plan = GraphGrad::compile(g.clone(), &ids(&["w"]), Limits::default()).unwrap();
    let budget = plan.expansion().logical_elements;
    let mut two = g.clone();
    let mut conv = two.nodes[0].clone();
    conv.id = "second".into();
    two.nodes.push(conv);
    two.outputs.push("second".into());
    assert!(matches!(
        GraphGrad::compile(
            two,
            &ids(&["w"]),
            Limits {
                max_advanced_elements: budget,
                ..Limits::default()
            }
        ),
        Err(Error::Limit(_))
    ));
    let g = attention_graph(mask(), true);
    assert!(matches!(
        GraphGrad::compile(
            g.clone(),
            &ids(&["q"]),
            Limits {
                max_attention_batches: 5,
                ..Limits::default()
            }
        ),
        Err(Error::Limit(_))
    ));
    let mut malformed = g.clone();
    malformed.nodes[0].attrs.mask.as_mut().unwrap().values.pop();
    assert!(GraphGrad::compile(malformed, &ids(&["q"]), Limits::default()).is_err());
    let mut zero = g;
    zero.nodes[0].attrs.scale = Some(0.);
    assert!(matches!(
        GraphGrad::compile(zero, &ids(&["q"]), Limits::default()),
        Err(Error::Unsupported { .. })
    ));
    for op in ["max_pool2d", "avg_pool2d"] {
        let g = graph(
            json!([{"id":"x","shape":[1,1,1,1],"dtype":"f64"}]),
            json!([{"id":"pool","op":op,"inputs":["x"],"attrs":{"kernel":[1,1],"stride":[1,1],"padding":[[2,0],[0,0]]}}]),
            json!(["pool"]),
        );
        assert!(matches!(
            GraphGrad::compile(g, &ids(&["x"]), Limits::default()),
            Err(Error::Unsupported { .. })
        ));
    }
    let g = graph(
        json!([{"id":"x","shape":[1,1,1,1],"dtype":"f64"}]),
        json!([{"id":"pool","op":"avg_pool2d","inputs":["x"],"attrs":{"kernel":[1,1],"stride":[1,1],"padding":[[2,0],[0,0]],"count_include_pad":true}}]),
        json!(["pool"]),
    );
    let ext = TensorSet::from([("x".into(), data(FloatType::F64, &[1, 1, 1, 1], &[7.]))]);
    let plan = GraphGrad::compile(g.clone(), &ids(&["x"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    parity(&g, &ext, &run, 0.);
    eq(
        &run.output("pool").unwrap().to_vec_f64().unwrap(),
        &[0., 0., 7.],
        0.,
    );
}

#[test]
fn conv_graph_training_and_exact_resume() {
    let g = graph(
        json!([
            {"id":"x","shape":[2,1,3,3],"dtype":"f64"},
            {"id":"w","shape":[1,1,2,2],"dtype":"f64"},
            {"id":"b","shape":[1],"dtype":"f64"},
            {"id":"target","shape":[2,1,2,2],"dtype":"f64"}
        ]),
        json!([
            {"id":"pred","op":"conv2d","inputs":["x","w","b"]},
            {"id":"error","op":"sub","inputs":["pred","target"]},
            {"id":"sq","op":"mul","inputs":["error","error"]},
            {"id":"loss","op":"mean","inputs":["sq"],"attrs":{"axes":[0,1,2,3]}}
        ]),
        json!(["loss", "pred"]),
    );
    let mut x = vec![0.; 18];
    x[4] = 2.;
    let desired = [0.5, -0.25, 0.75, 1.];
    let mut target = Vec::new();
    for n in 0..2 {
        for r in 0..2 {
            for c in 0..2 {
                let base = n * 9 + r * 3 + c;
                target.push(
                    x[base] * desired[0]
                        + x[base + 1] * desired[1]
                        + x[base + 3] * desired[2]
                        + x[base + 4] * desired[3]
                        + 0.2,
                );
            }
        }
    }
    let parameters = TensorSet::from([
        ("w".into(), data(FloatType::F64, &[1, 1, 2, 2], &[0.; 4])),
        ("b".into(), data(FloatType::F64, &[1], &[0.])),
    ]);
    let feed = TensorSet::from([
        ("x".into(), data(FloatType::F64, &[2, 1, 3, 3], &x)),
        (
            "target".into(),
            data(FloatType::F64, &[2, 1, 2, 2], &target),
        ),
    ]);
    let plan = || GraphGrad::compile(g.clone(), &ids(&["w", "b"]), Limits::default()).unwrap();
    let mut trainer = Trainer::new(
        plan(),
        parameters,
        SgdConfig {
            learning_rate: 0.08,
            weight_decay: 0.,
        },
    )
    .unwrap();
    let loss = |trainer: &Trainer| {
        trainer
            .forward(&feed)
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
    let bytes = trainer.to_bytes().unwrap();
    let mut resumed = Trainer::from_bytes(plan(), &bytes).unwrap();
    for _ in 100..500 {
        let a = trainer.step(&feed, "loss").unwrap();
        let b = resumed.step(&feed, "loss").unwrap();
        assert_eq!(a.loss.to_bits(), b.loss.to_bits());
    }
    assert_eq!(trainer.to_bytes().unwrap(), resumed.to_bytes().unwrap());
    let final_loss = loss(&trainer);
    assert!(final_loss < initial * 1e-6, "{initial} to {final_loss}");
    let learned = vals(&trainer.parameters()["w"]);
    let bias = vals(&trainer.parameters()["b"]);
    eq(&learned, &desired, 1e-3);
    eq(&bias, &[0.2], 1e-3);
    println!(
        "Native Conv2d graph SGD 500 steps MSE {initial:.12e} -> {final_loss:.12e}; learned {learned:?}, bias {bias:?}; {}-byte checkpoint, 400 exact resumed steps",
        bytes.len()
    );
}

#[test]
fn rank2_f32_attention_analytic_and_f32_pool_parity() {
    let g = graph(
        json!([{"id":"q","shape":[1,2],"dtype":"f32"},{"id":"k","shape":[2,2],"dtype":"f32"},{"id":"v","shape":[2,1],"dtype":"f32"}]),
        json!([{"id":"a","op":"attention","inputs":["q","k","v"]}]),
        json!(["a"]),
    );
    let ext = TensorSet::from([
        ("q".into(), data(FloatType::F32, &[1, 2], &[0., 0.])),
        ("k".into(), data(FloatType::F32, &[2, 2], &[1., 0., 0., 1.])),
        ("v".into(), data(FloatType::F32, &[2, 1], &[2., 4.])),
    ]);
    let plan = GraphGrad::compile(g.clone(), &ids(&["q", "k", "v"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    parity(&g, &ext, &run, 0.);
    let out = run.output("a").unwrap();
    eq(&out.to_vec_f64().unwrap(), &[3.], 0.);
    let seed = Tensor::ones(out.shape(), DType::F32).unwrap();
    let grads = run
        .backward(&[OutputSeed {
            id: "a",
            seed: Some(&seed),
        }])
        .unwrap();
    let expected = 0.5 / 2_f64.sqrt();
    eq(
        &grads.trainable["q"].as_ref().unwrap().to_vec_f64().unwrap(),
        &[-expected, expected],
        1e-7,
    );
    eq(
        &grads.trainable["k"].as_ref().unwrap().to_vec_f64().unwrap(),
        &[0.; 4],
        0.,
    );
    eq(
        &grads.trainable["v"].as_ref().unwrap().to_vec_f64().unwrap(),
        &[0.5; 2],
        0.,
    );
    let g = pool_graph("f32");
    let ext = TensorSet::from([(
        "x".into(),
        data(
            FloatType::F32,
            &[1, 1, 3, 4],
            &[0.125, -2., 3., 4.5, 2., -3.5, 0.5, 9., 5., -1., 7., 8.],
        ),
    )]);
    let plan = GraphGrad::compile(g.clone(), &ids(&["x"]), Limits::default()).unwrap();
    let run = plan.forward(&ext).unwrap();
    parity(&g, &ext, &run, 1e-6);
}
