use aixr_core::{DType, Tensor};
use aixr_graph::{
    Graph, execute,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{Error, GraphGrad, Limits, OutputSeed, SgdConfig, Trainer};
use serde_json::json;

fn ids(names: &[&str]) -> Vec<String> {
    names.iter().map(|&s| s.to_owned()).collect()
}
fn data(dtype: FloatType, shape: &[usize], v: &[f64]) -> TensorData {
    TensorData {
        dtype,
        shape: shape.to_vec(),
        data: v.iter().copied().map(Scalar::Number).collect(),
    }
}
fn vals(t: &TensorData) -> Vec<f64> {
    t.data.iter().map(|v| t.dtype.round(v.value())).collect()
}
fn seed(dtype: FloatType, shape: &[usize], v: &[f64]) -> Tensor {
    match dtype {
        FloatType::F32 => Tensor::from_f32(v.iter().map(|&x| x as f32).collect(), shape).unwrap(),
        FloatType::F64 => Tensor::from_f64(v.to_vec(), shape).unwrap(),
    }
}
fn graph(ad: FloatType, bd: FloatType, a: &[usize], b: &[usize]) -> Graph {
    serde_json::from_value(json!({
        "version":1,
        "inputs":[{"id":"a","shape":a,"dtype":ad},{"id":"b","shape":b,"dtype":bd}],
        "nodes":[{"id":"y","op":"matmul","inputs":["a","b"]}],
        "outputs":["y"]
    }))
    .unwrap()
}
fn close(a: &[f64], b: &[f64], tol: f64) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0_f64;
    for (&a, &b) in a.iter().zip(b) {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "{a:.16e} != {b:.16e}"
        );
        worst = worst.max((a - b).abs());
    }
    worst
}
fn independent(a: &[f64], b: &[f64]) -> Vec<f64> {
    // Specific fixture: [2,1,2,3] times [1,3,3,2], independent explicit
    // loop indices instead of the runtime's matmul layout or broadcast map.
    let mut out = Vec::with_capacity(24);
    for ab in 0..2 {
        for bb in 0..3 {
            for i in 0..2 {
                for j in 0..2 {
                    let mut y = 0.;
                    for p in 0..3 {
                        y += a[ab * 6 + i * 3 + p] * b[bb * 6 + p * 2 + j];
                    }
                    out.push(y);
                }
            }
        }
    }
    out
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn fd(feed: &TensorSet, name: &str, h: f64, f: impl Fn(&TensorSet) -> f64) -> Vec<f64> {
    let input = &feed[name];
    let mut trial = feed.clone();
    let mut out = Vec::new();
    for (i, x) in vals(input).into_iter().enumerate() {
        let lo = input.dtype.round(x - h);
        let hi = input.dtype.round(x + h);
        trial.get_mut(name).unwrap().data[i] = Scalar::Number(hi);
        let up = f(&trial);
        trial.get_mut(name).unwrap().data[i] = Scalar::Number(lo);
        let down = f(&trial);
        trial.get_mut(name).unwrap().data[i] = input.data[i];
        out.push((up - down) / (hi - lo));
    }
    out
}

#[test]
fn graph_broadcast_matmul_matches_actual_forward_and_independent_gradient_in_f32_f64_mixed() {
    let av: Vec<_> = (0..12).map(|i| (f64::from(i) - 5.) / 8.).collect();
    let bv: Vec<_> = (0..18).map(|i| (f64::from(i % 7) - 3.) / 4.).collect();
    let w: Vec<_> = (0..24).map(|i| (f64::from(i % 9) - 4.) / 8.).collect();
    let mut mathematical_error = 0_f64;
    let mut graph_fd_error = 0_f64;
    for (ad, bd) in [
        (FloatType::F32, FloatType::F32),
        (FloatType::F64, FloatType::F64),
        (FloatType::F64, FloatType::F32),
    ] {
        let od = FloatType::promote(ad, bd);
        let g = graph(ad, bd, &[2, 1, 2, 3], &[1, 3, 3, 2]);
        let feed = TensorSet::from([
            ("a".into(), data(ad, &[2, 1, 2, 3], &av)),
            ("b".into(), data(bd, &[1, 3, 3, 2], &bv)),
        ]);
        let p = GraphGrad::compile(g.clone(), &ids(&["a", "b"]), Limits::default()).unwrap();
        let f = p.forward(&feed).unwrap();
        let y = f.output("y").unwrap();
        assert_eq!(y.shape(), [2, 3, 2, 2]);
        assert_eq!(y.dtype(), od.core());
        let reference = execute(&g, &feed, &Limits::default().graph).unwrap();
        close(&y.to_vec_f64().unwrap(), &vals(&reference.outputs["y"]), 0.);
        close(&y.to_vec_f64().unwrap(), &independent(&av, &bv), 0.);
        let s = seed(od, &[2, 3, 2, 2], &w);
        let grads = f
            .backward(&[OutputSeed {
                id: "y",
                seed: Some(&s),
            }])
            .unwrap();
        for name in ["a", "b"] {
            let grad = grads.trainable[name].as_ref().unwrap();
            assert_eq!(grad.dtype(), feed[name].dtype.core());
            assert_eq!(grad.shape(), feed[name].shape);
            let grad = grad.to_vec_f64().unwrap();
            let expected = fd(&feed, name, 1e-5, |x| {
                dot(&independent(&vals(&x["a"]), &vals(&x["b"])), &w)
            });
            let actual_fd = fd(
                &feed,
                name,
                if od == FloatType::F32 { 1e-3 } else { 1e-5 },
                |x| {
                    dot(
                        &vals(&execute(&g, x, &Limits::default().graph).unwrap().outputs["y"]),
                        &w,
                    )
                },
            );
            mathematical_error = mathematical_error.max(close(&grad, &expected, 1e-8));
            graph_fd_error = graph_fd_error.max(close(
                &grad,
                &actual_fd,
                if od == FloatType::F32 { 1e-4 } else { 1e-8 },
            ));
        }
        assert_eq!(grads.tape_nodes, 3);
    }
    println!(
        "90 actual graph broadcast matmul partials, independent FD max abs {mathematical_error:.3e}; actual graph finite diff {graph_fd_error:.3e}"
    );
}

#[test]
fn graph_vector_promotion_scalar_and_empty_output_contract_cases() {
    struct Case<'a> {
        a: &'a [usize],
        b: &'a [usize],
        o: &'a [usize],
        y: &'a [f64],
        ga: &'a [f64],
        gb: &'a [f64],
    }
    let cases = [
        Case {
            a: &[2],
            b: &[2],
            o: &[],
            y: &[2.],
            ga: &[1., 1.],
            gb: &[1., 1.],
        },
        Case {
            a: &[2],
            b: &[2, 3],
            o: &[3],
            y: &[2.; 3],
            ga: &[3.; 2],
            gb: &[1.; 6],
        },
        Case {
            a: &[3, 2],
            b: &[2],
            o: &[3],
            y: &[2.; 3],
            ga: &[1.; 6],
            gb: &[3.; 2],
        },
        Case {
            a: &[2],
            b: &[3, 2, 1],
            o: &[3, 1],
            y: &[2.; 3],
            ga: &[3.; 2],
            gb: &[1.; 6],
        },
        Case {
            a: &[2, 3, 2],
            b: &[2],
            o: &[2, 3],
            y: &[2.; 6],
            ga: &[1.; 12],
            gb: &[6.; 2],
        },
        Case {
            a: &[0, 2, 3],
            b: &[1, 3, 4],
            o: &[0, 2, 4],
            y: &[],
            ga: &[],
            gb: &[0.; 12],
        },
        Case {
            a: &[2, 3],
            b: &[3, 0],
            o: &[2, 0],
            y: &[],
            ga: &[0.; 6],
            gb: &[],
        },
        Case {
            a: &[2, 1, 2, 0],
            b: &[1, 3, 0, 2],
            o: &[2, 3, 2, 2],
            y: &[0.; 24],
            ga: &[],
            gb: &[],
        },
        Case {
            a: &[0],
            b: &[0],
            o: &[],
            y: &[0.],
            ga: &[],
            gb: &[],
        },
    ];
    for (ad, bd) in [
        (FloatType::F32, FloatType::F32),
        (FloatType::F32, FloatType::F64),
    ] {
        for c in &cases {
            let od = FloatType::promote(ad, bd);
            let g = graph(ad, bd, c.a, c.b);
            let feed = TensorSet::from([
                ("a".into(), data(ad, c.a, &vec![1.; c.a.iter().product()])),
                ("b".into(), data(bd, c.b, &vec![1.; c.b.iter().product()])),
            ]);
            let p = GraphGrad::compile(g.clone(), &ids(&["a", "b"]), Limits::default()).unwrap();
            let f = p.forward(&feed).unwrap();
            let y = f.output("y").unwrap();
            assert_eq!(y.shape(), c.o);
            close(&y.to_vec_f64().unwrap(), c.y, 0.);
            let reference = execute(&g, &feed, &Limits::default().graph).unwrap();
            close(&vals(&reference.outputs["y"]), c.y, 0.);
            let s = Tensor::ones(c.o, od.core()).unwrap();
            let grads = f
                .backward(&[OutputSeed {
                    id: "y",
                    seed: Some(&s),
                }])
                .unwrap();
            for (name, shape, values, dtype) in [("a", c.a, c.ga, ad), ("b", c.b, c.gb, bd)] {
                let t = grads.trainable[name].as_ref().unwrap();
                assert_eq!(t.shape(), shape);
                assert_eq!(t.dtype(), dtype.core());
                close(&t.to_vec_f64().unwrap(), values, 0.);
            }
        }
    }
}

#[test]
fn reverse_expansion_budget_and_invalid_shape_admission() {
    let g = graph(
        FloatType::F64,
        FloatType::F64,
        &[32, 1, 1, 64],
        &[1, 32, 64, 1],
    );
    // Declared output has just 1,024 elements; each expanded reverse
    // matrix contains 65,536, before summing broadcast axes.
    let p = GraphGrad::compile(g.clone(), &ids(&["a", "b"]), Limits::default()).unwrap();
    let bound = p.expansion().logical_elements;
    assert!(bound >= 2 * 65_536);
    assert!(matches!(
        GraphGrad::compile(
            g.clone(),
            &ids(&["a", "b"]),
            Limits {
                max_advanced_elements: bound - 1,
                ..Limits::default()
            }
        ),
        Err(Error::Limit(_))
    ));
    assert!(
        GraphGrad::compile(
            g,
            &ids(&["a", "b"]),
            Limits {
                max_advanced_elements: bound,
                ..Limits::default()
            }
        )
        .is_ok()
    );
    let empty = graph(
        FloatType::F64,
        FloatType::F64,
        &[32, 1, 1, 64],
        &[1, 32, 64, 0],
    );
    // Empty output needs only shaped zeros, not expanded derivatives.
    let p = GraphGrad::compile(
        empty,
        &ids(&["a", "b"]),
        Limits {
            max_advanced_elements: 4096,
            ..Limits::default()
        },
    )
    .unwrap();
    assert_eq!(p.expansion().logical_elements, 4096);
    for (a, b) in [
        (&[][..], &[2][..]),
        (&[3, 2, 4][..], &[2, 4, 3][..]),
        (&[2, 5][..], &[4][..]),
    ] {
        assert!(
            GraphGrad::compile(
                graph(FloatType::F64, FloatType::F64, a, b),
                &ids(&["a"]),
                Limits::default()
            )
            .is_err()
        );
    }
    let g = graph(FloatType::F64, FloatType::F64, &[2, 1, 2, 3], &[1, 3, 3, 2]);
    let p = GraphGrad::compile(g.clone(), &ids(&["a"]), Limits::default()).unwrap();
    let per = p.validation().estimated_scalar_work
        + (p.validation().total_logical_elements as u64)
        + (p.expansion().logical_elements as u64);
    let p = GraphGrad::compile(
        g,
        &ids(&["a"]),
        Limits {
            max_training_work: 3 * per,
            ..Limits::default()
        },
    )
    .unwrap();
    let feed = TensorSet::from([
        ("a".into(), data(FloatType::F64, &[2, 1, 2, 3], &[1.; 12])),
        ("b".into(), data(FloatType::F64, &[1, 3, 3, 2], &[1.; 18])),
    ]);
    let f = p.forward(&feed).unwrap();
    let s = Tensor::ones(&[2, 3, 2, 2], DType::F64).unwrap();
    assert!(matches!(
        f.backward(&[OutputSeed {
            id: "y",
            seed: Some(&s)
        }]),
        Err(Error::Limit(_))
    ));
}

#[test]
fn native_batched_vector_regression_training_and_checkpoint() {
    let g:Graph=serde_json::from_value(json!({
        "version":1,
        "inputs":[{"id":"x","shape":[2,3,2],"dtype":"f64"},{"id":"w","shape":[2],"dtype":"f64"},{"id":"target","shape":[2,3],"dtype":"f64"}],
        "nodes":[
            {"id":"y","op":"matmul","inputs":["x","w"]},
            {"id":"err","op":"sub","inputs":["y","target"]},
            {"id":"sq","op":"mul","inputs":["err","err"]},
            {"id":"loss","op":"mean","inputs":["sq"],"attrs":{"axes":[0,1]}}
        ],
        "outputs":["y","loss"]
    })).unwrap();
    let x: [f64; 12] = [1., 0., 0., 1., 2., -1., -1., 2., 3., 1., -1., -2.];
    let w = [1.25, -0.7];
    let target: Vec<_> = x
        .as_chunks::<2>()
        .0
        .iter()
        .map(|r| r[0] * w[0] + r[1] * w[1])
        .collect();
    let params = TensorSet::from([("w".into(), data(FloatType::F64, &[2], &[0., 0.]))]);
    let feed = TensorSet::from([
        ("x".into(), data(FloatType::F64, &[2, 3, 2], &x)),
        ("target".into(), data(FloatType::F64, &[2, 3], &target)),
    ]);
    let plan = || GraphGrad::compile(g.clone(), &ids(&["w"]), Limits::default()).unwrap();
    let mut t = Trainer::new(
        plan(),
        params,
        SgdConfig {
            learning_rate: 0.09,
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
    let first = loss(&t);
    for _ in 0..60 {
        t.step(&feed, "loss").unwrap();
    }
    let mut resumed = Trainer::from_bytes(plan(), &t.to_bytes().unwrap()).unwrap();
    for _ in 60..170 {
        t.step(&feed, "loss").unwrap();
        resumed.step(&feed, "loss").unwrap();
        assert_eq!(t.to_bytes().unwrap(), resumed.to_bytes().unwrap());
    }
    let last = loss(&t);
    assert!(last < 1e-20, "final {last}");
    let y = t
        .forward(&feed)
        .unwrap()
        .output("y")
        .unwrap()
        .to_vec_f64()
        .unwrap();
    close(&y, &target, 1e-10);
    println!(
        "170 actual batched-vector SGD steps MSE {first:.9e} -> {last:.9e}; 110 exact resume steps"
    );
}
