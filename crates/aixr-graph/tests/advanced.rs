use aixr_graph::{
    execute, io::parse_graph, oracle::verify, schema::TensorSet, validate, Graph, Limits,
};
use serde_json::{json, Value};

fn graph(inputs: Value, nodes: Value, outputs: Value) -> Graph {
    parse_graph(
        &serde_json::to_vec(&json!({"version":1,"inputs":inputs,"nodes":nodes,"outputs":outputs}))
            .unwrap(),
        &Limits::default(),
    )
    .unwrap()
}
fn run(g: &Graph) -> TensorSet {
    let limits = Limits::default();
    let external = TensorSet::new();
    let result = execute(g, &external, &limits).unwrap();
    let proof = verify(g, &external, &limits, None).unwrap();
    assert!(
        proof.passed,
        "{}",
        serde_json::to_string_pretty(&proof).unwrap()
    );
    result.outputs
}
fn data(out: &TensorSet, name: &str) -> Vec<f64> {
    out[name].data.iter().map(|v| v.value()).collect()
}
fn close(actual: &[f64], expected: &[f64], epsilon: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            if b.is_nan() {
                a.is_nan()
            } else if b.is_infinite() {
                a == b
            } else {
                (a - b).abs() <= epsilon
            },
            "{a} != {b}"
        );
    }
}
#[test]
fn native_extended_primitives_independent_oracle() {
    let g = graph(
        json!([
            {"id":"a","shape":[4],"dtype":"f64","data":[-2,0,3,"nan"]},
            {"id":"b","shape":[],"dtype":"f32","data":[1]}
        ]),
        json!([
            {"id":"hi","op":"maximum","inputs":["a","b"]},
            {"id":"lo","op":"minimum","inputs":["a","b"]},
            {"id":"eq","op":"equal","inputs":["a","b"]},
            {"id":"gt","op":"greater","inputs":["a","b"]},
            {"id":"cl","op":"clamp","inputs":["a"],"attrs":{"lo":-1,"hi":2}},
            {"id":"si","op":"silu","inputs":["a"]}
        ]),
        json!(["hi", "lo", "eq", "gt", "cl", "si"]),
    );
    let out = run(&g);
    close(&data(&out, "hi"), &[1., 1., 3., f64::NAN], 0.);
    close(&data(&out, "lo"), &[-2., 0., 1., f64::NAN], 0.);
    close(&data(&out, "eq"), &[0., 0., 0., 0.], 0.);
    close(&data(&out, "gt"), &[0., 0., 1., 0.], 0.);
    close(&data(&out, "cl"), &[-1., 0., 2., f64::NAN], 0.);
    close(
        &data(&out, "si"),
        &[
            -2. / (1. + 2f64.exp()),
            0.,
            3. / (1. + (-3f64).exp()),
            f64::NAN,
        ],
        1e-12,
    );
}
#[test]
fn concat_stack_gather_scatter_and_index_select() {
    let g = graph(
        json!([
            {"id":"a","shape":[2,3],"dtype":"f32","data":[1,2,3,4,5,6]},
            {"id":"b","shape":[2,3],"dtype":"f64","data":[7,8,9,10,11,12]},
            {"id":"u","shape":[2,2],"dtype":"f32","data":[10,20,30,40]}
        ]),
        json!([
            {"id":"concat","op":"concat","inputs":["a","b"],"attrs":{"axis":1}},
            {"id":"stack","op":"stack","inputs":["a","b"],"attrs":{"axis":1}},
            {"id":"select","op":"index_select","inputs":["a"],"attrs":{"axis":1,"indices":[2,0,2]}},
            {"id":"gather","op":"gather","inputs":["a"],"attrs":{"axis":1,"indices":[1,0,2,1],"index_shape":[2,2]}},
            {"id":"scatter","op":"scatter_add","inputs":["a","u"],"attrs":{"axis":1,"indices":[1,1,0,2]}}
        ]),
        json!(["concat", "stack", "select", "gather", "scatter"]),
    );
    let out = run(&g);
    assert_eq!(out["concat"].shape, [2, 6]);
    assert_eq!(out["stack"].shape, [2, 2, 3]);
    close(
        &data(&out, "concat"),
        &[1., 2., 3., 7., 8., 9., 4., 5., 6., 10., 11., 12.],
        0.,
    );
    close(&data(&out, "stack"), &data(&out, "concat"), 0.);
    close(&data(&out, "select"), &[3., 1., 3., 6., 4., 6.], 0.);
    close(&data(&out, "gather"), &[2., 1., 6., 5.], 0.);
    close(&data(&out, "scatter"), &[1., 32., 3., 34., 5., 46.], 0.);
}
#[test]
fn batched_convolution_with_optional_bias_and_pooling() {
    let g = graph(
        json!([
            {"id":"a","shape":[1,1,3,3],"dtype":"f32","data":[1,2,3,4,5,6,7,8,9]},
            {"id":"w","shape":[1,1,2,2],"dtype":"f64","data":[1,0,0,-1]},
            {"id":"b","shape":[1],"dtype":"f32","data":[1]}
        ]),
        json!([
            {"id":"conv","op":"conv2d","inputs":["a","w","b"]},
            {"id":"max","op":"max_pool2d","inputs":["a"],"attrs":{"kernel":[2,2],"stride":[1,1]}},
            {"id":"avg","op":"avg_pool2d","inputs":["a"],"attrs":{"kernel":[2,2],"stride":[1,1]}}
        ]),
        json!(["conv", "max", "avg"]),
    );
    let out = run(&g);
    assert_eq!(out["conv"].shape, [1, 1, 2, 2]);
    close(&data(&out, "conv"), &[-3., -3., -3., -3.], 0.);
    close(&data(&out, "max"), &[5., 6., 8., 9.], 0.);
    close(&data(&out, "avg"), &[3., 4., 6., 7.], 0.);
}
#[test]
fn grouped_convolution_and_asymmetric_padding() {
    let g = graph(
        json!([
            {"id":"a","shape":[1,2,2,2],"dtype":"f64","data":[1,2,3,4,5,6,7,8]},
            {"id":"w","shape":[2,1,1,1],"dtype":"f64","data":[2,-1]},
            {"id":"b","shape":[2],"dtype":"f64","data":[0.5,1]}
        ]),
        json!([
            {"id":"g","op":"conv2d","inputs":["a","w","b"],"attrs":{"groups":2}},
            {"id":"pad","op":"conv2d","inputs":["a","w"],"attrs":{"groups":2,"stride":[2,1],"padding":[[1,0],[0,1]]}}
        ]),
        json!(["g", "pad"]),
    );
    let out = run(&g);
    close(
        &data(&out, "g"),
        &[2.5, 4.5, 6.5, 8.5, -4., -5., -6., -7.],
        0.,
    );
    assert_eq!(out["pad"].shape, [1, 2, 2, 3]);
    close(
        &data(&out, "pad"),
        &[0., 0., 0., 6., 8., 0., 0., 0., 0., -7., -8., 0.],
        0.,
    );
}
#[test]
fn pooling_completely_padded_windows() {
    let g = graph(
        json!([{"id":"a","shape":[1,1,1,1],"dtype":"f64","data":[5]}]),
        json!([
            {"id":"max","op":"max_pool2d","inputs":["a"],"attrs":{"kernel":[1,1],"stride":[1,1],"padding":[[2,0],[0,0]]}},
            {"id":"avg","op":"avg_pool2d","inputs":["a"],"attrs":{"kernel":[1,1],"stride":[1,1],"padding":[[2,0],[0,0]]}},
            {"id":"pad","op":"avg_pool2d","inputs":["a"],"attrs":{"kernel":[1,1],"stride":[1,1],"padding":[[2,0],[0,0]],"count_include_pad":true}}
        ]),
        json!(["max", "avg", "pad"]),
    );
    let out = run(&g);
    close(
        &data(&out, "max"),
        &[f64::NEG_INFINITY, f64::NEG_INFINITY, 5.],
        0.,
    );
    close(&data(&out, "avg"), &[f64::NAN, f64::NAN, 5.], 0.);
    close(&data(&out, "pad"), &[0., 0., 5.], 0.);
}
#[test]
fn normalization_affine_and_rms() {
    let g = graph(
        json!([
            {"id":"a","shape":[2,2],"dtype":"f64","data":[1,3,2,2]},
            {"id":"scale","shape":[2],"dtype":"f64","data":[2,3]},
            {"id":"bias","shape":[2],"dtype":"f64","data":[-1,1]}
        ]),
        json!([
            {"id":"n","op":"layer_norm","inputs":["a","scale","bias"],"attrs":{"trailing_axes":1,"epsilon":1.0}},
            {"id":"r","op":"rms_norm","inputs":["a","scale"],"attrs":{"trailing_axes":1,"epsilon":1.0}}
        ]),
        json!(["n", "r"]),
    );
    let out = run(&g);
    let root = 2f64.sqrt();
    close(
        &data(&out, "n"),
        &[-1. - 2. / root, 1. + 3. / root, -1., 1.],
        1e-12,
    );
    close(
        &data(&out, "r"),
        &[
            2. / 6f64.sqrt(),
            9. / 6f64.sqrt(),
            4. / 5f64.sqrt(),
            6. / 5f64.sqrt(),
        ],
        1e-12,
    );
}
#[test]
fn stable_logsumexp_and_log_softmax() {
    let g = graph(
        json!([{"id":"a","shape":[2,2],"dtype":"f64","data":[1000,1001,"-inf","-inf"]}]),
        json!([
            {"id":"lse","op":"logsumexp","inputs":["a"],"attrs":{"axes":[1]}},
            {"id":"log","op":"log_softmax","inputs":["a"],"attrs":{"axis":1}},
            {"id":"identity","op":"logsumexp","inputs":["a"],"attrs":{"axes":[]}}
        ]),
        json!(["lse", "log", "identity"]),
    );
    let out = run(&g);
    let c = (1. + (-1f64).exp()).ln();
    close(&data(&out, "lse"), &[1001. + c, f64::NEG_INFINITY], 1e-12);
    close(
        &data(&out, "log"),
        &[-1. - c, -c, f64::NAN, f64::NAN],
        1e-12,
    );
    close(
        &data(&out, "identity"),
        &[1000., 1001., f64::NEG_INFINITY, f64::NEG_INFINITY],
        0.,
    );
}
#[test]
fn attention_mask_causal_broadcast_and_weighted() {
    let g = graph(
        json!([
            {"id":"q","shape":[1,2,2],"dtype":"f64","data":[0,0,0,0]},
            {"id":"k","shape":[2,2],"dtype":"f64","data":[0,0,0,0]},
            {"id":"v","shape":[2,2],"dtype":"f64","data":[2,4,6,8]},
            {"id":"q2","shape":[1,2],"dtype":"f64","data":[1,0]},
            {"id":"k2","shape":[2,2],"dtype":"f64","data":[0,0,1,0]}
        ]),
        json!([
            {"id":"causal","op":"attention","inputs":["q","k","v"],"attrs":{"causal":true}},
            {"id":"masked","op":"attention","inputs":["q","k","v"],"attrs":{"mask":{"shape":[2,2],"values":[false,false,true,true]}}},
            {"id":"weighted","op":"attention","inputs":["q2","k2","v"],"attrs":{"scale":1.0}}
        ]),
        json!(["causal", "masked", "weighted"]),
    );
    let out = run(&g);
    assert_eq!(out["causal"].shape, [1, 2, 2]);
    close(&data(&out, "causal"), &[2., 4., 4., 6.], 1e-12);
    close(&data(&out, "masked"), &[0., 0., 4., 6.], 1e-12);
    let e = 1f64.exp();
    close(
        &data(&out, "weighted"),
        &[(2. + 6. * e) / (1. + e), (4. + 8. * e) / (1. + e)],
        1e-12,
    );
}
#[test]
fn attention_nonfinite_masked_keys_do_not_contaminate() {
    let g = graph(
        json!([
            {"id":"q","shape":[1,1],"dtype":"f64","data":[1]},
            {"id":"k","shape":[3,1],"dtype":"f64","data":["+inf","+inf","nan"]},
            {"id":"v","shape":[3,1],"dtype":"f64","data":[2,6,"nan"]}
        ]),
        json!([
            {"id":"a","op":"attention","inputs":["q","k","v"],"attrs":{"mask":{"shape":[3],"values":[true,true,false]}}},
            {"id":"all","op":"attention","inputs":["q","k","v"],"attrs":{"mask":{"shape":[3],"values":[false,false,false]}}}
        ]),
        json!(["a", "all"]),
    );
    let out = run(&g);
    close(&data(&out, "a"), &[4.], 0.);
    close(&data(&out, "all"), &[0.], 0.);
}
#[test]
fn advanced_invalid_shapes_arity_and_attrs_rejected() {
    let inputs = json!([
        {"id":"q","shape":[1,2,2],"dtype":"f32","data":[1,2,3,4]},
        {"id":"k","shape":[2,2],"dtype":"f32","data":[1,2,3,4]},
        {"id":"v","shape":[2,1],"dtype":"f32","data":[1,2]}
    ]);
    let cases = [
        json!({"id":"o","op":"concat","inputs":[],"attrs":{"axis":0}}),
        json!({"id":"o","op":"concat","inputs":["q","k"],"attrs":{"axis":0}}),
        json!({"id":"o","op":"stack","inputs":["k","v"],"attrs":{"axis":0}}),
        json!({"id":"o","op":"gather","inputs":["k"],"attrs":{"axis":1,"indices":[0,3],"index_shape":[2,1]}}),
        json!({"id":"o","op":"index_select","inputs":["k"],"attrs":{"axis":1,"indices":[2]}}),
        json!({"id":"o","op":"scatter_add","inputs":["k","v"],"attrs":{"axis":1,"indices":[0]}}),
        json!({"id":"o","op":"layer_norm","inputs":["k","v"],"attrs":{"trailing_axes":1,"epsilon":1.0}}),
        json!({"id":"o","op":"rms_norm","inputs":["k"],"attrs":{"trailing_axes":1,"epsilon":-1.0}}),
        json!({"id":"o","op":"rms_norm","inputs":["k","k","v"],"attrs":{"trailing_axes":1,"epsilon":1.0}}),
        json!({"id":"o","op":"conv2d","inputs":["k","v"]}),
        json!({"id":"o","op":"max_pool2d","inputs":["q"],"attrs":{"kernel":[2,2]}}),
        json!({"id":"o","op":"attention","inputs":["q","k","v"],"attrs":{"scale":-1.0}}),
        json!({"id":"o","op":"attention","inputs":["q","k","v"],"attrs":{"mask":{"shape":[2],"values":[true]}}}),
        json!({"id":"o","op":"attention","inputs":["q","k"],"attrs":{"causal":true}}),
        json!({"id":"o","op":"clamp","inputs":["k"],"attrs":{"lo":3,"hi":-2}}),
    ];
    for case in cases {
        let g = graph(inputs.clone(), json!([case]), json!(["o"]));
        assert!(validate(&g, &Limits::default()).is_err(), "{case}");
    }
}
#[test]
fn advanced_cost_admission_and_empty_index_validation() {
    let g = graph(
        json!([
            {"id":"a","shape":[1,1,3,3],"dtype":"f32","data":[1,2,3,4,5,6,7,8,9]},
            {"id":"w","shape":[1,1,2,2],"dtype":"f32","data":[1,0,0,-1]}
        ]),
        json!([{"id":"o","op":"conv2d","inputs":["a","w"]}]),
        json!(["o"]),
    );
    assert!(validate(
        &g,
        &Limits {
            max_scalar_work: 3,
            ..Limits::default()
        }
    )
    .is_err());
    let invalid = graph(
        json!([{"id":"a","shape":[0,2],"dtype":"f32","data":[]}]),
        json!([{"id":"o","op":"index_select","inputs":["a"],"attrs":{"axis":1,"indices":[2]}}]),
        json!(["o"]),
    );
    assert!(validate(&invalid, &Limits::default()).is_err());
}
#[test]
fn deterministic_small_convolution_grid() {
    // Several independent spatial configurations, with held parameters and
    // nonuniform signed fixtures. Production and coordinate oracle must agree.
    for h in 1..=4 {
        for w in 1..=4 {
            for stride in 1..=2 {
                for dilation in 1..=2 {
                    let values: Vec<_> =
                        (0..h * w).map(|i| (i as i64 * 3 % 11 - 5) as f64).collect();
                    let g = graph(
                        json!([
                            {"id":"a","shape":[1,1,h,w],"dtype":"f64","data":values},
                            {"id":"k","shape":[1,1,2,2],"dtype":"f64","data":[1,-2,3,-4]}
                        ]),
                        json!([{"id":"o","op":"conv2d","inputs":["a","k"],"attrs":{"stride":[stride,stride],"dilation":[dilation,1],"padding":[[1,0],[0,1]]}}]),
                        json!(["o"]),
                    );
                    let _ = run(&g);
                }
            }
        }
    }
}
