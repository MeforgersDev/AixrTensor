use aixr_pipeline_runtime::vmap::{lower, lower_jvp, VmapSpec};
#[cfg(feature = "vulkan")]
use aixr_pipeline_runtime::{
    owned_layout::{LayoutLimits, OwnedTensor},
    typed_provider::{Feeds, Policy, ProviderLimits, Session},
};
use aixr_typed_graph as tg;
use std::collections::BTreeMap;
fn node(id: &str, inputs: &[&str], op: tg::Op) -> tg::Node {
    tg::Node {
        id: id.into(),
        inputs: inputs.iter().map(|s| (*s).into()).collect(),
        op,
    }
}
fn input(id: &str, shape: &[usize], dtype: tg::DType) -> tg::Input {
    tg::Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype,
        constant: None,
    }
}
fn i32lit(shape: &[usize], v: &[i32]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: tg::DType::I32,
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn i64lit(shape: &[usize], v: &[i64]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: tg::DType::I64,
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn f64lit(shape: &[usize], v: &[f64]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: tg::DType::F64,
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn vals(v: &tg::BinaryLiteral) -> Vec<i32> {
    v.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| i32::from_le_bytes(*x))
        .collect()
}
fn doubles(v: &tg::BinaryLiteral) -> Vec<f64> {
    v.bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_le_bytes(*x))
        .collect()
}
#[cfg(feature = "vulkan")]
fn feeds(x: tg::BinaryTensorSet) -> Feeds {
    x.into_iter()
        .map(|(id, v)| {
            (
                id,
                OwnedTensor::host_binary(v, &LayoutLimits::default()).unwrap(),
            )
        })
        .collect()
}
fn graph() -> tg::Graph {
    let overflow = tg::Overflow::Checked;
    tg::Graph {
        version: 1,
        inputs: vec![
            input("x", &[3], tg::DType::I32),
            input("w", &[3, 2], tg::DType::I32),
            input("b", &[2], tg::DType::I32),
            input("ids", &[2], tg::DType::I64),
            tg::Input {
                id: "two".into(),
                shape: vec![],
                dtype: tg::DType::I32,
                constant: Some(tg::Data::I32(vec![2])),
            },
        ],
        nodes: vec![
            node(
                "reduce",
                &["pick"],
                tg::Op::IntegerReduce {
                    axis: None,
                    op: tg::IntegerReduce::Sum,
                    overflow,
                },
            ),
            node("pick", &["sum", "ids"], tg::Op::IndexSelect { axis: 0 }),
            node(
                "sum",
                &["product", "b"],
                tg::Op::IntegerBinary {
                    op: tg::IntegerBinary::Add,
                    overflow,
                },
            ),
            node(
                "product",
                &["dot", "two"],
                tg::Op::IntegerBinary {
                    op: tg::IntegerBinary::Mul,
                    overflow,
                },
            ),
            node("dot", &["x", "w"], tg::Op::IntegerMatmul { overflow }),
        ],
        outputs: vec!["reduce".into(), "pick".into(), "dot".into()],
    }
}
fn spec(batch: usize) -> VmapSpec {
    VmapSpec {
        batch,
        input_axes: BTreeMap::from([
            ("x".into(), Some(-1)),
            ("w".into(), None),
            ("b".into(), Some(0)),
            ("ids".into(), None),
        ]),
        output_axes: BTreeMap::from([("reduce".into(), 0), ("pick".into(), -1), ("dot".into(), 0)]),
    }
}
fn raw_batch(batch: usize) -> tg::BinaryTensorSet {
    let mut x = vec![];
    for feature in 0..3 {
        for lane in 0..batch {
            x.push(feature * 2 + lane as i32 - 2);
        }
    }
    let b = (0..2 * batch).map(|i| i as i32 - 1).collect::<Vec<_>>();
    BTreeMap::from([
        ("x".into(), i32lit(&[3, batch], &x)),
        ("w".into(), i32lit(&[3, 2], &[1, 2, -1, 3, 2, -2])),
        ("b".into(), i32lit(&[batch, 2], &b)),
        ("ids".into(), i64lit(&[2], &[1, 0])),
    ])
}
fn scalar_input(batch: usize, lane: usize) -> tg::BinaryTensorSet {
    let values = raw_batch(batch);
    let x = vals(&values["x"]);
    let b = vals(&values["b"]);
    BTreeMap::from([
        (
            "x".into(),
            i32lit(&[3], &[x[lane], x[batch + lane], x[2 * batch + lane]]),
        ),
        ("w".into(), values["w"].clone()),
        ("b".into(), i32lit(&[2], &b[2 * lane..2 * lane + 2])),
        ("ids".into(), values["ids"].clone()),
    ])
}
fn oracle(
    batch: usize,
    source: &tg::Graph,
    plan: &aixr_pipeline_runtime::vmap::VmapPlan,
) -> tg::BinaryTensorSet {
    let mut reduction = vec![];
    let mut pick = vec![0; 2 * batch];
    let mut dot = vec![];
    for lane in 0..batch {
        let input = scalar_input(batch, lane);
        let x = vals(&input["x"]);
        let b = vals(&input["b"]);
        let a = x[0] - x[1] + 2 * x[2];
        let z = 2 * x[0] + 3 * x[1] - 2 * x[2];
        let p = 2 * z + b[1];
        let q = 2 * a + b[0];
        // Independent arithmetic and actual original native graph loop.
        let original = tg::execute_binary(source, &input, &tg::Limits::default()).unwrap();
        assert_eq!(vals(&original["pick"]), [p, q]);
        assert_eq!(vals(&original["dot"]), [a, z]);
        assert_eq!(vals(&original["reduce"]), [p + q]);
        reduction.push(p + q);
        pick[lane] = p;
        pick[batch + lane] = q;
        dot.extend([a, z]);
    }
    BTreeMap::from([
        (plan.outputs["reduce"].clone(), i32lit(&[batch], &reduction)),
        (plan.outputs["pick"].clone(), i32lit(&[2, batch], &pick)),
        (plan.outputs["dot"].clone(), i32lit(&[batch, 2], &dot)),
    ])
}
#[test]
fn native_vectorized_graph_matches_independent_lane_oracle_and_nested() {
    let source = graph();
    let l = tg::Limits::default();
    let mut count = 0;
    for batch in [0, 1, 2, 7, 13] {
        let plan = lower(&source, &spec(batch), &l).unwrap();
        let output = tg::execute_binary(&plan.graph, &raw_batch(batch), &l).unwrap();
        let expected = oracle(batch, &source, &plan);
        assert_eq!(output, expected);
        count += output.values().map(|v| v.bytes.len() / 4).sum::<usize>();
        assert!(plan.transformed_nodes < 40);
    }
    let plan = lower(&source, &spec(4), &l).unwrap();
    let outer = VmapSpec {
        batch: 3,
        input_axes: plan
            .graph
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .map(|i| (i.id.clone(), Some(0)))
            .collect(),
        output_axes: plan
            .graph
            .outputs
            .iter()
            .map(|id| (id.clone(), 0))
            .collect(),
    };
    let nested = lower(&plan.graph, &outer, &l).unwrap();
    let once = raw_batch(4);
    let nested_feeds = once
        .iter()
        .map(|(id, v)| {
            let mut v = v.clone();
            v.shape.insert(0, 3);
            v.bytes = v.bytes.repeat(3);
            (id.clone(), v)
        })
        .collect();
    let actual = tg::execute_binary(&nested.graph, &nested_feeds, &l).unwrap();
    let results = tg::execute_binary(&plan.graph, &once, &l).unwrap();
    for (id, v) in results {
        let got = &actual[&nested.outputs[&id]];
        assert_eq!(got.bytes, v.bytes.repeat(3));
        count += got.bytes.len() / got.dtype.bytes();
    }
    let mut invalid_dynamic = raw_batch(4);
    invalid_dynamic.insert("ids".into(), i64lit(&[2], &[-1, 0]));
    assert!(tg::execute_binary(&plan.graph, &invalid_dynamic, &l).is_err());
    let mut source_invalid = scalar_input(4, 0);
    source_invalid.insert("ids".into(), i64lit(&[2], &[-1, 0]));
    assert!(tg::execute_binary(&source, &source_invalid, &l).is_err());
    let mut invalid = spec(4);
    invalid.input_axes.insert("x".into(), Some(2));
    assert!(lower(&source, &invalid, &l).is_err());
    assert!(lower(
        &source,
        &spec(4),
        &tg::Limits {
            max_nodes: source.nodes.len(),
            ..l
        }
    )
    .is_err());
    eprintln!(
        "vmap actual native CPU independent exact outputs: {count} (including empty and nested)"
    );
}
#[test]
fn native_vmap_jvp_independent_directional_finite_difference() {
    let dtype = tg::DType::F64;
    let source = tg::Graph {
        version: 1,
        inputs: vec![
            input("x", &[2, 3], dtype),
            input("w", &[3, 2], dtype),
            input("b", &[2], dtype),
        ],
        nodes: vec![
            node("y", &["x", "w"], tg::Op::FloatMatmul),
            node(
                "z",
                &["y", "b"],
                tg::Op::FloatBinary {
                    op: tg::Binary::Add,
                },
            ),
            node(
                "square",
                &["z", "z"],
                tg::Op::FloatBinary {
                    op: tg::Binary::Mul,
                },
            ),
            node(
                "loss",
                &["square"],
                tg::Op::FloatReduce {
                    op: tg::FloatReduce::Sum,
                    axis: Some(1),
                },
            ),
        ],
        outputs: vec!["loss".into()],
    };
    let batch = 5;
    let spec = VmapSpec {
        batch,
        input_axes: BTreeMap::from([
            ("x".into(), Some(1)),
            ("w".into(), None),
            ("b".into(), Some(-1)),
        ]),
        output_axes: BTreeMap::from([("loss".into(), -1)]),
    };
    let limits = tg::Limits::default();
    let p = lower_jvp(&source, &spec, &limits).unwrap();
    let xt = (0..2 * batch * 3)
        .map(|i| i as f64 / 16.0 - 1.0)
        .collect::<Vec<_>>();
    let wt = vec![0.5, -0.25, 0.125, 1.0, -0.5, 0.75];
    let bt = (0..2 * batch).map(|i| i as f64 / 32.0).collect::<Vec<_>>();
    let dx = vec![0.25; xt.len()];
    let dw = vec![0.125; wt.len()];
    let db = vec![-0.25; bt.len()];
    let input = BTreeMap::from([
        ("x".into(), f64lit(&[2, batch, 3], &xt)),
        ("w".into(), f64lit(&[3, 2], &wt)),
        ("b".into(), f64lit(&[2, batch], &bt)),
        (p.tangent_inputs["x"].clone(), f64lit(&[2, batch, 3], &dx)),
        (p.tangent_inputs["w"].clone(), f64lit(&[3, 2], &dw)),
        (p.tangent_inputs["b"].clone(), f64lit(&[2, batch], &db)),
    ]);
    let out = tg::execute_binary(&p.vmapped.graph, &input, &limits).unwrap();
    let loss = doubles(&out[&p.vmapped.outputs["loss"]]);
    let derivative = doubles(&out[&p.tangent_outputs["loss"]]);
    let mut max: f64 = 0.0;
    for row in 0..2 {
        for lane in 0..batch {
            let mut exact = 0.0;
            let mut primal = 0.0;
            for col in 0..2 {
                let mut y = bt[col * batch + lane];
                let mut t = db[col * batch + lane];
                for k in 0..3 {
                    let i = row * batch * 3 + lane * 3 + k;
                    y += xt[i] * wt[k * 2 + col];
                    t += dx[i] * wt[k * 2 + col] + xt[i] * dw[k * 2 + col];
                }
                primal += y * y;
                exact += 2.0 * y * t;
            }
            assert_eq!(loss[row * batch + lane], primal);
            assert_eq!(derivative[row * batch + lane], exact);
            // Independent central directional finite difference of the scalar
            // formula, not a derivative of the transformed implementation.
            let eval = |eps: f64| -> f64 {
                (0..2)
                    .map(|col| {
                        let y = bt[col * batch + lane]
                            + eps * db[col * batch + lane]
                            + (0..3)
                                .map(|k| {
                                    let i = row * batch * 3 + lane * 3 + k;
                                    (xt[i] + eps * dx[i])
                                        * (wt[k * 2 + col] + eps * dw[k * 2 + col])
                                })
                                .sum::<f64>();
                        y * y
                    })
                    .sum()
            };
            let eps = 1e-5;
            let fd = (eval(eps) - eval(-eps)) / (2.0 * eps);
            max = max.max((fd - exact).abs());
        }
    }
    assert!(max < 1e-8);
    eprintln!("vmap JVP 10 independent exact primal and directional values, max FD {max:e}");
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan adapter"]
fn actual_vmap_native_dispatch_memory_and_exact_loop() {
    let source = graph();
    let l = ProviderLimits::default();
    let batch = 8;
    let plan = lower(&source, &spec(batch), &l.graph).unwrap();
    let open =
        || aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    let gpu = open();
    let loop_gpu = open();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let session = Session::with_vulkan(l.clone(), gpu.clone());
    let f = feeds(raw_batch(batch));
    let compiled = session
        .compile(&plan.graph, Policy::StrictVulkan, &f)
        .unwrap();
    let result = session
        .execute(&compiled, &f, &tg::CancellationToken::new())
        .unwrap();
    assert_eq!(result.outputs, oracle(batch, &source, &plan));
    let ls = Session::with_vulkan(l, loop_gpu.clone());
    for lane in 0..batch {
        let f = feeds(scalar_input(batch, lane));
        let p = ls.compile(&source, Policy::StrictVulkan, &f).unwrap();
        let got = ls.execute(&p, &f, &tg::CancellationToken::new()).unwrap();
        let want = tg::execute_binary(&source, &scalar_input(batch, lane), &tg::Limits::default())
            .unwrap();
        assert_eq!(got.outputs, want);
    }
    let a = gpu.stats();
    let b = loop_gpu.stats();
    let ma = gpu.memory_usage();
    let mb = loop_gpu.memory_usage();
    assert!(
        a.dispatches < b.dispatches,
        "native vmap must dispatch fewer kernels in this fixture"
    );
    assert_eq!(ma.total.live_bytes, 0);
    assert_eq!(mb.total.live_bytes, 0);
    eprintln!("actual Vulkan {:?}: vmap/loop dispatch {}/{}, device peak live bytes {}/{}, upload bytes {}/{}",gpu.info().kind,a.dispatches,b.dispatches,ma.total.peak_live_bytes,mb.total.peak_live_bytes,a.tensor_upload_bytes,b.tensor_upload_bytes);
}

#[test]
fn vmap_checked_scatter_select_boolean_quantization_shared_params() {
    let dtype = tg::DType::I32;
    let source = tg::Graph {
        version: 1,
        inputs: vec![
            input("data", &[2, 3], dtype),
            input("ids", &[2, 2], tg::DType::I64),
            input("updates", &[2, 2], dtype),
            input("flag", &[2, 1], tg::DType::Bool),
        ],
        nodes: vec![
            node(
                "scatter",
                &["data", "ids", "updates"],
                tg::Op::IntegerScatterAdd {
                    axis: 1,
                    overflow: tg::Overflow::Checked,
                },
            ),
            node("choice", &["flag", "scatter", "data"], tg::Op::Select),
            node(
                "gate",
                &["flag"],
                tg::Op::BoolReduceAxes {
                    op: tg::BoolReduce::All,
                    axes: vec![0, 1],
                    keepdim: false,
                },
            ),
        ],
        outputs: vec!["choice".into(), "gate".into()],
    };
    let batch = 3;
    let l = tg::Limits::default();
    let p = lower(
        &source,
        &VmapSpec {
            batch,
            input_axes: BTreeMap::from([
                ("data".into(), None),
                ("ids".into(), Some(0)),
                ("updates".into(), Some(-1)),
                ("flag".into(), Some(1)),
            ]),
            output_axes: BTreeMap::from([("choice".into(), 1), ("gate".into(), 0)]),
        },
        &l,
    )
    .unwrap();
    let base = [0, 1, 2, 3, 4, 5];
    let mut ids = vec![];
    let mut updates = vec![];
    for lane in 0..batch {
        ids.extend([lane as i64, 0, 2, lane as i64]);
    }
    for elem in 0..4 {
        for lane in 0..batch {
            updates.push(elem + lane as i32 + 1);
        }
    }
    let flag = vec![0, 1, 1, 1, 1, 0];
    let boollit = |shape: Vec<usize>, bytes: Vec<u8>| tg::BinaryLiteral {
        shape,
        dtype: tg::DType::Bool,
        bytes,
    };
    let feed = BTreeMap::from([
        ("data".into(), i32lit(&[2, 3], &base)),
        ("ids".into(), i64lit(&[batch, 2, 2], &ids)),
        ("updates".into(), i32lit(&[2, 2, batch], &updates)),
        ("flag".into(), boollit(vec![2, batch, 1], flag.clone())),
    ]);
    let native = tg::execute_binary(&p.graph, &feed, &l).unwrap();
    let mut wanted = vec![0; 2 * batch * 3];
    let mut gate = vec![];
    for lane in 0..batch {
        let mut independent = base;
        let update = (0..4)
            .map(|i| updates[i * batch + lane])
            .collect::<Vec<_>>();
        for row in 0..2 {
            for j in 0..2 {
                independent[row * 3 + ids[lane * 4 + row * 2 + j] as usize] += update[row * 2 + j];
            }
            let selected = if flag[row * batch + lane] != 0 {
                &independent
            } else {
                &base
            };
            wanted[(row * batch + lane) * 3..(row * batch + lane + 1) * 3]
                .copy_from_slice(&selected[row * 3..row * 3 + 3]);
        }
        gate.push(flag[lane] & flag[batch + lane]);
    }
    assert_eq!(
        native[&p.outputs["choice"]],
        i32lit(&[2, batch, 3], &wanted)
    );
    assert_eq!(native[&p.outputs["gate"]].bytes, gate);
    let quant = tg::Graph {
        version: 1,
        inputs: vec![
            input("q", &[2], tg::DType::F64),
            input("scale", &[2], tg::DType::F64),
            input("zero", &[2], tg::DType::U8),
        ],
        nodes: vec![
            node(
                "code",
                &["q", "scale", "zero"],
                tg::Op::QuantizeLinearU8 { axis: Some(0) },
            ),
            node(
                "rounded",
                &["code", "scale", "zero"],
                tg::Op::DequantizeLinearU8 { axis: Some(0) },
            ),
        ],
        outputs: vec!["code".into(), "rounded".into()],
    };
    let mut spec = VmapSpec {
        batch: 2,
        input_axes: BTreeMap::from([
            ("q".into(), Some(0)),
            ("scale".into(), None),
            ("zero".into(), None),
        ]),
        output_axes: BTreeMap::from([("code".into(), 1), ("rounded".into(), 1)]),
    };
    let p = lower(&quant, &spec, &l).unwrap();
    let f = BTreeMap::from([
        ("q".into(), f64lit(&[2, 2], &[1.25, 2.5, -1.25, -2.5])),
        ("scale".into(), f64lit(&[2], &[0.5, 1.0])),
        (
            "zero".into(),
            tg::BinaryLiteral {
                shape: vec![2],
                dtype: tg::DType::U8,
                bytes: vec![10, 20],
            },
        ),
    ]);
    let out = tg::execute_binary(&p.graph, &f, &l).unwrap();
    assert_eq!(out[&p.outputs["code"]].bytes, [12, 8, 22, 18]);
    assert_eq!(doubles(&out[&p.outputs["rounded"]]), [1.0, -1.0, 2.0, -2.0]);
    spec.input_axes.insert("scale".into(), Some(0));
    assert!(lower(&quant, &spec, &l).is_err());
}
