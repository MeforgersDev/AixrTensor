use aixr_core::{DType, Tensor};
use aixr_graph::schema::{FloatType, Graph, Scalar, TensorData, TensorSet};
use aixr_graph_grad::{
    CarryBinding, OutputSeed, PredicateGraph, ScanInput, ScanLimits, ScanOutput, ScanPlan,
    ScanRegion, ScanSpec,
};

fn body(sign: bool) -> Graph {
    serde_json::from_value(serde_json::json!({
        "version":1,
        "inputs":[
            {"id":"h","shape":[],"dtype":"f64"},
            {"id":"c","shape":[2],"dtype":"f64"},
            {"id":"w","shape":[],"dtype":"f64"},
            {"id":"x","shape":[],"dtype":"f64"},
            {"id":"z","shape":[2],"dtype":"f64"}
        ],
        "nodes":[
            {"id":"p","op":"mul","inputs":["h","w"]},
            {"id":"hn","op":"add","inputs":["p","x"]},
            {"id":"q","op":"mul","inputs":["z","hn"]},
            {"id":"cn","op":if sign {"add"} else {"sub"},"inputs":["c","q"]}
        ],
        "outputs":["hn","cn"]
    }))
    .unwrap()
}
fn predicate(input: &str, bound: f64, positive: bool) -> PredicateGraph {
    let graph=serde_json::from_value(serde_json::json!({
        "version":1,"inputs":[
            {"id":input,"shape":[],"dtype":"f64"},
            {"id":"bound","shape":[],"dtype":"f64","data":[bound]}
        ],
        "nodes":[{"id":"decision","op":"greater","inputs":if positive {vec![input,"bound"]}else{vec!["bound",input]}}],
        "outputs":["decision"]
    })).unwrap();
    PredicateGraph {
        graph,
        output: "decision".into(),
    }
}
fn spec(branch: bool, stop: Option<f64>, scan: bool) -> ScanSpec {
    let body = if branch {
        ScanRegion::If {
            id: "sign_path".into(),
            predicate: predicate("h", 0., true),
            yes: Box::new(ScanRegion::Graph { graph: body(true) }),
            no: Box::new(ScanRegion::Graph { graph: body(false) }),
        }
    } else {
        ScanRegion::Graph { graph: body(true) }
    };
    ScanSpec {
        body,
        carries: vec![
            CarryBinding {
                input: "h".into(),
                body_output: "hn".into(),
                result: "hf".into(),
            },
            CarryBinding {
                input: "c".into(),
                body_output: "cn".into(),
                result: "cf".into(),
            },
        ],
        scanned_inputs: if scan {
            vec![
                ScanInput {
                    input: "x".into(),
                    axis: 0,
                    reverse: false,
                },
                ScanInput {
                    input: "z".into(),
                    axis: 1,
                    reverse: true,
                },
            ]
        } else {
            vec![]
        },
        scanned_outputs: vec![
            ScanOutput {
                body_output: "hn".into(),
                result: "hs".into(),
                axis: 0,
                reverse: false,
            },
            ScanOutput {
                body_output: "cn".into(),
                result: "cs".into(),
                axis: 1,
                reverse: true,
            },
        ],
        continue_if: stop.map(|n| predicate("hn", n, false)),
    }
}
fn trainable() -> Vec<String> {
    ["h", "c", "w", "x", "z"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}
fn t(shape: Vec<usize>, values: Vec<f64>) -> TensorData {
    TensorData {
        shape,
        dtype: FloatType::F64,
        data: values.into_iter().map(Scalar::Number).collect(),
    }
}
fn feeds(h: f64, c: [f64; 2], w: f64, x: Vec<f64>, z: Vec<f64>, scan: bool) -> TensorSet {
    let n = x.len();
    [
        ("h".into(), t(vec![], vec![h])),
        ("c".into(), t(vec![2], c.to_vec())),
        ("w".into(), t(vec![], vec![w])),
        ("x".into(), t(if scan { vec![n] } else { vec![] }, x)),
        ("z".into(), t(if scan { vec![2, n] } else { vec![2] }, z)),
    ]
    .into()
}
fn vals(ins: &TensorSet, key: &str) -> Vec<f64> {
    ins[key].data.iter().map(|x| x.value()).collect()
}
#[derive(Debug)]
struct Reference {
    h: f64,
    c: [f64; 2],
    hs: Vec<f64>,
    cs: Vec<f64>,
    selected: [usize; 2],
}
fn oracle(
    ins: &TensorSet,
    branch: bool,
    stop: Option<f64>,
    steps: usize,
    scan: bool,
    initial: bool,
) -> Reference {
    let mut h = vals(ins, "h")[0];
    let c = vals(ins, "c");
    let mut c = [c[0], c[1]];
    let w = vals(ins, "w")[0];
    let x = vals(ins, "x");
    let z = vals(ins, "z");
    let mut hs = Vec::new();
    let mut cs = Vec::new();
    let mut selected = [0; 2];
    if initial {
        for i in 0..steps {
            let choose = !branch || h > 0.;
            if branch {
                selected[usize::from(choose)] += 1;
            }
            h = h * w + x[if scan { i } else { 0 }];
            for j in 0..2 {
                let value = z[if scan { j * steps + (steps - i - 1) } else { j }] * h;
                c[j] = if choose { c[j] + value } else { c[j] - value };
            }
            hs.push(h);
            cs.push(c);
            if stop.is_some_and(|bound| h >= bound) {
                break;
            }
        }
    }
    let cs = (0..2)
        .flat_map(|j| cs.iter().rev().map(move |row| row[j]))
        .collect();
    Reference {
        h,
        c,
        hs,
        cs,
        selected,
    }
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{i}: {a} != {b}");
    }
}
fn weight(i: usize) -> f64 {
    (i as f64 + 1.) / 8.
}
fn objective(r: &Reference) -> f64 {
    r.h + 0.25 * r.c[0] - 0.5 * r.c[1]
        + r.hs
            .iter()
            .enumerate()
            .map(|(i, v)| weight(i) * v)
            .sum::<f64>()
        + r.cs
            .iter()
            .enumerate()
            .map(|(i, v)| weight(i) * v)
            .sum::<f64>()
}
fn assert_native(r: &Reference, actual: &aixr_graph_grad::ScanForward<'_>) {
    let n = r.hs.len();
    assert_eq!(actual.statistics().executed_iterations, n);
    assert!(actual.output("hf").unwrap().shape().is_empty());
    assert_eq!(actual.output("cf").unwrap().shape(), &[2]);
    assert_eq!(actual.output("hs").unwrap().shape(), &[n]);
    assert_eq!(actual.output("cs").unwrap().shape(), &[2, n]);
    close(
        &actual.output("hf").unwrap().to_vec_f64().unwrap(),
        &[r.h],
        0.,
    );
    close(
        &actual.output("cf").unwrap().to_vec_f64().unwrap(),
        &r.c,
        0.,
    );
    close(
        &actual.output("hs").unwrap().to_vec_f64().unwrap(),
        &r.hs,
        0.,
    );
    close(
        &actual.output("cs").unwrap().to_vec_f64().unwrap(),
        &r.cs,
        0.,
    );
}
fn compare_gradients(
    plan: &ScanPlan,
    ins: &TensorSet,
    branch: bool,
    stop: Option<f64>,
    steps: usize,
    scan: bool,
) {
    let actual = plan.forward(ins, Some(steps), true).unwrap();
    let r = oracle(ins, branch, stop, steps, scan, true);
    assert_native(&r, &actual);
    if branch {
        for (truth, n) in [(false, r.selected[0]), (true, r.selected[1])] {
            assert_eq!(
                actual
                    .statistics()
                    .branch_visits
                    .get(&("sign_path".into(), truth))
                    .copied()
                    .unwrap_or(0),
                n
            );
        }
    }
    let n = r.hs.len();
    let cf = Tensor::from_f64(vec![0.25, -0.5], &[2]).unwrap();
    let hs = Tensor::from_f64((0..n).map(weight).collect(), &[n]).unwrap();
    let cs = Tensor::from_f64((0..n * 2).map(weight).collect(), &[2, n]).unwrap();
    let adj = actual
        .backward(&[
            OutputSeed {
                id: "hf",
                seed: None,
            },
            OutputSeed {
                id: "cf",
                seed: Some(&cf),
            },
            OutputSeed {
                id: "hs",
                seed: Some(&hs),
            },
            OutputSeed {
                id: "cs",
                seed: Some(&cs),
            },
        ])
        .unwrap();
    let eps = 1e-5;
    for id in trainable() {
        let source = vals(ins, &id);
        let actual = adj.trainable[&id]
            .as_ref()
            .map(|t| t.to_vec_f64().unwrap())
            .unwrap_or_else(|| vec![0.; source.len()]);
        let expected = source
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut plus = ins.clone();
                let mut minus = ins.clone();
                plus.get_mut(&id).unwrap().data[i] = Scalar::Number(v + eps);
                minus.get_mut(&id).unwrap().data[i] = Scalar::Number(v - eps);
                let plus = oracle(&plus, branch, stop, steps, scan, true);
                let minus = oracle(&minus, branch, stop, steps, scan, true);
                assert_eq!(plus.hs.len(), r.hs.len());
                assert_eq!(minus.hs.len(), r.hs.len());
                assert_eq!(plus.selected, r.selected);
                assert_eq!(minus.selected, r.selected);
                (objective(&plus) - objective(&minus)) / (2. * eps)
            })
            .collect::<Vec<_>>();
        close(&actual, &expected, 1e-8);
    }
}
#[test]
fn multi_carry_axes_directions_and_shared_parameters_40_shapes() {
    let plan =
        ScanPlan::compile(spec(false, None, true), &trainable(), ScanLimits::default()).unwrap();
    for case in 0..40 {
        let n = 1 + case % 8;
        let x = (0..n)
            .map(|i| ((case * 7 + i * 3) % 13) as f64 / 8. - 0.6)
            .collect();
        let z = (0..2 * n)
            .map(|i| ((case * 11 + i * 5) % 17) as f64 / 9. - 1.)
            .collect();
        let ins = feeds(-0.31, [0.2, -0.7], 0.75, x, z, true);
        compare_gradients(&plan, &ins, false, None, n, true);
    }
}
#[test]
fn pathwise_if_and_data_dependent_termination() {
    let plan = ScanPlan::compile(
        spec(true, Some(1.25), true),
        &trainable(),
        ScanLimits::default(),
    )
    .unwrap();
    let ins = feeds(
        -0.7,
        [0.1, 0.4],
        0.5,
        vec![0.6, 0.9, 1.1, 0.8, 0.7],
        vec![0.1, 0.2, 0.3, 0.4, 0.5, -1., -2., -3., -4., -5.],
        true,
    );
    let actual = plan.forward(&ins, None, true).unwrap();
    assert_eq!(actual.statistics().executed_iterations, 3);
    assert_eq!(actual.statistics().predicate_checks, 6);
    assert!(actual.statistics().early_stopped);
    assert_eq!(
        actual.statistics().branch_visits[&("sign_path".into(), false)],
        1
    );
    assert_eq!(
        actual.statistics().branch_visits[&("sign_path".into(), true)],
        2
    );
    compare_gradients(&plan, &ins, true, Some(1.25), 5, true);
    let seed = Tensor::ones(&[3], DType::F64).unwrap();
    let adj = actual
        .backward(&[OutputSeed {
            id: "hs",
            seed: Some(&seed),
        }])
        .unwrap();
    let x = adj.trainable["x"].as_ref().unwrap().to_vec_f64().unwrap();
    close(&x, &[1.75, 1.5, 1., 0., 0.], 0.);
}
#[test]
fn bounded_loop_without_sequences_and_early_stop() {
    let plan = ScanPlan::compile(
        spec(false, Some(2.4), false),
        &trainable(),
        ScanLimits::default(),
    )
    .unwrap();
    let ins = feeds(0.1, [0.2, -0.3], 1., vec![0.8], vec![0.3, 0.7], false);
    assert!(plan.forward(&ins, None, true).is_err());
    let actual = plan.forward(&ins, Some(8), true).unwrap();
    assert_eq!(actual.statistics().executed_iterations, 3);
    assert!(actual.statistics().early_stopped);
    compare_gradients(&plan, &ins, false, Some(2.4), 8, false);
}
#[test]
fn zero_steps_and_initial_false_preserve_carries() {
    let plan = ScanPlan::compile(
        spec(true, Some(1.25), true),
        &trainable(),
        ScanLimits::default(),
    )
    .unwrap();
    for (n, enabled) in [(0, true), (3, false)] {
        let ins = feeds(-0.4, [0.2, 0.3], 0.75, vec![1.; n], vec![2.; 2 * n], true);
        let actual = plan.forward(&ins, None, enabled).unwrap();
        let r = oracle(&ins, true, Some(1.25), n, true, enabled);
        assert_native(&r, &actual);
        assert_eq!(actual.statistics().predicate_checks, 0);
        assert!(actual.statistics().branch_visits.is_empty());
        let seed = Tensor::from_f64(vec![3., 4.], &[2]).unwrap();
        let report = actual
            .backward(&[
                OutputSeed {
                    id: "hf",
                    seed: None,
                },
                OutputSeed {
                    id: "cf",
                    seed: Some(&seed),
                },
            ])
            .unwrap();
        close(
            &report.trainable["h"]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap(),
            &[1.],
            0.,
        );
        close(
            &report.trainable["c"]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap(),
            &[3., 4.],
            0.,
        );
        assert!(report.trainable["x"].is_none());
        assert!(report.trainable["z"].is_none());
        assert!(report.trainable["w"].is_none());
    }
}
#[test]
fn static_signature_admission_and_failure_are_non_mutating() {
    let l = ScanLimits::default();
    let mut s = spec(false, None, true);
    s.carries[0].body_output = "cn".into(); // scalar -> vector invariant violation
    assert!(ScanPlan::compile(s, &trainable(), l.clone()).is_err());
    let mut s = spec(false, None, true);
    s.scanned_inputs[1].axis = 2;
    assert!(ScanPlan::compile(s, &trainable(), l.clone()).is_err());
    let mut s = spec(true, None, true);
    if let ScanRegion::If { no, .. } = &mut s.body {
        let mut g = body(false);
        g.outputs = vec!["cn".into()];
        **no = ScanRegion::Graph { graph: g };
    }
    assert!(ScanPlan::compile(s, &trainable(), l.clone()).is_err());
    let ins = feeds(
        0.2,
        [0.1, 0.4],
        0.75,
        vec![0.6, 0.9],
        vec![0.1, 0.2, 0.3, 0.4],
        true,
    );
    for bounds in [
        ScanLimits {
            max_iterations: 1,
            ..l.clone()
        },
        ScanLimits {
            max_total_logical_elements: 2,
            ..l.clone()
        },
        ScanLimits {
            training: aixr_graph_grad::Limits {
                max_expanded_tape_nodes: 4,
                ..l.training.clone()
            },
            ..l.clone()
        },
        ScanLimits {
            training: aixr_graph_grad::Limits {
                max_training_work: 1,
                ..l.training.clone()
            },
            ..l.clone()
        },
    ] {
        let plan = ScanPlan::compile(spec(false, None, true), &trainable(), bounds);
        assert!(plan.is_err() || plan.unwrap().forward(&ins, None, true).is_err());
    }
    let plan = ScanPlan::compile(spec(false, None, true), &trainable(), l).unwrap();
    let mut wrong = ins.clone();
    wrong.insert("z".into(), t(vec![2, 3], vec![0.; 6]));
    assert!(plan.forward(&wrong, None, true).is_err());
    assert!(plan.forward(&ins, Some(1), true).is_err());
    let correct = plan.forward(&ins, None, true).unwrap();
    assert_native(&oracle(&ins, false, None, 2, true, true), &correct);
    assert!(
        correct
            .backward(&[OutputSeed {
                id: "cs",
                seed: None
            }])
            .is_err()
    );
    assert!(
        correct
            .backward(&[
                OutputSeed {
                    id: "hf",
                    seed: None
                },
                OutputSeed {
                    id: "hf",
                    seed: None
                }
            ])
            .is_err()
    );
}

mod native_ort {
    use super::*;
    use std::path::Path;

    // Independent protobuf encoder for equivalent ONNX control-flow fixtures.
    // No Python or Aixr library is linked into the ORT reference process.
    fn vi(mut n: u64) -> Vec<u8> {
        let mut r = Vec::new();
        while n >= 128 {
            r.push((n as u8 & 127) | 128);
            n >>= 7;
        }
        r.push(n as u8);
        r
    }
    fn integer(tag: u64, n: u64) -> Vec<u8> {
        cat([vi(tag << 3), vi(n)])
    }
    fn bytes(tag: u64, v: &[u8]) -> Vec<u8> {
        cat([vi((tag << 3) | 2), vi(v.len() as u64), v.to_vec()])
    }
    fn strf(tag: u64, v: &str) -> Vec<u8> {
        bytes(tag, v.as_bytes())
    }
    fn cat(s: impl IntoIterator<Item = Vec<u8>>) -> Vec<u8> {
        s.into_iter().flatten().collect()
    }
    fn attr_int(name: &str, v: u64) -> Vec<u8> {
        cat([strf(1, name), integer(3, v), integer(20, 2)])
    }
    fn attr_ints(name: &str, vs: &[u64]) -> Vec<u8> {
        cat([
            strf(1, name),
            cat(vs.iter().map(|&x| integer(8, x))),
            integer(20, 7),
        ])
    }
    fn attr_graph(name: &str, g: &[u8]) -> Vec<u8> {
        cat([strf(1, name), bytes(6, g), integer(20, 5)])
    }
    fn node(op: &str, inputs: &[&str], outputs: &[&str], attrs: Vec<Vec<u8>>) -> Vec<u8> {
        let n = cat([
            cat(inputs.iter().map(|v| strf(1, v))),
            cat(outputs.iter().map(|v| strf(2, v))),
            strf(4, op),
            cat(attrs.iter().map(|a| bytes(5, a))),
        ]);
        bytes(1, &n)
    }
    fn val(tag: u64, name: &str, dtype: u64, shape: &[&str]) -> Vec<u8> {
        let s = cat(shape.iter().map(|d| {
            let v = if let Ok(n) = d.parse::<u64>() {
                integer(1, n)
            } else {
                strf(2, d)
            };
            bytes(1, &v)
        }));
        bytes(
            tag,
            &cat([
                strf(1, name),
                bytes(2, &bytes(1, &cat([integer(1, dtype), bytes(2, &s)]))),
            ]),
        )
    }
    fn f64val(tag: u64, name: &str, shape: &[&str]) -> Vec<u8> {
        val(tag, name, 11, shape)
    }
    fn scalar_initializer(name: &str, dtype: u64, payload: &[u8]) -> Vec<u8> {
        bytes(
            5,
            &cat([integer(2, dtype), strf(8, name), bytes(9, payload)]),
        )
    }
    fn recurrence() -> Vec<u8> {
        cat([
            node("Mul", &["h", "w"], &["p"], vec![]),
            node("Add", &["p", "x"], &["hn"], vec![]),
            node("Mul", &["z", "hn"], &["q"], vec![]),
            node("Add", &["c", "q"], &["cn"], vec![]),
            node("Identity", &["w"], &["wn"], vec![]),
            node("Identity", &["hn"], &["hseq"], vec![]),
            node("Identity", &["cn"], &["cseq"], vec![]),
        ])
    }
    fn model(g: &[u8]) -> Vec<u8> {
        cat([integer(1, 8), bytes(7, g), bytes(8, &integer(2, 18))])
    }
    fn scan_model() -> Vec<u8> {
        let body = cat([
            strf(2, "tuple_scan_body"),
            recurrence(),
            f64val(11, "h", &[]),
            f64val(11, "c", &["2"]),
            f64val(11, "w", &[]),
            f64val(11, "x", &[]),
            f64val(11, "z", &["2"]),
            f64val(12, "hn", &[]),
            f64val(12, "cn", &["2"]),
            f64val(12, "wn", &[]),
            f64val(12, "hseq", &[]),
            f64val(12, "cseq", &["2"]),
        ]);
        model(&cat([
            strf(2, "tuple_scan"),
            node(
                "Scan",
                &["h", "c", "w", "x", "z"],
                &["hf", "cf", "wf", "hs", "cs"],
                vec![
                    attr_graph("body", &body),
                    attr_int("num_scan_inputs", 2),
                    attr_ints("scan_input_axes", &[0, 1]),
                    attr_ints("scan_input_directions", &[0, 1]),
                    attr_ints("scan_output_axes", &[0, 1]),
                    attr_ints("scan_output_directions", &[0, 1]),
                ],
            ),
            f64val(11, "h", &[]),
            f64val(11, "c", &["2"]),
            f64val(11, "w", &[]),
            f64val(11, "x", &["T"]),
            f64val(11, "z", &["2", "T"]),
            f64val(12, "hf", &[]),
            f64val(12, "cf", &["2"]),
            f64val(12, "hs", &["T"]),
            f64val(12, "cs", &["2", "T"]),
        ]))
    }
    fn loop_model(trip: u64, bound: f64) -> Vec<u8> {
        let body = cat([
            strf(2, "tuple_loop_body"),
            recurrence(),
            node("Less", &["hn", "bound"], &["keep_going"], vec![]),
            node("Identity", &["x"], &["xn"], vec![]),
            node("Identity", &["z"], &["zn"], vec![]),
            scalar_initializer("bound", 11, &bound.to_le_bytes()),
            val(11, "iteration", 7, &[]),
            val(11, "condition", 9, &[]),
            f64val(11, "h", &[]),
            f64val(11, "c", &["2"]),
            f64val(11, "w", &[]),
            f64val(11, "x", &[]),
            f64val(11, "z", &["2"]),
            val(12, "keep_going", 9, &[]),
            f64val(12, "hn", &[]),
            f64val(12, "cn", &["2"]),
            f64val(12, "wn", &[]),
            f64val(12, "xn", &[]),
            f64val(12, "zn", &["2"]),
            f64val(12, "hseq", &[]),
            f64val(12, "cseq", &["2"]),
        ]);
        model(&cat([
            strf(2, "bounded_tuple_loop"),
            node(
                "Loop",
                &["trip", "enabled", "h", "c", "w", "x", "z"],
                &["hf", "cf", "wf", "xf", "zf", "hs", "cs"],
                vec![attr_graph("body", &body)],
            ),
            scalar_initializer("trip", 7, &trip.to_le_bytes()),
            scalar_initializer("enabled", 9, &[1]),
            f64val(11, "h", &[]),
            f64val(11, "c", &["2"]),
            f64val(11, "w", &[]),
            f64val(11, "x", &[]),
            f64val(11, "z", &["2"]),
            f64val(12, "hf", &[]),
            f64val(12, "cf", &["2"]),
            f64val(12, "hs", &["T"]),
            f64val(12, "cs", &["T", "2"]),
        ]))
    }
    fn binary_input(ins: &TensorSet) -> Vec<u8> {
        let mut b = b"AXTBIN01".to_vec();
        b.extend((ins.len() as u32).to_le_bytes());
        for (key, t) in ins {
            b.extend((key.len() as u32).to_le_bytes());
            b.extend([2, t.shape.len() as u8, 0, 0]);
            b.extend(((t.data.len() * 8) as u64).to_le_bytes());
            b.extend(key.as_bytes());
            for d in &t.shape {
                b.extend((*d as u64).to_le_bytes());
            }
            for d in &t.data {
                b.extend(d.value().to_le_bytes());
            }
        }
        b
    }
    fn take<const N: usize>(data: &mut &[u8]) -> [u8; N] {
        let (left, right) = data.split_at(N);
        *data = right;
        left.try_into().unwrap()
    }
    fn read_output(mut b: &[u8]) -> TensorSet {
        assert_eq!(&take::<8>(&mut b), b"AXTBIN01");
        let count = u32::from_le_bytes(take(&mut b));
        let mut result = TensorSet::new();
        for _ in 0..count {
            let len = u32::from_le_bytes(take(&mut b)) as usize;
            let [dtype, rank, r0, r1] = take(&mut b);
            assert_eq!([dtype, r0, r1], [2, 0, 0]);
            let bytes = u64::from_le_bytes(take(&mut b)) as usize;
            let (name, rest) = b.split_at(len);
            b = rest;
            let shape = (0..rank)
                .map(|_| u64::from_le_bytes(take(&mut b)) as usize)
                .collect::<Vec<_>>();
            assert_eq!(bytes, shape.iter().product::<usize>() * 8);
            let payload = (0..bytes / 8)
                .map(|_| Scalar::Number(f64::from_le_bytes(take(&mut b))))
                .collect();
            result.insert(
                String::from_utf8(name.to_vec()).unwrap(),
                TensorData {
                    shape,
                    dtype: FloatType::F64,
                    data: payload,
                },
            );
        }
        assert!(b.is_empty());
        result
    }
    fn compare(
        runner: &std::ffi::OsStr,
        root: &Path,
        model: &Path,
        ins: &TensorSet,
        actual: &aixr_graph_grad::ScanForward<'_>,
    ) -> usize {
        let input = root.join("input.bin");
        let out = root.join("output.bin");
        std::fs::write(&input, binary_input(ins)).unwrap();
        let status = std::process::Command::new(runner)
            .args([model, &input, &out])
            .output()
            .unwrap();
        assert!(
            status.status.success(),
            "{}",
            String::from_utf8_lossy(&status.stderr)
        );
        let reference = read_output(&std::fs::read(out).unwrap());
        let native = actual.output_data().unwrap();
        assert_eq!(native.len(), reference.len());
        let mut count = 0;
        for (id, r) in reference {
            let a = &native[&id];
            assert_eq!(a.dtype, r.dtype);
            assert_eq!(a.shape, r.shape);
            assert_eq!(a.data.len(), r.data.len());
            for (a, b) in a.data.iter().zip(r.data) {
                assert_eq!(a.value().to_bits(), b.value().to_bits(), "{id}");
                count += 1;
            }
        }
        count
    }

    #[test]
    #[ignore = "requires independently installed official native ORT 1.22.0 CPU runner"]
    fn native_scan_and_loop_ort_primal_exact() {
        let runner = std::env::var_os("AIXR_SCAN_ORT").expect("set AIXR_SCAN_ORT");
        let root = std::env::temp_dir().join(format!("aixr-scan-ort-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let scan = root.join("scan.onnx");
        let loop_path = root.join("loop.onnx");
        std::fs::write(&scan, scan_model()).unwrap();
        std::fs::write(&loop_path, loop_model(8, 2.4)).unwrap();
        let plan = ScanPlan::compile(spec(false, None, true), &trainable(), ScanLimits::default())
            .unwrap();
        let mut count = 0;
        for case in 0..24 {
            let n = 1 + case % 8;
            let x = (0..n)
                .map(|i| ((case * 7 + i * 3) % 13) as f64 / 8.)
                .collect();
            let z = (0..2 * n)
                .map(|i| ((case * 11 + i * 5) % 17) as f64 / 8. - 1.)
                .collect();
            let ins = feeds(-0.25, [0.25, -0.75], 0.75, x, z, true);
            let actual = plan.forward(&ins, None, true).unwrap();
            count += compare(&runner, &root, &scan, &ins, &actual);
        }
        assert_eq!(count, 396);
        let mut s = spec(false, Some(2.4), false);
        s.scanned_outputs[1].axis = 0;
        s.scanned_outputs[1].reverse = false;
        let plan = ScanPlan::compile(s, &trainable(), ScanLimits::default()).unwrap();
        let mut loop_count = 0;
        let mut distinct = std::collections::BTreeSet::new();
        for case in 0..12 {
            let ins = feeds(
                0.,
                [0.25, -0.25],
                1.,
                vec![0.125 + case as f64 / 8.],
                vec![0.5, -0.25],
                false,
            );
            let actual = plan.forward(&ins, Some(8), true).unwrap();
            distinct.insert(actual.statistics().executed_iterations);
            loop_count += compare(&runner, &root, &loop_path, &ins, &actual);
        }
        assert!(distinct.len() >= 4);
        println!(
            "24 native multi-carry Scan exact ORT values {count}; 12 early Loop exact ORT values {loop_count}; actual loop lengths {distinct:?}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
