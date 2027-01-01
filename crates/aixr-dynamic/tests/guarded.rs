use aixr_dynamic::{parse, Dim, DimExpr, GuardedArtifact};
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{FloatType, Scalar, TensorData, TensorSet},
    Limits,
};

const MODEL: &[u8] = br#"{
  "version":1,
  "inputs":[
    {"id":"aux","shape":[{"expr":{"mul":[{"constant":2},{"mul":[{"symbol":"B"},{"symbol":"K"}]}]}}],"dtype":"f64"},
    {"id":"A","shape":[{"symbol":"B"},{"symbol":"K"}],"dtype":"f64"}
  ],
  "constraints":[
    {"kind":"compare","left":{"symbol":"B"},"predicate":"greater","right":{"fixed":0}},
    {"kind":"divisible","dividend":{"symbol":"K"},"divisor":{"fixed":2}},
    {"kind":"compare","left":{"expr":{"mul":[{"symbol":"B"},{"symbol":"K"}]}},"predicate":"less_equal","right":{"fixed":100}}
  ],
  "nodes":[
    {"id":"F","op":"reshape","inputs":["A"],"reshape":[{"expr":{"mul":[{"symbol":"B"},{"symbol":"K"}]}}]},
    {"id":"C","op":"concat","inputs":["F","F"],"attrs":{"axis":0},"expect_shape":[{"expr":{"mul":[{"constant":2},{"mul":[{"symbol":"B"},{"symbol":"K"}]}]}}]},
    {"id":"Z","op":"add","inputs":["C","aux"]},
    {"id":"R","op":"reshape","inputs":["Z"],"reshape":[{"expr":{"add":[{"symbol":"B"},{"symbol":"B"}]}},{"symbol":"K"}],
      "expect_shape":[{"expr":{"mul":[{"symbol":"B"},{"constant":2}]}},{"symbol":"K"}]}
  ],
  "outputs":["R","Z"]
}"#;

fn t(shape: Vec<usize>, data: impl Iterator<Item = f64>) -> TensorData {
    TensorData {
        shape,
        dtype: FloatType::F64,
        data: data.map(Scalar::Number).collect(),
    }
}
fn inputs(b: u32, k: u32) -> TensorSet {
    let n = b * k;
    [
        (
            "aux".into(),
            t(
                vec![(2 * n) as usize],
                (0..2 * n).map(|j| f64::from(j % 11) - 5.),
            ),
        ),
        (
            "A".into(),
            t(
                vec![b as usize, k as usize],
                (0..n).map(|j| f64::from(j % 17) - 8.),
            ),
        ),
    ]
    .into()
}

#[test]
fn single_artifact_fifty_shapes_actual_native_and_independent_math() {
    let l = Limits::default();
    let model = parse(MODEL, &l).unwrap();
    let artifact = GuardedArtifact::compile(&model, &l).unwrap();
    let instructions = artifact.instruction_count();
    assert_eq!(artifact.symbol_count(), 2);
    assert_eq!(instructions, 29);
    let mut count = 0;
    let mut scalar_outputs = 0;
    for b in 1..=10 {
        for k in (2..=10).step_by(2) {
            let ins = inputs(b, k);
            let spec = artifact.specialize(&ins).unwrap();
            let r = artifact.run(&ins).unwrap();
            assert_eq!(spec.bindings["B"].value, b as usize);
            assert_eq!(spec.bindings["K"].value, k as usize);
            assert_eq!(r.outputs["R"].shape, vec![(2 * b) as usize, k as usize]);
            assert_eq!(r.outputs["Z"].shape, vec![(2 * b * k) as usize]);
            for key in ["R", "Z"] {
                for j in 0..2 * b * k {
                    let expect = f64::from((j % (b * k)) % 17) - 8. + f64::from(j % 11) - 5.;
                    assert_eq!(r.outputs[key].data[j as usize].value(), expect);
                    scalar_outputs += 1;
                }
            }
            assert!(
                compare_outputs(
                    &r.outputs,
                    &reference_outputs(&spec.graph, &ins, &l).unwrap(),
                    None
                )
                .unwrap()
                .passed
            );
            assert!(!r.fallback_used);
            assert_eq!(artifact.instruction_count(), instructions);
            count += 1;
        }
    }
    assert_eq!(count, 50);
    assert_eq!(scalar_outputs, 6600);
}

#[test]
fn metadata_guards_fail_before_native_execution() {
    let l = Limits::default();
    let model = parse(MODEL, &l).unwrap();
    let artifact = GuardedArtifact::compile(&model, &l).unwrap();
    let mut bad_shape = inputs(2, 4);
    bad_shape.insert("aux".into(), t(vec![17], std::iter::repeat_n(1., 17)));
    let mut wrong_dtype = inputs(2, 4);
    wrong_dtype.get_mut("A").unwrap().dtype = FloatType::F32;
    let mut bad_elements = inputs(2, 4);
    bad_elements.get_mut("A").unwrap().data.pop();
    let mut missing = inputs(2, 4);
    missing.remove("A");
    for (bad, message) in [
        (bad_shape, "derived symbolic input dimension mismatch"),
        (wrong_dtype, "rank or dtype"),
        (bad_elements, "data length mismatch"),
        (missing, "input count mismatch"),
        (inputs(0, 4), "symbolic shape guard failed"),
        (inputs(2, 3), "symbolic shape guard failed"),
        (inputs(11, 10), "symbolic shape guard failed"),
    ] {
        assert!(artifact
            .run(&bad)
            .unwrap_err()
            .to_string()
            .contains(message));
    }
    // Rejection did not poison the immutable template.
    assert_eq!(
        artifact.run(&inputs(3, 4)).unwrap().outputs["R"].shape,
        vec![6, 4]
    );
    let tighter = GuardedArtifact::compile(
        &model,
        &Limits {
            max_scalar_work: 1,
            ..l
        },
    )
    .unwrap();
    assert!(tighter.run(&inputs(2, 4)).is_err());
}

fn expr(s: &str) -> DimExpr {
    serde_json::from_str(s).unwrap()
}
#[test]
fn arithmetic_checked_boundaries_and_malformed_templates() {
    let l = Limits::default();
    let mut model = parse(MODEL, &l).unwrap();
    model.inputs[0].shape[0] = Dim::Expr(expr(r#"{"symbol":"NO_BINDER"}"#));
    assert!(GuardedArtifact::compile(&model, &l).is_err());
    for text in [
        r#"{"sub":[{"constant":0},{"symbol":"B"}]}"#,
        r#"{"exact_div":[{"constant":5},{"constant":2}]}"#,
        r#"{"floor_div":[{"constant":4},{"constant":0}]}"#,
        r#"{"mod":[{"constant":1},{"constant":0}]}"#,
    ] {
        model.inputs[0].shape[0] = Dim::Expr(expr(text));
        let artifact = GuardedArtifact::compile(&model, &l).unwrap();
        assert!(artifact.run(&inputs(2, 4)).is_err());
    }
    model.inputs[0].shape[0] = Dim::Expr(DimExpr::Mul(
        Box::new(DimExpr::Constant(usize::MAX)),
        Box::new(DimExpr::Constant(2)),
    ));
    assert!(GuardedArtifact::compile(&model, &l)
        .unwrap()
        .run(&inputs(2, 4))
        .is_err());
    let mut too_deep = DimExpr::Constant(1);
    for _ in 0..70 {
        too_deep = DimExpr::Add(Box::new(too_deep), Box::new(DimExpr::Constant(1)));
    }
    model.inputs[0].shape[0] = Dim::Expr(too_deep);
    assert!(GuardedArtifact::compile(&model, &l).is_err());
    // Non-negative exact/floor division, min/max and modulo all compose.
    model = parse(MODEL, &l).unwrap();
    model.inputs[0].shape[0] = Dim::Expr(expr(
        r#"{"add":[{"max":[{"constant":16},{"floor_div":[{"constant":17},{"constant":2}]}]},{"min":[{"constant":0},{"mod":[{"constant":7},{"constant":3}]}]}]}"#,
    ));
    assert!(GuardedArtifact::compile(&model, &l)
        .unwrap()
        .run(&inputs(2, 4))
        .is_ok());
}

#[test]
fn immutable_artifact_concurrent_shape_invocations() {
    let artifact = std::sync::Arc::new(
        GuardedArtifact::compile(
            &parse(MODEL, &Limits::default()).unwrap(),
            &Limits::default(),
        )
        .unwrap(),
    );
    let handles = (1..=8)
        .map(|b| {
            let plan = artifact.clone();
            std::thread::spawn(move || {
                for k in (2..=10).step_by(2) {
                    let output = plan.run(&inputs(b, k)).unwrap();
                    assert_eq!(
                        output.outputs["R"].shape,
                        vec![(b * 2) as usize, k as usize]
                    );
                }
            })
        })
        .collect::<Vec<_>>();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn actual_guarded_batch_cli_reuses_plan() {
    let bin = env!("CARGO_BIN_EXE_aixr-dynamic");
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/projection.dynamic.json"
    );
    let inp = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/projection.inputs.json"
    );
    let out = std::process::Command::new(bin)
        .args(["guarded-run", model, inp, inp, inp])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows: Vec<_> = std::str::from_utf8(&out.stdout)
        .unwrap()
        .lines()
        .map(|v| serde_json::from_str::<serde_json::Value>(v).unwrap())
        .collect();
    assert_eq!(rows.len(), 3);
    for row in rows {
        assert_eq!(row["symbol_count"], 3);
        assert_eq!(
            row["report"]["outputs"]["R"]["data"],
            serde_json::json!([1., 4., 0., 0.])
        );
        assert_eq!(row["report"]["fallback_used"], false);
    }
}

// Minimal independent protobuf encoder for the semantically equivalent
// dynamic ONNX reference. The native guarded template remains JSON; neither
// engine consumes the other's outputs or concrete shape inference.
mod ort_reference {
    use super::*;

    fn varint(mut n: u64) -> Vec<u8> {
        let mut b = Vec::new();
        while n >= 128 {
            b.push((n as u8 & 127) | 128);
            n >>= 7;
        }
        b.push(n as u8);
        b
    }
    fn integer(tag: u64, n: u64) -> Vec<u8> {
        let mut b = varint(tag << 3);
        b.extend(varint(n));
        b
    }
    fn bytes(tag: u64, v: &[u8]) -> Vec<u8> {
        let mut b = varint((tag << 3) | 2);
        b.extend(varint(v.len() as u64));
        b.extend(v);
        b
    }
    fn strf(tag: u64, s: &str) -> Vec<u8> {
        bytes(tag, s.as_bytes())
    }
    fn merge(fields: impl IntoIterator<Item = Vec<u8>>) -> Vec<u8> {
        fields.into_iter().flatten().collect()
    }
    fn node(op: &str, ins: &[&str], output: &str, attrs: Vec<Vec<u8>>) -> Vec<u8> {
        let mut n = merge(ins.iter().map(|v| strf(1, v)));
        n.extend(strf(2, output));
        n.extend(strf(4, op));
        n.extend(merge(attrs.into_iter().map(|a| bytes(5, &a))));
        bytes(1, &n)
    }
    fn val(tag: u64, name: &str, dims: &[&str]) -> Vec<u8> {
        let shape = merge(dims.iter().map(|s| bytes(1, &strf(2, s))));
        let tensor = merge([integer(1, 11), bytes(2, &shape)]); // DOUBLE
        bytes(tag, &merge([strf(1, name), bytes(2, &bytes(1, &tensor))]))
    }
    fn initializer(name: &str, values: &[i64]) -> Vec<u8> {
        let payload = values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        bytes(
            5,
            &merge([
                integer(1, values.len() as u64),
                integer(2, 7),
                strf(8, name),
                bytes(9, &payload),
            ]),
        )
    }
    fn onnx() -> Vec<u8> {
        let graph = merge([
            strf(2, "shape-polymorphic-projection"),
            node("Reshape", &["A", "flat_shape"], "F", vec![]),
            node(
                "Concat",
                &["F", "F"],
                "C",
                vec![merge([strf(1, "axis"), integer(3, 0), integer(20, 2)])],
            ),
            node("Add", &["C", "aux"], "Z", vec![]),
            node("Shape", &["A"], "original_shape", vec![]),
            node(
                "Mul",
                &["original_shape", "shape_scale"],
                "target_shape",
                vec![],
            ),
            node("Reshape", &["Z", "target_shape"], "R", vec![]),
            initializer("flat_shape", &[-1]),
            initializer("shape_scale", &[2, 1]),
            val(11, "A", &["B", "K"]),
            val(11, "aux", &["P"]),
            val(12, "R", &["TB", "K"]),
            val(12, "Z", &["P"]),
        ]);
        merge([integer(1, 8), bytes(7, &graph), bytes(8, &integer(2, 18))])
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
    fn output(mut b: &[u8]) -> TensorSet {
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

    #[test]
    #[ignore = "requires independently installed official ORT CPU 1.22.0 native runner"]
    fn fifty_guarded_shapes_native_ort_equivalent_graph() {
        let runner = std::env::var_os("AIXR_GUARDED_ORT").expect("set AIXR_GUARDED_ORT");
        let root = std::env::temp_dir().join(format!("aixr-guarded-ort-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let model = root.join("equivalent.onnx");
        let input = root.join("input.bin");
        let out = root.join("output.bin");
        std::fs::write(&model, onnx()).unwrap();
        let l = Limits::default();
        let artifact = GuardedArtifact::compile(&parse(MODEL, &l).unwrap(), &l).unwrap();
        let mut scalars = 0;
        for b in 1..=10 {
            for k in (2..=10).step_by(2) {
                let ins = inputs(b, k);
                std::fs::write(&input, binary_input(&ins)).unwrap();
                let status = std::process::Command::new(&runner)
                    .args([&model, &input, &out])
                    .output()
                    .unwrap();
                assert!(
                    status.status.success(),
                    "{}",
                    String::from_utf8_lossy(&status.stderr)
                );
                let reference = output(&std::fs::read(&out).unwrap());
                let actual = artifact.run(&ins).unwrap();
                assert_eq!(actual.outputs.len(), reference.len());
                for (key, r) in reference {
                    let a = &actual.outputs[&key];
                    assert_eq!(a.shape, r.shape);
                    assert_eq!(a.dtype, r.dtype);
                    assert_eq!(a.data.len(), r.data.len());
                    for (p, q) in a.data.iter().zip(r.data) {
                        assert_eq!(p.value().to_bits(), q.value().to_bits());
                        scalars += 1;
                    }
                }
            }
        }
        assert_eq!(scalars, 6600);
        std::fs::remove_dir_all(root).unwrap();
        println!("one guarded artifact, one equivalent ONNX model, 50 shapes / {scalars} native ORT exact F64 outputs");
    }
}
