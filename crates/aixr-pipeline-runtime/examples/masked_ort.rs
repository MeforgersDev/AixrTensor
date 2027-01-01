//! Optional actual ONNX Runtime same-file test for the generated functional
//! integer mask DAG. Independent protobuf authoring only, no ONNX/ORT
//! runtime copied into the library. Native import and original transformed
//! native graph execute matched tensors and all mask outputs bit-exact.
use aixr_pipeline_runtime::vmap::{error_masks::lower_masked, VmapSpec};
use aixr_typed_graph as t;
use std::{collections::BTreeSet, path::Path};
use t::{DType, Data, Graph, Input, Literal, Node, Op};
fn var(mut n: u64, out: &mut Vec<u8>) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}
#[derive(Default)]
struct Proto(Vec<u8>);
impl Proto {
    fn int(&mut self, f: u64, n: u64) {
        var(f * 8, &mut self.0);
        var(n, &mut self.0);
    }
    fn bytes(&mut self, f: u64, b: &[u8]) {
        var(f * 8 + 2, &mut self.0);
        var(b.len() as u64, &mut self.0);
        self.0.extend_from_slice(b);
    }
    fn text(&mut self, f: u64, s: &str) {
        self.bytes(f, s.as_bytes());
    }
    fn msg(&mut self, f: u64, build: impl FnOnce(&mut Self)) {
        let mut p = Self::default();
        build(&mut p);
        self.bytes(f, &p.0);
    }
    fn value(&mut self, field: u64, id: &str, dt: DType, shape: &[usize]) {
        self.msg(field, |v| {
            v.text(1, id);
            v.msg(2, |ty| {
                ty.msg(1, |t| {
                    t.int(1, dtype(dt));
                    t.msg(2, |s| {
                        for &d in shape {
                            s.msg(1, |axis| axis.int(1, d as u64));
                        }
                    });
                })
            });
        });
    }
    fn constant(&mut self, id: &str, dt: DType, shape: &[usize], bytes: &[u8]) {
        self.msg(5, |v| {
            for &d in shape {
                v.int(1, d as u64);
            }
            v.int(2, dtype(dt));
            v.text(8, id);
            v.bytes(9, bytes);
        });
    }
    fn node(&mut self, op: &str, args: &[&str], result: &str, attrs: &[Attr]) {
        self.msg(1, |n| {
            for a in args {
                n.text(1, a);
            }
            n.text(2, result);
            n.text(4, op);
            for attr in attrs {
                n.msg(5, |a| match attr {
                    Attr::Int(name, v) => {
                        a.text(1, name);
                        a.int(3, *v);
                        a.int(20, 2);
                    }
                    Attr::Ints(name, xs) => {
                        a.text(1, name);
                        for &v in xs {
                            a.int(8, v);
                        }
                        a.int(20, 7);
                    }
                })
            }
        });
    }
}
enum Attr<'a> {
    Int(&'a str, u64),
    Ints(&'a str, Vec<u64>),
}
fn dtype(dt: DType) -> u64 {
    match dt {
        DType::F32 => 1,
        DType::F64 => 11,
        DType::I32 => 6,
        DType::I64 => 7,
        DType::U8 => 2,
        DType::Bool => 9,
    }
}
fn bits(data: &Data) -> Vec<u8> {
    match data {
        Data::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Data::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Data::U8(v) => v.clone(),
        Data::Bool(v) => v.iter().map(|&x| u8::from(x)).collect(),
        Data::F32(v) => v
            .iter()
            .flat_map(|x| (x.value() as f32).to_le_bytes())
            .collect(),
        Data::F64(v) => v.iter().flat_map(|x| x.value().to_le_bytes()).collect(),
    }
}
fn export(g: &Graph) -> Vec<u8> {
    let validated = t::validate(g, &Default::default()).unwrap();
    let mut model = Proto::default();
    model.int(1, 7);
    model.msg(8, |o| o.int(2, 13));
    let mut names = validated.values().keys().cloned().collect::<BTreeSet<_>>();
    let mut next = 0;
    let mut name = || loop {
        let id = format!("__ort_export_{next}");
        next += 1;
        if names.insert(id.clone()) {
            return id;
        }
    };
    model.msg(7, |p| {
        p.text(2, "masked_native_graph");
        for input in &g.inputs {
            if let Some(value) = &input.constant {
                p.constant(&input.id, input.dtype, &input.shape, &bits(value));
            } else {
                p.value(11, &input.id, input.dtype, &input.shape);
            }
        }
        for &index in validated.order() {
            let n = &g.nodes[index];
            let args = n.inputs.iter().map(String::as_str).collect::<Vec<_>>();
            match &n.op {
                Op::IntegerBinary { op, .. } => {
                    let op = match op {
                        t::IntegerBinary::Add => "Add",
                        t::IntegerBinary::Sub => "Sub",
                        t::IntegerBinary::Mul => "Mul",
                        t::IntegerBinary::Div => "Div",
                        t::IntegerBinary::Rem => "Mod",
                        t::IntegerBinary::Min => "Min",
                        t::IntegerBinary::Max => "Max",
                    };
                    p.node(op, &args, &n.id, &[]);
                }
                Op::Compare { op } => {
                    let op = match op {
                        t::Compare::Eq => "Equal",
                        t::Compare::Ne => "Equal",
                        t::Compare::Lt => "Less",
                        t::Compare::Le => "LessOrEqual",
                        t::Compare::Gt => "Greater",
                        t::Compare::Ge => "GreaterOrEqual",
                    };
                    if matches!(n.op, Op::Compare { op: t::Compare::Ne }) {
                        let tmp = name();
                        p.node(op, &args, &tmp, &[]);
                        p.node("Not", &[&tmp], &n.id, &[]);
                    } else {
                        p.node(op, &args, &n.id, &[]);
                    }
                }
                Op::Logical { op } => p.node(
                    match op {
                        t::Logical::And => "And",
                        t::Logical::Or => "Or",
                        t::Logical::Xor => "Xor",
                    },
                    &args,
                    &n.id,
                    &[],
                ),
                Op::Not => p.node("Not", &args, &n.id, &[]),
                Op::Cast { to, .. } => p.node("Cast", &args, &n.id, &[Attr::Int("to", dtype(*to))]),
                Op::Reshape { shape } | Op::Broadcast { shape } => {
                    let size = name();
                    let dims = shape
                        .iter()
                        .flat_map(|&d| (d as i64).to_le_bytes())
                        .collect::<Vec<_>>();
                    p.constant(&size, DType::I64, &[shape.len()], &dims);
                    let op = if matches!(n.op, Op::Reshape { .. }) {
                        "Reshape"
                    } else {
                        "Expand"
                    };
                    p.node(op, &[args[0], &size], &n.id, &[]);
                }
                Op::Permute { axes } => p.node(
                    "Transpose",
                    &args,
                    &n.id,
                    &[Attr::Ints("perm", axes.iter().map(|&d| d as u64).collect())],
                ),
                Op::GatherNd { batch_dims } => p.node(
                    "GatherND",
                    &args,
                    &n.id,
                    &[Attr::Int("batch_dims", *batch_dims as u64)],
                ),
                Op::Gather { axis } => p.node(
                    "GatherElements",
                    &args,
                    &n.id,
                    &[Attr::Int("axis", *axis as u64)],
                ),
                Op::BoolReduceAxes { op, axes, keepdim } => {
                    let cast = name();
                    let reduced = name();
                    p.node("Cast", &args, &cast, &[Attr::Int("to", dtype(DType::I64))]);
                    p.node(
                        if matches!(op, t::BoolReduce::Any) {
                            "ReduceMax"
                        } else {
                            "ReduceMin"
                        },
                        &[&cast],
                        &reduced,
                        &[
                            Attr::Ints("axes", axes.iter().map(|&x| x as u64).collect()),
                            Attr::Int("keepdims", u64::from(*keepdim)),
                        ],
                    );
                    p.node(
                        "Cast",
                        &[&reduced],
                        &n.id,
                        &[Attr::Int("to", dtype(DType::Bool))],
                    );
                }
                _ => panic!("unhandled bounded export {:?}", n.op),
            }
        }
        for id in &g.outputs {
            let v = &validated.values()[id];
            p.value(12, id, v.dtype, &v.shape);
        }
    });
    model.0
}
fn fixture(lanes: usize, seed: usize) -> (Graph, VmapSpec, t::TensorSet) {
    let source = Graph {
        version: 1,
        inputs: vec![
            Input {
                id: "a".into(),
                shape: vec![3],
                dtype: DType::I64,
                constant: None,
            },
            Input {
                id: "b".into(),
                shape: vec![3],
                dtype: DType::I64,
                constant: None,
            },
            Input {
                id: "index".into(),
                shape: vec![2],
                dtype: DType::I64,
                constant: None,
            },
        ],
        nodes: vec![
            Node {
                id: "div".into(),
                op: Op::IntegerBinary {
                    op: t::IntegerBinary::Div,
                    overflow: t::Overflow::Checked,
                },
                inputs: vec!["a".into(), "b".into()],
            },
            Node {
                id: "gather".into(),
                op: Op::GatherAxis { axis: 0 },
                inputs: vec!["div".into(), "index".into()],
            },
        ],
        outputs: vec!["gather".into()],
    };
    let spec = VmapSpec {
        batch: lanes,
        input_axes: [
            ("a".into(), Some(0)),
            ("b".into(), Some(0)),
            ("index".into(), Some(0)),
        ]
        .into_iter()
        .collect(),
        output_axes: [("gather".into(), 1)].into_iter().collect(),
    };
    let mut a = vec![];
    let mut b = vec![];
    let mut ix = vec![];
    for i in 0..lanes {
        let p = (i + seed) % 5;
        a.extend([12 + seed as i64, if p == 1 { i64::MIN } else { 24 }, 36]);
        b.extend([if p == 0 { 0 } else { 3 }, if p == 1 { -1 } else { 6 }, 9]);
        ix.extend([
            0,
            if p == 2 {
                -1
            } else if p == 3 {
                4
            } else {
                2
            },
        ]);
    }
    let values = [
        (
            "a".into(),
            Literal {
                shape: vec![lanes, 3],
                data: Data::I64(a),
            },
        ),
        (
            "b".into(),
            Literal {
                shape: vec![lanes, 3],
                data: Data::I64(b),
            },
        ),
        (
            "index".into(),
            Literal {
                shape: vec![lanes, 2],
                data: Data::I64(ix),
            },
        ),
    ]
    .into_iter()
    .collect();
    (source, spec, values)
}
fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    assert_eq!(
        args.len(),
        4,
        "ORT-COMPARATOR AIXR-ONNX-CLI OUTPUT-DIRECTORY"
    );
    let dir = Path::new(&args[3]);
    std::fs::create_dir_all(dir).unwrap();
    let limits = t::Limits::default();
    let mut compared = 0;
    let mut cases = 0;
    for lanes in [1, 2, 3, 5, 7, 16, 31, 64] {
        for seed in 0..3 {
            let (source, spec, feeds) = fixture(lanes, seed);
            let plan = lower_masked(&source, &spec, true, true, &limits).unwrap();
            let graph = plan.graph();
            let model = dir.join(format!("mask-{lanes}-{seed}.onnx"));
            let input = dir.join(format!("mask-{lanes}-{seed}.axtb"));
            let output = dir.join(format!("ort-{lanes}-{seed}.axtb"));
            let native_output = dir.join(format!("aixr-{lanes}-{seed}.axtb"));
            std::fs::write(&model, export(graph)).unwrap();
            let feed_binary = feeds
                .iter()
                .map(|(id, v)| {
                    (
                        id.clone(),
                        t::BinaryLiteral {
                            dtype: v.data.dtype(),
                            shape: v.shape.clone(),
                            bytes: bits(&v.data),
                        },
                    )
                })
                .collect();
            std::fs::write(&input, t::encode_binary(&feed_binary, &limits).unwrap()).unwrap();
            let binary = t::decode_binary(&std::fs::read(&input).unwrap(), &limits).unwrap();
            let native = t::execute_binary(graph, &binary, &limits).unwrap();
            for (program, prefix, dest) in [
                (&args[1], None, &output),
                (&args[2], Some("run-typed-binary"), &native_output),
            ] {
                let mut c = std::process::Command::new(program);
                if let Some(p) = prefix {
                    c.arg(p);
                }
                let out = c.arg(&model).arg(&input).arg(dest).output().unwrap();
                assert!(
                    out.status.success(),
                    "{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let got = t::decode_binary(&std::fs::read(dest).unwrap(), &limits).unwrap();
                assert_eq!(got, native);
            }
            compared += native
                .values()
                .map(|x| x.bytes.len() / x.dtype.bytes())
                .sum::<usize>();
            cases += 1;
        }
    }
    println!("actual ORT and Aixr native same serialized mask ONNX: {cases} cases, {compared} exact scalar mask/output values in each reference path");
}
