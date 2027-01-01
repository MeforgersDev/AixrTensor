//! Real ONNX Runtime C runner; the fixture writer uses only a bounded
//! ModelProto subset and no Python/protobuf runtime. No ORT code is linked
//! into the native executor. Native and optimized graphs receive the same
//! exact binary inputs as the independent official runtime.
use aixr_opt::typed::optimize_typed;
use aixr_typed_graph as t;
use std::{
    path::{Path, PathBuf},
    process::Command,
};
type Enc = Vec<u8>;
fn var(mut n: u64) -> Enc {
    let mut out = vec![];
    while n >= 128 {
        out.push((n as u8) | 128);
        n >>= 7;
    }
    out.push(n as u8);
    out
}
fn int(f: u32, n: u64) -> Enc {
    [var(u64::from(f) << 3), var(n)].concat()
}
fn bytes(f: u32, b: &[u8]) -> Enc {
    [
        var((u64::from(f) << 3) | 2),
        var(b.len() as u64),
        b.to_vec(),
    ]
    .concat()
}
fn string(f: u32, s: &str) -> Enc {
    bytes(f, s.as_bytes())
}
fn message(f: u32, parts: Vec<Enc>) -> Enc {
    bytes(f, &parts.concat())
}
fn value(f: u32, name: &str, dtype: u64, shape: &[usize]) -> Enc {
    let dims = shape
        .iter()
        .map(|&n| message(1, vec![int(1, n as u64)]))
        .collect();
    message(
        f,
        vec![
            string(1, name),
            message(2, vec![message(1, vec![int(1, dtype), message(2, dims)])]),
        ],
    )
}
fn node(op: &str, inputs: &[&str], output: &str, axis: Option<usize>) -> Enc {
    let mut fields: Vec<_> = inputs.iter().map(|id| string(1, id)).collect();
    fields.extend([string(2, output), string(4, op)]);
    if let Some(axis) = axis {
        fields.push(message(
            5,
            vec![string(1, "axis"), int(3, axis as u64), int(20, 2)],
        ));
    }
    message(1, fields)
}
fn model(shape: &[usize], axis: Option<usize>) -> Enc {
    let parameters = axis.map_or_else(Vec::new, |a| vec![shape[a]]);
    let graph = message(
        7,
        vec![
            string(2, "aixr_linear_qdq"),
            node("QuantizeLinear", &["x", "s", "z"], "q", axis),
            node("DequantizeLinear", &["q", "s", "z"], "dq", axis),
            value(11, "x", 1, shape),
            value(11, "s", 1, &parameters),
            value(11, "z", 2, &parameters),
            value(12, "q", 2, shape),
            value(12, "dq", 1, shape),
        ],
    );
    [int(1, 7), message(8, vec![int(2, 13)]), graph].concat()
}
fn input(id: &str, shape: &[usize], dtype: t::DType) -> t::Input {
    t::Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype,
        constant: None,
    }
}
fn native(shape: &[usize], axis: Option<usize>) -> t::Graph {
    let params = axis.map_or_else(Vec::new, |a| vec![shape[a]]);
    t::Graph {
        version: 1,
        inputs: vec![
            input("x", shape, t::DType::F32),
            input("s", &params, t::DType::F32),
            input("z", &params, t::DType::U8),
        ],
        nodes: vec![
            t::Node {
                id: "q".into(),
                inputs: vec!["x".into(), "s".into(), "z".into()],
                op: t::Op::QuantizeLinearU8 { axis },
            },
            t::Node {
                id: "dq".into(),
                inputs: vec!["q".into(), "s".into(), "z".into()],
                op: t::Op::DequantizeLinearU8 { axis },
            },
        ],
        outputs: vec!["q".into(), "dq".into()],
    }
}
fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn lit(shape: &[usize], dtype: t::DType, bytes: Vec<u8>) -> t::BinaryLiteral {
    t::BinaryLiteral {
        shape: shape.to_vec(),
        dtype,
        bytes,
    }
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("aixr-qdq-reference-{}", std::process::id()));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn run_ort(exe: &Path, m: &Path, inputs: &Path, outputs: &Path) {
    let result = Command::new(exe)
        .args([m, inputs, outputs])
        .output()
        .expect("ORT C runner");
    assert!(
        result.status.success(),
        "actual ORT run failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
#[ignore = "requires official ONNX Runtime CPU 1.22.0 and independent C runner"]
fn actual_ort_u8_affine_quantize_dequantize_same_fixture() {
    let exe = PathBuf::from(
        std::env::var_os("AIXR_QDQ_ORT").expect("run tests/reference/run_qdq_ort.sh"),
    );
    let tmp = Temp::new();
    let m = tmp.join("model.onnx");
    let i = tmp.join("inputs.axtb");
    let o = tmp.join("outputs.axtb");
    let limits = t::Limits::default();
    let mut cases = 0;
    let mut scalars = 0;
    for (shape, axis) in [
        (vec![7, 17], None),
        (vec![5, 13], Some(1)),
        (vec![3, 7, 11], Some(0)),
        (vec![3, 7, 11], Some(1)),
        (vec![3, 7, 11], Some(2)),
    ] {
        let n = shape.iter().product::<usize>();
        let parameters = axis.map_or_else(Vec::new, |a| vec![shape[a]]);
        let channels = axis.map_or(1, |a| shape[a]);
        let trailing = axis.map_or(1, |a| shape[a + 1..].iter().product::<usize>());
        let g = native(&shape, axis);
        let plan = optimize_typed(&g, &limits, &Default::default()).unwrap();
        std::fs::write(&m, model(&shape, axis)).unwrap();
        for run in 0..6 {
            let scales: Vec<_> = (0..channels)
                .map(|c| 2f32.powi((c as i32 + run) % 10 - 5))
                .collect();
            let zeroes: Vec<_> = (0..channels)
                .map(|c| (c * 37 + run as usize * 19) % 256)
                .map(|z| z as u8)
                .collect();
            let channel = |i: usize| {
                if axis.is_some() {
                    i / trailing % channels
                } else {
                    0
                }
            };
            // Half-integer ratios and exact binary scales enable an
            // independently computed integer rounding oracle with no reuse
            // of float round_ties_even() from the implementation.
            let ratios: Vec<_> = (0..n)
                .map(|i| ((i * 719 + run as usize * 103) % 1501) as i32 - 750)
                .collect();
            let x: Vec<_> = ratios
                .iter()
                .enumerate()
                .map(|(i, &ratio)| ratio as f32 / 2. * scales[channel(i)])
                .collect();
            let q: Vec<_> = ratios
                .iter()
                .enumerate()
                .map(|(i, &ratio)| {
                    let floor = ratio.div_euclid(2);
                    let half = ratio.rem_euclid(2);
                    let rounded = floor + i32::from(half == 1 && floor % 2 != 0);
                    (rounded + i32::from(zeroes[channel(i)])).clamp(0, 255) as u8
                })
                .collect();
            let dq: Vec<_> = q
                .iter()
                .enumerate()
                .map(|(i, &code)| {
                    let c = channel(i);
                    (i16::from(code) - i16::from(zeroes[c])) as f32 * scales[c]
                })
                .collect();
            let feeds = t::BinaryTensorSet::from([
                ("x".into(), lit(&shape, t::DType::F32, float_bytes(&x))),
                (
                    "s".into(),
                    lit(&parameters, t::DType::F32, float_bytes(&scales)),
                ),
                ("z".into(), lit(&parameters, t::DType::U8, zeroes)),
            ]);
            let expected = t::BinaryTensorSet::from([
                ("q".into(), lit(&shape, t::DType::U8, q)),
                ("dq".into(), lit(&shape, t::DType::F32, float_bytes(&dq))),
            ]);
            let source = t::execute_binary(&g, &feeds, &limits).unwrap();
            let optimized = plan.execute_binary(&feeds, &limits).unwrap();
            assert_eq!(source, expected);
            assert_eq!(optimized, expected);
            std::fs::write(&i, t::encode_binary(&feeds, &limits).unwrap()).unwrap();
            run_ort(&exe, &m, &i, &o);
            let external = t::decode_binary(&std::fs::read(&o).unwrap(), &limits).unwrap();
            assert_eq!(
                external, expected,
                "same-model native/ORT divergence, shape {shape:?}, axis {axis:?}, run {run}"
            );
            scalars += n * 2;
            cases += 1;
        }
    }
    println!("actual ORT 1.22.0 CPU QDQ same-model: {cases} runs, {scalars} exact scalar/code outputs, independent integer ties-even oracle");
}
