use aixr_onnx::{import_typed, PlanLimits, ShapeBounds, TypedOnnxSession};
use aixr_typed_graph as tg;
use std::{
    collections::BTreeMap,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

type Enc = Vec<u8>;
fn var(mut n: u64) -> Enc {
    let mut v = vec![];
    while n >= 128 {
        v.push((n as u8) | 128);
        n >>= 7;
    }
    v.push(n as u8);
    v
}
fn int(f: u32, n: i64) -> Enc {
    let mut v = var(u64::from(f) << 3);
    v.extend(var(n as u64));
    v
}
fn bytes(f: u32, b: &[u8]) -> Enc {
    let mut v = var((u64::from(f) << 3) | 2);
    v.extend(var(b.len() as u64));
    v.extend_from_slice(b);
    v
}
fn msg(f: u32, v: Vec<Enc>) -> Enc {
    bytes(f, &v.concat())
}
fn s(f: u32, t: &str) -> Enc {
    bytes(f, t.as_bytes())
}
#[derive(Clone, Copy)]
enum D {
    N(i64),
    S(&'static str),
    Any,
}
fn value(f: u32, id: &str, dt: i64, shape: &[D]) -> Enc {
    let axes = shape
        .iter()
        .map(|d| {
            msg(
                1,
                match d {
                    D::N(n) => vec![int(1, *n)],
                    D::S(sy) => vec![s(2, sy)],
                    D::Any => vec![],
                },
            )
        })
        .collect();
    msg(
        f,
        vec![
            s(1, id),
            msg(2, vec![msg(1, vec![int(1, dt), msg(2, axes)])]),
        ],
    )
}
fn attr(id: &str, v: i64) -> Enc {
    msg(5, vec![s(1, id), int(20, 2), int(3, v)])
}
fn attrs(id: &str, v: &[i64]) -> Enc {
    msg(
        5,
        vec![
            s(1, id),
            int(20, 7),
            bytes(
                8,
                &v.iter().flat_map(|&x| var(x as u64)).collect::<Vec<_>>(),
            ),
        ],
    )
}
fn node(op: &str, ins: &[&str], out: &str, attrs: Vec<Enc>) -> Enc {
    let mut v: Vec<_> = ins.iter().map(|x| s(1, x)).collect();
    v.extend([s(2, out), s(4, op)]);
    v.extend(attrs);
    msg(1, v)
}
fn model(mut fields: Vec<Enc>) -> Enc {
    fields.push(s(2, "typed_dynamic"));
    [int(1, 7), msg(8, vec![int(2, 13)]), msg(7, fields)].concat()
}
fn initializer(id: &str, dtype: i64, shape: &[i64], payload: Vec<u8>) -> Enc {
    msg(
        5,
        vec![
            s(8, id),
            int(2, dtype),
            bytes(
                1,
                &shape
                    .iter()
                    .flat_map(|&x| var(x as u64))
                    .collect::<Vec<_>>(),
            ),
            bytes(9, &payload),
        ],
    )
}
fn b64(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn c64(id: &str, v: &[i64]) -> Enc {
    initializer(id, 7, &[v.len() as i64], b64(v))
}
fn fixture(with_nd: bool) -> Enc {
    let n = D::S("N");
    let dims = [n, D::N(3)];
    let picked = [n, D::N(2)];
    let mut f = vec![
        value(11, "A", 7, &dims),
        value(11, "B", 7, &[D::N(3)]),
        value(11, "IX", 7, &[D::N(2)]),
        value(11, "P", 9, &[n, D::N(1)]),
        value(11, "X", 1, &dims),
        value(11, "Y", 11, &dims),
        value(11, "U", 2, &dims),
        value(11, "I32", 6, &dims),
        initializer("zero", 7, &[], b64(&[0])),
        c64("reduce_axes", &[1]),
        c64("starts", &[-2]),
        c64("ends", &[i64::MAX]),
        c64("slice_axes", &[1]),
        c64("steps", &[1]),
        c64("unsq_axes", &[2]),
        node("Add", &["A", "B"], "sum", vec![]),
        node("Greater", &["sum", "zero"], "gt", vec![]),
        node("And", &["gt", "P"], "gate", vec![]),
        node("Where", &["gate", "sum", "A"], "chosen", vec![]),
        node(
            "Gather",
            &["chosen", "IX"],
            "gathered",
            vec![attr("axis", -1)],
        ),
        node("Shape", &["gathered"], "shape", vec![]),
        node("Reshape", &["gathered", "shape"], "reshape", vec![]),
        node(
            "Transpose",
            &["reshape"],
            "transposed",
            vec![attrs("perm", &[1, 0])],
        ),
        node(
            "ReduceSum",
            &["reshape", "reduce_axes"],
            "reduced",
            vec![attr("keepdims", 0)],
        ),
        node("Cast", &["gate"], "boolcast", vec![attr("to", 7)]),
        node(
            "Concat",
            &["reshape", "gathered"],
            "joined",
            vec![attr("axis", 0)],
        ),
        node("Max", &["chosen", "sum", "A"], "maximal", vec![]),
        node(
            "Slice",
            &["sum", "starts", "ends", "slice_axes", "steps"],
            "sliced",
            vec![],
        ),
        node("Unsqueeze", &["reshape", "unsq_axes"], "unsq", vec![]),
        node("Squeeze", &["unsq", "unsq_axes"], "sq", vec![]),
        node("Neg", &["X"], "Xneg", vec![]),
        node("Where", &["gate", "X", "Xneg"], "xout", vec![]),
        node("Abs", &["Y"], "Yabs", vec![]),
        node("Min", &["Y", "Yabs"], "yout", vec![]),
        node("Gather", &["U", "IX"], "uout", vec![attr("axis", 1)]),
        node("Cast", &["I32"], "i64cast", vec![attr("to", 7)]),
        node("Shape", &["X"], "xshape", vec![]),
        node("Expand", &["P", "xshape"], "expanded", vec![]),
        value(12, "gathered", 7, &picked),
        value(12, "shape", 7, &[D::N(2)]),
        value(12, "transposed", 7, &[D::N(2), n]),
        value(12, "reduced", 7, &[n]),
        value(12, "boolcast", 7, &dims),
        value(12, "joined", 7, &[D::Any, D::N(2)]),
        value(12, "maximal", 7, &dims),
        value(12, "sliced", 7, &picked),
        value(12, "sq", 7, &picked),
        value(12, "xout", 1, &dims),
        value(12, "yout", 11, &dims),
        value(12, "uout", 2, &picked),
        value(12, "expanded", 9, &dims),
        value(12, "i64cast", 7, &dims),
        value(13, "sum", 7, &dims),
    ];
    if with_nd {
        f.extend([
            initializer("ndix", 7, &[2, 2], b64(&[0, -1, -1, 0])),
            node("GatherND", &["chosen", "ndix"], "ndout", vec![]),
            value(12, "ndout", 7, &[D::N(2)]),
        ]);
    }
    model(f)
}
fn input(n: usize, variant: usize) -> tg::BinaryTensorSet {
    let a = (0..n * 3)
        .map(|i| {
            if i % 3 == 0 {
                9_007_199_254_740_993i64 + i as i64
            } else {
                -(i as i64) - 2 + variant as i64
            }
        })
        .collect::<Vec<_>>();
    let x = (0..n * 3)
        .map(|i| 0.25 * (i as f32 + 1.0))
        .collect::<Vec<_>>();
    let y = (0..n * 3)
        .map(|i| {
            if i % 2 == 0 {
                -0.5 * (i as f64 + 1.0)
            } else {
                0.5 * (i as f64 + 1.0)
            }
        })
        .collect::<Vec<_>>();
    let ix = if variant % 2 == 0 { [-1, 0] } else { [1, -3] };
    let bools = (0..n)
        .map(|i| ((i + variant) % 2 == 0) as u8)
        .collect::<Vec<_>>();
    let u = (0..n * 3)
        .map(|i| ((i * 7 + 129) % 256) as u8)
        .collect::<Vec<_>>();
    let i32s = (0..n * 3)
        .map(|i| {
            if i % 2 == 0 {
                i32::MIN + i as i32
            } else {
                i32::MAX - i as i32
            }
        })
        .collect::<Vec<_>>();
    let lit = |dtype, shape, bytes| tg::BinaryLiteral {
        dtype,
        shape,
        bytes,
    };
    [
        ("A", lit(tg::DType::I64, vec![n, 3], b64(&a))),
        ("B", lit(tg::DType::I64, vec![3], b64(&[1, -4, 5]))),
        ("IX", lit(tg::DType::I64, vec![2], b64(&ix))),
        ("P", lit(tg::DType::Bool, vec![n, 1], bools)),
        (
            "X",
            lit(
                tg::DType::F32,
                vec![n, 3],
                x.into_iter().flat_map(f32::to_le_bytes).collect(),
            ),
        ),
        (
            "Y",
            lit(
                tg::DType::F64,
                vec![n, 3],
                y.into_iter().flat_map(f64::to_le_bytes).collect(),
            ),
        ),
        ("U", lit(tg::DType::U8, vec![n, 3], u)),
        (
            "I32",
            lit(
                tg::DType::I32,
                vec![n, 3],
                i32s.into_iter().flat_map(i32::to_le_bytes).collect(),
            ),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}
fn ints(v: &tg::BinaryLiteral) -> Vec<i64> {
    assert_eq!(v.dtype, tg::DType::I64);
    v.bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| i64::from_le_bytes(*x))
        .collect()
}
fn oracle(input: &tg::BinaryTensorSet, out: &tg::BinaryTensorSet, n: usize, with_nd: bool) {
    let a = ints(&input["A"]);
    let b = ints(&input["B"]);
    let ix = ints(&input["IX"]);
    let mut chosen = vec![];
    let mut selected = vec![];
    let mut expected_gate = vec![];
    let mut sums = vec![];
    let mut sliced = vec![];
    let mut maxima = vec![];
    let mut xout = vec![];
    let mut yout = vec![];
    let x = input["X"]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect::<Vec<_>>();
    let y = input["Y"]
        .bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_le_bytes(*x))
        .collect::<Vec<_>>();
    let mut uout = vec![];
    for r in 0..n {
        for (c, &bc) in b.iter().enumerate().take(3) {
            let j = r * 3 + c;
            let sum = a[j] + bc;
            let gate = sum > 0 && input["P"].bytes[r] == 1;
            let v = if gate { sum } else { a[j] };
            expected_gate.push(i64::from(gate));
            chosen.push(v);
            maxima.push(v.max(sum).max(a[j]));
            if c >= 1 {
                sliced.push(sum);
            }
            xout.extend((if gate { x[j] } else { -x[j] }).to_le_bytes());
            yout.extend(y[j].min(y[j].abs()).to_le_bytes());
        }
        for &i in &ix {
            let i = (if i < 0 { i + 3 } else { i }) as usize;
            selected.push(chosen[r * 3 + i]);
            uout.push(input["U"].bytes[r * 3 + i]);
        }
        sums.push(selected[r * 2] + selected[r * 2 + 1]);
    }
    assert_eq!(ints(&out["gathered"]), selected);
    assert_eq!(ints(&out["sq"]), selected);
    assert_eq!(
        ints(&out["joined"]),
        [selected.clone(), selected.clone()].concat()
    );
    let transposed = (0..2)
        .flat_map(|c| (0..n).map(|r| selected[r * 2 + c]).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    assert_eq!(ints(&out["transposed"]), transposed);
    assert_eq!(out["transposed"].shape, [2, n]);
    assert_eq!(ints(&out["shape"]), vec![n as i64, 2]);
    assert_eq!(ints(&out["reduced"]), sums);
    assert_eq!(ints(&out["boolcast"]), expected_gate);
    assert_eq!(ints(&out["sliced"]), sliced);
    assert_eq!(ints(&out["maximal"]), maxima);
    assert_eq!(out["xout"].bytes, xout);
    assert_eq!(out["yout"].bytes, yout);
    assert_eq!(out["uout"].bytes, uout);
    let exp = input["P"]
        .bytes
        .iter()
        .flat_map(|&p| [p; 3])
        .collect::<Vec<_>>();
    assert_eq!(out["expanded"].bytes, exp);
    let i32c = input["I32"]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| i64::from(i32::from_le_bytes(*x)))
        .collect::<Vec<_>>();
    assert_eq!(ints(&out["i64cast"]), i32c);
    if with_nd {
        assert_eq!(ints(&out["ndout"]), vec![chosen[2], chosen[(n - 1) * 3]]);
    }
}
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-typed-dynamic-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn run_case(ort: Option<&str>) -> usize {
    let l = tg::Limits::default();
    let t = Temp::new();
    let path = t.0.join("m.onnx");
    let binary = t.0.join("i.axtb");
    let expected = t.0.join("o.axtb");
    let mut count = 0;
    for with_nd in [false, true] {
        let model = fixture(with_nd);
        std::fs::write(&path, &model).unwrap();
        let parsed = import_typed(&model, &l).unwrap();
        let mut s = TypedOnnxSession::new(
            parsed,
            [(
                "N".into(),
                ShapeBounds {
                    min: if with_nd { 1 } else { 0 },
                    max: 8,
                },
            )]
            .into_iter()
            .collect(),
            PlanLimits {
                max_plans: 2,
                max_retained_logical_bytes: 5_000_000,
            },
        )
        .unwrap();
        let cases = if with_nd {
            vec![1, 3, 1, 5, 3, 5]
        } else {
            vec![0, 2, 2, 4, 0, 4]
        };
        for (variant, n) in cases.into_iter().enumerate() {
            let input = input(n, variant);
            let out = s.run_binary(&input).unwrap();
            oracle(&input, &out, n, with_nd);
            count += out
                .values()
                .map(|v| v.bytes.len() / v.dtype.bytes())
                .sum::<usize>();
            if let Some(ort) = ort {
                std::fs::write(&binary, tg::encode_binary(&input, &l).unwrap()).unwrap();
                let run = Command::new(ort)
                    .arg(&path)
                    .arg(&binary)
                    .arg(&expected)
                    .output()
                    .unwrap();
                assert!(
                    run.status.success(),
                    "{}",
                    String::from_utf8_lossy(&run.stderr)
                );
                let reference = tg::decode_binary(&std::fs::read(&expected).unwrap(), &l).unwrap();
                assert_eq!(
                    out, reference,
                    "same native and ORT fixture N={n},nd={with_nd}"
                );
            }
        }
        assert!(s.stats().hits >= 2);
        assert_eq!(s.stats().resident_plans, 2);
        assert!(s.stats().evictions > 0);
        let before = s.stats();
        let _bad = s.run_binary(&input(9, 0)).unwrap_err();
        assert_eq!(s.stats().resident_plans, before.resident_plans);
        assert_eq!(
            s.stats().retained_logical_bytes,
            before.retained_logical_bytes
        );
        let mut bad = input(1, 0);
        bad.get_mut("P").unwrap().shape = vec![2, 1];
        bad.get_mut("P").unwrap().bytes = vec![0, 1];
        assert!(s.run_binary(&bad).is_err());
        s.clear();
        assert_eq!(s.stats().retained_logical_bytes, 0);
    }
    count
}
#[test]
fn actual_typed_dynamic_native_and_ort() {
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let n = run_case(ort.as_deref());
    eprintln!("typed native symbolic plan, independent oracle {n} exact scalars; actual ORT comparison {}",if ort.is_some(){"PASS same bytes"}else{"NOT_RUN (optional driver)"});
}
#[test]
fn typed_native_cli_and_bad_shapes() {
    let l = tg::Limits::default();
    let t = Temp::new();
    let path = t.0.join("m.onnx");
    let data = t.0.join("i.axtb");
    let output = t.0.join("o.axtb");
    let model = fixture(true);
    std::fs::write(&path, &model).unwrap();
    let input = input(3, 0);
    std::fs::write(&data, tg::encode_binary(&input, &l).unwrap()).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_aixr-onnx"))
        .arg("run-typed-binary")
        .arg(&path)
        .arg(&data)
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    oracle(
        &input,
        &tg::decode_binary(&std::fs::read(&output).unwrap(), &l).unwrap(),
        3,
        true,
    );
    let malformed = model[..model.len() - 1].to_vec();
    assert!(import_typed(&malformed, &l).is_err());
    let small = tg::Limits {
        max_edges: 2,
        ..l.clone()
    };
    assert!(import_typed(&model, &small).is_err());
    // Valid graph metadata but bad runtime coordinate is rejected, not clamped.
    let parsed = import_typed(&model, &l).unwrap();
    let mut s = TypedOnnxSession::new(parsed, BTreeMap::new(), PlanLimits::default()).unwrap();
    let mut bad = input.clone();
    bad.get_mut("IX").unwrap().bytes = b64(&[-4, 1]);
    assert!(s.run_binary(&bad).is_err());
    let mut bad = input;
    bad.get_mut("IX").unwrap().bytes = b64(&[i64::MAX, 1]);
    assert!(s.run_binary(&bad).is_err());
}
#[test]
fn input_symbol_range_and_frozen_opset_validation() {
    let l = tg::Limits::default();
    let m = fixture(false);
    let parsed = import_typed(&m, &l).unwrap();
    assert!(TypedOnnxSession::new(
        parsed,
        [("absent".into(), ShapeBounds { min: 0, max: 1 })]
            .into_iter()
            .collect(),
        PlanLimits::default()
    )
    .is_err());
    let wrong = model(vec![
        value(11, "A", 7, &[D::N(1)]),
        node("Identity", &["A"], "B", vec![]),
        value(12, "B", 7, &[D::N(2)]),
    ]);
    let parsed = import_typed(&wrong, &l).unwrap();
    let mut s = TypedOnnxSession::new(parsed, BTreeMap::new(), PlanLimits::default()).unwrap();
    assert!(s
        .run_binary(
            &[(
                "A".into(),
                tg::BinaryLiteral {
                    shape: vec![1],
                    dtype: tg::DType::I64,
                    bytes: b64(&[1])
                }
            )]
            .into_iter()
            .collect()
        )
        .is_err());
}
fn graph_attr(name: &str, mut body: Vec<Enc>) -> Enc {
    body.push(s(2, name));
    msg(5, vec![s(1, name), int(20, 5), msg(6, body)])
}
fn control_fixture(invalid_shape: bool) -> Vec<u8> {
    let d = [D::N(2)];
    let then = vec![
        node("Identity", &["Start"], "good", vec![]),
        value(12, "good", 7, &d),
    ];
    let bad = [D::N(if invalid_shape { 1 } else { 2 })];
    let ix = if invalid_shape {
        vec![99]
    } else {
        vec![99, 99]
    };
    let otherwise = vec![
        c64("bad_ix", &ix),
        node("Gather", &["Start", "bad_ix"], "bad", vec![attr("axis", 0)]),
        value(12, "bad", 7, &bad),
    ];
    let loop_add = vec![
        node("Add", &["state", "step"], "added", vec![]),
        value(12, "added", 7, &d),
    ];
    let loop_sub = vec![
        node("Sub", &["state", "step"], "subbed", vec![]),
        value(12, "subbed", 7, &d),
    ];
    let body = vec![
        value(11, "iter", 7, &[]),
        value(11, "keep_in", 9, &[]),
        value(11, "state", 7, &d),
        node(
            "If",
            &["Choose"],
            "next_state",
            vec![
                graph_attr("then_branch", loop_add),
                graph_attr("else_branch", loop_sub),
            ],
        ),
        node("Less", &["iter", "Limit"], "continue", vec![]),
        value(12, "continue", 9, &[]),
        value(12, "next_state", 7, &d),
    ];
    model(vec![
        value(11, "Take", 9, &[]),
        value(11, "Choose", 9, &[]),
        value(11, "Cond", 9, &[]),
        value(11, "Trip", 7, &[]),
        value(11, "Limit", 7, &[]),
        value(11, "Start", 7, &d),
        c64("step", &[3, 7]),
        node(
            "If",
            &["Take"],
            "initial",
            vec![
                graph_attr("then_branch", then),
                graph_attr("else_branch", otherwise),
            ],
        ),
        node(
            "Loop",
            &["Trip", "Cond", "initial"],
            "final",
            vec![graph_attr("body", body)],
        ),
        value(12, "final", 7, &d),
    ])
}
fn control_input(take: bool, choose: bool, cond: bool, trip: i64, lim: i64) -> tg::BinaryTensorSet {
    let boolean = |v| tg::BinaryLiteral {
        dtype: tg::DType::Bool,
        shape: vec![],
        bytes: vec![u8::from(v)],
    };
    let integer = |v: i64| tg::BinaryLiteral {
        dtype: tg::DType::I64,
        shape: vec![],
        bytes: v.to_le_bytes().to_vec(),
    };
    [
        ("Take", boolean(take)),
        ("Choose", boolean(choose)),
        ("Cond", boolean(cond)),
        ("Trip", integer(trip)),
        ("Limit", integer(lim)),
        (
            "Start",
            tg::BinaryLiteral {
                dtype: tg::DType::I64,
                shape: vec![2],
                bytes: b64(&[9_007_199_254_740_993, -13]),
            },
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v))
    .collect()
}
#[test]
fn control_if_loop_native_and_ort() {
    let l = tg::Limits::default();
    let t = Temp::new();
    let m = control_fixture(false);
    let path = t.0.join("region.onnx");
    let binary = t.0.join("region.axtb");
    let expected = t.0.join("region-ort.axtb");
    std::fs::write(&path, &m).unwrap();
    let control = aixr_onnx::import_control(
        &m,
        &l,
        aixr_onnx::RegionLimits {
            max_loop_iterations: 16,
            ..Default::default()
        },
    )
    .unwrap();
    // Native graph-v1 typed import intentionally rejects control flow rather
    // than eager-executing both branches.
    assert!(import_typed(&m, &l).is_err());
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut values = 0;
    for (choose, cond, trip, lim) in [
        (true, true, 5, 2),
        (false, true, 7, 1),
        (true, false, 7, 5),
        (false, true, 0, 0),
        (true, true, 5, -1),
        (false, true, 2, 10),
    ] {
        let input = control_input(true, choose, cond, trip, lim);
        let report = control.run_binary(&input).unwrap();
        let mut i = 0i64;
        let mut active = cond;
        let mut a = 9_007_199_254_740_993i64;
        let mut b = -13i64;
        while i < trip && active {
            if choose {
                a += 3;
                b += 7;
            } else {
                a -= 3;
                b -= 7;
            }
            active = i < lim;
            i += 1;
        }
        assert_eq!(ints(&report.outputs["final"]), [a, b]);
        values += 2;
        assert_eq!(report.trace.loop_iterations, i as u64);
        assert_eq!(
            report.trace.then_branches,
            1 + if choose { i as u64 } else { 0 }
        );
        assert_eq!(
            report.trace.else_branches,
            if choose { 0 } else { i as u64 }
        );
        assert_eq!(report.trace.native_stages, 1 + 2 * i as u64);
        assert!(report.validated_worst_case_stages >= report.trace.native_stages);
        if let Some(ort) = &ort {
            std::fs::write(&binary, tg::encode_binary(&input, &l).unwrap()).unwrap();
            let run = Command::new(ort)
                .arg(&path)
                .arg(&binary)
                .arg(&expected)
                .output()
                .unwrap();
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
            assert_eq!(
                report.outputs,
                tg::decode_binary(&std::fs::read(&expected).unwrap(), &l).unwrap()
            );
        }
    }
    // Unselected invalid Gather is never run; selected invalid branch
    // errors rather than hiding the failure.
    assert!(control
        .run_binary(&control_input(false, true, true, 3, 2))
        .is_err());
    assert!(control
        .run_binary(&control_input(true, true, true, 17, 2))
        .is_err());
    assert!(control
        .run_binary(&control_input(true, true, true, -1, 2))
        .is_err());
    // Untaken branch is still shape checked. A mismatched region cannot run.
    let wrong = aixr_onnx::import_control(&control_fixture(true), &l, Default::default()).unwrap();
    assert!(wrong
        .run_binary(&control_input(true, true, true, 2, 2))
        .is_err());
    let small = aixr_onnx::import_control(
        &m,
        &l,
        aixr_onnx::RegionLimits {
            max_native_stages: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(small
        .run_binary(&control_input(true, true, false, 0, 0))
        .is_err());
    assert!(aixr_onnx::import_control(
        &m,
        &l,
        aixr_onnx::RegionLimits {
            max_depth: 1,
            ..Default::default()
        }
    )
    .is_err());
    let input = control_input(true, true, true, 2, 5);
    std::fs::write(&binary, tg::encode_binary(&input, &l).unwrap()).unwrap();
    let cli_out = t.0.join("region-cli.axtb");
    let run = Command::new(env!("CARGO_BIN_EXE_aixr-onnx"))
        .arg("run-control")
        .arg(&path)
        .arg(&binary)
        .arg(&cli_out)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        tg::decode_binary(&std::fs::read(&cli_out).unwrap(), &l).unwrap(),
        control.run_binary(&input).unwrap().outputs
    );
    eprintln!("actual native nested If/Loop control: {values} exact independently checked values, reference ORT {}",if ort.is_some(){"PASS"}else{"NOT_RUN"});
}

fn numeric_bytes(dtype: tg::DType, values: &[i64]) -> Vec<u8> {
    let mut bytes = vec![];
    for &v in values {
        match dtype {
            tg::DType::F32 => bytes.extend((v as f32).to_le_bytes()),
            tg::DType::F64 => bytes.extend((v as f64).to_le_bytes()),
            tg::DType::I32 => bytes.extend((v as i32).to_le_bytes()),
            tg::DType::I64 => bytes.extend(v.to_le_bytes()),
            tg::DType::U8 => bytes.push(v as u8),
            tg::DType::Bool => bytes.push(u8::from(v != 0)),
        }
    }
    bytes
}
fn onnx_type(dt: tg::DType) -> i64 {
    match dt {
        tg::DType::F32 => 1,
        tg::DType::F64 => 11,
        tg::DType::I32 => 6,
        tg::DType::I64 => 7,
        tg::DType::U8 => 2,
        tg::DType::Bool => 9,
    }
}
fn tensor_nums(dt: tg::DType, shape: Vec<usize>, v: &[i64]) -> tg::BinaryLiteral {
    assert_eq!(shape.iter().product::<usize>(), v.len());
    tg::BinaryLiteral {
        dtype: dt,
        shape,
        bytes: numeric_bytes(dt, v),
    }
}
fn source_nums(dt: tg::DType, shape: &[usize]) -> (tg::BinaryLiteral, Vec<i64>) {
    let values = (0..shape.iter().product::<usize>())
        .map(|i| {
            let v = ((i * 13 + 7) % 31) as i64;
            match dt {
                tg::DType::U8 => v,
                tg::DType::I64 => 9_007_199_254_740_993 + v - 15,
                _ => v - 15,
            }
        })
        .collect::<Vec<_>>();
    (tensor_nums(dt, shape.to_vec(), &values), values)
}
/// Independent reduction oracle: enumerate every flat input coordinate,
/// accumulate into retained-axis lanes using only scalar integers. Floating
/// fixtures contain small exactly representable integers; the I64 fixture
/// deliberately exceeds exact f64 integer precision.
fn reduction_oracle(
    dt: tg::DType,
    shape: &[usize],
    data: &[i64],
    axes: &[usize],
    keepdim: bool,
    op: &str,
) -> tg::BinaryLiteral {
    let mut output = vec![];
    for (axis, &dim) in shape.iter().enumerate() {
        if axes.contains(&axis) {
            if keepdim {
                output.push(1);
            }
        } else {
            output.push(dim);
        }
    }
    let count = output.iter().product::<usize>();
    let mut lanes = vec![None::<i64>; count];
    for (flat, &value) in data.iter().enumerate() {
        let mut rest = flat;
        let mut coord = vec![0; shape.len()];
        for (axis, &dim) in shape.iter().enumerate().rev() {
            coord[axis] = rest % dim;
            rest /= dim;
        }
        let index = shape.iter().enumerate().fold(0, |n, (i, &d)| {
            if axes.contains(&i) {
                n
            } else {
                n * d + coord[i]
            }
        });
        lanes[index] = Some(match (lanes[index], op) {
            (None, _) => value,
            (Some(x), "ReduceMax") => x.max(value),
            (Some(x), "ReduceMin") => x.min(value),
            (Some(x), "ReduceSum") => x.wrapping_add(value),
            _ => unreachable!(),
        });
    }
    let mut bytes = vec![];
    for value in lanes {
        if let Some(v) = value {
            bytes.extend(numeric_bytes(dt, &[v]));
        } else if op == "ReduceSum" {
            bytes.extend(numeric_bytes(dt, &[0]));
        } else {
            let is_min = op == "ReduceMin";
            match dt {
                tg::DType::F32 => bytes.extend(
                    (if is_min {
                        f32::INFINITY
                    } else {
                        f32::NEG_INFINITY
                    })
                    .to_le_bytes(),
                ),
                tg::DType::F64 => bytes.extend(
                    (if is_min {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    })
                    .to_le_bytes(),
                ),
                tg::DType::I32 => {
                    bytes.extend((if is_min { i32::MAX } else { i32::MIN }).to_le_bytes())
                }
                tg::DType::I64 => {
                    bytes.extend((if is_min { i64::MAX } else { i64::MIN }).to_le_bytes())
                }
                tg::DType::U8 => bytes.push(if is_min { 255 } else { 0 }),
                _ => unreachable!(),
            }
        }
    }
    tg::BinaryLiteral {
        dtype: dt,
        shape: output,
        bytes,
    }
}
fn reference_case(driver: &str, model: &[u8], input: &tg::BinaryTensorSet) -> tg::BinaryTensorSet {
    let temp = Temp::new();
    let onnx = temp.0.join("model.onnx");
    let i = temp.0.join("input.axtb");
    let o = temp.0.join("output.axtb");
    let l = tg::Limits::default();
    std::fs::write(&onnx, model).unwrap();
    std::fs::write(&i, tg::encode_binary(input, &l).unwrap()).unwrap();
    let r = Command::new(driver)
        .arg(onnx)
        .arg(i)
        .arg(&o)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "ORT: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    tg::decode_binary(&std::fs::read(o).unwrap(), &l).unwrap()
}
/// Require a specific upstream implementation/schema rejection; never turn
/// an arbitrary ORT invocation failure into a passing comparison.
fn reference_rejects(driver: &str, model: &[u8], input: &tg::BinaryTensorSet, reason: &str) {
    let temp = Temp::new();
    let onnx = temp.0.join("model.onnx");
    let i = temp.0.join("input.axtb");
    let o = temp.0.join("output.axtb");
    std::fs::write(&onnx, model).unwrap();
    std::fs::write(
        &i,
        tg::encode_binary(input, &tg::Limits::default()).unwrap(),
    )
    .unwrap();
    let r = Command::new(driver)
        .arg(onnx)
        .arg(i)
        .arg(&o)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(
        !r.status.success() && stderr.contains(reason),
        "unexpected ORT rejection: {stderr}"
    );
}
fn axis_tensor(axes: &[i64]) -> tg::BinaryLiteral {
    tensor_nums(tg::DType::I64, vec![axes.len()], axes)
}
fn dynamic_sum_fixture(
    dt: tg::DType,
    rank: usize,
    keepdim: bool,
    noop: bool,
    out_rank: usize,
) -> Enc {
    model(vec![
        value(11, "X", onnx_type(dt), &vec![D::Any; rank]),
        value(11, "AX", 7, &[D::Any]),
        node(
            "ReduceSum",
            &["X", "AX"],
            "Y",
            vec![
                attr("keepdims", i64::from(keepdim)),
                attr("noop_with_empty_axes", i64::from(noop)),
            ],
        ),
        // The same metadata vector also has a true data consumer. It must
        // not become an overridable or synthesized constant in the graph.
        node("Identity", &["AX"], "ECHO", vec![]),
        value(12, "Y", onnx_type(dt), &vec![D::Any; out_rank]),
        value(12, "ECHO", 7, &[D::Any]),
    ])
}
#[test]
fn dynamic_reduce_sum_axes_value_cache_native_and_ort() {
    let l = tg::Limits::default();
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut scalars = 0;
    let mut matched = 0;
    let mut documented_differences = 0;
    for dt in [
        tg::DType::F32,
        tg::DType::F64,
        tg::DType::I32,
        tg::DType::I64,
    ] {
        for noop in [false, true] {
            let bytes = dynamic_sum_fixture(dt, 3, true, noop, 3);
            let m = import_typed(&bytes, &l).unwrap();
            let mut s = TypedOnnxSession::new(
                m,
                Default::default(),
                PlanLimits {
                    max_plans: 4,
                    max_retained_logical_bytes: 1_000_000,
                },
            )
            .unwrap();
            for shape in [[2, 3, 4], [2, 0, 4], [0, 0, 3], [1, 1, 1], [3, 2, 1]] {
                let (x, data) = source_nums(dt, &shape);
                for axes in [
                    vec![0],
                    vec![1],
                    vec![-1],
                    vec![0, 2],
                    vec![],
                    vec![0, 1, 2],
                    vec![-3, -1],
                    vec![1],
                    vec![0],
                ] {
                    let canonical = if axes.is_empty() && !noop {
                        vec![0, 1, 2]
                    } else {
                        axes.iter()
                            .map(|&v| if v < 0 { v + 3 } else { v } as usize)
                            .collect()
                    };
                    let input = [("X".into(), x.clone()), ("AX".into(), axis_tensor(&axes))]
                        .into_iter()
                        .collect::<tg::BinaryTensorSet>();
                    let native = s.run_binary(&input).unwrap();
                    let expected =
                        reduction_oracle(dt, &shape, &data, &canonical, true, "ReduceSum");
                    assert_eq!(
                        native["Y"], expected,
                        "{dt:?} {shape:?} {axes:?} noop={noop}"
                    );
                    assert_eq!(native["ECHO"], input["AX"]);
                    scalars += expected.bytes.len() / dt.bytes() + axes.len();
                    if let Some(driver) = &ort {
                        // ORT 1.22's early empty-set branch uses raw unnormalized
                        // axes and ignores noop_with_empty_axes. Compare exactly
                        // when applicable; explicitly verify that known divergence
                        // rather than silently teaching native code the wrong spec.
                        let reference = reference_case(driver, &bytes, &input);
                        if shape.contains(&0)
                            && (axes.iter().any(|&v| v < 0) || (axes.is_empty() && noop))
                        {
                            let raw_axes = if axes.is_empty() {
                                vec![0, 1, 2]
                            } else {
                                axes.iter()
                                    .filter(|&&v| v >= 0)
                                    .map(|&v| v as usize)
                                    .collect()
                            };
                            assert_eq!(
                                reference["Y"],
                                reduction_oracle(dt, &shape, &data, &raw_axes, true, "ReduceSum")
                            );
                            documented_differences += usize::from(reference["Y"] != expected);
                            if reference == native {
                                matched += 1;
                            }
                        } else {
                            assert_eq!(reference, native);
                            matched += 1;
                        }
                    }
                }
                // With identical shapes and vector length, different axis
                // values must create different executable plans rather than
                // erroneously reusing a prior shape-key hit. Repeated values
                // must hit the cache and retain exact output semantics.
                let i0 = [("X".into(), x.clone()), ("AX".into(), axis_tensor(&[0]))]
                    .into_iter()
                    .collect();
                let i1 = [("X".into(), x.clone()), ("AX".into(), axis_tensor(&[1]))]
                    .into_iter()
                    .collect();
                s.run_binary(&i0).unwrap();
                s.run_binary(&i1).unwrap();
                let before = s.stats();
                s.run_binary(&i0).unwrap();
                s.run_binary(&i1).unwrap();
                assert_eq!(s.stats().hits - before.hits, 2);
                for invalid in [
                    vec![-4],
                    vec![3],
                    vec![0, -3],
                    vec![i64::MIN],
                    vec![i64::MAX],
                    vec![0; l.max_rank + 1],
                ] {
                    let bad = [
                        ("X".into(), x.clone()),
                        ("AX".into(), axis_tensor(&invalid)),
                    ]
                    .into_iter()
                    .collect();
                    let before = s.stats();
                    assert!(s.run_binary(&bad).is_err());
                    assert_eq!(s.stats().resident_plans, before.resident_plans);
                    assert_eq!(
                        s.stats().retained_logical_bytes,
                        before.retained_logical_bytes
                    );
                }
                let mut malformed = i0;
                malformed.get_mut("AX").unwrap().bytes.pop();
                assert!(s.run_binary(&malformed).is_err());
                assert!(s.stats().resident_plans <= 4);
            }
            assert!(s.stats().evictions > 0);
        }
        let bytes = dynamic_sum_fixture(dt, 2, false, false, 1);
        let mut s = TypedOnnxSession::new(
            import_typed(&bytes, &l).unwrap(),
            Default::default(),
            Default::default(),
        )
        .unwrap();
        let (x, data) = source_nums(dt, &[3, 2]);
        for axes in [vec![0], vec![1], vec![-1]] {
            let input = [("X".into(), x.clone()), ("AX".into(), axis_tensor(&axes))]
                .into_iter()
                .collect();
            let native = s.run_binary(&input).unwrap();
            let canonical = if axes == [0] { 0 } else { 1 };
            assert_eq!(
                native["Y"],
                reduction_oracle(dt, &[3, 2], &data, &[canonical], false, "ReduceSum")
            );
            if let Some(driver) = &ort {
                assert_eq!(reference_case(driver, &bytes, &input), native);
                matched += 1;
            }
            scalars += native["Y"].bytes.len() / dt.bytes() + 1;
        }
        // Unconstrained output rank is intentionally unsupported in this
        // ONNX profile; an invalid all-axis request cannot complete a plan
        // whose declared rank is one.
        let bad = [("X".into(), x), ("AX".into(), axis_tensor(&[]))]
            .into_iter()
            .collect();
        assert!(s.run_binary(&bad).is_err());
    }
    // Scalar ReduceSum with absent axes, and scalar runtime axes vector.
    let model = dynamic_sum_fixture(tg::DType::F32, 0, false, false, 0);
    let mut s = TypedOnnxSession::new(
        import_typed(&model, &l).unwrap(),
        Default::default(),
        Default::default(),
    )
    .unwrap();
    let i = [
        ("X".into(), tensor_nums(tg::DType::F32, vec![], &[-9])),
        ("AX".into(), axis_tensor(&[])),
    ]
    .into_iter()
    .collect::<tg::BinaryTensorSet>();
    assert_eq!(s.run_binary(&i).unwrap()["Y"], i["X"]);
    if let Some(driver) = &ort {
        assert_eq!(
            reference_case(driver, &model, &i),
            s.run_binary(&i).unwrap()
        );
        matched += 1;
    }
    // Explicit no-op preserves raw IEEE payloads and signed-zero bits on
    // the binary entry point, and graph export rejects unguarded value keys.
    let model = dynamic_sum_fixture(tg::DType::F32, 1, true, true, 1);
    let m = import_typed(&model, &l).unwrap();
    assert!(m
        .specialize(&tg::TensorSet::new(), &Default::default())
        .is_err());
    let mut s = TypedOnnxSession::new(m, Default::default(), Default::default()).unwrap();
    let raw = [0x80000000u32, 0x7fc12345, 0xff800000, 0x7f800000, 1]
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let i = [
        (
            "X".into(),
            tg::BinaryLiteral {
                dtype: tg::DType::F32,
                shape: vec![5],
                bytes: raw,
            },
        ),
        ("AX".into(), axis_tensor(&[])),
    ]
    .into_iter()
    .collect::<tg::BinaryTensorSet>();
    assert_eq!(s.run_binary(&i).unwrap()["Y"], i["X"]);
    if let Some(driver) = &ort {
        assert_eq!(
            reference_case(driver, &model, &i),
            s.run_binary(&i).unwrap()
        );
        matched += 1;
    }
    eprintln!("ONX01 dynamic sum PASS: {scalars} explicit independent numerical outputs; ORT matched {matched} same-file runs, documented empty-path discrepancies {documented_differences}");
}

#[test]
fn dynamic_extrema_identity_and_strict_contract_native_and_ort() {
    let l = tg::Limits::default();
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut count = 0;
    let mut matched = 0;
    let mut divergences = 0;
    for dt in [
        tg::DType::F32,
        tg::DType::F64,
        tg::DType::I32,
        tg::DType::I64,
        tg::DType::U8,
    ] {
        for keepdim in [false, true] {
            for axes in [vec![0], vec![1], vec![-1], vec![0, 2], vec![], vec![-3, -1]] {
                let canonical: Vec<_> = if axes.is_empty() {
                    vec![0, 1, 2]
                } else {
                    axes.iter()
                        .map(|v| if *v < 0 { v + 3 } else { *v } as usize)
                        .collect()
                };
                let out_rank = if keepdim { 3 } else { 3 - canonical.len() };
                let bytes = model(vec![
                    value(11, "X", onnx_type(dt), &[D::Any, D::Any, D::Any]),
                    node(
                        "ReduceMax",
                        &["X"],
                        "MAX",
                        vec![attrs("axes", &axes), attr("keepdims", i64::from(keepdim))],
                    ),
                    node(
                        "ReduceMin",
                        &["X"],
                        "MIN",
                        vec![attrs("axes", &axes), attr("keepdims", i64::from(keepdim))],
                    ),
                    value(12, "MAX", onnx_type(dt), &vec![D::Any; out_rank]),
                    value(12, "MIN", onnx_type(dt), &vec![D::Any; out_rank]),
                ]);
                let mut session = TypedOnnxSession::new(
                    import_typed(&bytes, &l).unwrap(),
                    Default::default(),
                    Default::default(),
                )
                .unwrap();
                for shape in [[2, 3, 4], [2, 0, 4], [0, 0, 3], [1, 1, 1]] {
                    let (x, data) = source_nums(dt, &shape);
                    let input = [("X".into(), x)].into_iter().collect();
                    let native = session.run_binary(&input).unwrap();
                    assert_eq!(
                        native["MAX"],
                        reduction_oracle(dt, &shape, &data, &canonical, keepdim, "ReduceMax")
                    );
                    assert_eq!(
                        native["MIN"],
                        reduction_oracle(dt, &shape, &data, &canonical, keepdim, "ReduceMin")
                    );
                    count += 2 * native["MAX"].bytes.len() / dt.bytes();
                    if let Some(driver) = &ort {
                        let reference = reference_case(driver, &bytes, &input);
                        if native != reference && shape.contains(&0) {
                            // The pinned ORT source uses unnormalized axes in its
                            // empty-corner path; integral extrema also erroneously
                            // use numeric_limits<T>::infinity()==0. Native follows
                            // ONNX's exact integer extrema and negative-axis spec.
                            let raw_axes: Vec<_> = if axes.is_empty() {
                                vec![0, 1, 2]
                            } else {
                                axes.iter()
                                    .filter(|&&v| v >= 0)
                                    .map(|&v| v as usize)
                                    .collect()
                            };
                            for (id, op) in [("MIN", "ReduceMin"), ("MAX", "ReduceMax")] {
                                let mut wanted =
                                    reduction_oracle(dt, &shape, &data, &raw_axes, keepdim, op);
                                if !dt.is_float() {
                                    wanted.bytes.fill(0);
                                }
                                assert_eq!(
                                    reference[id], wanted,
                                    "{dt:?} {shape:?} {axes:?} {keepdim}"
                                );
                            }
                            divergences += 1;
                        } else {
                            assert_eq!(native, reference);
                            matched += 1;
                        }
                    }
                }
            }
        }
        for op in ["ReduceMax", "ReduceMin"] {
            let bytes = model(vec![
                value(11, "X", onnx_type(dt), &[]),
                node(op, &["X"], "Y", vec![]),
                value(12, "Y", onnx_type(dt), &[]),
            ]);
            let mut s = TypedOnnxSession::new(
                import_typed(&bytes, &l).unwrap(),
                Default::default(),
                Default::default(),
            )
            .unwrap();
            let (x, _) = source_nums(dt, &[]);
            let inputs = [("X".into(), x.clone())].into_iter().collect();
            let native = s.run_binary(&inputs).unwrap();
            assert_eq!(native["Y"], x);
            if let Some(driver) = &ort {
                assert_eq!(reference_case(driver, &bytes, &inputs), native);
                matched += 1;
            }
        }
    }
    for bad_axes in [vec![0, -2], vec![2], vec![-3], vec![i64::MAX]] {
        let bytes = model(vec![
            value(11, "A", 11, &[D::N(1), D::N(2)]),
            node("ReduceMin", &["A"], "O", vec![attrs("axes", &bad_axes)]),
            value(12, "O", 11, &[D::Any, D::Any]),
        ]);
        let mut s = TypedOnnxSession::new(
            import_typed(&bytes, &l).unwrap(),
            Default::default(),
            Default::default(),
        )
        .unwrap();
        let i = [("A".into(), tensor_nums(tg::DType::F64, vec![1, 2], &[1, 2]))]
            .into_iter()
            .collect();
        assert!(s.run_binary(&i).is_err());
    }
    eprintln!("ONX03/04 extrema PASS: {count} independent scalar outputs; ORT matched {matched} same-file runs, documented empty-path discrepancies {divergences}");
}

fn scatter_reverse_fixture(dt: tg::DType) -> Enc {
    let ty = onnx_type(dt);
    model(vec![
        value(11, "X", ty, &[D::N(3), D::N(4)]),
        value(11, "EI", 6, &[D::N(2), D::N(2)]),
        value(11, "EU", ty, &[D::N(2), D::N(2)]),
        value(11, "NI", 7, &[D::N(2), D::N(1)]),
        value(11, "NU", ty, &[D::N(2), D::N(4)]),
        value(11, "STARTS", 7, &[D::N(2)]),
        value(11, "ENDS", 7, &[D::N(2)]),
        value(11, "STEPS", 7, &[D::N(2)]),
        c64("sliceaxes", &[0, -1]),
        node(
            "ScatterElements",
            &["X", "EI", "EU"],
            "ELEMENTS",
            vec![attr("axis", -1)],
        ),
        node("ScatterND", &["ELEMENTS", "NI", "NU"], "ND", vec![]),
        node(
            "Slice",
            &["ND", "STARTS", "ENDS", "sliceaxes", "STEPS"],
            "REVERSED",
            vec![],
        ),
        value(12, "ELEMENTS", ty, &[D::N(3), D::N(4)]),
        value(12, "ND", ty, &[D::N(3), D::N(4)]),
        value(12, "REVERSED", ty, &[D::Any, D::Any]),
    ])
}
#[test]
fn native_scatter_and_reverse_slice_dynamic_metadata() {
    let limits = tg::Limits::default();
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut count = 0;
    let mut matches = 0;
    for dtype in [
        tg::DType::F32,
        tg::DType::F64,
        tg::DType::I32,
        tg::DType::I64,
        tg::DType::U8,
        tg::DType::Bool,
    ] {
        let bytes = scatter_reverse_fixture(dtype);
        let mut s = TypedOnnxSession::new(
            import_typed(&bytes, &limits).unwrap(),
            Default::default(),
            Default::default(),
        )
        .unwrap();
        let source = if dtype == tg::DType::Bool {
            (0..12)
                .map(|i| i % 3 == 0)
                .map(i64::from)
                .collect::<Vec<_>>()
        } else {
            (1..13).collect::<Vec<_>>()
        };
        let eu = if dtype == tg::DType::Bool {
            vec![1, 1, 1, 0]
        } else {
            vec![31, 32, 33, 34]
        };
        let nu = if dtype == tg::DType::Bool {
            vec![1, 0, 1, 0, 0, 1, 0, 1]
        } else {
            (51..59).collect::<Vec<_>>()
        };
        let mut input = tg::BinaryTensorSet::new();
        input.insert("X".into(), tensor_nums(dtype, vec![3, 4], &source));
        input.insert(
            "EI".into(),
            tensor_nums(tg::DType::I32, vec![2, 2], &[-1, 0, 1, -2]),
        );
        input.insert("EU".into(), tensor_nums(dtype, vec![2, 2], &eu));
        input.insert(
            "NI".into(),
            tensor_nums(tg::DType::I64, vec![2, 1], &[-1, 0]),
        );
        input.insert("NU".into(), tensor_nums(dtype, vec![2, 4], &nu));
        let mut elt = source.clone();
        for (dst, &val) in [3, 0, 5, 6].into_iter().zip(&eu) {
            elt[dst] = val;
        }
        let mut nd = elt.clone();
        nd[8..].copy_from_slice(&nu[..4]);
        nd[..4].copy_from_slice(&nu[4..]);
        // Each case declares independent expected coordinate sequences, not
        // calls to production clipping or shape inference. Includes INT64
        // sentinel and extreme negative step without overflow.
        let cases: Vec<_> = vec![
            (
                [-1, -1],
                [i64::MIN, i64::MIN],
                [-1, -1],
                vec![2, 1, 0],
                vec![3, 2, 1, 0],
            ),
            ([2, 0], [-4, 4], [-2, 2], vec![2, 0], vec![0, 2]),
            ([0, 2], [3, i64::MIN], [2, -2], vec![0, 2], vec![2, 0]),
            ([100, 100], [i64::MIN, -2], [i64::MIN, -1], vec![2], vec![3]),
            ([0, 0], [3, 3], [1, -1], vec![0, 1, 2], vec![]),
            ([1, 3], [1, i64::MIN], [1, -3], vec![], vec![3, 0]),
        ];
        for (starts, ends, steps, rows, cols) in cases {
            input.insert("STARTS".into(), axis_tensor(&starts));
            input.insert("ENDS".into(), axis_tensor(&ends));
            input.insert("STEPS".into(), axis_tensor(&steps));
            let native = s.run_binary(&input).unwrap();
            assert_eq!(native["ELEMENTS"], tensor_nums(dtype, vec![3, 4], &elt));
            assert_eq!(native["ND"], tensor_nums(dtype, vec![3, 4], &nd));
            let expected = rows
                .iter()
                .flat_map(|&r| cols.iter().map(|&c| nd[r * 4 + c]).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            assert_eq!(
                native["REVERSED"],
                tensor_nums(dtype, vec![rows.len(), cols.len()], &expected),
                "{dtype:?} {starts:?} {ends:?} {steps:?}"
            );
            count += 24 + expected.len();
            if let Some(driver) = &ort {
                assert_eq!(
                    reference_case(driver, &bytes, &input),
                    native,
                    "{dtype:?} {starts:?} {ends:?} {steps:?}"
                );
                matches += 1;
            }
        }
        let valid = input.clone();
        for (name, replacement) in [
            (
                "EI",
                tensor_nums(tg::DType::I32, vec![2, 2], &[4, 0, 1, -2]),
            ),
            (
                "EI",
                tensor_nums(tg::DType::I32, vec![2, 2], &[-5, 0, 1, -2]),
            ),
            ("NI", tensor_nums(tg::DType::I64, vec![2, 1], &[-4, 0])),
            ("NI", tensor_nums(tg::DType::I64, vec![2, 1], &[3, 0])),
            ("STEPS", axis_tensor(&[0, 1])),
        ] {
            let mut invalid = valid.clone();
            invalid.insert(name.into(), replacement);
            assert!(
                s.run_binary(&invalid).is_err(),
                "{dtype:?} malformed {name}"
            );
        }
        assert_eq!(s.run_binary(&valid).unwrap(), s.run_binary(&valid).unwrap());
    }
    eprintln!("ScatterElements/ScatterND and reverse Slice PASS: {count} scalar outputs, actual ORT same-file matched {matches} runs");
}
#[test]
fn dynamic_metadata_json_session_guard_and_budget() {
    let l = tg::Limits::default();
    let bytes = model(vec![
        value(11, "A", 7, &[D::N(2), D::N(3)]),
        value(11, "D", 7, &[D::N(2)]),
        node("Reshape", &["A", "D"], "R", vec![]),
        value(12, "R", 7, &[D::Any, D::Any]),
    ]);
    let graph = import_typed(&bytes, &l).unwrap();
    let input = |dims: Vec<i64>| {
        [
            (
                "A".into(),
                tg::Literal {
                    shape: vec![2, 3],
                    data: tg::Data::I64(vec![1, 2, 3, 4, 5, 6]),
                },
            ),
            (
                "D".into(),
                tg::Literal {
                    shape: vec![2],
                    data: tg::Data::I64(dims),
                },
            ),
        ]
        .into_iter()
        .collect::<tg::TensorSet>()
    };
    assert!(graph
        .specialize(&input(vec![3, 2]), &Default::default())
        .is_err());
    let mut s = TypedOnnxSession::new(
        graph,
        Default::default(),
        PlanLimits {
            max_plans: 2,
            max_retained_logical_bytes: 512,
        },
    )
    .unwrap();
    for (dims, expected) in [
        (vec![3, 2], vec![3, 2]),
        (vec![1, 6], vec![1, 6]),
        (vec![3, 2], vec![3, 2]),
        (vec![-1, 3], vec![2, 3]),
    ] {
        let r = s.run(&input(dims)).unwrap();
        assert_eq!(r.outputs["R"].shape, expected);
        assert!(matches!(&r.outputs["R"].data,tg::Data::I64(v) if v==&[1,2,3,4,5,6]));
    }
    assert_eq!(s.stats().hits, 1);
    assert_eq!(s.stats().misses, 3);
    let before = s.stats();
    for dims in [vec![5, 2], vec![-1, -1], vec![1, 1, 6], vec![i64::MAX, 2]] {
        assert!(s.run(&input(dims)).is_err());
        assert_eq!(s.stats().resident_plans, before.resident_plans);
        assert_eq!(
            s.stats().retained_logical_bytes,
            before.retained_logical_bytes
        );
    }
    let m = import_typed(&bytes, &l).unwrap();
    let mut tight = TypedOnnxSession::new(
        m,
        Default::default(),
        PlanLimits {
            max_plans: 2,
            max_retained_logical_bytes: 1,
        },
    )
    .unwrap();
    assert!(tight.run(&input(vec![2, 3])).is_err());
    assert_eq!(tight.stats().resident_plans, 0);
    assert_eq!(tight.stats().retained_logical_bytes, 0);
}

fn optimized_control_fixture(taken: bool, wrong_shape: bool) -> Enc {
    let d = [D::N(2)];
    let then = vec![
        node("Less", &["V", "nine"], "pred_a", vec![]),
        node("Less", &["V", "nine"], "pred_b", vec![]),
        node("And", &["pred_a", "pred_b"], "pred_both", vec![]),
        node(
            "If",
            &["pred_both"],
            "branch_result",
            vec![
                graph_attr(
                    "then_branch",
                    vec![
                        node("Add", &["X", "delta"], "positive_branch", vec![]),
                        value(12, "positive_branch", 7, &d),
                    ],
                ),
                graph_attr(
                    "else_branch",
                    vec![
                        node("Sub", &["X", "delta"], "negative_branch", vec![]),
                        value(12, "negative_branch", 7, &d),
                    ],
                ),
            ],
        ),
        value(12, "branch_result", 7, &d),
    ];
    let invalid_branch = vec![
        c64(
            "invalid_gather",
            if wrong_shape {
                &[99][..]
            } else {
                &[99, 99][..]
            },
        ),
        node(
            "Gather",
            &["X", "invalid_gather"],
            "invalid_result",
            vec![attr("axis", 0)],
        ),
        value(
            12,
            "invalid_result",
            7,
            &[D::N(if wrong_shape { 1 } else { 2 })],
        ),
    ];
    let body = vec![
        value(11, "it", 7, &[]),
        value(11, "condition_in", 9, &[]),
        value(11, "carried", 7, &d),
        node(
            "If",
            &["fold_gt"],
            "next",
            vec![
                graph_attr(
                    "then_branch",
                    vec![
                        node("Add", &["carried", "delta"], "loop_add", vec![]),
                        value(12, "loop_add", 7, &d),
                    ],
                ),
                graph_attr(
                    "else_branch",
                    vec![
                        c64("invalid_loop_coord", &[99, 99]),
                        node(
                            "Gather",
                            &["carried", "invalid_loop_coord"],
                            "loop_invalid",
                            vec![attr("axis", 0)],
                        ),
                        value(12, "loop_invalid", 7, &d),
                    ],
                ),
            ],
        ),
        node("Identity", &["condition_in"], "condition_out", vec![]),
        value(12, "condition_out", 9, &[]),
        value(12, "next", 7, &d),
    ];
    let zero_body = vec![
        value(11, "zero_it", 7, &[]),
        value(11, "zero_cond", 9, &[]),
        value(11, "zero_carried", 7, &d),
        c64("zero_bad_idx", &[99, 99]),
        node(
            "Gather",
            &["zero_carried", "zero_bad_idx"],
            "zero_bad_output",
            vec![attr("axis", 0)],
        ),
        node("Identity", &["zero_cond"], "zero_next_cond", vec![]),
        value(12, "zero_next_cond", 9, &[]),
        value(12, "zero_bad_output", 7, &d),
    ];
    let bool_then = vec![
        initializer("const_true", 9, &[], vec![1]),
        value(12, "const_true", 9, &[]),
    ];
    let bool_else = vec![
        initializer("const_false", 9, &[], vec![0]),
        value(12, "const_false", 9, &[]),
    ];
    model(vec![
        value(11, "X", 7, &d),
        value(11, "V", 7, &[]),
        value(11, "TRIP", 7, &[]),
        value(11, "ACTIVE", 9, &[]),
        initializer("nine", 7, &[], b64(&[9])),
        initializer("two", 7, &[], b64(&[if taken { 2 } else { 10 }])),
        initializer("zero_trip", 7, &[], b64(&[0])),
        c64("delta", &[3, 7]),
        node("Greater", &["nine", "two"], "fold_gt", vec![]),
        node("Not", &["fold_gt"], "fold_not", vec![]),
        node(
            "If",
            &["fold_gt"],
            "from_phi",
            vec![
                graph_attr("then_branch", bool_then),
                graph_attr("else_branch", bool_else),
            ],
        ),
        node("Not", &["from_phi"], "after_phi", vec![]),
        node(
            "If",
            &["fold_gt"],
            "initial",
            vec![
                graph_attr("then_branch", then),
                graph_attr("else_branch", invalid_branch),
            ],
        ),
        node(
            "Loop",
            &["TRIP", "ACTIVE", "initial"],
            "after_loop",
            vec![graph_attr("body", body)],
        ),
        node(
            "Loop",
            &["zero_trip", "ACTIVE", "after_loop"],
            "result",
            vec![graph_attr("body", zero_body)],
        ),
        value(12, "result", 7, &d),
        value(12, "fold_not", 9, &[]),
        value(12, "after_phi", 9, &[]),
    ])
}
#[test]
fn region_predicate_sccp_cse_and_zero_trip_control_parity() {
    let limits = tg::Limits::default();
    let bytes = optimized_control_fixture(true, false);
    let region = aixr_onnx::RegionLimits {
        max_loop_iterations: 8,
        ..Default::default()
    };
    let control = aixr_onnx::import_control(&bytes, &limits, region).unwrap();
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut scalars = 0;
    let mut matched = 0;
    let mut stages_before = 0;
    let mut stages_after = 0;
    for v in [-2, 8, 9, 10, i64::MAX] {
        for trip in [0, 1, 4, 8] {
            for active in [false, true] {
                let src = [9_007_199_254_740_993, -13];
                let input = [
                    ("X".into(), tensor_nums(tg::DType::I64, vec![2], &src)),
                    ("V".into(), tensor_nums(tg::DType::I64, vec![], &[v])),
                    ("TRIP".into(), tensor_nums(tg::DType::I64, vec![], &[trip])),
                    (
                        "ACTIVE".into(),
                        tensor_nums(tg::DType::Bool, vec![], &[i64::from(active)]),
                    ),
                ]
                .into_iter()
                .collect::<tg::BinaryTensorSet>();
                let a = control.run_binary_unoptimized(&input).unwrap();
                let b = control.run_binary(&input).unwrap();
                assert_eq!(a.outputs, b.outputs);
                let k = if active { trip } else { 0 } + if v < 9 { 1 } else { -1 };
                assert_eq!(
                    ints(&b.outputs["result"]),
                    vec![src[0] + 3 * k, src[1] + 7 * k]
                );
                assert_eq!(b.outputs["fold_not"].bytes, [0]);
                assert_eq!(b.outputs["after_phi"].bytes, [0]);
                assert_eq!(a.trace.loop_iterations, b.trace.loop_iterations);
                assert_eq!(a.trace.then_branches, b.trace.then_branches);
                assert_eq!(a.trace.else_branches, b.trace.else_branches);
                assert_eq!(b.trace.native_stages + 4, a.trace.native_stages);
                assert_eq!(b.optimization.scalar_predicates_folded, 3);
                assert_eq!(b.optimization.known_if_regions_pruned, 3);
                assert_eq!(b.optimization.duplicate_scalar_predicates_eliminated, 1);
                assert_eq!(b.optimization.zero_iteration_loops_eliminated, 1);
                assert_eq!(a.optimization, Default::default());
                scalars += 4;
                stages_before += a.trace.native_stages;
                stages_after += b.trace.native_stages;
                if let Some(driver) = &ort {
                    assert_eq!(reference_case(driver, &bytes, &input), b.outputs);
                    matched += 1;
                }
            }
        }
    }
    let input = |trip: i64, active: bool| {
        [
            ("X".into(), tensor_nums(tg::DType::I64, vec![2], &[1, 2])),
            ("V".into(), tensor_nums(tg::DType::I64, vec![], &[0])),
            ("TRIP".into(), tensor_nums(tg::DType::I64, vec![], &[trip])),
            (
                "ACTIVE".into(),
                tensor_nums(tg::DType::Bool, vec![], &[i64::from(active)]),
            ),
        ]
        .into_iter()
        .collect::<tg::BinaryTensorSet>()
    };
    for t in [-1, 9, i64::MAX] {
        let i = input(t, false);
        assert!(control.run_binary(&i).is_err());
        assert!(control.run_binary_unoptimized(&i).is_err());
    }
    // Selected invalid branch remains checked and reports error. Untaken
    // mismatched branch is rejected even when condition folds to true.
    for bad in [
        optimized_control_fixture(false, false),
        optimized_control_fixture(true, true),
    ] {
        let bad = aixr_onnx::import_control(&bad, &limits, region).unwrap();
        let i = input(1, true);
        assert!(bad.run_binary(&i).is_err());
        assert!(bad.run_binary_unoptimized(&i).is_err());
    }
    let limited = aixr_onnx::import_control(
        &bytes,
        &limits,
        aixr_onnx::RegionLimits {
            max_native_stages: 1,
            ..region
        },
    )
    .unwrap();
    assert!(limited.run_binary(&input(0, false)).is_err());
    assert!(limited.run_binary_unoptimized(&input(0, false)).is_err());
    eprintln!("Region SCCP pure scalar predicate folding and SSA CSE: {scalars} exact outputs, native runtime stages {stages_before}->{stages_after}, actual ORT matched {matched} runs");
}

#[test]
fn regional_pruning_preserves_checked_effect_and_eager_select_difference() {
    let limits = tg::Limits::default();
    let input = [("X".into(), tensor_nums(tg::DType::I64, vec![2], &[10, -4]))]
        .into_iter()
        .collect::<tg::BinaryTensorSet>();
    for choose_fault in [false, true] {
        let m = model(vec![
            value(11, "X", 7, &[D::N(2)]),
            initializer("choose", 9, &[], vec![u8::from(choose_fault)]),
            node(
                "If",
                &["choose"],
                "selected",
                vec![
                    graph_attr(
                        "then_branch",
                        vec![
                            c64("bad_index", &[99, 99]),
                            // Deliberately hidden failure: result is not the branch
                            // output. The stage must execute if its region is selected.
                            node(
                                "Gather",
                                &["X", "bad_index"],
                                "hidden_bad",
                                vec![attr("axis", 0)],
                            ),
                            initializer("yes", 9, &[], vec![1]),
                            value(12, "yes", 9, &[]),
                        ],
                    ),
                    graph_attr(
                        "else_branch",
                        vec![initializer("no", 9, &[], vec![0]), value(12, "no", 9, &[])],
                    ),
                ],
            ),
            // This output can fold under a known phi predicate, but that
            // cannot become permission to omit a selected branch's check.
            node("Not", &["selected"], "result", vec![]),
            value(12, "result", 9, &[]),
        ]);
        let control = aixr_onnx::import_control(&m, &limits, Default::default()).unwrap();
        if choose_fault {
            assert!(control.run_binary(&input).is_err());
            assert!(control.run_binary_unoptimized(&input).is_err());
        } else {
            let a = control.run_binary(&input).unwrap();
            let b = control.run_binary_unoptimized(&input).unwrap();
            assert_eq!(a.outputs, b.outputs);
            assert_eq!(a.outputs["result"].bytes, [1]);
            assert_eq!(a.trace.native_stages, 0);
            assert_eq!(a.optimization.scalar_predicates_folded, 1);
            assert_eq!(a.optimization.known_if_regions_pruned, 1);
        }

        // Unlike lexical If, native typed Where (Select) has data inputs;
        // both producers execute eagerly even when the mask is all false.
        let eager = model(vec![
            value(11, "X", 7, &[D::N(2)]),
            initializer("choose", 9, &[], vec![u8::from(choose_fault)]),
            c64("bad_index", &[99, 99]),
            node("Gather", &["X", "bad_index"], "bad", vec![attr("axis", 0)]),
            node("Where", &["choose", "bad", "X"], "selected", vec![]),
            value(12, "selected", 7, &[D::N(2)]),
        ]);
        let mut eager = TypedOnnxSession::new(
            import_typed(&eager, &limits).unwrap(),
            Default::default(),
            Default::default(),
        )
        .unwrap();
        assert!(eager.run_binary(&input).is_err());
    }
}

// Runtime PRE with immutable lexical availability and true data-dependent
// join paths. The same native stage can be available on only one path;
// the other still computes it after the join. No operation is hoisted.
fn partial_region_fixture(dt: i64, side_effect: bool) -> Enc {
    let d = [D::N(8)];
    let mut then = vec![
        node("Add", &["X", "Y"], "then_add", vec![]),
        node("Sub", &["X", "Y"], "then_sub", vec![]),
        node("Mul", &["then_add", "then_sub"], "then_out", vec![]),
        value(12, "then_out", dt, &d),
    ];
    if side_effect {
        then.insert(
            2,
            node("Gather", &["X", "IX"], "guarded", vec![attr("axis", 0)]),
        );
    }
    let otherwise = vec![
        node("Sub", &["X", "Y"], "else_sub", vec![]),
        node("Mul", &["X", "Y"], "else_out", vec![]),
        value(12, "else_out", dt, &d),
    ];
    // A second If intentionally shares sibling-local identifiers with
    // unequal values. Neither sibling-local expression may escape.
    let local_then = vec![
        node("Add", &["X", "Y"], "temp", vec![]),
        node("Neg", &["temp"], "local", vec![]),
        value(12, "local", dt, &d),
    ];
    let local_else = vec![
        node("Sub", &["X", "Y"], "temp", vec![]),
        node("Neg", &["temp"], "local", vec![]),
        value(12, "local", dt, &d),
    ];
    model(vec![
        value(11, "X", dt, &d),
        value(11, "Y", dt, &d),
        value(11, "C", 9, &[]),
        value(11, "D", 9, &[]),
        value(11, "IX", 7, &[D::N(1)]),
        node("Sub", &["X", "Y"], "dom", vec![]),
        node(
            "If",
            &["C"],
            "choice",
            vec![
                graph_attr("then_branch", then),
                graph_attr("else_branch", otherwise),
            ],
        ),
        node("Add", &["X", "Y"], "join", vec![]),
        node(
            "If",
            &["D"],
            "local_choice",
            vec![
                graph_attr("then_branch", local_then),
                graph_attr("else_branch", local_else),
            ],
        ),
        // Operand ordering and exact floating roundings are observable.
        node("Sub", &["join", "dom"], "ordered", vec![]),
        value(12, "dom", dt, &d),
        value(12, "choice", dt, &d),
        value(12, "join", dt, &d),
        value(12, "local_choice", dt, &d),
        value(12, "ordered", dt, &d),
    ])
}

fn native_float_literal(dt: tg::DType, vals: &[f64]) -> tg::BinaryLiteral {
    let bytes = match dt {
        tg::DType::F32 => vals
            .iter()
            .flat_map(|x| (*x as f32).to_le_bytes())
            .collect(),
        tg::DType::F64 => vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
        _ => unreachable!(),
    };
    tg::BinaryLiteral {
        dtype: dt,
        shape: vec![vals.len()],
        bytes,
    }
}

#[test]
fn regional_data_dependent_partial_redundancy_and_exact_float_order() {
    let limits = tg::Limits::default();
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut values = 0usize;
    let mut matched = 0usize;
    let mut before = 0u64;
    let mut after = 0u64;
    for (dt, onnx_dt) in [(tg::DType::F32, 1), (tg::DType::F64, 11)] {
        let bytes = partial_region_fixture(onnx_dt, true);
        let control = aixr_onnx::import_control(&bytes, &limits, Default::default()).unwrap();
        let narrow = |x: f64| {
            if dt == tg::DType::F32 {
                x as f32 as f64
            } else {
                x
            }
        };
        for seed in 0..12 {
            let mut x = vec![0.0, -0.0, 1e16, -1e16, 0.5, -3.25, 4.0, 5.0];
            let mut y = vec![-0.0, -0.0, -1e16, 1e16, -0.5, 7.25, -2.0, -8.0];
            x[6] += 0.25 * seed as f64;
            y[7] -= 0.125 * seed as f64;
            for c in [false, true] {
                for d in [false, true] {
                    let feeds = tg::BinaryTensorSet::from([
                        ("X".into(), native_float_literal(dt, &x)),
                        ("Y".into(), native_float_literal(dt, &y)),
                        (
                            "C".into(),
                            tensor_nums(tg::DType::Bool, vec![], &[i64::from(c)]),
                        ),
                        (
                            "D".into(),
                            tensor_nums(tg::DType::Bool, vec![], &[i64::from(d)]),
                        ),
                        ("IX".into(), tensor_nums(tg::DType::I64, vec![1], &[0])),
                    ]);
                    let original = control.run_binary_unoptimized(&feeds).unwrap();
                    let optimized = control.run_binary(&feeds).unwrap();
                    assert_eq!(original.outputs, optimized.outputs);
                    assert_eq!(original.trace.then_branches, optimized.trace.then_branches);
                    assert_eq!(original.trace.else_branches, optimized.trace.else_branches);
                    assert_eq!(optimized.trace.dominating_expression_reuses, 2);
                    assert_eq!(optimized.trace.branch_expression_reuses, u64::from(c));
                    // The then path exposes Add(X,Y); the else path does not.
                    assert_eq!(
                        original.trace.native_stages - optimized.trace.native_stages,
                        2 + u64::from(c)
                    );
                    let (mut dom, mut choice, mut join, mut local, mut order) =
                        (vec![], vec![], vec![], vec![], vec![]);
                    for (&a, &b) in x.iter().zip(&y) {
                        let a = narrow(a);
                        let b = narrow(b);
                        let p = narrow(a - b);
                        let q = narrow(a + b);
                        dom.push(p);
                        join.push(q);
                        choice.push(if c { narrow(q * p) } else { narrow(a * b) });
                        local.push(narrow(-(if d { q } else { p })));
                        order.push(narrow(q - p));
                    }
                    for (id, want) in [
                        ("dom", &dom),
                        ("choice", &choice),
                        ("join", &join),
                        ("local_choice", &local),
                        ("ordered", &order),
                    ] {
                        assert_eq!(optimized.outputs[id], native_float_literal(dt, want));
                        values += want.len();
                    }
                    before += original.trace.native_stages;
                    after += optimized.trace.native_stages;
                    if let Some(ref driver) = ort {
                        assert_eq!(reference_case(driver, &bytes, &feeds), optimized.outputs);
                        matched += 1;
                    }
                    if !d {
                        // Hidden checked gather must run only if then is
                        // selected; it cannot be PRE'd or hoisted.
                        let mut broken = feeds.clone();
                        broken.insert("IX".into(), tensor_nums(tg::DType::I64, vec![1], &[99]));
                        if c {
                            assert!(control.run_binary(&broken).is_err());
                            assert!(control.run_binary_unoptimized(&broken).is_err());
                        } else {
                            assert_eq!(
                                control.run_binary(&broken).unwrap().outputs,
                                control.run_binary_unoptimized(&broken).unwrap().outputs
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(values, 3840);
    assert!(after < before);
    eprintln!("path-sensitive regional PRE: {values} exact scalars, stages {before}->{after}, {matched} actual ORT files");
}

#[test]
fn regional_pre_never_reuses_iteration_local_carried_state() {
    let d = [D::N(2)];
    let body = vec![
        value(11, "it", 7, &[]),
        value(11, "go", 9, &[]),
        value(11, "carried", 1, &d),
        node("Add", &["carried", "Y"], "first", vec![]),
        node("Add", &["carried", "Y"], "again", vec![]),
        node("Add", &["first", "again"], "next", vec![]),
        node("Identity", &["go"], "continue", vec![]),
        value(12, "continue", 9, &[]),
        value(12, "next", 1, &d),
    ];
    let bytes = model(vec![
        value(11, "X", 1, &d),
        value(11, "Y", 1, &d),
        value(11, "TRIP", 7, &[]),
        initializer("ACTIVE", 9, &[], vec![1]),
        node(
            "Loop",
            &["TRIP", "ACTIVE", "X"],
            "result",
            vec![graph_attr("body", body)],
        ),
        value(12, "result", 1, &d),
    ]);
    let model = aixr_onnx::import_control(
        &bytes,
        &Default::default(),
        aixr_onnx::RegionLimits {
            max_loop_iterations: 8,
            ..Default::default()
        },
    )
    .unwrap();
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    for trip in 0..=8 {
        let input = tg::BinaryTensorSet::from([
            ("X".into(), native_float_literal(tg::DType::F32, &[1., -3.])),
            (
                "Y".into(),
                native_float_literal(tg::DType::F32, &[0.25, 1.5]),
            ),
            ("TRIP".into(), tensor_nums(tg::DType::I64, vec![], &[trip])),
        ]);
        let a = model.run_binary_unoptimized(&input).unwrap();
        let b = model.run_binary(&input).unwrap();
        assert_eq!(a.outputs, b.outputs);
        assert_eq!(b.trace.local_expression_reuses, trip as u64);
        let mut v = [1f32, -3f32];
        for _ in 0..trip {
            for (z, y) in v.iter_mut().zip([0.25f32, 1.5]) {
                let q = *z + y;
                *z = q + q;
            }
        }
        assert_eq!(
            b.outputs["result"],
            native_float_literal(tg::DType::F32, &v.map(f64::from))
        );
        assert_eq!(a.trace.native_stages - b.trace.native_stages, trip as u64);
        if let Some(ref driver) = ort {
            assert_eq!(reference_case(driver, &bytes, &input), b.outputs);
        }
    }
}

#[cfg(feature = "vulkan-coverage")]
mod typed_gpu_coverage {
    use super::*;
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    use serde_json::json;

    fn literal(dt: tg::DType, shape: &[usize], v: &[i64]) -> tg::Literal {
        let data = match dt {
            tg::DType::I32 => tg::Data::I32(v.iter().map(|&x| x as i32).collect()),
            tg::DType::I64 => tg::Data::I64(v.to_vec()),
            tg::DType::U8 => tg::Data::U8(v.iter().map(|&x| x as u8).collect()),
            tg::DType::Bool => tg::Data::Bool(v.iter().map(|&x| x != 0).collect()),
            tg::DType::F32 => tg::Data::F32(
                v.iter()
                    .map(|&x| tg::FloatScalar::Number(x as f64))
                    .collect(),
            ),
            tg::DType::F64 => tg::Data::F64(
                v.iter()
                    .map(|&x| tg::FloatScalar::Number(x as f64))
                    .collect(),
            ),
        };
        tg::Literal {
            shape: shape.to_vec(),
            data,
        }
    }
    fn binary(v: &tg::Literal) -> tg::BinaryLiteral {
        let bytes = match &v.data {
            tg::Data::I32(a) => a.iter().flat_map(|x| x.to_le_bytes()).collect(),
            tg::Data::I64(a) => a.iter().flat_map(|x| x.to_le_bytes()).collect(),
            tg::Data::U8(a) => a.clone(),
            tg::Data::Bool(a) => a.iter().map(|&x| u8::from(x)).collect(),
            tg::Data::F32(a) => a
                .iter()
                .flat_map(|x| (x.value() as f32).to_le_bytes())
                .collect(),
            tg::Data::F64(a) => a.iter().flat_map(|x| x.value().to_le_bytes()).collect(),
        };
        tg::BinaryLiteral {
            shape: v.shape.clone(),
            dtype: v.data.dtype(),
            bytes,
        }
    }
    fn narrowed(dt: tg::DType, x: i128) -> i64 {
        match dt {
            tg::DType::I32 => x as i32 as i64,
            tg::DType::I64 => x as i64,
            tg::DType::U8 => x as u8 as i64,
            _ => x as i64,
        }
    }
    fn operator_fixture(
        dt: tg::DType,
        op: &str,
        shape: &[usize],
        rhs_shape: Option<&[usize]>,
        result_dt: tg::DType,
        out_shape: &[usize],
        attr_fields: Vec<Enc>,
    ) -> Enc {
        let ds = shape.iter().map(|&n| D::N(n as i64)).collect::<Vec<_>>();
        let os = out_shape
            .iter()
            .map(|&n| D::N(n as i64))
            .collect::<Vec<_>>();
        let mut fields = vec![value(11, "A", onnx_type(dt), &ds)];
        let mut inputs = vec!["A"];
        if let Some(b) = rhs_shape {
            let b = b.iter().map(|&n| D::N(n as i64)).collect::<Vec<_>>();
            fields.push(value(11, "B", onnx_type(dt), &b));
            inputs.push("B");
        }
        if op == "ReduceSum" {
            fields.push(initializer("axes", 7, &[1], b64(&[1])));
            inputs.push("axes");
        }
        fields.push(node(op, &inputs, "Y", attr_fields));
        fields.push(value(12, "Y", onnx_type(result_dt), &os));
        model(fields)
    }
    #[test]
    #[ignore = "requires actual software Vulkan and pinned ONNX Runtime C runner"]
    fn systematic_same_file_typed_gpu_cpu_ort_coverage() {
        let info = enumerate_devices()
            .unwrap()
            .into_iter()
            .find(|d| d.kind == AdapterKind::SoftwareCpu)
            .expect("software Vulkan required");
        let gpu = VulkanBackend::new_expected_uuid(info.index, info.uuid, AdapterPolicy::AnyVulkan)
            .unwrap();
        let driver =
            std::env::var("AIXR_TYPED_DYNAMIC_ORT").expect("actual pinned ORT C runner required");
        let limits = tg::Limits::default();
        let mut rows = Vec::new();
        let mut exact = 0usize;
        for dt in [
            tg::DType::I32,
            tg::DType::I64,
            tg::DType::U8,
            tg::DType::Bool,
            tg::DType::F32,
            tg::DType::F64,
        ] {
            let ops: &[&str] = match dt {
                tg::DType::I32 | tg::DType::I64 => &[
                    "Add",
                    "Sub",
                    "Mul",
                    "Div",
                    "Neg",
                    "Abs",
                    "Equal",
                    "Greater",
                    "ReduceSum",
                    "ReduceMin",
                    "ReduceMax",
                    "MatMul",
                ],
                tg::DType::U8 => &["Equal", "Greater", "ReduceMin", "ReduceMax"],
                tg::DType::Bool => &["And", "Or", "Xor", "Not", "Equal"],
                tg::DType::F32 => &["Add", "Mul", "Neg", "MatMul"],
                tg::DType::F64 => &[
                    "Add",
                    "Sub",
                    "Mul",
                    "Div",
                    "Neg",
                    "Abs",
                    "ReduceSum",
                    "ReduceMin",
                    "ReduceMax",
                    "MatMul",
                ],
            };
            for shape in [[2, 3], [3, 7], [1, 17]] {
                let (m, k) = (shape[0], shape[1]);
                let a = (0..m * k)
                    .map(|i| {
                        let v = (i as i64 * 17 % 19) - 9;
                        match dt {
                            tg::DType::I64 => 9_007_199_254_740_993 + v,
                            tg::DType::U8 => v + 16,
                            tg::DType::Bool => i64::from(i % 2 == 0),
                            _ => v,
                        }
                    })
                    .collect::<Vec<_>>();
                for &op in ops {
                    let mat = op == "MatMul";
                    let reduction = op.starts_with("Reduce");
                    let unary = matches!(op, "Neg" | "Abs" | "Not");
                    let bshape = if mat { vec![k, 4] } else { vec![k] };
                    let b = (0..bshape.iter().product::<usize>())
                        .map(|i| {
                            let v = if dt == tg::DType::F64 {
                                [-4, -2, 1, 2, 4][i % 5]
                            } else {
                                [-3, -2, 1, 2, 3][i % 5]
                            };
                            match dt {
                                tg::DType::U8 => i as i64 % 13 + 5,
                                tg::DType::Bool => i64::from(i % 3 == 0),
                                _ => v,
                            }
                        })
                        .collect::<Vec<_>>();
                    let result_dt = if matches!(op, "Equal" | "Greater") {
                        tg::DType::Bool
                    } else {
                        dt
                    };
                    let result_shape = if mat {
                        vec![m, 4]
                    } else if reduction {
                        vec![m]
                    } else {
                        shape.to_vec()
                    };
                    let attrs = if reduction && op != "ReduceSum" {
                        vec![attrs("axes", &[1]), attr("keepdims", 0)]
                    } else if reduction {
                        vec![attr("keepdims", 0)]
                    } else {
                        vec![]
                    };
                    let fixture = operator_fixture(
                        dt,
                        op,
                        &shape,
                        (!unary && !reduction).then_some(bshape.as_slice()),
                        result_dt,
                        &result_shape,
                        attrs,
                    );
                    let mut input = tg::TensorSet::from([("A".into(), literal(dt, &shape, &a))]);
                    if !unary && !reduction {
                        input.insert("B".into(), literal(dt, &bshape, &b));
                    }
                    let binaries = input
                        .iter()
                        .map(|(id, v)| (id.clone(), binary(v)))
                        .collect::<tg::BinaryTensorSet>();
                    let expected = if mat {
                        (0..m)
                            .flat_map(|row| {
                                (0..4)
                                    .map(|col| {
                                        narrowed(
                                            dt,
                                            (0..k)
                                                .map(|i| {
                                                    i128::from(a[row * k + i])
                                                        * i128::from(b[i * 4 + col])
                                                })
                                                .sum::<i128>(),
                                        )
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>()
                    } else if reduction {
                        a.chunks_exact(k)
                            .map(|x| match op {
                                "ReduceSum" => {
                                    narrowed(dt, x.iter().map(|&v| i128::from(v)).sum::<i128>())
                                }
                                "ReduceMin" => *x.iter().min().unwrap(),
                                _ => *x.iter().max().unwrap(),
                            })
                            .collect()
                    } else {
                        a.iter()
                            .enumerate()
                            .map(|(i, &x)| {
                                let y = b[i % k];
                                let x = i128::from(x);
                                let y = i128::from(y);
                                narrowed(
                                    result_dt,
                                    match op {
                                        "Add" => x + y,
                                        "Sub" => x - y,
                                        "Mul" => x * y,
                                        "Div" => x / y,
                                        "Neg" => -x,
                                        "Abs" => x.abs(),
                                        "Equal" => i128::from(x == y),
                                        "Greater" => i128::from(x > y),
                                        "And" => i128::from(x != 0 && y != 0),
                                        "Or" => i128::from(x != 0 || y != 0),
                                        "Xor" => i128::from((x != 0) ^ (y != 0)),
                                        "Not" => i128::from(x == 0),
                                        _ => unreachable!(),
                                    },
                                )
                            })
                            .collect()
                    };
                    let want = if dt.is_float() && (mat || reduction) {
                        let values = expected.iter().map(|x| *x as f64).collect::<Vec<_>>();
                        let mut lit = native_float_literal(dt, &values);
                        lit.shape = result_shape.clone();
                        lit
                    } else if dt.is_float() {
                        // Exact native sign of zero is observable for Neg and
                        // multiplication. Do not use the integer oracle to
                        // manufacture +0 for a floating operation.
                        let v = a
                            .iter()
                            .enumerate()
                            .map(|(i, &x)| {
                                let x = x as f64;
                                let y = b[i % k] as f64;
                                match op {
                                    "Add" => x + y,
                                    "Sub" => x - y,
                                    "Mul" => x * y,
                                    "Div" => x / y,
                                    "Neg" => -x,
                                    "Abs" => x.abs(),
                                    _ => unreachable!(),
                                }
                            })
                            .collect::<Vec<_>>();
                        let mut lit = native_float_literal(dt, &v);
                        lit.shape = result_shape.clone();
                        lit
                    } else {
                        tensor_nums(result_dt, result_shape.clone(), &expected)
                    };
                    let model = import_typed(&fixture, &limits).unwrap();
                    let graph = model.specialize(&input, &BTreeMap::new()).unwrap();
                    let cpu = tg::execute_binary(&graph, &binaries, &limits).unwrap();
                    assert_eq!(cpu["Y"], want, "CPU independent oracle {dt:?} {op}");
                    let ort = reference_case(&driver, &fixture, &binaries);
                    assert_eq!(ort["Y"], want, "ORT independent oracle {dt:?} {op}");
                    let before = gpu.stats();
                    let result = tg::execute_vulkan(&graph, &input, &limits, &gpu, 1 << 20);
                    if dt == tg::DType::F64 && !info.shader_float64 {
                        assert!(
                            result.is_err(),
                            "unsupported Float arithmetic was not rejected"
                        );
                        let after = gpu.stats();
                        assert_eq!(before.dispatches, after.dispatches);
                        assert_eq!(before.tensor_upload_bytes, after.tensor_upload_bytes);
                        rows.push(json!({"dtype":dt,"operation":op,"shape":shape,"native":"unsupported_before_traffic","reference":"actual_ORT_1.22_pass","expected_scalars":expected.len()}));
                    } else {
                        let actual = result.unwrap();
                        assert!(!actual.fallback_used);
                        assert_eq!(
                            binary(&actual.outputs["Y"]),
                            want,
                            "GPU independent oracle {dt:?} {op}"
                        );
                        assert!(actual.stats.dispatches > 0);
                        exact += expected.len();
                        rows.push(json!({"dtype":dt,"operation":op,"shape":shape,"native":"software_vulkan_pass","reference":"actual_ORT_1.22_pass","exact_scalars":expected.len(),"native_dispatches":actual.stats.dispatches,"upload_bytes":actual.stats.tensor_upload_bytes,"download_bytes":actual.stats.download_bytes}));
                    }
                }
            }
        }
        // An actual ORT-supported F64 transcendental remains explicitly
        // unsupported by the native generated double arithmetic kernel.
        // Exact zero input is a deterministic same-file reference and
        // checks pretraffic rejection even when shaderFloat64 is available.
        for shape in [[2, 3], [3, 7], [1, 17]] {
            let count = shape.iter().product::<usize>();
            let v = vec![0i64; count];
            let dt = tg::DType::F64;
            let fixture = operator_fixture(dt, "Sin", &shape, None, dt, &shape, vec![]);
            let input = tg::TensorSet::from([("A".into(), literal(dt, &shape, &v))]);
            let binaries = input
                .iter()
                .map(|(id, v)| (id.clone(), binary(v)))
                .collect::<tg::BinaryTensorSet>();
            let model = import_typed(&fixture, &limits).unwrap();
            let graph = model.specialize(&input, &BTreeMap::new()).unwrap();
            let cpu = tg::execute_binary(&graph, &binaries, &limits).unwrap();
            let ort = reference_case(&driver, &fixture, &binaries);
            assert_eq!(cpu["Y"], ort["Y"]);
            let before = gpu.stats();
            assert!(tg::execute_vulkan(&graph, &input, &limits, &gpu, 1 << 20).is_err());
            assert_eq!(before, gpu.stats());
            rows.push(json!({"dtype":dt,"operation":"Sin","shape":shape,"native":"unsupported_before_traffic","reference":"actual_ORT_1.22_pass","expected_scalars":count}));
        }
        // Checked invalid input distinct from the valid wrapping fixtures.
        let graph:tg::Graph=serde_json::from_value(json!({"version":1,"inputs":[
            {"id":"A","shape":[2],"dtype":"i32"},{"id":"B","shape":[2],"dtype":"i32"}],
            "nodes":[{"id":"Y","inputs":["A","B"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}}],
            "outputs":["Y"]})).unwrap();
        let input = tg::TensorSet::from([
            (
                "A".into(),
                literal(tg::DType::I32, &[2], &[i32::MAX as i64, 1]),
            ),
            ("B".into(), literal(tg::DType::I32, &[2], &[1, 2])),
        ]);
        assert!(tg::execute(&graph, &input, &limits).is_err());
        assert!(tg::execute_vulkan(&graph, &input, &limits, &gpu, 1 << 20).is_err());
        let pass = rows
            .iter()
            .filter(|r| r["native"] == "software_vulkan_pass")
            .count();
        let rejects = rows
            .iter()
            .filter(|r| r["native"] == "unsupported_before_traffic")
            .count();
        assert_eq!(
            (pass, rejects),
            if info.shader_float64 {
                (141, 3)
            } else {
                (111, 33)
            }
        );
        let report = json!({"adapter_name":info.name,"adapter_kind":format!("{:?}",info.kind),"uuid":info.uuid,"driver_version":info.driver_version,"api_version":info.api_version,"shader_int64":info.shader_int64,"shader_float64":info.shader_float64,
            "physical_gpu":"NOT_RUN","external_reference":"actual ONNX Runtime 1.22.0 CPU / same serialized files","timing":"not compared: separate reference processes",
            "software_passes":pass,"unsupported_before_traffic":rejects,"checked_overflow_reject":true,"exact_scalars":exact,"rows":rows});
        println!("TYPED_GPU_COVERAGE {}", report);
        if let Ok(path) = std::env::var("AIXR_TYPED_COVERAGE_REPORT") {
            std::fs::write(path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        }
    }
}

fn w22_model(fields: Vec<Enc>, opset: i64) -> Enc {
    [int(1, 8), msg(8, vec![int(2, opset)]), msg(7, fields)].concat()
}
fn w22_multi(op: &str, ins: &[&str], outs: &[&str], attrs: Vec<Enc>) -> Enc {
    let mut fields: Vec<_> = ins.iter().map(|v| s(1, v)).collect();
    fields.extend(outs.iter().map(|v| s(2, v)));
    fields.push(s(4, op));
    fields.extend(attrs);
    msg(1, fields)
}
fn w22_str_attr(name: &str, val: &str) -> Enc {
    msg(5, vec![s(1, name), int(20, 3), s(4, val)])
}
fn w22_decl(field: u32, name: &str, dt: tg::DType, shape: &[usize]) -> Enc {
    value(
        field,
        name,
        onnx_type(dt),
        &shape.iter().map(|&v| D::N(v as i64)).collect::<Vec<_>>(),
    )
}
fn w22_run(m: &[u8], inputs: &tg::BinaryTensorSet) -> tg::BinaryTensorSet {
    let l = tg::Limits::default();
    let model = import_typed(m, &l).unwrap();
    let mut session = TypedOnnxSession::new(model, BTreeMap::new(), PlanLimits::default()).unwrap();
    session.run_binary(inputs).unwrap()
}
fn w22_float(dt: tg::DType, shape: &[usize], data: &[f64]) -> tg::BinaryLiteral {
    let mut t = native_float_literal(dt, data);
    t.shape = shape.to_vec();
    t
}
fn w22_values(l: &tg::BinaryLiteral) -> Vec<f64> {
    match l.dtype {
        tg::DType::F32 => l
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f64::from(f32::from_le_bytes(*v)))
            .collect(),
        tg::DType::F64 => l
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|v| f64::from_le_bytes(*v))
            .collect(),
        _ => panic!("expected float output"),
    }
}
fn w22_close(values: &[f64], expected: &[f64], tol: f64) -> f64 {
    assert_eq!(values.len(), expected.len());
    let mut max = 0f64;
    for (&a, &b) in values.iter().zip(expected) {
        let e = (a - b).abs();
        assert!(e <= tol * (1.0 + b.abs()), "{a} != {b}, error {e}");
        max = max.max(e);
    }
    max
}
fn w22_topk_model(dt: tg::DType, shape: &[usize], axis: usize, largest: bool, opset: i64) -> Enc {
    let mut out: Vec<_> = shape.iter().map(|&v| D::N(v as i64)).collect();
    out[axis] = D::S("K");
    w22_model(
        vec![
            w22_decl(11, "X", dt, shape),
            w22_decl(11, "K", tg::DType::I64, &[1]),
            w22_multi(
                "TopK",
                &["X", "K"],
                &["V", "I"],
                vec![
                    attr("axis", axis as i64 - shape.len() as i64),
                    attr("largest", i64::from(largest)),
                ],
            ),
            // Both outputs are also consumed by subsequent nodes, not only returned.
            node("Identity", &["V"], "Vout", vec![]),
            node("Identity", &["I"], "Iout", vec![]),
            value(12, "Vout", onnx_type(dt), &out),
            value(12, "Iout", 7, &out),
        ],
        opset,
    )
}
fn w22_topk_oracle(
    shape: &[usize],
    axis: usize,
    k: usize,
    data: &[i64],
    largest: bool,
) -> (Vec<i64>, Vec<i64>) {
    let outer = shape[..axis].iter().product::<usize>();
    let inner = shape[axis + 1..].iter().product::<usize>();
    let mut values = vec![0; outer * k * inner];
    let mut indices = values.clone();
    for o in 0..outer {
        for i in 0..inner {
            let mut order = (0..shape[axis]).collect::<Vec<_>>();
            order.sort_by(|&a, &b| {
                let a_value = data[(o * shape[axis] + a) * inner + i];
                let b_value = data[(o * shape[axis] + b) * inner + i];
                (if largest {
                    b_value.cmp(&a_value)
                } else {
                    a_value.cmp(&b_value)
                })
                .then_with(|| a.cmp(&b))
            });
            for (p, ix) in order.into_iter().take(k).enumerate() {
                let dest = (o * k + p) * inner + i;
                values[dest] = data[(o * shape[axis] + ix) * inner + i];
                indices[dest] = ix as i64;
            }
        }
    }
    (values, indices)
}
#[test]
fn w22_topk_multioutput_dynamic_k_and_exact_math() {
    let l = tg::Limits::default();
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut cases = 0;
    let mut scalars = 0;
    let mut external = 0;
    for dt in [
        tg::DType::F32,
        tg::DType::F64,
        tg::DType::I32,
        tg::DType::I64,
        tg::DType::U8,
    ] {
        for shape in [vec![5], vec![2, 5, 3], vec![3, 4, 2]] {
            for axis in 0..shape.len() {
                for largest in [false, true] {
                    let m = w22_topk_model(dt, &shape, axis, largest, 13);
                    let parsed = import_typed(&m, &l).unwrap();
                    let mut session =
                        TypedOnnxSession::new(parsed, BTreeMap::new(), PlanLimits::default())
                            .unwrap();
                    let len = shape.iter().product::<usize>();
                    let data = (0..len)
                        .map(|i| {
                            let v = ((i * 17 + i / 3 * 5) % 7) as i64;
                            if dt == tg::DType::I64 {
                                i64::MAX - 7 + v
                            } else if dt == tg::DType::I32 {
                                i64::from(i32::MIN) + v
                            } else {
                                v
                            }
                        })
                        .collect::<Vec<_>>();
                    let x = tensor_nums(dt, shape.clone(), &data);
                    // Same external shape but different K value; exact
                    // metadata keys and cached graph replay must be correct.
                    for k in [1, shape[axis], 1] {
                        let input = tg::BinaryTensorSet::from([
                            ("X".into(), x.clone()),
                            ("K".into(), axis_tensor(&[k as i64])),
                        ]);
                        let result = session.run_binary(&input).unwrap();
                        let mut outshape = shape.clone();
                        outshape[axis] = k;
                        let (v, ix) = w22_topk_oracle(&shape, axis, k, &data, largest);
                        assert_eq!(result["Vout"], tensor_nums(dt, outshape.clone(), &v));
                        assert_eq!(result["Iout"], tensor_nums(tg::DType::I64, outshape, &ix));
                        cases += 1;
                        scalars += v.len() + ix.len();
                        // ORT CPU TopK does not implement every ONNX admitted
                        // dtype; test its known F32/I64 kernels separately.
                        if let Some(ref driver) = ort {
                            if dt == tg::DType::F32 || dt == tg::DType::I64 {
                                assert_eq!(reference_case(driver, &m, &input), result);
                                external += 1;
                            }
                        }
                    }
                    assert!(session.stats().hits >= 1);
                    let invalid = tg::BinaryTensorSet::from([
                        ("X".into(), x),
                        ("K".into(), axis_tensor(&[shape[axis] as i64 + 1])),
                    ]);
                    assert!(session.run_binary(&invalid).is_err());
                }
            }
        }
    }
    println!("W22 TopK {cases} native cases {scalars} exact value/index scalars; {external} same-file ORT cases");
}
#[test]
fn w22_multioutput_split_and_dropout_schema_rejections() {
    let dt = tg::DType::F32;
    let shape = [2, 6];
    let mut fields = vec![
        w22_decl(11, "X", dt, &shape),
        c64("lengths", &[1, 0, 5]),
        w22_multi(
            "Split",
            &["X", "lengths"],
            &["A", "empty", "B"],
            vec![attr("axis", 1)],
        ),
        w22_multi("Dropout", &["B"], &["D", "mask"], vec![]),
        w22_multi("Dropout", &["A"], &["C", ""], vec![]),
        w22_decl(12, "C", dt, &[2, 1]),
        w22_decl(12, "empty", dt, &[2, 0]),
        w22_decl(12, "D", dt, &[2, 5]),
        w22_decl(12, "mask", tg::DType::Bool, &[2, 5]),
    ];
    let x = (0..12).map(i64::from).collect::<Vec<_>>();
    let input = tg::BinaryTensorSet::from([("X".into(), tensor_nums(dt, shape.to_vec(), &x))]);
    let m = w22_model(fields.clone(), 17);
    let out = w22_run(&m, &input);
    assert_eq!(out["C"], tensor_nums(dt, vec![2, 1], &[0, 6]));
    assert_eq!(out["empty"], tensor_nums(dt, vec![2, 0], &[]));
    assert_eq!(
        out["D"],
        tensor_nums(dt, vec![2, 5], &[1, 2, 3, 4, 5, 7, 8, 9, 10, 11])
    );
    assert_eq!(
        out["mask"],
        tensor_nums(tg::DType::Bool, vec![2, 5], &[1; 10])
    );
    if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
        assert_eq!(reference_case(&driver, &m, &input), out);
    }
    let l = tg::Limits::default();
    assert!(import_typed(&w22_model(fields.clone(), 20), &l).is_err());
    fields[2] = w22_multi(
        "Split",
        &["X", "lengths"],
        &["A", "A", "B"],
        vec![attr("axis", 1)],
    );
    assert!(import_typed(&w22_model(fields, 13), &l).is_err());
    for op in ["TopK", "Identity", "Split", "Dropout"] {
        let mut parts = vec![w22_decl(11, "X", dt, &shape), c64("K", &[1])];
        let (ins, outs) = match op {
            "TopK" => (vec!["X", "K"], vec!["A", ""]),
            "Split" => (vec!["X"], vec!["A", ""]),
            "Dropout" => (vec!["X"], vec!["A", "B", "C"]),
            _ => (vec!["X"], vec!["A", "B"]),
        };
        parts.push(w22_multi(op, &ins, &outs, vec![]));
        parts.push(w22_decl(12, "A", dt, &shape));
        assert!(import_typed(&w22_model(parts, 13), &l).is_err());
    }
}
#[allow(clippy::too_many_arguments)]
fn w22_resize_model(
    dt: tg::DType,
    input: &[usize],
    out: &[usize],
    scales: Option<&[f32]>,
    coord: &str,
    mode: &str,
    nearest: &str,
) -> Enc {
    let mut f = vec![w22_decl(11, "X", dt, input)];
    let inputs = if let Some(scales) = scales {
        f.push(initializer(
            "scales",
            1,
            &[scales.len() as i64],
            scales.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
        vec!["X", "", "scales"]
    } else {
        f.push(w22_decl(11, "sizes", tg::DType::I64, &[out.len()]));
        vec!["X", "", "", "sizes"]
    };
    f.push(node(
        "Resize",
        &inputs,
        "Y",
        vec![
            w22_str_attr("coordinate_transformation_mode", coord),
            w22_str_attr("mode", mode),
            w22_str_attr("nearest_mode", nearest),
        ],
    ));
    f.push(w22_decl(12, "Y", dt, out));
    w22_model(f, 13)
}
fn w22_axis_position(coord: &str, i: usize, n: usize, m: usize, scale: f64) -> f64 {
    match coord {
        "half_pixel" => (i as f64 + 0.5) / scale - 0.5,
        "pytorch_half_pixel" => {
            if m > 1 {
                (i as f64 + 0.5) / scale - 0.5
            } else {
                0.0
            }
        }
        "align_corners" => {
            if m > 1 {
                i as f64 * (n - 1) as f64 / (m - 1) as f64
            } else {
                0.0
            }
        }
        "asymmetric" => i as f64 / scale,
        _ => unreachable!(),
    }
}
fn w22_nearest(x: f64, mode: &str) -> i64 {
    match mode {
        "round_prefer_floor" => {
            if x.fract().abs() == 0.5 {
                x.floor() as i64
            } else {
                x.round() as i64
            }
        }
        "round_prefer_ceil" => {
            if x.fract().abs() == 0.5 {
                x.ceil() as i64
            } else {
                x.round() as i64
            }
        }
        "floor" => x.floor() as i64,
        "ceil" => x.ceil() as i64,
        _ => unreachable!(),
    }
}
#[allow(clippy::too_many_arguments)]
fn w22_resize_oracle(
    x: &[f64],
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    s: [f64; 2],
    coord: &str,
    mode: &str,
    nearest: &str,
) -> Vec<f64> {
    let get = |y: i64, x0: i64| {
        x[y.clamp(0, h as i64 - 1) as usize * w + x0.clamp(0, w as i64 - 1) as usize]
    };
    let mut result = vec![];
    for oy in 0..oh {
        let y = w22_axis_position(coord, oy, h, oh, s[0]);
        for ox in 0..ow {
            let x = w22_axis_position(coord, ox, w, ow, s[1]);
            if mode == "nearest" {
                result.push(get(w22_nearest(y, nearest), w22_nearest(x, nearest)));
            } else {
                let yf = y.floor();
                let xf = x.floor();
                let fy = y - yf;
                let fx = x - xf;
                result.push(
                    get(yf as i64, xf as i64) * (1.0 - fy) * (1.0 - fx)
                        + get(yf as i64, xf as i64 + 1) * (1.0 - fy) * fx
                        + get(yf as i64 + 1, xf as i64) * fy * (1.0 - fx)
                        + get(yf as i64 + 1, xf as i64 + 1) * fy * fx,
                );
            }
        }
    }
    result
}
#[test]
fn w22_resize_actual_import_with_sizes_scales_and_independent_math() {
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut cases = 0;
    let mut scalars = 0;
    let mut external = 0;
    let mut max = 0f64;
    let data = (0..12)
        .map(|i| f64::from((i * 13) % 17) - 8.0)
        .collect::<Vec<_>>();
    let input = [3, 4];
    for dt in [tg::DType::F32, tg::DType::F64] {
        for (oh, ow, scales) in [(5, 7, None), (1, 3, None), (4, 2, Some([1.5f32, 0.7]))] {
            let out = [oh, ow];
            let s = scales
                .map(|s| s.map(f64::from))
                .unwrap_or([oh as f64 / 3.0, ow as f64 / 4.0]);
            for coord in [
                "half_pixel",
                "pytorch_half_pixel",
                "align_corners",
                "asymmetric",
            ] {
                for (mode, nearest) in [
                    ("linear", "round_prefer_floor"),
                    ("nearest", "round_prefer_floor"),
                    ("nearest", "round_prefer_ceil"),
                    ("nearest", "floor"),
                    ("nearest", "ceil"),
                ] {
                    let m = w22_resize_model(
                        dt,
                        &input,
                        &out,
                        scales.as_ref().map(|x| x.as_slice()),
                        coord,
                        mode,
                        nearest,
                    );
                    let mut values =
                        tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &input, &data))]);
                    if scales.is_none() {
                        values.insert("sizes".into(), axis_tensor(&[oh as i64, ow as i64]));
                    }
                    let got = w22_run(&m, &values);
                    let expected = w22_resize_oracle(&data, 3, 4, oh, ow, s, coord, mode, nearest);
                    let tol = if dt == tg::DType::F32 { 2e-6 } else { 1e-12 };
                    assert_eq!(got["Y"].shape, out);
                    max = max.max(w22_close(&w22_values(&got["Y"]), &expected, tol));
                    scalars += expected.len();
                    cases += 1;
                    if dt == tg::DType::F32 {
                        if let Some(ref driver) = ort {
                            let expected = reference_case(driver, &m, &values);
                            max = max.max(w22_close(
                                &w22_values(&got["Y"]),
                                &w22_values(&expected["Y"]),
                                5e-6,
                            ));
                            external += 1;
                        }
                    }
                }
            }
        }
    }
    println!("W22 Resize {cases} native cases {scalars} scalar comparisons, {external} actual ORT, max absolute {max:e}");
}
fn w22_grid_model(
    dt: tg::DType,
    image: &[usize],
    grid: &[usize],
    opset: i64,
    align: bool,
    nearest: bool,
    border: bool,
) -> Enc {
    w22_grid_padding_model(
        dt,
        image,
        grid,
        opset,
        align,
        nearest,
        if border { "border" } else { "zeros" },
    )
}
fn w22_grid_padding_model(
    dt: tg::DType,
    image: &[usize],
    grid: &[usize],
    opset: i64,
    align: bool,
    nearest: bool,
    padding: &str,
) -> Enc {
    w22_model(
        vec![
            w22_decl(11, "X", dt, image),
            w22_decl(11, "G", dt, grid),
            node(
                "GridSample",
                &["X", "G"],
                "Y",
                vec![
                    attr("align_corners", i64::from(align)),
                    w22_str_attr("mode", if nearest { "nearest" } else { "bilinear" }),
                    w22_str_attr("padding_mode", padding),
                ],
            ),
            w22_decl(12, "Y", dt, &[image[0], image[1], grid[1], grid[2]]),
        ],
        opset,
    )
}
#[allow(clippy::too_many_arguments)]
fn w22_grid_oracle(
    image: &[f64],
    shape: &[usize],
    grid: &[f64],
    oh: usize,
    ow: usize,
    align: bool,
    nearest: bool,
    border: bool,
) -> Vec<f64> {
    w22_grid_oracle_impl(image, shape, grid, oh, ow, align, nearest, border, false)
}
#[allow(clippy::too_many_arguments)]
fn w22_grid_oracle_impl(
    image: &[f64],
    shape: &[usize],
    grid: &[f64],
    oh: usize,
    ow: usize,
    align: bool,
    nearest: bool,
    border: bool,
    reflection: bool,
) -> Vec<f64> {
    let (n, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
    let index = |g: f64, size: usize| {
        if align {
            (g + 1.0) * (size - 1) as f64 / 2.0
        } else {
            ((g + 1.0) * size as f64 - 1.0) / 2.0
        }
    };
    let mut out = vec![];
    for b in 0..n {
        for channel in 0..c {
            let fetch = |y: i64, x: i64| {
                if !border && (x < 0 || y < 0 || x >= w as i64 || y >= h as i64) {
                    return 0.0;
                }
                image[((b * c + channel) * h + y.clamp(0, h as i64 - 1) as usize) * w
                    + x.clamp(0, w as i64 - 1) as usize]
            };
            for i in 0..oh * ow {
                let mut x = index(grid[2 * (b * oh * ow + i)], w);
                let mut y = index(grid[2 * (b * oh * ow + i) + 1], h);
                if reflection {
                    // ONNX applies nearest-even before reflecting discrete
                    // sample indices, which changes parity at half edges.
                    if nearest {
                        x = x.round_ties_even();
                        y = y.round_ties_even();
                    }
                    x = w22_reflect_pos(x, w, align);
                    y = w22_reflect_pos(y, h, align);
                }
                if border {
                    x = x.clamp(0.0, (w - 1) as f64);
                    y = y.clamp(0.0, (h - 1) as f64);
                }
                if nearest {
                    out.push(fetch(
                        y.round_ties_even() as i64,
                        x.round_ties_even() as i64,
                    ));
                } else {
                    let fx = x - x.floor();
                    let fy = y - y.floor();
                    let x = x.floor() as i64;
                    let y = y.floor() as i64;
                    out.push(
                        (1.0 - fx) * (1.0 - fy) * fetch(y, x)
                            + fx * (1.0 - fy) * fetch(y, x + 1)
                            + (1.0 - fx) * fy * fetch(y + 1, x)
                            + fx * fy * fetch(y + 1, x + 1),
                    );
                }
            }
        }
    }
    out
}
#[test]
fn w22_grid_sample_dynamic_coordinates_native_and_ort() {
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut cases = 0;
    let mut external = 0;
    let mut scalars = 0;
    let mut max = 0f64;
    for dt in [tg::DType::F32, tg::DType::F64] {
        for image in [[2, 3, 3, 4], [1, 2, 1, 5], [1, 1, 4, 1]] {
            let gs = [image[0], 3, 4, 2];
            let input = (0..image.iter().product::<usize>())
                .map(|i| ((i * 19) % 41) as f64 / 8.0 - 2.5)
                .collect::<Vec<_>>();
            let grid = (0..gs.iter().product::<usize>())
                .map(|i| ((i * 11) % 23) as f64 / 8.0 - 1.375)
                .collect::<Vec<_>>();
            for align in [false, true] {
                for nearest in [false, true] {
                    for border in [false, true] {
                        let m = w22_grid_model(dt, &image, &gs, 16, align, nearest, border);
                        let values = tg::BinaryTensorSet::from([
                            ("X".into(), w22_float(dt, &image, &input)),
                            ("G".into(), w22_float(dt, &gs, &grid)),
                        ]);
                        let got = w22_run(&m, &values);
                        let expected =
                            w22_grid_oracle(&input, &image, &grid, 3, 4, align, nearest, border);
                        max = max.max(w22_close(
                            &w22_values(&got["Y"]),
                            &expected,
                            if dt == tg::DType::F32 { 2e-6 } else { 1e-12 },
                        ));
                        scalars += expected.len();
                        cases += 1;
                        if dt == tg::DType::F32 {
                            if let Some(ref driver) = ort {
                                let external_out = reference_case(driver, &m, &values);
                                max = max.max(w22_close(
                                    &w22_values(&got["Y"]),
                                    &w22_values(&external_out["Y"]),
                                    5e-6,
                                ));
                                external += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(import_typed(
        &w22_grid_model(
            tg::DType::F32,
            &[1, 1, 2, 2],
            &[1, 1, 1, 2],
            15,
            false,
            false,
            false
        ),
        &tg::Limits::default()
    )
    .is_err());
    println!("W22 GridSample {cases} native cases {scalars} scalars, {external} actual ORT cases, max absolute {max:e}");
}

#[test]
fn w22_dynamic_float_metadata_uses_exact_value_keys() {
    let model = w22_model(
        vec![
            w22_decl(11, "X", tg::DType::F32, &[4]),
            w22_decl(11, "S", tg::DType::F32, &[1]),
            node(
                "Resize",
                &["X", "", "S"],
                "Y",
                vec![
                    w22_str_attr("mode", "nearest"),
                    w22_str_attr("coordinate_transformation_mode", "asymmetric"),
                    w22_str_attr("nearest_mode", "floor"),
                ],
            ),
            value(12, "Y", 1, &[D::Any]),
        ],
        17,
    );
    let limits = tg::Limits::default();
    let parsed = import_typed(&model, &limits).unwrap();
    let mut session =
        TypedOnnxSession::new(parsed, BTreeMap::new(), PlanLimits::default()).unwrap();
    let input = tg::BinaryTensorSet::from([(
        "X".into(),
        w22_float(tg::DType::F32, &[4], &[1.0, 2.0, 3.0, 4.0]),
    )]);
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut external = 0;
    for (scale, expected) in [
        (1.5, vec![1., 1., 2., 3., 3., 4.]),
        (1.6, vec![1., 1., 2., 2., 3., 4.]),
        (1.5, vec![1., 1., 2., 3., 3., 4.]),
    ] {
        // Same input *and output shape* but different scale -> different
        // gather coordinates. Shape-only specialization would be unsound.
        let mut feeds = input.clone();
        feeds.insert("S".into(), w22_float(tg::DType::F32, &[1], &[scale]));
        let got = session.run_binary(&feeds).unwrap();
        assert_eq!(w22_values(&got["Y"]), expected);
        if let Some(ref driver) = ort {
            assert_eq!(reference_case(driver, &model, &feeds), got);
            external += 1;
        }
    }
    assert_eq!(session.stats().misses, 2);
    assert_eq!(session.stats().hits, 1);
    for s in [f64::NAN, f64::INFINITY, 0.0, -1.0, 1e10] {
        let mut feeds = input.clone();
        feeds.insert("S".into(), w22_float(tg::DType::F32, &[1], &[s]));
        assert!(session.run_binary(&feeds).is_err());
    }
    assert_eq!(session.stats().resident_plans, 2);
    println!("W22 exact F32 scale metadata 3 native replay cases; {external} ORT; 5 invalid guards before publication");
}

fn w22_reflect_pos(pos: f64, n: usize, align: bool) -> f64 {
    // Independent triangle-wave oracle using actual floating remainder,
    // not binary decomposition from the native graph.
    let (low, span) = if align {
        (0.0, (n - 1) as f64)
    } else {
        (-0.5, n as f64)
    };
    if span == 0.0 {
        return 0.0;
    }
    let t = (pos - low).abs() % (2.0 * span);
    (low + t.min(2.0 * span - t)).clamp(0.0, (n - 1) as f64)
}
#[test]
fn w22_grid_reflection_multi_period_native_math() {
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut external = 0;
    let mut cases = 0;
    let mut scalars = 0;
    let mut max = 0f64;
    for dt in [tg::DType::F32, tg::DType::F64] {
        for image in [[1, 2, 3, 5], [1, 1, 1, 4], [2, 1, 4, 1]] {
            let gs = [image[0], 2, 4, 2];
            let input = (0..image.iter().product::<usize>())
                .map(|i| (i % 17) as f64 / 4.0 - 1.0)
                .collect::<Vec<_>>();
            let grid = (0..gs.iter().product::<usize>())
                .map(|i| ((i * 113) % 257) as f64 / 8.0 - 16.0)
                .collect::<Vec<_>>();
            for align in [false, true] {
                for nearest in [false, true] {
                    let model =
                        w22_grid_padding_model(dt, &image, &gs, 17, align, nearest, "reflection");
                    let feeds = tg::BinaryTensorSet::from([
                        ("X".into(), w22_float(dt, &image, &input)),
                        ("G".into(), w22_float(dt, &gs, &grid)),
                    ]);
                    let got = w22_run(&model, &feeds);
                    let expected = w22_grid_oracle_impl(
                        &input, &image, &grid, 2, 4, align, nearest, true, true,
                    );
                    max = max.max(w22_close(
                        &w22_values(&got["Y"]),
                        &expected,
                        if dt == tg::DType::F32 { 5e-6 } else { 2e-12 },
                    ));
                    cases += 1;
                    scalars += expected.len();
                    if let Some(ref driver) = ort {
                        if dt == tg::DType::F32 {
                            let want = reference_case(driver, &model, &feeds);
                            max = max.max(w22_close(
                                &w22_values(&got["Y"]),
                                &w22_values(&want["Y"]),
                                5e-6,
                            ));
                            external += 1;
                        }
                    }
                }
            }
        }
    }
    println!("W22 GridSample reflection: {cases} native cases, {scalars} values, {external} ORT cases, max absolute {max:e}");
}

fn w22_float_attr(name: &str, v: f32) -> Enc {
    let mut bytes = var((2 << 3) | 5);
    bytes.extend(v.to_le_bytes());
    msg(5, vec![s(1, name), int(20, 1), bytes])
}
fn w22_cubic_kernel(d: f64, a: f64) -> f64 {
    if d <= 1.0 {
        (a + 2.0) * d.powi(3) - (a + 3.0) * d.powi(2) + 1.0
    } else if d < 2.0 {
        a * d.powi(3) - 5.0 * a * d.powi(2) + 8.0 * a * d - 4.0 * a
    } else {
        0.0
    }
}
fn w22_cubic_oracle(
    data: &[f64],
    input: [usize; 2],
    output: [usize; 2],
    coordinate: &str,
    coef: f64,
    exclude: bool,
) -> Vec<f64> {
    let mut result = vec![];
    for y in 0..output[0] {
        for x in 0..output[1] {
            let sy = w22_axis_position(
                coordinate,
                y,
                input[0],
                output[0],
                output[0] as f64 / input[0] as f64,
            );
            let sx = w22_axis_position(
                coordinate,
                x,
                input[1],
                output[1],
                output[1] as f64 / input[1] as f64,
            );
            let mut sum = 0.0;
            let mut norm = 0.0;
            for iy in sy.floor() as i64 - 1..=sy.floor() as i64 + 2 {
                for ix in sx.floor() as i64 - 1..=sx.floor() as i64 + 2 {
                    if exclude
                        && (iy < 0 || ix < 0 || iy >= input[0] as i64 || ix >= input[1] as i64)
                    {
                        continue;
                    }
                    let weight = w22_cubic_kernel((sy - iy as f64).abs(), coef)
                        * w22_cubic_kernel((sx - ix as f64).abs(), coef);
                    sum += data[iy.clamp(0, input[0] as i64 - 1) as usize * input[1]
                        + ix.clamp(0, input[1] as i64 - 1) as usize]
                        * weight;
                    norm += weight;
                }
            }
            result.push(if exclude { sum / norm } else { sum });
        }
    }
    result
}
#[test]
fn w22_resize_cubic_and_crop_roi_native() {
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut known_reference_divergences = 0usize;
    let mut cases = 0;
    let mut scalars = 0;
    let mut external = 0;
    let mut max = 0f64;
    let input = [3, 4];
    let data = (0..12)
        .map(|i| ((i * 11) % 19) as f64 / 4.0 - 2.0)
        .collect::<Vec<_>>();
    for dt in [tg::DType::F32, tg::DType::F64] {
        for out in [[5, 7], [1, 3], [2, 2]] {
            for coord in ["half_pixel", "align_corners", "asymmetric"] {
                for coef in [-0.75f32, -0.5] {
                    for exclude in [false, true] {
                        let model = w22_model(
                            vec![
                                w22_decl(11, "X", dt, &input),
                                c64("sizes", &out.map(|x| x as i64)),
                                node(
                                    "Resize",
                                    &["X", "", "", "sizes"],
                                    "Y",
                                    vec![
                                        w22_str_attr("mode", "cubic"),
                                        w22_str_attr("coordinate_transformation_mode", coord),
                                        w22_float_attr("cubic_coeff_a", coef),
                                        attr("exclude_outside", i64::from(exclude)),
                                    ],
                                ),
                                w22_decl(12, "Y", dt, &out),
                            ],
                            13,
                        );
                        let feeds =
                            tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &input, &data))]);
                        let got = w22_run(&model, &feeds);
                        let expected =
                            w22_cubic_oracle(&data, input, out, coord, f64::from(coef), exclude);
                        max = max.max(w22_close(
                            &w22_values(&got["Y"]),
                            &expected,
                            if dt == tg::DType::F32 { 1e-5 } else { 1e-12 },
                        ));
                        cases += 1;
                        scalars += expected.len();
                        if dt == tg::DType::F32 {
                            if let Some(ref driver) = ort {
                                let want = reference_case(driver, &model, &feeds);
                                max = max.max(w22_close(
                                    &w22_values(&got["Y"]),
                                    &w22_values(&want["Y"]),
                                    2e-5,
                                ));
                                external += 1;
                            }
                        }
                    }
                }
            }
        }
        for roi in [
            [0.25f64, 0.0, 0.75, 1.0],
            [-0.5, 0.25, 1.5, 1.25],
            [1.0, 1.0, 0.0, 0.0],
        ] {
            // Crop on N-dimensional axes: output exactly one point on axis1
            // uses midpoint (not simply the beginning of the ROI).
            for out in [[5, 3], [4, 1], [3, 1]] {
                for mode in ["nearest", "linear"] {
                    let model = w22_model(
                        vec![
                            w22_decl(11, "X", dt, &input),
                            w22_decl(11, "ROI", tg::DType::F32, &[4]),
                            c64("sizes", &out.map(|x| x as i64)),
                            node(
                                "Resize",
                                &["X", "ROI", "", "sizes"],
                                "Y",
                                vec![
                                    w22_str_attr("mode", mode),
                                    w22_str_attr(
                                        "coordinate_transformation_mode",
                                        "tf_crop_and_resize",
                                    ),
                                    w22_float_attr("extrapolation_value", -7.25),
                                ],
                            ),
                            w22_decl(12, "Y", dt, &out),
                        ],
                        13,
                    );
                    let feeds = tg::BinaryTensorSet::from([
                        ("X".into(), w22_float(dt, &input, &data)),
                        ("ROI".into(), w22_float(tg::DType::F32, &[4], &roi)),
                    ]);
                    let got = w22_run(&model, &feeds);
                    let mut expected = vec![];
                    let coord = |axis: usize, i: usize| {
                        if out[axis] == 1 {
                            0.5 * (roi[axis] + roi[axis + 2]) * (input[axis] - 1) as f64
                        } else {
                            (roi[axis]
                                + i as f64 * (roi[axis + 2] - roi[axis]) / (out[axis] - 1) as f64)
                                * (input[axis] - 1) as f64
                        }
                    };
                    for y in 0..out[0] {
                        for x in 0..out[1] {
                            let sy = coord(0, y);
                            let sx = coord(1, x);
                            if sy < 0.0 || sy > 2.0 || sx < 0.0 || sx > 3.0 {
                                expected.push(-7.25);
                            } else if mode == "nearest" {
                                expected.push(
                                    data[w22_nearest(sy, "round_prefer_floor") as usize * 4
                                        + w22_nearest(sx, "round_prefer_floor") as usize],
                                );
                            } else {
                                let fy = sy - sy.floor();
                                let fx = sx - sx.floor();
                                let y0 = sy.floor() as usize;
                                let x0 = sx.floor() as usize;
                                let y1 = (y0 + 1).min(2);
                                let x1 = (x0 + 1).min(3);
                                expected.push(
                                    data[y0 * 4 + x0] * (1.0 - fy) * (1.0 - fx)
                                        + data[y0 * 4 + x1] * (1.0 - fy) * fx
                                        + data[y1 * 4 + x0] * fy * (1.0 - fx)
                                        + data[y1 * 4 + x1] * fy * fx,
                                );
                            }
                        }
                    }
                    max = max.max(w22_close(
                        &w22_values(&got["Y"]),
                        &expected,
                        if dt == tg::DType::F32 { 1e-5 } else { 1e-12 },
                    ));
                    cases += 1;
                    scalars += expected.len();
                    if dt == tg::DType::F32 {
                        if let Some(ref driver) = ort {
                            let want = reference_case(driver, &model, &feeds);
                            let got_v = w22_values(&got["Y"]);
                            let ref_v = w22_values(&want["Y"]);
                            if out[0] == input[0]
                                && got_v
                                    .iter()
                                    .zip(&ref_v)
                                    .any(|(a, b)| (a - b).abs() > 2e-5 * (1.0 + b.abs()))
                            {
                                // ORT 1.22 retains unchanged-size axes for
                                // this crop optimization; the explicit ONNX
                                // crop-coordinate oracle above is still
                                // required. Never count a divergent case as
                                // external conformance.
                                known_reference_divergences += 1;
                                eprintln!("ORT 1.22 crop same-size axis divergence: {roi:?}, {out:?}, {mode}");
                            } else {
                                max = max.max(w22_close(&got_v, &ref_v, 2e-5));
                                external += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    println!("W22 Resize cubic/ROI: {cases} native cases {scalars} values {external} actual ORT, {known_reference_divergences} explicit same-size ROI reference divergences, max absolute {max:e}");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "requires actual software Vulkan and pinned ORT"]
fn w22_native_software_vulkan_resize_nearest_and_split() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let info = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .expect("actual software adapter required");
    let gpu =
        VulkanBackend::new_expected_uuid(info.index, info.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let limits = tg::Limits::default();
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").expect("actual ORT C runner required");
    let data = (0..12).map(i64::from).collect::<Vec<_>>();
    let tensor = tg::Literal {
        shape: vec![3, 4],
        data: tg::Data::F32(
            data.iter()
                .map(|&x| tg::FloatScalar::from_value(x as f64))
                .collect(),
        ),
    };
    let input = tg::TensorSet::from([("X".into(), tensor)]);
    let bytes =
        tg::BinaryTensorSet::from([("X".into(), tensor_nums(tg::DType::F32, vec![3, 4], &data))]);
    let mut cases = 0;
    let mut scalars = 0;
    let mut dispatches = 0;
    for coord in [
        "half_pixel",
        "pytorch_half_pixel",
        "align_corners",
        "asymmetric",
    ] {
        for nearest in ["floor", "ceil", "round_prefer_floor", "round_prefer_ceil"] {
            let model = w22_model(
                vec![
                    w22_decl(11, "X", tg::DType::F32, &[3, 4]),
                    c64("sizes", &[5, 7]),
                    node(
                        "Resize",
                        &["X", "", "", "sizes"],
                        "Y",
                        vec![
                            w22_str_attr("mode", "nearest"),
                            w22_str_attr("coordinate_transformation_mode", coord),
                            w22_str_attr("nearest_mode", nearest),
                        ],
                    ),
                    w22_decl(12, "Y", tg::DType::F32, &[5, 7]),
                ],
                13,
            );
            let parsed = import_typed(&model, &limits).unwrap();
            let graph = parsed.specialize(&input, &BTreeMap::new()).unwrap();
            let expected = reference_case(&driver, &model, &bytes);
            let report = tg::execute_vulkan(&graph, &input, &limits, &gpu, 1 << 20).unwrap();
            assert!(!report.fallback_used && report.stats.dispatches > 0);
            let got = match &report.outputs["Y"].data {
                tg::Data::F32(v) => v.iter().map(|x| x.value()).collect::<Vec<_>>(),
                _ => panic!("native dtype"),
            };
            assert_eq!(got, w22_values(&expected["Y"]));
            cases += 1;
            scalars += got.len();
            dispatches += report.stats.dispatches;
        }
    }
    let model = w22_model(
        vec![
            w22_decl(11, "X", tg::DType::F32, &[3, 4]),
            c64("lengths", &[1, 3]),
            w22_multi(
                "Split",
                &["X", "lengths"],
                &["L", "R"],
                vec![attr("axis", 1)],
            ),
            w22_decl(12, "L", tg::DType::F32, &[3, 1]),
            w22_decl(12, "R", tg::DType::F32, &[3, 3]),
        ],
        13,
    );
    let parsed = import_typed(&model, &limits).unwrap();
    let graph = parsed.specialize(&input, &BTreeMap::new()).unwrap();
    let expected = reference_case(&driver, &model, &bytes);
    let report = tg::execute_vulkan(&graph, &input, &limits, &gpu, 1 << 20).unwrap();
    assert!(!report.fallback_used && report.stats.dispatches > 0);
    for name in ["L", "R"] {
        let got = match &report.outputs[name].data {
            tg::Data::F32(v) => v.iter().map(|x| x.value()).collect::<Vec<_>>(),
            _ => panic!("native dtype"),
        };
        assert_eq!(got, w22_values(&expected[name]));
        scalars += got.len();
    }
    cases += 1;
    dispatches += report.stats.dispatches;
    // Linear lowering now uses native Select and floating comparison.
    // Check the original geometry against both ORT and an independent
    // half-pixel interpolation oracle, including clamped border samples.
    let model = w22_model(
        vec![
            w22_decl(11, "X", tg::DType::F32, &[3, 4]),
            c64("sizes", &[5, 7]),
            node(
                "Resize",
                &["X", "", "", "sizes"],
                "Y",
                vec![w22_str_attr("mode", "linear")],
            ),
            w22_decl(12, "Y", tg::DType::F32, &[5, 7]),
        ],
        13,
    );
    let graph = import_typed(&model, &limits)
        .unwrap()
        .specialize(&input, &BTreeMap::new())
        .unwrap();
    let expected = reference_case(&driver, &model, &bytes);
    let report = tg::execute_vulkan(&graph, &input, &limits, &gpu, 1 << 20).unwrap();
    assert!(!report.fallback_used && report.stats.dispatches > 0);
    let got = match &report.outputs["Y"].data {
        tg::Data::F32(v) => v.iter().map(|x| x.value()).collect::<Vec<_>>(),
        _ => panic!("native dtype"),
    };
    let ort = w22_values(&expected["Y"]);
    assert_eq!(got.len(), 35);
    assert_eq!(ort.len(), got.len());
    for (index, (&actual, &reference)) in got.iter().zip(&ort).enumerate() {
        let y = (((index / 7) as f64 + 0.5) * 3.0 / 5.0 - 0.5).clamp(0.0, 2.0);
        let x = (((index % 7) as f64 + 0.5) * 4.0 / 7.0 - 0.5).clamp(0.0, 3.0);
        // X[r,c] = 4*r+c, so bilinear interpolation has this closed form.
        let analytic = 4.0 * y + x;
        assert!(
            (actual - analytic).abs() <= 2e-6,
            "index {index}: {actual} vs {analytic}"
        );
        assert!(
            (actual - reference).abs() <= 2e-6,
            "index {index}: {actual} vs ORT {reference}"
        );
    }
    dispatches += report.stats.dispatches;
    // Preserve the preflight guarantee for a genuinely unsupported graph.
    // F64 Sin has a CPU and ORT implementation but no native double kernel.
    let shape = [2, 3];
    let dtype = tg::DType::F64;
    let fixture = w22_model(
        vec![
            w22_decl(11, "A", dtype, &shape),
            node("Add", &["A", "A"], "prefix", vec![]),
            node("Sin", &["prefix"], "Y", vec![]),
            w22_decl(12, "Y", dtype, &shape),
        ],
        13,
    );
    let sin_input = tg::TensorSet::from([(
        "A".into(),
        tg::Literal {
            shape: shape.to_vec(),
            data: tg::Data::F64(vec![tg::FloatScalar::from_value(0.0); 6]),
        },
    )]);
    let binaries =
        tg::BinaryTensorSet::from([("A".into(), tensor_nums(dtype, shape.to_vec(), &[0; 6]))]);
    let sin_graph = import_typed(&fixture, &limits)
        .unwrap()
        .specialize(&sin_input, &BTreeMap::new())
        .unwrap();
    let cpu = tg::execute_binary(&sin_graph, &binaries, &limits).unwrap();
    assert_eq!(cpu["Y"], reference_case(&driver, &fixture, &binaries)["Y"]);
    let before = gpu.stats();
    assert!(tg::execute_vulkan(&sin_graph, &sin_input, &limits, &gpu, 1 << 20).is_err());
    assert_eq!(before, gpu.stats());
    println!("Native software Vulkan {cases} nearest/split ORT cases {scalars} exact values, 35 independent linear/ORT values, {dispatches} dispatches; F64 Sin rejected before traffic");
}

#[test]
fn w22_topk_unsorted_set_nonfinite_ties_and_preflight() {
    let data = [
        f64::NAN,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        3.0,
        3.0,
        f64::INFINITY,
        f64::NAN,
    ];
    let dt = tg::DType::F64;
    for largest in [false, true] {
        let model = w22_model(
            vec![
                w22_decl(11, "X", dt, &[8]),
                c64("K", &[8]),
                w22_multi(
                    "TopK",
                    &["X", "K"],
                    &["V", "I"],
                    vec![attr("largest", i64::from(largest)), attr("sorted", 0)],
                ),
                w22_decl(12, "V", dt, &[8]),
                w22_decl(12, "I", tg::DType::I64, &[8]),
            ],
            17,
        );
        let feeds = tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &[8], &data))]);
        let got = w22_run(&model, &feeds);
        let indices = if largest {
            vec![6, 4, 5, 2, 3, 1, 0, 7]
        } else {
            vec![1, 2, 3, 4, 5, 6, 0, 7]
        };
        assert_eq!(got["I"], tensor_nums(tg::DType::I64, vec![8], &indices));
        let values = w22_values(&got["V"]);
        for (&v, i) in values.iter().zip(indices) {
            let e = data[i as usize];
            assert!(if e.is_nan() {
                v.is_nan()
            } else {
                e.to_bits() == v.to_bits()
            });
        }
    }
    let mut external = 0;
    for largest in [false, true] {
        let model = w22_model(
            vec![
                w22_decl(11, "X", tg::DType::F32, &[8]),
                c64("K", &[4]),
                w22_multi(
                    "TopK",
                    &["X", "K"],
                    &["V", "I"],
                    vec![attr("largest", i64::from(largest)), attr("sorted", 0)],
                ),
                w22_decl(12, "V", tg::DType::F32, &[4]),
                w22_decl(12, "I", tg::DType::I64, &[4]),
            ],
            17,
        );
        let data = [1, 6, 4, 4, 2, 4, 9, 0];
        let feed =
            tg::BinaryTensorSet::from([("X".into(), tensor_nums(tg::DType::F32, vec![8], &data))]);
        let got = w22_run(&model, &feed);
        let paired = |v: &tg::BinaryTensorSet| {
            let mut rows = v["I"]
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .zip(w22_values(&v["V"]))
                .map(|(i, x)| (i64::from_le_bytes(*i), x as i64))
                .collect::<Vec<_>>();
            rows.sort_unstable();
            rows
        };
        let (v, i) = w22_topk_oracle(&[8], 0, 4, &data, largest);
        let mut expected = i.into_iter().zip(v).collect::<Vec<_>>();
        expected.sort_unstable();
        assert_eq!(paired(&got), expected);
        if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
            assert_eq!(paired(&reference_case(&driver, &model, &feed)), expected);
            external += 1;
        }
    }
    println!("W22 TopK sorted=0 actual ORT matched paired unordered sets {external} cases; explicit NaN/Inf and signed-zero policy passed independently");
    let limits = tg::Limits {
        max_nodes: 20,
        ..tg::Limits::default()
    };
    let model = w22_model(
        vec![
            w22_decl(11, "X", tg::DType::F32, &[8]),
            c64("K", &[8]),
            w22_multi("TopK", &["X", "K"], &["V", "I"], vec![]),
            w22_decl(12, "V", tg::DType::F32, &[8]),
            w22_decl(12, "I", tg::DType::I64, &[8]),
        ],
        13,
    );
    let parsed = import_typed(&model, &limits).unwrap();
    let mut session =
        TypedOnnxSession::new(parsed, BTreeMap::new(), PlanLimits::default()).unwrap();
    let feeds =
        tg::BinaryTensorSet::from([("X".into(), tensor_nums(tg::DType::F32, vec![8], &[0; 8]))]);
    assert!(session.run_binary(&feeds).is_err());
    assert_eq!(session.stats().resident_plans, 0);
}

#[test]
fn w23_convtranspose_grouped_native_import() {
    let dt = tg::DType::F32;
    let shape = [1, 2, 2, 2];
    let out = [1, 2, 4, 3];
    let m = w22_model(
        vec![
            w22_decl(11, "X", dt, &shape),
            w22_decl(11, "W", dt, &[2, 1, 2, 2]),
            w22_decl(11, "B", dt, &[2]),
            node(
                "ConvTranspose",
                &["X", "W", "B"],
                "Y",
                vec![
                    attr("group", 2),
                    attrs("strides", &[2, 1]),
                    attrs("output_padding", &[0, 0]),
                ],
            ),
            w22_decl(12, "Y", dt, &out),
        ],
        13,
    );
    let mut session = TypedOnnxSession::new(
        import_typed(&m, &tg::Limits::default()).unwrap(),
        BTreeMap::new(),
        PlanLimits::default(),
    )
    .unwrap();
    let x = [1., 2., 3., 4., -1., -2., -3., -4.];
    let w = [1., 2., 3., 4., 5., 6., 7., 8.];
    let b = [0.25, -0.25];
    let input = tg::BinaryTensorSet::from([
        ("X".into(), w22_float(dt, &shape, &x)),
        ("W".into(), w22_float(dt, &[2, 1, 2, 2], &w)),
        ("B".into(), w22_float(dt, &[2], &b)),
    ]);
    let mut expect = vec![0.; 24];
    for c in 0..2 {
        for o in 0..12 {
            expect[c * 12 + o] = b[c];
        }
        for i in 0..2 {
            for j in 0..2 {
                for u in 0..2 {
                    for v in 0..2 {
                        expect[c * 12 + (i * 2 + u) * 3 + j + v] +=
                            x[c * 4 + i * 2 + j] * w[c * 4 + u * 2 + v];
                    }
                }
            }
        }
    }
    let actual = session.run_binary(&input).unwrap();
    assert_eq!(actual["Y"], w22_float(dt, &out, &expect));
    if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
        assert_eq!(reference_case(&driver, &m, &input), actual);
    }
}

#[test]
fn w23_einsum_matmul_diagonal_broadcast_and_three_operand() {
    let dt = tg::DType::F64;
    type EinsumCase = (
        &'static str,
        Vec<Vec<usize>>,
        Vec<Vec<f64>>,
        Vec<usize>,
        Vec<f64>,
    );
    let cases: Vec<EinsumCase> = vec![
        (
            "ij,jk->ik",
            vec![vec![2, 3], vec![3, 2]],
            vec![vec![1., 2., 3., 4., 5., 6.], vec![1., 2., 3., 4., 5., 6.]],
            vec![2, 2],
            vec![22., 28., 49., 64.],
        ),
        (
            "ii->i",
            vec![vec![3, 3]],
            vec![(1..=9).map(|v| v as f64).collect()],
            vec![3],
            vec![1., 5., 9.],
        ),
        (
            "ii",
            vec![vec![3, 3]],
            vec![(1..=9).map(|v| v as f64).collect()],
            vec![],
            vec![15.],
        ),
        (
            "...i,...i->...",
            vec![vec![2, 1, 3], vec![1, 2, 3]],
            vec![vec![1., 2., 3., 4., 5., 6.], vec![2., 3., 4., 3., 4., 5.]],
            vec![2, 2],
            vec![20., 26., 47., 62.],
        ),
        (
            "ij,j,k->ik",
            vec![vec![2, 2], vec![2], vec![3]],
            vec![vec![1., 2., 3., 4.], vec![5., 6.], vec![2., 4., 6.]],
            vec![2, 3],
            vec![34., 68., 102., 78., 156., 234.],
        ),
    ];
    for (eq, shapes, data, out, expect) in cases {
        let names = ["A", "B", "C"];
        let mut fields = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| w22_decl(11, names[i], dt, s))
            .collect::<Vec<_>>();
        fields.push(node(
            "Einsum",
            &names[..shapes.len()],
            "Y",
            vec![w22_str_attr("equation", eq)],
        ));
        fields.push(w22_decl(12, "Y", dt, &out));
        let m = w22_model(fields, 13);
        let mut session = TypedOnnxSession::new(
            import_typed(&m, &tg::Limits::default()).unwrap(),
            BTreeMap::new(),
            PlanLimits::default(),
        )
        .unwrap();
        let input = tg::BinaryTensorSet::from_iter(
            shapes
                .iter()
                .zip(&data)
                .enumerate()
                .map(|(i, (s, d))| (names[i].into(), w22_float(dt, s, d))),
        );
        let actual = session.run_binary(&input).unwrap();
        assert_eq!(actual["Y"], w22_float(dt, &out, &expect), "{eq}");
        if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
            assert_eq!(reference_case(&driver, &m, &input), actual);
        }
    }
    // ONNX schema disallows different ellipsis widths; the original W23
    // fixture used NumPy semantics and was not a valid ONNX parity fixture.
    let bad = w22_model(
        vec![
            w22_decl(11, "A", dt, &[2, 1, 3]),
            w22_decl(11, "B", dt, &[2, 3]),
            node(
                "Einsum",
                &["A", "B"],
                "Y",
                vec![w22_str_attr("equation", "...i,...i->...")],
            ),
            w22_decl(12, "Y", dt, &[2, 2]),
        ],
        13,
    );
    let input = tg::BinaryTensorSet::from([
        (
            "A".into(),
            w22_float(dt, &[2, 1, 3], &[1., 2., 3., 4., 5., 6.]),
        ),
        (
            "B".into(),
            w22_float(dt, &[2, 3], &[2., 3., 4., 3., 4., 5.]),
        ),
    ]);
    let mut session = TypedOnnxSession::new(
        import_typed(&bad, &tg::Limits::default()).unwrap(),
        BTreeMap::new(),
        PlanLimits::default(),
    )
    .unwrap();
    assert!(session.run_binary(&input).is_err());
    if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
        reference_rejects(
            &driver,
            &bad,
            &input,
            "Ellipsis represents incompatible dimensions",
        );
    }
}

#[test]
fn w23_nms_dynamic_output_values_not_shape_cache() {
    let dt = tg::DType::F32;
    let m = w22_model(
        vec![
            w22_decl(11, "boxes", dt, &[1, 4, 4]),
            w22_decl(11, "scores", dt, &[1, 1, 4]),
            w22_decl(11, "max", tg::DType::I64, &[]),
            w22_decl(11, "iou", dt, &[]),
            w22_decl(11, "threshold", dt, &[]),
            node(
                "NonMaxSuppression",
                &["boxes", "scores", "max", "iou", "threshold"],
                "Y",
                vec![],
            ),
            value(12, "Y", 7, &[D::Any, D::N(3)]),
        ],
        13,
    );
    let ort = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut session = TypedOnnxSession::new(
        import_typed(&m, &tg::Limits::default()).unwrap(),
        BTreeMap::new(),
        PlanLimits::default(),
    )
    .unwrap();
    let boxes = [
        0., 0., 2., 2., 0.1, 0.1, 2.1, 2.1, 3., 3., 5., 5., 5., 5., 3., 3.,
    ];
    for (scores, threshold, expected) in [
        ([0.9, 0.8, 0.7, 0.6], 0.0, vec![0, 0, 0, 0, 0, 2]),
        ([0.1, 0.9, 0.1, 0.2], 0.5, vec![0, 0, 1]),
        ([0.1, 0.2, 0.1, 0.2], 0.5, vec![]),
    ] {
        let input = tg::BinaryTensorSet::from([
            ("boxes".into(), w22_float(dt, &[1, 4, 4], &boxes)),
            ("scores".into(), w22_float(dt, &[1, 1, 4], &scores)),
            ("max".into(), tensor_nums(tg::DType::I64, vec![], &[3])),
            ("iou".into(), w22_float(dt, &[], &[0.5])),
            ("threshold".into(), w22_float(dt, &[], &[threshold])),
        ]);
        let result = session.run_binary(&input).unwrap();
        assert_eq!(
            result["Y"],
            tensor_nums(tg::DType::I64, vec![expected.len() / 3, 3], &expected)
        );
        if let Some(ref driver) = ort {
            assert_eq!(reference_case(driver, &m, &input), result);
        }
    }
    assert_eq!(session.stats().resident_plans, 0);
}

fn w23_float_values(literal: &tg::BinaryLiteral) -> Vec<f64> {
    match literal.dtype {
        tg::DType::F64 => literal
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect(),
        tg::DType::F32 => literal
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        _ => panic!("recurrent output dtype"),
    }
}
fn w23_compare_f64(literal: &tg::BinaryLiteral, shape: &[usize], expect: &[f64]) {
    assert_eq!(literal.shape, shape);
    let actual = w23_float_values(literal);
    assert_eq!(actual.len(), expect.len());
    let tol = if literal.dtype == tg::DType::F32 {
        2e-6
    } else {
        2e-12
    };
    for (a, b) in actual.iter().zip(expect) {
        assert!((a - b).abs() < tol, "actual={a} expected={b}");
    }
}
fn w23_recurrent_reference(
    dt: tg::DType,
    m: &[u8],
    input: &tg::BinaryTensorSet,
    actual: &tg::BinaryTensorSet,
) {
    if dt == tg::DType::F32 {
        if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
            let external = reference_case(&driver, m, input);
            assert_eq!(actual.len(), external.len());
            for (id, v) in actual {
                w23_compare_f64(v, &external[id].shape, &w23_float_values(&external[id]));
            }
        }
    }
}
fn w23_sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
#[test]
fn w23_gru_bidirectional_runtime_lengths_two_reset_equations() {
    for dt in [tg::DType::F64, tg::DType::F32] {
        let x = [0.2, -0.6, 0.4, -0.8, 0.5, 0.7];
        let w = [0.4, 0.3, 0.7, -0.2, 0.5, -0.6];
        let r = [0.3, -0.5, 0.8, 0.2, -0.5, 0.4];
        let biases = [
            0.1, 0.2, 0.3, -0.2, 0.4, -0.1, 0.1, -0.2, 0.5, -0.3, 0.2, -0.1,
        ];
        let init = [0.05, 0.1, -0.15, 0.2];
        for linear in [0, 1] {
            let m = w22_model(
                vec![
                    w22_decl(11, "X", dt, &[3, 2, 1]),
                    w22_decl(11, "W", dt, &[2, 3, 1]),
                    w22_decl(11, "R", dt, &[2, 3, 1]),
                    w22_decl(11, "B", dt, &[2, 6]),
                    w22_decl(11, "lengths", tg::DType::I32, &[2]),
                    w22_decl(11, "H", dt, &[2, 2, 1]),
                    w22_multi(
                        "GRU",
                        &["X", "W", "R", "B", "lengths", "H"],
                        &["Y", "Yh"],
                        vec![
                            attr("hidden_size", 1),
                            attr("linear_before_reset", linear),
                            w22_str_attr("direction", "bidirectional"),
                        ],
                    ),
                    w22_decl(12, "Y", dt, &[3, 2, 2, 1]),
                    w22_decl(12, "Yh", dt, &[2, 2, 1]),
                ],
                14,
            );
            let mut session = TypedOnnxSession::new(
                import_typed(&m, &tg::Limits::default()).unwrap(),
                BTreeMap::new(),
                PlanLimits::default(),
            )
            .unwrap();
            for lengths in [[3i64, 1i64], [2, 3], [3, 1]] {
                let input = tg::BinaryTensorSet::from([
                    ("X".into(), w22_float(dt, &[3, 2, 1], &x)),
                    ("W".into(), w22_float(dt, &[2, 3, 1], &w)),
                    ("R".into(), w22_float(dt, &[2, 3, 1], &r)),
                    ("B".into(), w22_float(dt, &[2, 6], &biases)),
                    (
                        "lengths".into(),
                        tensor_nums(tg::DType::I32, vec![2], &lengths),
                    ),
                    ("H".into(), w22_float(dt, &[2, 2, 1], &init)),
                ]);
                let mut y = vec![0.; 12];
                let mut yh = vec![0.; 4];
                for dir in 0..2 {
                    for batch in 0..2 {
                        let mut h = init[dir * 2 + batch];
                        for step in 0..3 {
                            let t = if dir == 0 { step } else { 2 - step };
                            if t >= lengths[batch] as usize {
                                continue;
                            }
                            let xt = x[t * 2 + batch];
                            let gw = dir * 3;
                            let gb = dir * 6;
                            let z =
                                w23_sigmoid(xt * w[gw] + h * r[gw] + biases[gb] + biases[gb + 3]);
                            let reset = w23_sigmoid(
                                xt * w[gw + 1] + h * r[gw + 1] + biases[gb + 1] + biases[gb + 4],
                            );
                            let candidate = (xt * w[gw + 2]
                                + biases[gb + 2]
                                + if linear == 1 {
                                    reset * (h * r[gw + 2] + biases[gb + 5])
                                } else {
                                    reset * h * r[gw + 2] + biases[gb + 5]
                                })
                            .tanh();
                            h = (1. - z) * candidate + z * h;
                            y[t * 4 + dir * 2 + batch] = h;
                        }
                        yh[dir * 2 + batch] = h;
                    }
                }
                let actual = session.run_binary(&input).unwrap();
                w23_compare_f64(&actual["Y"], &[3, 2, 2, 1], &y);
                w23_compare_f64(&actual["Yh"], &[2, 2, 1], &yh);
                w23_recurrent_reference(dt, &m, &input, &actual);
            }
            assert_eq!(session.stats().resident_plans, 2);
            assert_eq!(session.stats().hits, 1);
            let invalid = tg::BinaryTensorSet::from([
                ("X".into(), w22_float(dt, &[3, 2, 1], &x)),
                ("W".into(), w22_float(dt, &[2, 3, 1], &w)),
                ("R".into(), w22_float(dt, &[2, 3, 1], &r)),
                ("B".into(), w22_float(dt, &[2, 6], &biases)),
                (
                    "lengths".into(),
                    tensor_nums(tg::DType::I32, vec![2], &[-1, 4]),
                ),
                ("H".into(), w22_float(dt, &[2, 2, 1], &init)),
            ]);
            assert!(session.run_binary(&invalid).is_err());
            assert_eq!(session.stats().resident_plans, 2);
        }
    }
}

#[test]
fn w23_lstm_batch_first_optional_sequence_peepholes_and_final_state() {
    for dt in [tg::DType::F64, tg::DType::F32] {
        let x = [0.4, -0.2, 0.3, 0.5];
        let w = [0.3, 0.6, 0.4, -0.5];
        let r = [0.2, 0.1, -0.3, 0.6];
        let bias = [0.1, 0.2, -0.4, -0.2, 0.3, -0.2, 0.1, 0.4];
        let p = [0.5, -0.4, 0.3];
        let hi = [0.1, -0.2];
        let ci = [0.2, 0.1];
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &[2, 2, 1]),
                w22_decl(11, "W", dt, &[1, 4, 1]),
                w22_decl(11, "R", dt, &[1, 4, 1]),
                w22_decl(11, "B", dt, &[1, 8]),
                w22_decl(11, "H", dt, &[2, 1, 1]),
                w22_decl(11, "C", dt, &[2, 1, 1]),
                w22_decl(11, "P", dt, &[1, 3]),
                w22_multi(
                    "LSTM",
                    &["X", "W", "R", "B", "", "H", "C", "P"],
                    &["", "Yh", "Yc"],
                    vec![
                        attr("hidden_size", 1),
                        attr("layout", 1),
                        attr("input_forget", 0),
                    ],
                ),
                w22_decl(12, "Yh", dt, &[2, 1, 1]),
                w22_decl(12, "Yc", dt, &[2, 1, 1]),
            ],
            14,
        );
        let input = tg::BinaryTensorSet::from([
            ("X".into(), w22_float(dt, &[2, 2, 1], &x)),
            ("W".into(), w22_float(dt, &[1, 4, 1], &w)),
            ("R".into(), w22_float(dt, &[1, 4, 1], &r)),
            ("B".into(), w22_float(dt, &[1, 8], &bias)),
            ("H".into(), w22_float(dt, &[2, 1, 1], &hi)),
            ("C".into(), w22_float(dt, &[2, 1, 1], &ci)),
            ("P".into(), w22_float(dt, &[1, 3], &p)),
        ]);
        let mut session = TypedOnnxSession::new(
            import_typed(&m, &tg::Limits::default()).unwrap(),
            BTreeMap::new(),
            PlanLimits::default(),
        )
        .unwrap();
        let actual = session.run_binary(&input).unwrap();
        let mut hs = vec![];
        let mut cs = vec![];
        for b in 0..2 {
            let mut h = hi[b];
            let mut c = ci[b];
            for t in 0..2 {
                let g = (0..4)
                    .map(|i| x[b * 2 + t] * w[i] + h * r[i] + bias[i] + bias[i + 4])
                    .collect::<Vec<_>>();
                let i = w23_sigmoid(g[0] + p[0] * c);
                let f = w23_sigmoid(g[2] + p[2] * c);
                c = f * c + i * g[3].tanh();
                let o = w23_sigmoid(g[1] + p[1] * c);
                h = o * c.tanh();
            }
            hs.push(h);
            cs.push(c);
        }
        w23_compare_f64(&actual["Yh"], &[2, 1, 1], &hs);
        w23_compare_f64(&actual["Yc"], &[2, 1, 1], &cs);
        // ORT 1.22 CPU explicitly rejects layout=1. Preserve independent
        // layout-1 arithmetic checks and compare a valid semantically
        // equivalent time-major model with the actual external runtime.
        if dt == tg::DType::F32 {
            if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
                reference_rejects(
                    &driver,
                    &m,
                    &input,
                    "Batchwise recurrent operations (layout == 1) are not supported",
                );
                let time_major = w22_model(
                    vec![
                        w22_decl(11, "X", dt, &[2, 2, 1]),
                        w22_decl(11, "W", dt, &[1, 4, 1]),
                        w22_decl(11, "R", dt, &[1, 4, 1]),
                        w22_decl(11, "B", dt, &[1, 8]),
                        w22_decl(11, "H", dt, &[1, 2, 1]),
                        w22_decl(11, "C", dt, &[1, 2, 1]),
                        w22_decl(11, "P", dt, &[1, 3]),
                        w22_multi(
                            "LSTM",
                            &["X", "W", "R", "B", "", "H", "C", "P"],
                            &["", "Yh", "Yc"],
                            vec![
                                attr("hidden_size", 1),
                                attr("layout", 0),
                                attr("input_forget", 0),
                            ],
                        ),
                        w22_decl(12, "Yh", dt, &[1, 2, 1]),
                        w22_decl(12, "Yc", dt, &[1, 2, 1]),
                    ],
                    14,
                );
                let mut feed = input.clone();
                feed.insert(
                    "X".into(),
                    w22_float(dt, &[2, 2, 1], &[x[0], x[2], x[1], x[3]]),
                );
                feed.insert("H".into(), w22_float(dt, &[1, 2, 1], &hi));
                feed.insert("C".into(), w22_float(dt, &[1, 2, 1], &ci));
                let mut native = TypedOnnxSession::new(
                    import_typed(&time_major, &tg::Limits::default()).unwrap(),
                    BTreeMap::new(),
                    PlanLimits::default(),
                )
                .unwrap();
                let native = native.run_binary(&feed).unwrap();
                let external = reference_case(&driver, &time_major, &feed);
                for (name, expected) in [("Yh", &hs), ("Yc", &cs)] {
                    w23_compare_f64(&native[name], &[1, 2, 1], expected);
                    w23_compare_f64(&external[name], &[1, 2, 1], expected);
                    w23_compare_f64(
                        &native[name],
                        &external[name].shape,
                        &w23_float_values(&external[name]),
                    );
                }
            }
        }
    }
}

fn w24_float_list_attr(name: &str, v: &[f32]) -> Enc {
    msg(
        5,
        vec![
            s(1, name),
            int(20, 6),
            bytes(
                7,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            ),
        ],
    )
}
fn w24_activation_names(names: &[&str]) -> Enc {
    let mut fields = vec![s(1, "activations"), int(20, 8)];
    fields.extend(names.iter().map(|x| s(9, x)));
    msg(5, fields)
}
fn w24_activation(name: &str, x: f64, a: f64, b: f64) -> f64 {
    match name {
        "Sigmoid" => w23_sigmoid(x),
        "Tanh" => x.tanh(),
        "Relu" => x.max(0.),
        "Softplus" => (1. + x.exp()).ln(),
        "Affine" => a * x + b,
        "HardSigmoid" => (a * x + b).clamp(0., 1.),
        "LeakyRelu" => {
            if x >= 0. {
                x
            } else {
                a * x
            }
        }
        "ThresholdedRelu" => {
            if x > a {
                x
            } else {
                0.
            }
        }
        "ScaledTanh" => a * (b * x).tanh(),
        "Elu" => {
            if x >= 0. {
                x
            } else {
                a * (x.exp() - 1.)
            }
        }
        "Softsign" => x / (1. + x.abs()),
        _ => panic!(),
    }
}
#[test]
fn w24_parameterized_gru_all_activation_equations_and_actual_reference() {
    let x = [0.8, -1.1, 2.1, -0.6];
    let w = [0.45, -0.35, 0.9];
    let r = [0.25, -0.75, 0.4];
    let initial = [-0.2];
    let cases = [
        ("Sigmoid", 0., 0., false, false),
        ("Tanh", 0., 0., false, false),
        ("Relu", 0., 0., false, false),
        ("Softplus", 0., 0., false, false),
        ("Affine", 0.75, -0.125, true, true),
        ("HardSigmoid", 0.125, 0.625, true, true),
        ("LeakyRelu", 0.25, 0., true, false),
        ("ThresholdedRelu", 0.5, 0., true, false),
        ("ScaledTanh", 0.75, 1.25, true, true),
        ("Elu", 0.5, 0., true, false),
        ("Softsign", 0., 0., false, false),
    ];
    let mut exact_cases = 0;
    let mut external = 0;
    let oracle = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    for dt in [tg::DType::F32, tg::DType::F64] {
        for (name, a, b, uses_a, uses_b) in cases {
            for compact in [false, true] {
                let gate = if compact { "HardSigmoid" } else { "Sigmoid" };
                let (ga, gb) = (0.25, 0.5);
                let mut alphas = vec![];
                let mut betas = vec![];
                if compact {
                    alphas.push(ga as f32);
                    betas.push(gb as f32);
                }
                if uses_a {
                    alphas.push(a as f32)
                }
                if uses_b {
                    betas.push(b as f32)
                }
                let mut attrs = vec![attr("hidden_size", 1), w24_activation_names(&[gate, name])];
                if !alphas.is_empty() {
                    attrs.push(w24_float_list_attr("activation_alpha", &alphas))
                }
                if !betas.is_empty() {
                    attrs.push(w24_float_list_attr("activation_beta", &betas))
                }
                let m = w22_model(
                    vec![
                        w22_decl(11, "X", dt, &[4, 1, 1]),
                        w22_decl(11, "W", dt, &[1, 3, 1]),
                        w22_decl(11, "R", dt, &[1, 3, 1]),
                        w22_decl(11, "H", dt, &[1, 1, 1]),
                        w22_multi("GRU", &["X", "W", "R", "", "", "H"], &["Y", "Yh"], attrs),
                        w22_decl(12, "Y", dt, &[4, 1, 1, 1]),
                        w22_decl(12, "Yh", dt, &[1, 1, 1]),
                    ],
                    14,
                );
                let input = tg::BinaryTensorSet::from([
                    ("X".into(), w22_float(dt, &[4, 1, 1], &x)),
                    ("W".into(), w22_float(dt, &[1, 3, 1], &w)),
                    ("R".into(), w22_float(dt, &[1, 3, 1], &r)),
                    ("H".into(), w22_float(dt, &[1, 1, 1], &initial)),
                ]);
                let mut session = TypedOnnxSession::new(
                    import_typed(&m, &tg::Limits::default()).unwrap(),
                    BTreeMap::new(),
                    PlanLimits::default(),
                )
                .unwrap();
                let actual = session.run_binary(&input).unwrap();
                let mut h = initial[0];
                let mut expected = vec![];
                for v in x {
                    let z = w24_activation(gate, v * w[0] + h * r[0], ga, gb);
                    let reset = w24_activation(gate, v * w[1] + h * r[1], ga, gb);
                    let n = w24_activation(name, v * w[2] + reset * h * r[2], a, b);
                    h = z * h + (1. - z) * n;
                    expected.push(h);
                }
                w23_compare_f64(&actual["Y"], &[4, 1, 1, 1], &expected);
                w23_compare_f64(&actual["Yh"], &[1, 1, 1], &[h]);
                exact_cases += 1;
                if dt == tg::DType::F32 {
                    if let Some(ref driver) = oracle {
                        let external_output = reference_case(driver, &m, &input);
                        for (key, v) in &actual {
                            w23_compare_f64(
                                v,
                                &external_output[key].shape,
                                &w23_float_values(&external_output[key]),
                            );
                        }
                        external += 1;
                    }
                }
            }
        }
    }
    println!("W24 recurrent activation independent cases {exact_cases}, scalar components {}, official ORT cases {external}, scalar components {}",exact_cases*5,external*5);
}

#[test]
fn w24_parameterized_lstm_mixed_compact_parameters_and_optional_states() {
    let x = [0.6, -1.2, 0.3, 1.5];
    let w = [0.5, -0.4, 0.2, 0.75];
    let r = [0.2, 0.3, -0.25, 0.5];
    let initial = [-0.25];
    let cell = [0.125];
    for dt in [tg::DType::F32, tg::DType::F64] {
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &[4, 1, 1]),
                w22_decl(11, "W", dt, &[1, 4, 1]),
                w22_decl(11, "R", dt, &[1, 4, 1]),
                w22_decl(11, "H", dt, &[1, 1, 1]),
                w22_decl(11, "C", dt, &[1, 1, 1]),
                w22_multi(
                    "LSTM",
                    &["X", "W", "R", "", "", "H", "C"],
                    &["Y", "Yh", "Yc"],
                    vec![
                        attr("hidden_size", 1),
                        w24_activation_names(&["HardSigmoid", "ScaledTanh", "Softsign"]),
                        w24_float_list_attr("activation_alpha", &[0.25, 0.75]),
                        w24_float_list_attr("activation_beta", &[0.5, 1.25]),
                    ],
                ),
                w22_decl(12, "Y", dt, &[4, 1, 1, 1]),
                w22_decl(12, "Yh", dt, &[1, 1, 1]),
                w22_decl(12, "Yc", dt, &[1, 1, 1]),
            ],
            14,
        );
        let feed = tg::BinaryTensorSet::from([
            ("X".into(), w22_float(dt, &[4, 1, 1], &x)),
            ("W".into(), w22_float(dt, &[1, 4, 1], &w)),
            ("R".into(), w22_float(dt, &[1, 4, 1], &r)),
            ("H".into(), w22_float(dt, &[1, 1, 1], &initial)),
            ("C".into(), w22_float(dt, &[1, 1, 1], &cell)),
        ]);
        let mut model = TypedOnnxSession::new(
            import_typed(&m, &tg::Limits::default()).unwrap(),
            BTreeMap::new(),
            PlanLimits::default(),
        )
        .unwrap();
        let actual = model.run_binary(&feed).unwrap();
        let (mut h, mut c) = (initial[0], cell[0]);
        let mut expect = vec![];
        for v in x {
            let g = |i: usize| v * w[i] + h * r[i];
            let i = w24_activation("HardSigmoid", g(0), 0.25, 0.5);
            let o = w24_activation("HardSigmoid", g(1), 0.25, 0.5);
            let f = w24_activation("HardSigmoid", g(2), 0.25, 0.5);
            c = f * c + i * w24_activation("ScaledTanh", g(3), 0.75, 1.25);
            h = o * w24_activation("Softsign", c, 0., 0.);
            expect.push(h);
        }
        w23_compare_f64(&actual["Y"], &[4, 1, 1, 1], &expect);
        w23_compare_f64(&actual["Yh"], &[1, 1, 1], &[h]);
        w23_compare_f64(&actual["Yc"], &[1, 1, 1], &[c]);
        w23_recurrent_reference(dt, &m, &feed, &actual);
    }
}

#[test]
fn w24_nms_batch_class_ties_optional_threshold_and_degenerate_geometry() {
    let dt = tg::DType::F32;
    // (xmin,ymin,xmax,ymax) independent axis-aligned rectangle oracle.
    let base = [
        [0., 0., 2., 2.],
        [0., 0., 2., 2.],
        [0., 0., 1., 2.],
        [3., 0., 5., 2.],
        [1., 1., 1., 2.],
        [4., 0., 5., 2.],
    ];
    let mut rects = Vec::new();
    rects.extend(base);
    rects.extend(base.map(|r| [r[0] + 8., r[1], r[2] + 8., r[3]]));
    let scores = [
        0.75, 0.75, 0.5, 0., -0.25, 0.25, 0.5, 0.25, 0.75, -0.25, 0., 0.75, 0.25, 0.25, 0.25, 0.5,
        -0.5, 0., 0.75, 0.75, 0.5, 0.25, 0., -0.25,
    ];
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut cases = 0;
    let mut components = 0;
    for center in [false, true] {
        let boxes = rects
            .iter()
            .enumerate()
            .flat_map(|(i, r)| {
                if center {
                    [
                        (r[0] + r[2]) * 0.5,
                        (r[1] + r[3]) * 0.5,
                        r[2] - r[0],
                        r[3] - r[1],
                    ]
                } else if i % 2 == 1 {
                    [r[3], r[2], r[1], r[0]]
                } else {
                    [r[1], r[0], r[3], r[2]]
                }
            })
            .collect::<Vec<f64>>();
        for iou in [0., 0.5, 1.] {
            for threshold in [None, Some(0.), Some(0.5)] {
                for cap in [-1i64, 1, 8] {
                    let mut fields = vec![
                        w22_decl(11, "boxes", dt, &[2, 6, 4]),
                        w22_decl(11, "scores", dt, &[2, 2, 6]),
                        w22_decl(11, "max", tg::DType::I64, &[]),
                        w22_decl(11, "iou", dt, &[]),
                    ];
                    let mut ports = vec!["boxes", "scores", "max", "iou"];
                    if threshold.is_some() {
                        fields.push(w22_decl(11, "threshold", dt, &[]));
                        ports.push("threshold")
                    }
                    fields.push(node(
                        "NonMaxSuppression",
                        &ports,
                        "Y",
                        vec![attr("center_point_box", i64::from(center))],
                    ));
                    fields.push(value(12, "Y", 7, &[D::Any, D::N(3)]));
                    let m = w22_model(fields, 13);
                    let mut feeds = tg::BinaryTensorSet::from([
                        ("boxes".into(), w22_float(dt, &[2, 6, 4], &boxes)),
                        ("scores".into(), w22_float(dt, &[2, 2, 6], &scores)),
                        ("max".into(), tensor_nums(tg::DType::I64, vec![], &[cap])),
                        ("iou".into(), w22_float(dt, &[], &[iou])),
                    ]);
                    if let Some(th) = threshold {
                        feeds.insert("threshold".into(), w22_float(dt, &[], &[th]));
                    }
                    let mut expected = Vec::new();
                    let area = |a: [f64; 4]| (a[2] - a[0]) * (a[3] - a[1]);
                    for n in 0..2 {
                        for c in 0..2 {
                            let score = &scores[(n * 2 + c) * 6..(n * 2 + c + 1) * 6];
                            let mut ranked = (0..6usize)
                                .filter(|&i| threshold.is_none_or(|t| score[i] > t))
                                .collect::<Vec<_>>();
                            ranked.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
                            let mut chosen: Vec<usize> = vec![];
                            for k in ranked {
                                if chosen.len() >= cap.max(0) as usize {
                                    break;
                                }
                                let a = rects[n * 6 + k];
                                if chosen.iter().any(|&j| {
                                    let b = rects[n * 6 + j];
                                    let intersection = (a[2].min(b[2]) - a[0].max(b[0])).max(0.)
                                        * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
                                    let u = area(a) + area(b) - intersection;
                                    u > 0. && intersection / u > iou
                                }) {
                                    continue;
                                }
                                chosen.push(k);
                                expected.extend([n as i64, c as i64, k as i64]);
                            }
                        }
                    }
                    let mut session = TypedOnnxSession::new(
                        import_typed(&m, &tg::Limits::default()).unwrap(),
                        BTreeMap::new(),
                        PlanLimits::default(),
                    )
                    .unwrap();
                    let result = session.run_binary(&feeds).unwrap();
                    assert_eq!(
                        result["Y"],
                        tensor_nums(tg::DType::I64, vec![expected.len() / 3, 3], &expected),
                        "center {center}, iou {iou}, threshold {threshold:?}, cap {cap}"
                    );
                    if let Some(ref driver) = driver {
                        assert_eq!(
                            reference_case(driver, &m, &feeds),
                            result,
                            "center {center}, iou {iou}, threshold {threshold:?}, cap {cap}"
                        );
                    }
                    cases += 1;
                    components += expected.len();
                }
            }
        }
    }
    // Entirely empty box geometry, same file ORT output rank two with zero rows.
    let m = w22_model(
        vec![
            w22_decl(11, "boxes", dt, &[2, 0, 4]),
            w22_decl(11, "scores", dt, &[2, 2, 0]),
            w22_decl(11, "max", tg::DType::I64, &[]),
            node(
                "NonMaxSuppression",
                &["boxes", "scores", "max"],
                "Y",
                vec![],
            ),
            value(12, "Y", 7, &[D::Any, D::N(3)]),
        ],
        13,
    );
    let feed = tg::BinaryTensorSet::from([
        ("boxes".into(), w22_float(dt, &[2, 0, 4], &[])),
        ("scores".into(), w22_float(dt, &[2, 2, 0], &[])),
        ("max".into(), tensor_nums(tg::DType::I64, vec![], &[3])),
    ]);
    let mut session = TypedOnnxSession::new(
        import_typed(&m, &tg::Limits::default()).unwrap(),
        BTreeMap::new(),
        PlanLimits::default(),
    )
    .unwrap();
    let result = session.run_binary(&feed).unwrap();
    assert_eq!(result["Y"], tensor_nums(tg::DType::I64, vec![0, 3], &[]));
    if let Some(ref driver) = driver {
        assert_eq!(reference_case(driver, &m, &feed), result);
    }
    cases += 1;
    println!("W24 NMS geometry {cases} independent cases, {components} exact selected triplet components; actual ORT {}",if driver.is_some(){cases}else{0});
}

#[test]
fn w25_split18_versioned_multioutput_and_reductions() {
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dt = tg::DType::F32;
    let mut cases = 0;
    let mut exact = 0;
    for opset in [18, 19] {
        for n in [3usize, 5, 6, 10, 14] {
            for count in [2usize, 3] {
                let width = n.div_ceil(count);
                let Some(last) = n.checked_sub(width * (count - 1)) else {
                    continue;
                };
                if last == 0 {
                    continue;
                }
                let names = (0..count).map(|i| format!("s{i}")).collect::<Vec<_>>();
                let refs = names.iter().map(String::as_str).collect::<Vec<_>>();
                let mut fields = vec![
                    w22_decl(11, "X", dt, &[2, n]),
                    w22_multi(
                        "Split",
                        &["X"],
                        &refs,
                        vec![attr("axis", -1), attr("num_outputs", count as i64)],
                    ),
                ];
                let data = (0..2 * n).map(|i| i as i64 - 4).collect::<Vec<_>>();
                for (i, name) in names.iter().enumerate() {
                    let len = if i == count - 1 { last } else { width };
                    fields.push(w22_decl(12, name, dt, &[2, len]));
                }
                let m = w22_model(fields, opset);
                let inp =
                    tg::BinaryTensorSet::from([("X".into(), tensor_nums(dt, vec![2, n], &data))]);
                let actual = w22_run(&m, &inp);
                for (i, name) in names.iter().enumerate() {
                    let len = if i == count - 1 { last } else { width };
                    let start = i * width;
                    let v = [&data[start..start + len], &data[n + start..n + start + len]].concat();
                    assert_eq!(actual[name], tensor_nums(dt, vec![2, len], &v));
                    exact += v.len();
                }
                if let Some(ref d) = driver {
                    assert_eq!(reference_case(d, &m, &inp), actual);
                }
                cases += 1;
            }
        }
        for op in ["ReduceMean", "ReduceMin", "ReduceMax", "ReduceProd"] {
            let id = if op == "ReduceProd" {
                tg::DType::I64
            } else {
                dt
            };
            for noop in [false, true] {
                let axes = if noop { vec![] } else { vec![1] };
                let input = tg::BinaryTensorSet::from([
                    ("X".into(), tensor_nums(id, vec![2, 3], &[1, 2, 3, 4, 5, 6])),
                    ("axes".into(), axis_tensor(&axes)),
                ]);
                let model = w22_model(
                    vec![
                        w22_decl(11, "X", id, &[2, 3]),
                        w22_decl(11, "axes", tg::DType::I64, &[axes.len()]),
                        node(
                            op,
                            &["X", "axes"],
                            "Y",
                            vec![
                                attr("noop_with_empty_axes", i64::from(noop)),
                                attr("keepdims", 0),
                            ],
                        ),
                        w22_decl(12, "Y", id, if noop { &[2, 3] } else { &[2] }),
                    ],
                    opset,
                );
                let out = w22_run(&model, &input);
                let want = if noop {
                    vec![1, 2, 3, 4, 5, 6]
                } else {
                    match op {
                        "ReduceMean" => vec![2, 5],
                        "ReduceMin" => vec![1, 4],
                        "ReduceMax" => vec![3, 6],
                        _ => vec![6, 120],
                    }
                };
                assert_eq!(
                    out["Y"],
                    tensor_nums(id, if noop { vec![2, 3] } else { vec![2] }, &want)
                );
                if let Some(ref d) = driver {
                    assert_eq!(reference_case(d, &model, &input), out);
                }
                cases += 1;
                exact += want.len();
            }
        }
    }
    for (opset, attrs, inputs) in [
        (17, vec![attr("num_outputs", 2)], vec!["X"]),
        (18, vec![], vec!["X"]),
        (18, vec![attr("num_outputs", 3)], vec!["X"]),
        (18, vec![attr("num_outputs", 2)], vec!["X", "lengths"]),
        (18, vec![attr("num_outputs", 0)], vec!["X"]),
    ] {
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &[4]),
                c64("lengths", &[2, 2]),
                w22_multi("Split", &inputs, &["A", "B"], attrs),
                w22_decl(12, "A", dt, &[2]),
                w22_decl(12, "B", dt, &[2]),
            ],
            opset,
        );
        let rejection = import_typed(&m, &tg::Limits::default())
            .and_then(|m| TypedOnnxSession::new(m, BTreeMap::new(), PlanLimits::default()));
        if let Ok(mut session) = rejection {
            assert!(session
                .run_binary(&tg::BinaryTensorSet::from([(
                    "X".into(),
                    tensor_nums(dt, vec![4], &[1, 2, 3, 4])
                )]))
                .is_err());
        }
    }
    println!("W25 opset 18/19 {cases} versioned Split and Reduce cases, {exact} exact independent values, reference={}",driver.is_some());
}

#[test]
fn w25_resize18_axes_and_aspect_policy() {
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dt = tg::DType::F32;
    let mut cases = 0;
    let mut count = 0;
    let mut external = 0;
    for opset in [18, 19] {
        for (axes, sizes, policy, oh, ow) in [
            (vec![2], vec![5], "stretch", 5usize, 4usize),
            (vec![3], vec![7], "stretch", 2, 7),
            (vec![-1], vec![7], "stretch", 2, 7),
            (vec![2, 3], vec![4, 6], "stretch", 4, 6),
            (vec![2, 3], vec![4, 6], "not_larger", 3, 6),
            (vec![2, 3], vec![4, 6], "not_smaller", 4, 8),
            (vec![3, 2], vec![6, 4], "not_larger", 3, 6),
        ] {
            println!("Resize axes={axes:?} sizes={sizes:?} policy={policy} opset={opset}");
            let m = w22_model(
                vec![
                    w22_decl(11, "X", dt, &[1, 2, 2, 4]),
                    c64("sizes", &sizes),
                    node(
                        "Resize",
                        &["X", "", "", "sizes"],
                        "Y",
                        vec![
                            attrs("axes", &axes),
                            w22_str_attr("mode", "nearest"),
                            w22_str_attr("nearest_mode", "floor"),
                            w22_str_attr("coordinate_transformation_mode", "asymmetric"),
                            w22_str_attr("keep_aspect_ratio_policy", policy),
                        ],
                    ),
                    w22_decl(12, "Y", dt, &[1, 2, oh, ow]),
                ],
                opset,
            );
            let data = (0..16).map(i64::from).collect::<Vec<_>>();
            let inputs =
                tg::BinaryTensorSet::from([("X".into(), tensor_nums(dt, vec![1, 2, 2, 4], &data))]);
            let out = w22_run(&m, &inputs);
            let mut want = vec![];
            for c in 0..2 {
                for y in 0..oh {
                    for x in 0..ow {
                        want.push(data[(c * 2 + y * 2 / oh) * 4 + x * 4 / ow]);
                    }
                }
            }
            assert_eq!(out["Y"], tensor_nums(dt, vec![1, 2, oh, ow], &want));
            if let Some(ref d) = driver {
                // Pinned ORT 1.22.0 process crashed with no stderr on negative axes.
                // Keep the independent native negative-axis check, and compare its
                // positive-axis equivalent separately (not count a crash as pass).
                if axes.iter().all(|&a| a >= 0) {
                    assert_eq!(reference_case(d, &m, &inputs), out);
                    external += 1;
                }
            }
            cases += 1;
            count += want.len();
        }
    }
    println!(
        "W25 Resize axes/aspect {cases} cases, {count} coordinate oracle values, {external} actual ORT cases, reference={}",
        driver.is_some()
    );
}

#[test]
fn w25_convtranspose_rank1_rank3_grouped_ort() {
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dtype = tg::DType::F32;
    fn decode(mut i: usize, s: &[usize]) -> Vec<usize> {
        let mut c = vec![0; s.len()];
        for a in (0..s.len()).rev() {
            c[a] = i % s[a];
            i /= s[a];
        }
        c
    }
    fn encode(c: &[usize], s: &[usize]) -> usize {
        c.iter().zip(s).fold(0, |i, (&c, &d)| i * d + c)
    }
    let mut cases = 0;
    let mut checked = 0;
    for rank in [1usize, 2, 3] {
        let spatial = vec![3; rank];
        let kernel = vec![2; rank];
        for group in [1usize, 2] {
            for stride in [1usize, 2] {
                for dilation in [1usize, 2] {
                    let starts = (0..rank).map(|a| a % 2).collect::<Vec<_>>();
                    let ends = vec![1; rank];
                    let outpads = vec![usize::from(stride == 2); rank];
                    let outspace = (0..rank)
                        .map(|a| {
                            (spatial[a] - 1) * stride + dilation * (kernel[a] - 1) + 1 + outpads[a]
                                - starts[a]
                                - ends[a]
                        })
                        .collect::<Vec<_>>();
                    let xsh = [vec![2, 4], spatial.clone()].concat();
                    let wsh = [vec![4, 3], kernel.clone()].concat();
                    let ysh = [vec![2, 3 * group], outspace.clone()].concat();
                    let n = xsh.iter().product::<usize>();
                    let wn = wsh.iter().product::<usize>();
                    let on = ysh.iter().product::<usize>();
                    let x = (0..n).map(|i| (i % 7) as i64 - 3).collect::<Vec<_>>();
                    let w = (0..wn).map(|i| (i % 5) as i64 - 2).collect::<Vec<_>>();
                    let b = (0..3 * group).map(|i| i as i64 - 2).collect::<Vec<_>>();
                    let mut want = vec![0; on];
                    for (i, v) in want.iter_mut().enumerate() {
                        *v = b[decode(i, &ysh)[1]];
                    }
                    for (i, &val) in x.iter().enumerate() {
                        let xc = decode(i, &xsh);
                        for oc in 0..3 {
                            for k in 0..kernel.iter().product() {
                                let kc = decode(k, &kernel);
                                let mut yc = vec![xc[0], xc[1] / (4 / group) * 3 + oc];
                                for a in 0..rank {
                                    let pos = (xc[a + 2] * stride + kc[a] * dilation) as i64
                                        - starts[a] as i64;
                                    if pos < 0 || pos >= outspace[a] as i64 {
                                        break;
                                    }
                                    yc.push(pos as usize);
                                }
                                if yc.len() == rank + 2 {
                                    let wc = [vec![xc[1], oc], kc].concat();
                                    want[encode(&yc, &ysh)] += val * w[encode(&wc, &wsh)];
                                }
                            }
                        }
                    }
                    let ints = |v: &[usize]| v.iter().map(|&x| x as i64).collect::<Vec<_>>();
                    let pads = [starts, ends].concat();
                    let m = w22_model(
                        vec![
                            w22_decl(11, "X", dtype, &xsh),
                            w22_decl(11, "W", dtype, &wsh),
                            w22_decl(11, "B", dtype, &[3 * group]),
                            node(
                                "ConvTranspose",
                                &["X", "W", "B"],
                                "Y",
                                vec![
                                    attr("group", group as i64),
                                    attrs("strides", &vec![stride as i64; rank]),
                                    attrs("dilations", &vec![dilation as i64; rank]),
                                    attrs("pads", &ints(&pads)),
                                    attrs("output_padding", &ints(&outpads)),
                                ],
                            ),
                            w22_decl(12, "Y", dtype, &ysh),
                        ],
                        19,
                    );
                    let input = tg::BinaryTensorSet::from([
                        ("X".into(), tensor_nums(dtype, xsh, &x)),
                        ("W".into(), tensor_nums(dtype, wsh, &w)),
                        ("B".into(), tensor_nums(dtype, vec![3 * group], &b)),
                    ]);
                    let got = w22_run(&m, &input);
                    assert_eq!(got["Y"], tensor_nums(dtype, ysh, &want));
                    if let Some(ref d) = driver {
                        assert_eq!(reference_case(d, &m, &input), got);
                    }
                    cases += 1;
                    checked += want.len();
                }
            }
        }
    }
    println!("W25 ConvTranspose {cases} rank1/2/3 cases, {checked} exact scatter oracle values, reference={}",driver.is_some());
}

#[test]
fn w25_resize_antialias_native_and_ort() {
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dt = tg::DType::F32;
    let mut cases = 0;
    let mut scalars = 0;
    let mut max = 0f64;
    for old in [7usize, 11, 19] {
        for new in [2usize, 4, 6] {
            for mode in ["linear", "cubic"] {
                for exclude in [false, true] {
                    let scale = new as f64 / old as f64;
                    let data = (0..old)
                        .map(|i| ((i * 13) % 17) as f64 / 7. - 1.)
                        .collect::<Vec<_>>();
                    let input = tg::BinaryTensorSet::from([(
                        "X".into(),
                        w22_float(dt, &[1, 1, 1, old], &data),
                    )]);
                    let m = w22_model(
                        vec![
                            w22_decl(11, "X", dt, &[1, 1, 1, old]),
                            c64("sizes", &[new as i64]),
                            node(
                                "Resize",
                                &["X", "", "", "sizes"],
                                "Y",
                                vec![
                                    attrs("axes", &[3]),
                                    w22_str_attr("mode", mode),
                                    attr("antialias", 1),
                                    attr("exclude_outside", i64::from(exclude)),
                                ],
                            ),
                            w22_decl(12, "Y", dt, &[1, 1, 1, new]),
                        ],
                        18,
                    );
                    let out = w22_run(&m, &input);
                    let actual = w22_values(&out["Y"]);
                    let mut want = vec![];
                    for i in 0..new {
                        let x = (i as f64 + 0.5) / scale - 0.5;
                        let mut sum = 0.;
                        let mut denom = 0.;
                        let span = (2. / scale).ceil() as i64;
                        for p in (x.floor() as i64 - span)..=(x.ceil() as i64 + span) {
                            if exclude && (p < 0 || p >= old as i64) {
                                continue;
                            }
                            let z = (x - p as f64).abs() * scale;
                            let w = if mode == "linear" {
                                (1. - z).max(0.)
                            } else if z <= 1. {
                                1.25 * z * z * z - 2.25 * z * z + 1.
                            } else if z < 2. {
                                -0.75 * z * z * z + 3.75 * z * z - 6. * z + 3.
                            } else {
                                0.
                            };
                            sum += w * data[p.clamp(0, old as i64 - 1) as usize];
                            denom += w;
                        }
                        want.push(sum / denom);
                    }
                    for (&a, &b) in actual.iter().zip(&want) {
                        assert!(
                            (a - b).abs() < 4e-6,
                            "{mode} {old}->{new} {exclude}: {a} != {b}"
                        );
                    }
                    if let Some(ref d) = driver {
                        let ext = reference_case(d, &m, &input);
                        let ev = w22_values(&ext["Y"]);
                        for (&a, &b) in actual.iter().zip(&ev) {
                            max = max.max((a - b).abs());
                            assert!(
                                (a - b).abs() < 5e-6,
                                "ORT {mode} {old}->{new} {exclude}: {a} != {b}"
                            );
                        }
                    }
                    cases += 1;
                    scalars += new;
                }
            }
        }
    }
    println!(
        "W25 Resize antialias {cases} cases {scalars} values max ORT error {max:e}; reference={}",
        driver.is_some()
    );
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "requires actual native software Vulkan and pinned ORT"]
fn w25_native_spatial_vulkan_same_file() {
    use aixr_vulkan::{
        enumerate_devices, AdapterKind, AdapterPolicy, SpatialWorkLimit, VulkanBackend,
    };
    let dev = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu =
        VulkanBackend::new_expected_uuid(dev.index, dev.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").expect("pinned ORT");
    let limits = tg::Limits::default();
    let dt = tg::DType::F32;
    fn lit(shape: &[usize], data: &[f64]) -> tg::Literal {
        tg::Literal {
            shape: shape.to_vec(),
            data: tg::Data::F32(
                data.iter()
                    .map(|&x| tg::FloatScalar::from_value(x))
                    .collect(),
            ),
        }
    }
    let ash = [1, 2, 3, 4];
    let a = (0..24)
        .map(|i| ((i * 7) % 13) as f64 / 8. - 0.5)
        .collect::<Vec<_>>();
    let mut cases = 0;
    let mut scalars = 0;
    let mut max = 0f64;
    let mut dispatches = 0;
    let mut verify = |m: &[u8], host: &tg::TensorSet, bytes: &tg::BinaryTensorSet| {
        let parsed = import_typed(m, &limits).unwrap();
        let before = gpu.stats();
        let got = parsed
            .run_spatial_vulkan(host, &BTreeMap::new(), &gpu, SpatialWorkLimit::DEFAULT)
            .unwrap();
        let after = gpu.stats();
        assert!(after.dispatches > before.dispatches);
        dispatches += after.dispatches - before.dispatches;
        let out = match &got["Y"].data {
            tg::Data::F32(v) => v.iter().map(|x| x.value()).collect::<Vec<_>>(),
            _ => panic!(),
        };
        let expected = reference_case(&driver, m, bytes);
        let cpu = w22_run(m, bytes);
        assert_eq!(got["Y"].shape, expected["Y"].shape);
        for v in [&expected["Y"], &cpu["Y"]] {
            max = max.max(w22_close(&out, &w22_values(v), 5e-6));
        }
        cases += 1;
        scalars += out.len();
    };
    for (oh, ow) in [(2, 5), (5, 7), (1, 1)] {
        for coord in [
            "half_pixel",
            "pytorch_half_pixel",
            "align_corners",
            "asymmetric",
        ] {
            for mode in ["linear", "nearest"] {
                let m = w22_model(
                    vec![
                        w22_decl(11, "X", dt, &ash),
                        c64("sz", &[1, 2, oh as i64, ow as i64]),
                        node(
                            "Resize",
                            &["X", "", "", "sz"],
                            "Y",
                            vec![
                                w22_str_attr("mode", mode),
                                w22_str_attr("coordinate_transformation_mode", coord),
                                w22_str_attr("nearest_mode", "floor"),
                            ],
                        ),
                        w22_decl(12, "Y", dt, &[1, 2, oh, ow]),
                    ],
                    17,
                );
                verify(
                    &m,
                    &tg::TensorSet::from([("X".into(), lit(&ash, &a))]),
                    &tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &ash, &a))]),
                );
            }
        }
    }
    let gsh = [1, 2, 4, 2];
    let g = [
        -0.75, -0.25, -1.15, 1.25, 0.2, 0.3, 2.4, -2.4, -0.42, 0.71, 0.37, -0.83, -3.2, 2.7, 0.1,
        -0.1,
    ];
    for align in [false, true] {
        for nearest in [false, true] {
            for padding in ["zeros", "border", "reflection"] {
                let m = w22_grid_padding_model(dt, &ash, &gsh, 17, align, nearest, padding);
                verify(
                    &m,
                    &tg::TensorSet::from([
                        ("X".into(), lit(&ash, &a)),
                        ("G".into(), lit(&gsh, &g)),
                    ]),
                    &tg::BinaryTensorSet::from([
                        ("X".into(), w22_float(dt, &ash, &a)),
                        ("G".into(), w22_float(dt, &gsh, &g)),
                    ]),
                );
            }
        }
    }
    let ws = [2, 1, 2, 2];
    let weight = [1., 2., 3., 4., -1., 0.5, 0.25, 2.];
    let b = [0.5, -1.];
    for stride in [1, 2] {
        for dilation in [1, 2] {
            let oh = (3 - 1) * stride + dilation + 1 - 1;
            let ow = (4 - 1) * stride + dilation + 1 - 1;
            let m = w22_model(
                vec![
                    w22_decl(11, "X", dt, &ash),
                    w22_decl(11, "W", dt, &ws),
                    w22_decl(11, "B", dt, &[2]),
                    node(
                        "ConvTranspose",
                        &["X", "W", "B"],
                        "Y",
                        vec![
                            attr("group", 2),
                            attrs("strides", &[stride as i64; 2]),
                            attrs("dilations", &[dilation as i64; 2]),
                            attrs("pads", &[0, 1, 1, 0]),
                        ],
                    ),
                    w22_decl(12, "Y", dt, &[1, 2, oh, ow]),
                ],
                17,
            );
            verify(
                &m,
                &tg::TensorSet::from([
                    ("X".into(), lit(&ash, &a)),
                    ("W".into(), lit(&ws, &weight)),
                    ("B".into(), lit(&[2], &b)),
                ]),
                &tg::BinaryTensorSet::from([
                    ("X".into(), w22_float(dt, &ash, &a)),
                    ("W".into(), w22_float(dt, &ws, &weight)),
                    ("B".into(), w22_float(dt, &[2], &b)),
                ]),
            );
        }
    }
    // Unsupported cubic profile is rejected before any GPU work.
    let m = w22_model(
        vec![
            w22_decl(11, "X", dt, &ash),
            c64("sz", &[1, 2, 5, 7]),
            node(
                "Resize",
                &["X", "", "", "sz"],
                "Y",
                vec![w22_str_attr("mode", "cubic")],
            ),
            w22_decl(12, "Y", dt, &[1, 2, 5, 7]),
        ],
        17,
    );
    let before = gpu.stats();
    assert!(import_typed(&m, &limits)
        .unwrap()
        .run_spatial_vulkan(
            &tg::TensorSet::from([("X".into(), lit(&ash, &a))]),
            &BTreeMap::new(),
            &gpu,
            SpatialWorkLimit::DEFAULT
        )
        .is_err());
    assert_eq!(gpu.stats().dispatches, before.dispatches);
    assert_eq!(gpu.stats().tensor_upload_bytes, before.tensor_upload_bytes);
    println!("W25 strict native ONNX spatial GPU: {cases} same-model cases, {scalars} F32 values, {dispatches} native dispatches, max error {max:e}");
}

#[test]
fn w25_resize19_half_pixel_symmetric() {
    let dt = tg::DType::F32;
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let mut n = 0;
    let mut max = 0f64;
    for src in [3usize, 5, 7] {
        let data = (0..src).map(|i| i as f64 * 0.25 - 0.5).collect::<Vec<_>>();
        for ratio in [0.625f32, 1.375, 1.75] {
            let scale = f64::from(ratio);
            let dst = (src as f64 * scale).floor() as usize;
            let m = w22_model(
                vec![
                    w22_decl(11, "X", dt, &[1, 1, 1, src]),
                    initializer(
                        "S",
                        1,
                        &[4],
                        [1f32, 1., 1., ratio]
                            .iter()
                            .flat_map(|x| x.to_le_bytes())
                            .collect(),
                    ),
                    node(
                        "Resize",
                        &["X", "", "S"],
                        "Y",
                        vec![
                            w22_str_attr("mode", "linear"),
                            w22_str_attr("coordinate_transformation_mode", "half_pixel_symmetric"),
                        ],
                    ),
                    w22_decl(12, "Y", dt, &[1, 1, 1, dst]),
                ],
                19,
            );
            let input =
                tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &[1, 1, 1, src], &data))]);
            let out = w22_run(&m, &input);
            let mut expected = Vec::new();
            for i in 0..dst {
                let x = ((i as f64 + 0.5) / scale - 0.5
                    + src as f64 / 2. * (1. - dst as f64 / (src as f64 * scale)))
                    .clamp(0., (src - 1) as f64);
                let lo = x.floor() as usize;
                let hi = x.ceil() as usize;
                expected.push(data[lo] * (1. - x.fract()) + data[hi] * x.fract());
            }
            let got = w22_values(&out["Y"]);
            w22_close(&got, &expected, 3e-6);
            if let Some(ref driver) = driver {
                max = max.max(w22_close(
                    &got,
                    &w22_values(&reference_case(driver, &m, &input)["Y"]),
                    3e-6,
                ));
            }
            n += dst;
        }
    }
    println!("W25 Resize19 half_pixel_symmetric 9 cases {n} values max ORT {max:e}");
}

#[test]
fn w25_shape_slice_and_reshape_allowzero_versions() {
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dt = tg::DType::F32;
    let mut count = 0;
    for opset in [15, 17, 19] {
        for (start, end, expected) in [
            (-2, 4, vec![3, 4]),
            (1, -1, vec![3]),
            (-99, 99, vec![2, 3, 4]),
            (3, 1, vec![]),
            (0, 0, vec![]),
        ] {
            let m = w22_model(
                vec![
                    w22_decl(11, "X", dt, &[2, 3, 4]),
                    node(
                        "Shape",
                        &["X"],
                        "Y",
                        vec![attr("start", start), attr("end", end)],
                    ),
                    w22_decl(12, "Y", tg::DType::I64, &[expected.len()]),
                ],
                opset,
            );
            let inp =
                tg::BinaryTensorSet::from([("X".into(), tensor_nums(dt, vec![2, 3, 4], &[0; 24]))]);
            let out = w22_run(&m, &inp);
            assert_eq!(
                out["Y"],
                tensor_nums(tg::DType::I64, vec![expected.len()], &expected)
            );
            if let Some(ref driver) = driver {
                assert_eq!(reference_case(driver, &m, &inp), out);
            }
            count += expected.len();
        }
    }
    for opset in [14, 19] {
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &[2, 0, 3]),
                c64("S", &[0, 6]),
                node("Reshape", &["X", "S"], "Y", vec![attr("allowzero", 1)]),
                w22_decl(12, "Y", dt, &[0, 6]),
            ],
            opset,
        );
        let inp = tg::BinaryTensorSet::from([("X".into(), tensor_nums(dt, vec![2, 0, 3], &[]))]);
        let out = w22_run(&m, &inp);
        assert_eq!(out["Y"], tensor_nums(dt, vec![0, 6], &[]));
        if let Some(ref driver) = driver {
            assert_eq!(reference_case(driver, &m, &inp), out);
        }
    }
    println!("W25 Shape15 and Reshape14 17 cases {count} exact shape scalars");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan device"]
fn native_topk_vulkan_paired_dynamic_k() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let dev = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu =
        VulkanBackend::new_expected_uuid(dev.index, dev.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let shape = [2, 5, 3];
    let limits = tg::Limits::default();
    let mut cases = 0;
    let mut scalars = 0;
    for dtype in [
        tg::DType::F32,
        tg::DType::F64,
        tg::DType::I32,
        tg::DType::I64,
        tg::DType::U8,
    ] {
        for axis in 0..shape.len() {
            for largest in [false, true] {
                let mut output_shape: Vec<_> = shape.iter().map(|&d| D::N(d as i64)).collect();
                output_shape[axis] = D::S("K");
                let m = w22_model(
                    vec![
                        w22_decl(11, "X", dtype, &shape),
                        w22_decl(11, "K", tg::DType::I64, &[1]),
                        w22_multi(
                            "TopK",
                            &["X", "K"],
                            &["V", "I"],
                            vec![
                                attr("axis", axis as i64 - shape.len() as i64),
                                attr("largest", i64::from(largest)),
                                attr("sorted", 0),
                            ],
                        ),
                        value(12, "V", onnx_type(dtype), &output_shape),
                        value(12, "I", 7, &output_shape),
                    ],
                    13,
                );
                let model = import_typed(&m, &limits).unwrap();
                let data = (0..30)
                    .map(|i| match dtype {
                        tg::DType::I64 => i64::MIN + (i * 7 % 11),
                        tg::DType::I32 => i64::from(i32::MAX) - (i * 7 % 11),
                        _ => i * 7 % 11,
                    })
                    .collect::<Vec<_>>();
                fn literal(dt: tg::DType, shape: Vec<usize>, v: &[i64]) -> tg::Literal {
                    let data = match dt {
                        tg::DType::F32 => tg::Data::F32(
                            v.iter()
                                .map(|&x| tg::FloatScalar::from_value(x as f64))
                                .collect(),
                        ),
                        tg::DType::F64 => tg::Data::F64(
                            v.iter()
                                .map(|&x| tg::FloatScalar::from_value(x as f64))
                                .collect(),
                        ),
                        tg::DType::I32 => tg::Data::I32(v.iter().map(|&x| x as i32).collect()),
                        tg::DType::I64 => tg::Data::I64(v.to_vec()),
                        tg::DType::U8 => tg::Data::U8(v.iter().map(|&x| x as u8).collect()),
                        _ => unreachable!(),
                    };
                    tg::Literal { shape, data }
                }
                for k in [1, shape[axis]] {
                    let inputs = tg::TensorSet::from([
                        ("X".into(), literal(dtype, shape.to_vec(), &data)),
                        ("K".into(), literal(tg::DType::I64, vec![1], &[k as i64])),
                    ]);
                    let before = gpu.stats();
                    let got = model
                        .run_topk_vulkan(&inputs, &BTreeMap::new(), &gpu, 1024)
                        .unwrap();
                    assert!(gpu.stats().dispatches > before.dispatches);
                    let (vals, ids) = w22_topk_oracle(&shape, axis, k, &data, largest);
                    let mut out = shape.to_vec();
                    out[axis] = k;
                    assert_eq!(
                        serde_json::to_value(&got["V"]).unwrap(),
                        serde_json::to_value(literal(dtype, out.clone(), &vals)).unwrap()
                    );
                    assert_eq!(
                        serde_json::to_value(&got["I"]).unwrap(),
                        serde_json::to_value(literal(tg::DType::I64, out, &ids)).unwrap()
                    );
                    let before = gpu.stats();
                    assert!(model
                        .run_topk_vulkan(&inputs, &BTreeMap::new(), &gpu, 0)
                        .is_err());
                    assert_eq!(gpu.stats(), before);
                    cases += 1;
                    scalars += vals.len() + ids.len();
                }
            }
        }
    }
    println!("Native ONNX TopK {cases} models and K variants, {scalars} paired exact independent scalars.");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan backend"]
fn native_compiled_einsum_graph_contractions() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let dev = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu =
        VulkanBackend::new_expected_uuid(dev.index, dev.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let fixtures = [
        (
            "...i,...i->...",
            vec![vec![2, 1, 3], vec![1, 2, 3]],
            vec![vec![1., 2., 3., 4., 5., 6.], vec![2., 3., 4., 3., 4., 5.]],
            vec![2, 2],
            vec![20., 26., 47., 62.],
            true,
        ),
        (
            "ij,jk->ki",
            vec![vec![2, 3], vec![3, 2]],
            vec![vec![1., 2., 3., 4., 5., 6.], vec![1., 2., 3., 4., 5., 6.]],
            vec![2, 2],
            vec![22., 49., 28., 64.],
            true,
        ),
        (
            "ij,j,k->ik",
            vec![vec![2, 2], vec![2], vec![3]],
            vec![vec![1., 2., 3., 4.], vec![5., 6.], vec![2., 4., 6.]],
            vec![2, 3],
            vec![34., 68., 102., 78., 156., 234.],
            false,
        ),
        (
            "ii->i",
            vec![vec![3, 3]],
            vec![vec![1., 2., 3., 4., 5., 6., 7., 8., 9.]],
            vec![3],
            vec![1., 5., 9.],
            false,
        ),
    ];
    for dt in [tg::DType::F32, tg::DType::F64] {
        for (eq, shapes, data, out, want, gemm) in &fixtures {
            let names = ["A", "B", "C"];
            let mut fields = shapes
                .iter()
                .enumerate()
                .map(|(i, s)| w22_decl(11, names[i], dt, s))
                .collect::<Vec<_>>();
            fields.push(node(
                "Einsum",
                &names[..shapes.len()],
                "Y",
                vec![w22_str_attr("equation", eq)],
            ));
            fields.push(w22_decl(12, "Y", dt, out));
            let m = w22_model(fields, 13);
            let parsed = import_typed(&m, &tg::Limits::default()).unwrap();
            let input =
                tg::TensorSet::from_iter(shapes.iter().zip(data).enumerate().map(|(i, (s, d))| {
                    let values = d.iter().map(|&x| tg::FloatScalar::from_value(x)).collect();
                    (
                        names[i].into(),
                        tg::Literal {
                            shape: s.clone(),
                            data: if dt == tg::DType::F32 {
                                tg::Data::F32(values)
                            } else {
                                tg::Data::F64(values)
                            },
                        },
                    )
                }));
            let graph = parsed.specialize(&input, &BTreeMap::new()).unwrap();
            if *gemm {
                assert!(graph
                    .nodes
                    .iter()
                    .any(|n| matches!(n.op, tg::Op::FloatMatmul)));
                assert!(!graph
                    .nodes
                    .iter()
                    .any(|n| matches!(n.op, tg::Op::GatherAxis { .. })));
            }
            let r = parsed
                .run_vulkan_graph(&input, &BTreeMap::new(), &gpu, 1 << 22)
                .unwrap();
            assert!(!r.fallback_used);
            assert!(r.stats.dispatches > 0);
            assert_eq!(r.outputs["Y"].shape, *out);
            let actual = match &r.outputs["Y"].data {
                tg::Data::F32(v) | tg::Data::F64(v) => {
                    v.iter().map(|x| x.value()).collect::<Vec<_>>()
                }
                _ => panic!(),
            };
            assert_eq!(&actual, want, "{eq}");
        }
    }
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan backend"]
fn native_compiled_resize_and_recurrent_graphs() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let mut cases = 0;
    let mut values = 0;
    let mut max = 0.0f64;
    for dt in [tg::DType::F32, tg::DType::F64] {
        let literal = |shape: &[usize], v: &[f64]| {
            let data = v.iter().map(|&x| tg::FloatScalar::from_value(x)).collect();
            tg::Literal {
                shape: shape.to_vec(),
                data: if dt == tg::DType::F32 {
                    tg::Data::F32(data)
                } else {
                    tg::Data::F64(data)
                },
            }
        };
        let compare = |actual: &tg::Literal, want: &[f64]| {
            let got = match &actual.data {
                tg::Data::F32(v) | tg::Data::F64(v) => {
                    v.iter().map(|s| s.value()).collect::<Vec<_>>()
                }
                _ => panic!("expected floating output"),
            };
            assert_eq!(got.len(), want.len());
            got.iter()
                .zip(want)
                .map(|(a, b)| {
                    let e = (a - b).abs();
                    assert!(
                        e < if dt == tg::DType::F32 { 2e-5 } else { 1e-10 },
                        "{a} != {b}"
                    );
                    e
                })
                .fold(0.0, f64::max)
        };
        for old in [7usize, 13] {
            for new in [3usize, 5, 17] {
                for mode in ["linear", "cubic"] {
                    for exclude in [false, true] {
                        let s = new as f64 / old as f64;
                        let filter = s.min(1.);
                        let data = (0..old)
                            .map(|i| ((i * 13) % 17) as f64 / 7. - 1.)
                            .collect::<Vec<_>>();
                        let model = w22_model(
                            vec![
                                w22_decl(11, "X", dt, &[old]),
                                c64("sizes", &[new as i64]),
                                node(
                                    "Resize",
                                    &["X", "", "", "sizes"],
                                    "Y",
                                    vec![
                                        w22_str_attr("mode", mode),
                                        attr("antialias", 1),
                                        attr("exclude_outside", i64::from(exclude)),
                                    ],
                                ),
                                w22_decl(12, "Y", dt, &[new]),
                            ],
                            18,
                        );
                        let input = tg::TensorSet::from([("X".into(), literal(&[old], &data))]);
                        let graph = import_typed(&model, &tg::Limits::default()).unwrap();
                        let got = graph
                            .run_vulkan_graph(&input, &BTreeMap::new(), &gpu, 1 << 24)
                            .unwrap();
                        assert!(!got.fallback_used && got.stats.dispatches > 0);
                        let want = (0..new)
                            .map(|i| {
                                let x = (i as f64 + 0.5) / s - 0.5;
                                let radius = (2. / filter).ceil() as i64;
                                let mut sum = 0.;
                                let mut norm = 0.;
                                for p in (x.floor() as i64 - radius)..=(x.ceil() as i64 + radius) {
                                    if exclude && (p < 0 || p >= old as i64) {
                                        continue;
                                    }
                                    let z = (x - p as f64).abs() * filter;
                                    let w = if mode == "linear" {
                                        (1. - z).max(0.)
                                    } else {
                                        w22_cubic_kernel(z, -0.75)
                                    };
                                    sum += w * data[p.clamp(0, old as i64 - 1) as usize];
                                    norm += w;
                                }
                                sum / norm
                            })
                            .collect::<Vec<_>>();
                        max = max.max(compare(&got.outputs["Y"], &want));
                        cases += 1;
                        values += new;
                    }
                }
            }
        }
        for op in ["GRU", "LSTM"] {
            for seq in [1usize, 3, 5] {
                let gate = if op == "GRU" { 3 } else { 4 };
                let x = (0..seq).map(|i| i as f64 / 3. - 0.4).collect::<Vec<_>>();
                let w = [0.4, -0.3, 0.5, -0.2];
                let r = [0.3, 0.2, -0.4, 0.1];
                let model = w22_model(
                    vec![
                        w22_decl(11, "X", dt, &[seq, 1, 1]),
                        w22_decl(11, "W", dt, &[1, gate, 1]),
                        w22_decl(11, "R", dt, &[1, gate, 1]),
                        node(op, &["X", "W", "R"], "Y", vec![attr("hidden_size", 1)]),
                        w22_decl(12, "Y", dt, &[seq, 1, 1, 1]),
                    ],
                    14,
                );
                let feed = tg::TensorSet::from([
                    ("X".into(), literal(&[seq, 1, 1], &x)),
                    ("W".into(), literal(&[1, gate, 1], &w[..gate])),
                    ("R".into(), literal(&[1, gate, 1], &r[..gate])),
                ]);
                let g = import_typed(&model, &tg::Limits::default()).unwrap();
                let got = g
                    .run_vulkan_graph(&feed, &BTreeMap::new(), &gpu, 1 << 24)
                    .unwrap();
                assert!(!got.fallback_used && got.stats.dispatches > 0);
                let (mut h, mut c) = (0., 0.);
                let mut want = vec![];
                for v in x {
                    if op == "GRU" {
                        let z = w23_sigmoid(v * w[0] + h * r[0]);
                        let reset = w23_sigmoid(v * w[1] + h * r[1]);
                        let candidate = (v * w[2] + reset * h * r[2]).tanh();
                        h = (1. - z) * candidate + z * h;
                    } else {
                        let i = w23_sigmoid(v * w[0] + h * r[0]);
                        let o = w23_sigmoid(v * w[1] + h * r[1]);
                        let f = w23_sigmoid(v * w[2] + h * r[2]);
                        c = f * c + i * (v * w[3] + h * r[3]).tanh();
                        h = o * c.tanh();
                    }
                    want.push(h);
                }
                max = max.max(compare(&got.outputs["Y"], &want));
                cases += 1;
                values += seq;
            }
        }
    }
    println!("Compiled GPU antialias Resize and recurrent graphs: {cases} cases, {values} independent values, max {max:e}");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual native software Vulkan"]
fn native_resident_nested_control_flow_no_carry_readback() {
    use aixr_vulkan::{
        enumerate_devices, AdapterKind, AdapterPolicy, TypedHostData as H, TypedValues,
        VulkanBackend,
    };
    use tg::resident::ResidentSet;
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let l = tg::Limits::default();
    let region = aixr_onnx::RegionLimits {
        max_loop_iterations: 16,
        ..Default::default()
    };
    let m = aixr_onnx::import_control(&control_fixture(false), &l, region).unwrap();
    let upload = |take: bool, choose: bool, cond: bool, trip: i64, lim: i64| -> ResidentSet {
        ResidentSet::from([
            (
                "Take".into(),
                gpu.upload_typed(H::Bool(&[take]), &[]).unwrap(),
            ),
            (
                "Choose".into(),
                gpu.upload_typed(H::Bool(&[choose]), &[]).unwrap(),
            ),
            (
                "Cond".into(),
                gpu.upload_typed(H::Bool(&[cond]), &[]).unwrap(),
            ),
            (
                "Trip".into(),
                gpu.upload_typed(H::I64(&[trip]), &[]).unwrap(),
            ),
            (
                "Limit".into(),
                gpu.upload_typed(H::I64(&[lim]), &[]).unwrap(),
            ),
            (
                "Start".into(),
                gpu.upload_typed(H::I64(&[9_007_199_254_740_993, -13]), &[2])
                    .unwrap(),
            ),
        ])
    };
    let mut cases = 0;
    let mut scalar_results = 0;
    for choose in [false, true] {
        for cond in [false, true] {
            for trip in [0i64, 1, 4, 8] {
                for lim in [-1i64, 1, 5] {
                    let input = upload(true, choose, cond, trip, lim);
                    let before = gpu.stats();
                    let out = m
                        .run_vulkan_resident(&input, &gpu, 1 << 24, &tg::CancellationToken::new())
                        .unwrap();
                    let after = gpu.stats();
                    let rounds = if cond { trip.min((lim + 1).max(1)) } else { 0 };
                    let sign = if choose { 1 } else { -1 };
                    let want = vec![
                        9_007_199_254_740_993 + rounds * 3 * sign,
                        -13 + rounds * 7 * sign,
                    ];
                    assert_eq!(out.trace.loop_iterations, rounds as u64);
                    // Only explicit scalar control and checked integer status
                    // readbacks occurred; no final or carried tensor download.
                    assert_eq!(out.control_readback_bytes, 16 + 8 * rounds as u64);
                    assert_eq!(out.iteration_index_upload_bytes, 8 * rounds as u64);
                    assert_eq!(
                        after.download_bytes - before.download_bytes,
                        out.control_readback_bytes + after.validation_download_bytes
                            - before.validation_download_bytes
                    );
                    assert_eq!(
                        gpu.download_typed(&out.outputs["final"]).unwrap(),
                        TypedValues::I64(want)
                    );
                    cases += 1;
                    scalar_results += 2;
                }
            }
        }
    }
    for (take, trip) in [(false, 2), (true, 17), (true, -1)] {
        let input = upload(take, true, true, trip, 2);
        assert!(m
            .run_vulkan_resident(&input, &gpu, 1 << 24, &tg::CancellationToken::new())
            .is_err());
    }
    let wrong = aixr_onnx::import_control(&control_fixture(true), &l, region).unwrap();
    let inputs = upload(true, true, true, 1, 1);
    let before = gpu.stats();
    assert!(wrong
        .run_vulkan_resident(&inputs, &gpu, 1 << 24, &tg::CancellationToken::new())
        .is_err());
    assert_eq!(gpu.stats(), before);
    assert!(m
        .run_vulkan_resident(&inputs, &gpu, 1, &tg::CancellationToken::new())
        .is_err());
    assert_eq!(gpu.stats(), before);
    let cancel = tg::CancellationToken::new();
    cancel.cancel();
    assert!(m
        .run_vulkan_resident(&inputs, &gpu, 1 << 24, &cancel)
        .is_err());
    assert_eq!(gpu.stats(), before);
    println!("Native nested GPU control {cases} independent dynamic paths, {scalar_results} exact >2^53 integer carry values, only scalar control and status readback.");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan backend"]
fn onnx_compiled_fusion_and_float_resident_loop() {
    use aixr_vulkan::{
        enumerate_devices, AdapterKind, AdapterPolicy, TypedHostData as H, TypedValues,
        VulkanBackend,
    };
    use tg::resident::ResidentSet;
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let dt = tg::DType::F32;
    let l = tg::Limits::default();
    let literal = |shape: &[usize], values: &[f64]| tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::F32(
            values
                .iter()
                .map(|&x| tg::FloatScalar::from_value(x))
                .collect(),
        ),
    };
    let m = w22_model(
        vec![
            w22_decl(11, "X", dt, &[3, 17]),
            w22_decl(11, "Y", dt, &[1, 17]),
            node("Add", &["X", "Y"], "A", vec![]),
            node("Tanh", &["A"], "B", vec![]),
            node("Mul", &["B", "X"], "C", vec![]),
            node("Sigmoid", &["C"], "O", vec![]),
            w22_decl(12, "O", dt, &[3, 17]),
        ],
        13,
    );
    let inputs = tg::TensorSet::from([
        (
            "X".into(),
            literal(
                &[3, 17],
                &(0..51).map(|i| i as f64 / 16. - 1.).collect::<Vec<_>>(),
            ),
        ),
        (
            "Y".into(),
            literal(
                &[1, 17],
                &(0..17).map(|i| i as f64 / 8. - 1.).collect::<Vec<_>>(),
            ),
        ),
    ]);
    let g = import_typed(&m, &l).unwrap();
    let normal = g
        .run_vulkan_graph(&inputs, &BTreeMap::new(), &gpu, 1 << 24)
        .unwrap();
    let (fused, trace) = g
        .run_vulkan_graph_fused(
            &inputs,
            &BTreeMap::new(),
            &gpu,
            1 << 24,
            &tg::CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(trace.fused_nodes, 4);
    assert_eq!(fused.stats.dispatches, 1);
    assert!(normal.stats.dispatches > fused.stats.dispatches);
    assert_eq!(
        serde_json::to_value(&normal.outputs).unwrap(),
        serde_json::to_value(&fused.outputs).unwrap()
    );
    let n = 17usize;
    let body = vec![
        w22_decl(11, "iter", tg::DType::I64, &[]),
        w22_decl(11, "keep", tg::DType::Bool, &[]),
        w22_decl(11, "state", dt, &[n]),
        node("Mul", &["state", "decay"], "scaled", vec![]),
        node("Add", &["scaled", "offset"], "next", vec![]),
        node("Less", &["iter", "limit"], "again", vec![]),
        w22_decl(12, "again", tg::DType::Bool, &[]),
        w22_decl(12, "next", dt, &[n]),
    ];
    let loop_model = w22_model(
        vec![
            w22_decl(11, "trip", tg::DType::I64, &[]),
            w22_decl(11, "cond", tg::DType::Bool, &[]),
            w22_decl(11, "initial", dt, &[n]),
            w22_decl(11, "decay", dt, &[]),
            w22_decl(11, "offset", dt, &[n]),
            w22_decl(11, "limit", tg::DType::I64, &[]),
            node(
                "Loop",
                &["trip", "cond", "initial"],
                "result",
                vec![graph_attr("body", body)],
            ),
            w22_decl(12, "result", dt, &[n]),
        ],
        13,
    );
    let control = aixr_onnx::import_control(
        &loop_model,
        &l,
        aixr_onnx::RegionLimits {
            max_loop_iterations: 16,
            ..Default::default()
        },
    )
    .unwrap();
    let initial = (0..n).map(|i| i as f32 / 16. - 0.5).collect::<Vec<_>>();
    let offset = (0..n)
        .map(|i| ((i * 3 % 11) as f32) / 8. - 0.5)
        .collect::<Vec<_>>();
    let up = |x: &[f32], shape: &[usize]| {
        gpu.upload_typed(
            H::F32Bits(&x.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
            shape,
        )
        .unwrap()
    };
    let mut checks = 0;
    for trip in [0i64, 1, 5, 12] {
        for lim in [-1i64, 2, 20] {
            let feed = ResidentSet::from([
                (
                    "trip".into(),
                    gpu.upload_typed(H::I64(&[trip]), &[]).unwrap(),
                ),
                (
                    "cond".into(),
                    gpu.upload_typed(H::Bool(&[true]), &[]).unwrap(),
                ),
                ("initial".into(), up(&initial, &[n])),
                ("decay".into(), up(&[0.75], &[])),
                ("offset".into(), up(&offset, &[n])),
                (
                    "limit".into(),
                    gpu.upload_typed(H::I64(&[lim]), &[]).unwrap(),
                ),
            ]);
            let before = gpu.stats();
            let r = control
                .run_vulkan_resident(&feed, &gpu, 1 << 24, &tg::CancellationToken::new())
                .unwrap();
            let after = gpu.stats();
            let rounds = trip.min((lim + 1).max(1));
            assert_eq!(r.control_readback_bytes, 12 + 4 * rounds as u64);
            assert_eq!(
                after.download_bytes - before.download_bytes,
                r.control_readback_bytes + after.validation_download_bytes
                    - before.validation_download_bytes
            );
            let mut want = initial.clone();
            for _ in 0..rounds {
                for (v, b) in want.iter_mut().zip(&offset) {
                    *v = *v * 0.75 + *b;
                }
            }
            assert_eq!(
                gpu.download_typed(&r.outputs["result"]).unwrap(),
                TypedValues::F32Bits(want.iter().map(|x| x.to_bits()).collect())
            );
            checks += n;
        }
    }
    println!("ONNX fused 4 nodes one dispatch; native dynamic F32 loop {checks} exact carry scalars, no numerical carry readback.");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan and optional independent ONNX Runtime reference"]
fn native_onnx_gemm_softmax_layernorm_dynamic_clip() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let dt = tg::DType::F32;
    let mut values = 0;
    let mut max = 0f64;
    let mut external = 0;
    let ref_run = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    for axis in [0, 1, -1] {
        for input_shift in [-3., 0.5, 6.] {
            let x = [1. + input_shift, -2., 3., 4., 0.5, -1.];
            let w = [0.7, -0.4, 0.3, 0.2, 0.8, -0.5];
            let bias = [0.1, -0.2];
            let scale = [1.1, 0.7];
            let beta = [0.25, -0.1];
            let lo = -0.4;
            let hi = 0.6;
            let m = w22_model(
                vec![
                    w22_decl(11, "X", dt, &[2, 3]),
                    w22_decl(11, "W", dt, &[2, 3]),
                    w22_decl(11, "C", dt, &[2]),
                    w22_decl(11, "scale", dt, &[2]),
                    w22_decl(11, "beta", dt, &[2]),
                    w22_decl(11, "lo", dt, &[]),
                    w22_decl(11, "hi", dt, &[]),
                    node(
                        "Gemm",
                        &["X", "W", "C"],
                        "G",
                        vec![
                            attr("transB", 1),
                            w22_float_attr("alpha", 0.5),
                            w22_float_attr("beta", 0.75),
                        ],
                    ),
                    node("Softmax", &["G"], "S", vec![attr("axis", axis)]),
                    node("LogSoftmax", &["G"], "L", vec![attr("axis", axis)]),
                    w22_multi(
                        "LayerNormalization",
                        &["G", "scale", "beta"],
                        &["N", "mean", "inv"],
                        vec![attr("axis", -1)],
                    ),
                    node("Clip", &["N", "lo", "hi"], "Y", vec![]),
                    w22_decl(12, "G", dt, &[2, 2]),
                    w22_decl(12, "S", dt, &[2, 2]),
                    w22_decl(12, "L", dt, &[2, 2]),
                    w22_decl(12, "N", dt, &[2, 2]),
                    w22_decl(12, "Y", dt, &[2, 2]),
                    w22_decl(12, "mean", dt, &[2, 1]),
                    w22_decl(12, "inv", dt, &[2, 1]),
                ],
                17,
            );
            let arrays = [
                ("X", vec![2, 3], x.as_slice()),
                ("W", vec![2, 3], w.as_slice()),
                ("C", vec![2], bias.as_slice()),
                ("scale", vec![2], scale.as_slice()),
                ("beta", vec![2], beta.as_slice()),
                ("lo", vec![], std::slice::from_ref(&lo)),
                ("hi", vec![], std::slice::from_ref(&hi)),
            ];
            let bins = tg::BinaryTensorSet::from_iter(
                arrays
                    .iter()
                    .map(|(id, s, v)| ((*id).into(), w22_float(dt, s, v))),
            );
            let feeds = tg::TensorSet::from_iter(arrays.iter().map(|(id, s, v)| {
                (
                    (*id).into(),
                    tg::Literal {
                        shape: s.clone(),
                        data: tg::Data::F32(
                            v.iter().map(|&x| tg::FloatScalar::from_value(x)).collect(),
                        ),
                    },
                )
            }));
            let model = import_typed(&m, &tg::Limits::default()).unwrap();
            let got = model
                .run_vulkan_graph(&feeds, &BTreeMap::new(), &gpu, 1 << 24)
                .unwrap();
            assert!(!got.fallback_used && got.stats.dispatches > 0);
            let mut g = vec![0.; 4];
            for i in 0..2 {
                for j in 0..2 {
                    g[i * 2 + j] = 0.5 * (0..3).map(|k| x[i * 3 + k] * w[j * 3 + k]).sum::<f64>()
                        + 0.75 * bias[j];
                }
            }
            let mut s = vec![0.; 4];
            let mut log = vec![0.; 4];
            for i in 0..2 {
                let ids = if axis == 0 {
                    [i, 2 + i]
                } else {
                    [2 * i, 2 * i + 1]
                };
                let maximum = g[ids[0]].max(g[ids[1]]);
                let denom = ids.iter().map(|&j| (g[j] - maximum).exp()).sum::<f64>();
                for j in ids {
                    log[j] = g[j] - maximum - denom.ln();
                    s[j] = log[j].exp();
                }
            }
            let mut means = vec![];
            let mut invs = vec![];
            let mut norm = vec![];
            for row in g.as_chunks::<2>().0 {
                let mean = (row[0] + row[1]) / 2.;
                let inv = 1.
                    / (((row[0] - mean).powi(2) + (row[1] - mean).powi(2)) / 2.
                        + f64::from(1e-5f32))
                    .sqrt();
                means.push(mean);
                invs.push(inv);
                norm.extend((0..2).map(|i| (row[i] - mean) * inv * scale[i] + beta[i]));
            }
            let y = norm.iter().map(|v| v.clamp(lo, hi)).collect::<Vec<_>>();
            let cpu = w22_run(&m, &bins);
            for (id, want) in [
                ("G", g),
                ("S", s),
                ("L", log),
                ("N", norm),
                ("Y", y),
                ("mean", means),
                ("inv", invs),
            ] {
                let data = match &got.outputs[id].data {
                    tg::Data::F32(v) => v.iter().map(|v| v.value()).collect::<Vec<_>>(),
                    _ => panic!(),
                };
                max = max.max(w22_close(&data, &want, 1e-4));
                max = max.max(w22_close(&data, &w22_values(&cpu[id]), 1e-4));
                values += data.len();
            }
            if let Some(ref r) = ref_run {
                let ext = reference_case(r, &m, &bins);
                for (id, output) in &got.outputs {
                    let data = match &output.data {
                        tg::Data::F32(v) => v.iter().map(|v| v.value()).collect::<Vec<_>>(),
                        _ => panic!(),
                    };
                    max = max.max(w22_close(&data, &w22_values(&ext[id]), 1e-4));
                    external += data.len();
                }
            }
        }
    }
    println!("Native compiled ONNX Gemm/Softmax/LogSoftmax/LayerNormalization/Clip {values} independent oracle values, {external} actual ORT, max {max:e}.");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan and optional independent ONNX Runtime reference"]
fn native_onnx_forward_convolution_and_pooling() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    fn decode(mut i: usize, shape: &[usize]) -> Vec<usize> {
        let mut coords = vec![0; shape.len()];
        for (coord, &dim) in coords.iter_mut().zip(shape).rev() {
            *coord = i % dim;
            i /= dim;
        }
        coords
    }
    fn encode(coords: &[usize], shape: &[usize]) -> usize {
        coords.iter().zip(shape).fold(0, |v, (&i, &d)| v * d + i)
    }
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dt = tg::DType::F32;
    let mut cases = 0;
    let mut values = 0;
    let mut external = 0;
    let mut explicit_external = 0;
    let mut max = 0f64;
    for rank in [1usize, 2, 3] {
        for group in [1usize, 2, 4] {
            for (stride, dilation, auto) in [
                (1usize, 1usize, "NOTSET"),
                (2, 1, "SAME_UPPER"),
                (2, 2, "SAME_LOWER"),
                (1, 2, "VALID"),
            ] {
                let spatial = (0..rank).map(|i| 4 + i % 2).collect::<Vec<_>>();
                let kernel = vec![2; rank];
                let mut before = vec![0; rank];
                let mut after = vec![0; rank];
                let outspace = (0..rank)
                    .map(|i| {
                        let effective = 1 + dilation * (kernel[i] - 1);
                        if auto.starts_with("SAME") {
                            let size = spatial[i].div_ceil(stride);
                            let padding =
                                ((size - 1) * stride + effective).saturating_sub(spatial[i]);
                            before[i] = if auto == "SAME_LOWER" {
                                padding - padding / 2
                            } else {
                                padding / 2
                            };
                            after[i] = padding - before[i];
                            size
                        } else {
                            if auto == "NOTSET" {
                                before[i] = i % 2;
                                after[i] = 1;
                            }
                            (spatial[i] + before[i] + after[i] - effective) / stride + 1
                        }
                    })
                    .collect::<Vec<_>>();
                let xsh = [vec![2, 4], spatial.clone()].concat();
                let wsh = [vec![2 * group, 4 / group], kernel.clone()].concat();
                let ysh = [vec![2, 2 * group], outspace.clone()].concat();
                let x = (0..xsh.iter().product())
                    .map(|i| ((i * 17 + 1) % 23) as f64 / 8. - 1.5)
                    .collect::<Vec<_>>();
                let w = (0..wsh.iter().product())
                    .map(|i| ((i * 7 + 2) % 13) as f64 / 16. - 0.375)
                    .collect::<Vec<_>>();
                let b = (0..2 * group)
                    .map(|i| i as f64 / 8. - 0.25)
                    .collect::<Vec<_>>();
                let mut want = vec![0.; ysh.iter().product()];
                for (i, v) in want.iter_mut().enumerate() {
                    let yc = decode(i, &ysh);
                    let oc = yc[1];
                    *v = b[oc];
                    for c in 0..wsh[1] {
                        for k in 0..kernel.iter().product() {
                            let kc = decode(k, &kernel);
                            let mut xc = vec![yc[0], oc / 2 * wsh[1] + c];
                            for axis in 0..rank {
                                let q = (yc[axis + 2] * stride + kc[axis] * dilation) as i64
                                    - before[axis] as i64;
                                if q < 0 || q >= spatial[axis] as i64 {
                                    break;
                                }
                                xc.push(q as usize);
                            }
                            if xc.len() == rank + 2 {
                                let wc = [vec![oc, c], kc].concat();
                                *v += x[encode(&xc, &xsh)] * w[encode(&wc, &wsh)];
                            }
                        }
                    }
                }
                let mut at = vec![
                    attr("group", group as i64),
                    attrs("strides", &vec![stride as i64; rank]),
                    attrs("dilations", &vec![dilation as i64; rank]),
                ];
                let explicit_pads = [before.clone(), after.clone()].concat();
                if auto == "NOTSET" {
                    at.push(attrs(
                        "pads",
                        &[before, after]
                            .concat()
                            .iter()
                            .map(|&v| v as i64)
                            .collect::<Vec<_>>(),
                    ));
                } else {
                    at.push(w22_str_attr("auto_pad", auto));
                }
                let make_model = |at: Vec<Enc>| {
                    w22_model(
                        vec![
                            w22_decl(11, "X", dt, &xsh),
                            w22_decl(11, "W", dt, &wsh),
                            w22_decl(11, "B", dt, &[2 * group]),
                            node("Conv", &["X", "W", "B"], "Y", at),
                            w22_decl(12, "Y", dt, &ysh),
                        ],
                        19,
                    )
                };
                let explicit_reference = if dilation > 1 && auto.starts_with("SAME") {
                    let mut explicit = at[..3].to_vec();
                    explicit.push(attrs(
                        "pads",
                        &explicit_pads.iter().map(|&x| x as i64).collect::<Vec<_>>(),
                    ));
                    Some(make_model(explicit))
                } else {
                    None
                };
                let m = make_model(at);
                let mut arr = vec![("X", xsh, x), ("W", wsh, w), ("B", vec![2 * group], b)];
                let bins = tg::BinaryTensorSet::from_iter(
                    arr.iter()
                        .map(|(id, s, v)| ((*id).into(), w22_float(dt, s, v))),
                );
                let feeds = tg::TensorSet::from_iter(arr.drain(..).map(|(id, s, v)| {
                    (
                        id.into(),
                        tg::Literal {
                            shape: s,
                            data: tg::Data::F32(
                                v.into_iter().map(tg::FloatScalar::from_value).collect(),
                            ),
                        },
                    )
                }));
                let model = import_typed(&m, &tg::Limits::default()).unwrap();
                let got = model
                    .run_vulkan_graph(&feeds, &BTreeMap::new(), &gpu, 1 << 26)
                    .unwrap();
                assert!(!got.fallback_used && got.stats.dispatches > 0);
                let tg::Data::F32(v) = &got.outputs["Y"].data else {
                    panic!()
                };
                let v = v.iter().map(|x| x.value()).collect::<Vec<_>>();
                max = max.max(w22_close(&v, &want, 1e-4));
                max = max.max(w22_close(&v, &w22_values(&w22_run(&m, &bins)["Y"]), 1e-4));
                if let Some(ref d) = driver {
                    let reference = explicit_reference.as_ref().unwrap_or(&m);
                    max = max.max(w22_close(
                        &v,
                        &w22_values(&reference_case(d, reference, &bins)["Y"]),
                        1e-4,
                    ));
                    if explicit_reference.is_some() {
                        explicit_external += v.len();
                    } else {
                        external += v.len();
                    }
                }
                cases += 1;
                values += v.len();
            }
        }
        for (op, include, ceil, stride) in [
            ("AveragePool", false, false, 1usize),
            ("AveragePool", true, false, 2),
            ("AveragePool", false, true, 2),
            ("MaxPool", false, false, 1),
            ("MaxPool", false, true, 2),
        ] {
            let spatial = vec![4; rank];
            let kernel = vec![3; rank];
            let before = vec![1; rank];
            let after = vec![0; rank];
            let outspace =
                vec![(4usize + 1 - 3 + (if ceil { stride - 1 } else { 0 })) / stride + 1; rank];
            let xsh = [vec![2, 2], spatial.clone()].concat();
            let ysh = [vec![2, 2], outspace.clone()].concat();
            let x = (0..xsh.iter().product())
                .map(|i| ((i * 13) % 19) as f64 / 8. - 1.5)
                .collect::<Vec<_>>();
            let mut want = Vec::new();
            for i in 0..ysh.iter().product() {
                let yc = decode(i, &ysh);
                let mut nums = vec![];
                for j in 0..kernel.iter().product() {
                    let kc = decode(j, &kernel);
                    let mut xc = vec![yc[0], yc[1]];
                    let mut padded = true;
                    let mut valid = true;
                    for a in 0..rank {
                        let q = (yc[a + 2] * stride + kc[a]) as i64 - before[a] as i64;
                        padded &= q >= -(before[a] as i64) && q < (spatial[a] + after[a]) as i64;
                        if q < 0 || q >= spatial[a] as i64 {
                            valid = false;
                        } else {
                            xc.push(q as usize);
                        }
                    }
                    if valid {
                        nums.push(x[encode(&xc, &xsh)]);
                    } else if include && padded {
                        nums.push(0.);
                    }
                }
                want.push(if op == "MaxPool" {
                    nums.into_iter().fold(f64::NEG_INFINITY, f64::max)
                } else {
                    nums.iter().sum::<f64>() / nums.len() as f64
                });
            }
            let mut at = vec![
                attrs("kernel_shape", &vec![3; rank]),
                attrs("strides", &vec![stride as i64; rank]),
                attrs("pads", &[vec![1; rank], vec![0; rank]].concat()),
                attr("ceil_mode", i64::from(ceil)),
            ];
            if op == "AveragePool" {
                at.push(attr("count_include_pad", i64::from(include)));
            }
            let m = w22_model(
                vec![
                    w22_decl(11, "X", dt, &xsh),
                    node(op, &["X"], "Y", at),
                    w22_decl(12, "Y", dt, &ysh),
                ],
                19,
            );
            let bins = tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &xsh, &x))]);
            let feeds = tg::TensorSet::from([(
                "X".into(),
                tg::Literal {
                    shape: xsh,
                    data: tg::Data::F32(x.into_iter().map(tg::FloatScalar::from_value).collect()),
                },
            )]);
            let got = import_typed(&m, &tg::Limits::default())
                .unwrap()
                .run_vulkan_graph(&feeds, &BTreeMap::new(), &gpu, 1 << 26)
                .unwrap();
            assert!(!got.fallback_used && got.stats.dispatches > 0);
            let tg::Data::F32(v) = &got.outputs["Y"].data else {
                panic!()
            };
            let v = v.iter().map(|x| x.value()).collect::<Vec<_>>();
            max = max.max(w22_close(&v, &want, 1e-4));
            max = max.max(w22_close(&v, &w22_values(&w22_run(&m, &bins)["Y"]), 1e-4));
            if let Some(ref d) = driver {
                max = max.max(w22_close(
                    &v,
                    &w22_values(&reference_case(d, &m, &bins)["Y"]),
                    1e-4,
                ));
                external += v.len();
            }
            cases += 1;
            values += v.len();
        }
    }
    println!("Native ONNX forward Conv and pooling {cases} rank1/2/3 cases, {values} independent outputs, {external} exact-schema ORT, {explicit_external} equivalent explicit-padding ORT (ORT rejects dilated SAME), max error {max:e}");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan and optional independent ONNX Runtime reference"]
fn native_onnx_dynamic_pad_modes_exact() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dt = tg::DType::I64;
    let mut cases = 0;
    let mut count = 0;
    let mut external = 0;
    let raw = [
        9007199254740993,
        -9007199254740995,
        7,
        19,
        31,
        47,
        63,
        81,
        97,
        101,
        113,
        127,
    ];
    for (mode, pads, axes, expected_columns, expected_rows) in [
        (
            "constant",
            vec![2, -1, 1, 1],
            vec![1, 0],
            vec![-1, -1, 0, 1, 2, 3, -1],
            vec![1, 2, -1],
        ),
        (
            "constant",
            vec![1, 1, 2, -1],
            vec![1, 0],
            vec![-1, 0, 1, 2, 3, -1, -1],
            vec![-1, 0, 1],
        ),
        (
            "edge",
            vec![2, 1],
            vec![-1],
            vec![0, 0, 0, 1, 2, 3, 3],
            vec![0, 1, 2],
        ),
        (
            "reflect",
            vec![2, 1],
            vec![1],
            vec![2, 1, 0, 1, 2, 3, 2],
            vec![0, 1, 2],
        ),
        (
            "wrap",
            vec![2, 1],
            vec![-1],
            vec![2, 3, 0, 1, 2, 3, 0],
            vec![0, 1, 2],
        ),
        (
            "reflect",
            vec![-1, 1],
            vec![1],
            vec![1, 2, 3, 2],
            vec![0, 1, 2],
        ),
    ] {
        let output_shape = vec![expected_rows.len(), expected_columns.len()];
        let fill = -77777777777777777i64;
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &[3, 4]),
                w22_decl(11, "pads", dt, &[pads.len()]),
                w22_decl(11, "axes", dt, &[axes.len()]),
                w22_decl(11, "fill", dt, &[]),
                node(
                    "Pad",
                    &["X", "pads", "fill", "axes"],
                    "Y",
                    vec![w22_str_attr("mode", mode)],
                ),
                w22_decl(12, "Y", dt, &output_shape),
            ],
            19,
        );
        let bins = tg::BinaryTensorSet::from([
            ("X".into(), tensor_nums(dt, vec![3, 4], &raw)),
            ("pads".into(), tensor_nums(dt, vec![pads.len()], &pads)),
            ("axes".into(), tensor_nums(dt, vec![axes.len()], &axes)),
            ("fill".into(), tensor_nums(dt, vec![], &[fill])),
        ]);
        let feeds = tg::TensorSet::from([
            (
                "X".into(),
                tg::Literal {
                    shape: vec![3, 4],
                    data: tg::Data::I64(raw.to_vec()),
                },
            ),
            (
                "pads".into(),
                tg::Literal {
                    shape: vec![pads.len()],
                    data: tg::Data::I64(pads),
                },
            ),
            (
                "axes".into(),
                tg::Literal {
                    shape: vec![axes.len()],
                    data: tg::Data::I64(axes),
                },
            ),
            (
                "fill".into(),
                tg::Literal {
                    shape: vec![],
                    data: tg::Data::I64(vec![fill]),
                },
            ),
        ]);
        let expected = expected_rows
            .iter()
            .flat_map(|r| {
                expected_columns.iter().map(|c| {
                    if *r < 0 || *c < 0 {
                        fill
                    } else {
                        raw[(*r * 4 + *c) as usize]
                    }
                })
            })
            .collect::<Vec<_>>();
        let model = import_typed(&m, &tg::Limits::default()).unwrap();
        let got = model
            .run_vulkan_graph(&feeds, &BTreeMap::new(), &gpu, 1 << 20)
            .unwrap();
        assert!(!got.fallback_used && got.stats.dispatches > 0);
        let tg::Data::I64(got) = &got.outputs["Y"].data else {
            panic!()
        };
        assert_eq!(got, &expected, "{mode}");
        assert_eq!(ints(&w22_run(&m, &bins)["Y"]), expected);
        if let Some(ref d) = driver {
            assert_eq!(ints(&reference_case(d, &m, &bins)["Y"]), expected);
            external += expected.len();
        }
        count += expected.len();
        cases += 1;
    }
    println!("Native dynamic Pad {cases} cases, {count} exact I64 outputs including >2^53, {external} actual ORT.");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan and optional independent ONNX Runtime reference"]
fn native_onnx_pool_indices_and_global() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dt = tg::DType::F32;
    let mut checks = 0;
    let mut external = 0;
    for shift in [0., -7., 3.5] {
        // Repeated maxima exercise the first input-index tie policy.
        let x = (0..24)
            .map(|i| ([1., 4., 4., 2., 4., -3.][i % 6]) + shift + ((i / 6) as f64) * 0.125)
            .collect::<Vec<_>>();
        let shape = [2, 2, 2, 3];
        let output_shape = [2, 2, 2, 3];
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &shape),
                w22_multi(
                    "MaxPool",
                    &["X"],
                    &["Y", "I"],
                    vec![attrs("kernel_shape", &[2, 2]), attrs("pads", &[0, 0, 1, 1])],
                ),
                node("GlobalAveragePool", &["X"], "A", vec![]),
                node("GlobalMaxPool", &["X"], "M", vec![]),
                w22_decl(12, "Y", dt, &output_shape),
                w22_decl(12, "I", tg::DType::I64, &output_shape),
                w22_decl(12, "A", dt, &[2, 2, 1, 1]),
                w22_decl(12, "M", dt, &[2, 2, 1, 1]),
            ],
            19,
        );
        let bins = tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &shape, &x))]);
        let feeds = tg::TensorSet::from([(
            "X".into(),
            tg::Literal {
                shape: shape.to_vec(),
                data: tg::Data::F32(x.iter().map(|&v| tg::FloatScalar::from_value(v)).collect()),
            },
        )]);
        let mut want = vec![];
        let mut ids = vec![];
        let mut means = vec![];
        let mut maxima = vec![];
        for (f, row) in x.as_chunks::<6>().0.iter().enumerate() {
            means.push(row.iter().sum::<f64>() / 6.);
            maxima.push(row.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            for y in 0..2 {
                for x in 0..3 {
                    let mut chosen = y * 3 + x;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            if y + dy < 2 && x + dx < 3 {
                                let i = (y + dy) * 3 + x + dx;
                                if row[i] > row[chosen] {
                                    chosen = i;
                                }
                            }
                        }
                    }
                    want.push(row[chosen]);
                    ids.push((f * 6 + chosen) as i64);
                }
            }
        }
        let got = import_typed(&m, &tg::Limits::default())
            .unwrap()
            .run_vulkan_graph(&feeds, &BTreeMap::new(), &gpu, 1 << 22)
            .unwrap();
        assert!(!got.fallback_used && got.stats.dispatches > 0);
        let tg::Data::I64(i) = &got.outputs["I"].data else {
            panic!()
        };
        assert_eq!(i, &ids);
        checks += i.len();
        for (name, expected) in [("Y", want), ("A", means), ("M", maxima)] {
            let tg::Data::F32(v) = &got.outputs[name].data else {
                panic!()
            };
            let v = v.iter().map(|v| v.value()).collect::<Vec<_>>();
            w22_close(&v, &expected, 1e-6);
            checks += v.len();
        }
        if let Some(ref d) = driver {
            let ext = reference_case(d, &m, &bins);
            assert_eq!(ints(&ext["I"]), ids);
            external += ids.len();
            for name in ["Y", "A", "M"] {
                let tg::Data::F32(v) = &got.outputs[name].data else {
                    panic!()
                };
                let v = v.iter().map(|v| v.value()).collect::<Vec<_>>();
                w22_close(&v, &w22_values(&ext[name]), 1e-6);
                external += v.len();
            }
        }
    }
    println!("ONNX MaxPool stable row-major argmax and Global pooling {checks} independent outputs, {external} actual ORT.");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan and optional independent ONNX Runtime reference"]
fn native_onnx_channel_normalization_training_and_inference() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").ok();
    let dt = tg::DType::F32;
    let mut checks = 0;
    let mut external = 0;
    let mut max = 0f64;
    for spatial in [vec![4], vec![2, 3], vec![2, 2, 3]] {
        let count = spatial.iter().product::<usize>();
        let xsh = [vec![2, 3], spatial].concat();
        let x = (0..6 * count)
            .map(|i| ((i * 17 + 3) % 31) as f64 / 8. - 2.)
            .collect::<Vec<_>>();
        let scale = [0.5, 1.25, -0.75];
        let bias = [0.25, -0.5, 0.125];
        let mean = [0.5, -0.25, 1.];
        let var = [0.75, 2., 4.];
        let eps = f64::from(1e-5f32);
        let momentum = 0.75;
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &xsh),
                w22_decl(11, "scale", dt, &[3]),
                w22_decl(11, "bias", dt, &[3]),
                w22_decl(11, "mean", dt, &[3]),
                w22_decl(11, "var", dt, &[3]),
                node(
                    "BatchNormalization",
                    &["X", "scale", "bias", "mean", "var"],
                    "B",
                    vec![],
                ),
                w22_multi(
                    "BatchNormalization",
                    &["X", "scale", "bias", "mean", "var"],
                    &["T", "TM", "TV"],
                    vec![
                        attr("training_mode", 1),
                        w22_float_attr("momentum", momentum as f32),
                    ],
                ),
                node(
                    "InstanceNormalization",
                    &["X", "scale", "bias"],
                    "I",
                    vec![],
                ),
                w22_decl(12, "B", dt, &xsh),
                w22_decl(12, "T", dt, &xsh),
                w22_decl(12, "I", dt, &xsh),
                w22_decl(12, "TM", dt, &[3]),
                w22_decl(12, "TV", dt, &[3]),
            ],
            19,
        );
        let arrays = [
            ("X", xsh.clone(), x.as_slice()),
            ("scale", vec![3], scale.as_slice()),
            ("bias", vec![3], bias.as_slice()),
            ("mean", vec![3], mean.as_slice()),
            ("var", vec![3], var.as_slice()),
        ];
        let bins = tg::BinaryTensorSet::from_iter(
            arrays
                .iter()
                .map(|(id, s, v)| ((*id).into(), w22_float(dt, s, v))),
        );
        let feeds = tg::TensorSet::from_iter(arrays.iter().map(|(id, s, v)| {
            (
                (*id).into(),
                tg::Literal {
                    shape: s.clone(),
                    data: tg::Data::F32(
                        v.iter().map(|&x| tg::FloatScalar::from_value(x)).collect(),
                    ),
                },
            )
        }));
        let mut train_mean = [0.; 3];
        let mut train_var = [0.; 3];
        let moments = |v: &[f64]| {
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            (
                mean,
                v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64,
            )
        };
        for c in 0..3 {
            let mut both = x[c * count..(c + 1) * count].to_vec();
            both.extend_from_slice(&x[(3 + c) * count..(4 + c) * count]);
            (train_mean[c], train_var[c]) = moments(&both);
        }
        let mut inference = vec![];
        let mut trained = vec![];
        let mut instance = vec![];
        for (r, row) in x.chunks_exact(count).enumerate() {
            let c = r % 3;
            let (im, iv) = moments(row);
            for &v in row {
                inference.push((v - mean[c]) / (var[c] + eps).sqrt() * scale[c] + bias[c]);
                trained
                    .push((v - train_mean[c]) / (train_var[c] + eps).sqrt() * scale[c] + bias[c]);
                instance.push((v - im) / (iv + eps).sqrt() * scale[c] + bias[c]);
            }
        }
        let tm = (0..3)
            .map(|c| momentum * mean[c] + (1. - momentum) * train_mean[c])
            .collect::<Vec<_>>();
        let tv = (0..3)
            .map(|c| momentum * var[c] + (1. - momentum) * train_var[c])
            .collect::<Vec<_>>();
        let model = import_typed(&m, &tg::Limits::default()).unwrap();
        let got = model
            .run_vulkan_graph(&feeds, &BTreeMap::new(), &gpu, 1 << 24)
            .unwrap();
        assert!(!got.fallback_used && got.stats.dispatches > 0);
        let cpu = w22_run(&m, &bins);
        for (id, want) in [
            ("B", inference),
            ("T", trained),
            ("I", instance),
            ("TM", tm),
            ("TV", tv),
        ] {
            let tg::Data::F32(v) = &got.outputs[id].data else {
                panic!()
            };
            let v = v.iter().map(|v| v.value()).collect::<Vec<_>>();
            max = max.max(w22_close(&v, &want, 1e-5));
            max = max.max(w22_close(&v, &w22_values(&cpu[id]), 1e-5));
            checks += v.len();
        }
        if let Some(ref d) = driver {
            let ext = reference_case(d, &m, &bins);
            for (id, out) in &got.outputs {
                let tg::Data::F32(v) = &out.data else {
                    panic!()
                };
                let v = v.iter().map(|v| v.value()).collect::<Vec<_>>();
                max = max.max(w22_close(&v, &w22_values(&ext[id]), 1e-5));
                external += v.len();
            }
        }
    }
    println!("Native channel normalization {checks} independent scalars, {external} actual ORT, max error {max:e}");
}

#[test]
fn native_cumsum_dynamic_axis_and_trilu_offsets() {
    let shape = [D::N(2), D::N(2), D::N(3)];
    let vals = [1_i64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let binary = |axis: i64, k: i64| {
        BTreeMap::from([
            (
                "X".into(),
                tg::BinaryLiteral {
                    shape: vec![2, 2, 3],
                    dtype: tg::DType::I64,
                    bytes: b64(&vals),
                },
            ),
            (
                "axis".into(),
                tg::BinaryLiteral {
                    shape: vec![],
                    dtype: tg::DType::I64,
                    bytes: b64(&[axis]),
                },
            ),
            (
                "k".into(),
                tg::BinaryLiteral {
                    shape: vec![],
                    dtype: tg::DType::I64,
                    bytes: b64(&[k]),
                },
            ),
        ])
    };
    let read = |v: &tg::BinaryLiteral| {
        v.bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect::<Vec<_>>()
    };
    for reverse in [false, true] {
        for exclusive in [false, true] {
            for upper in [false, true] {
                let raw = w22_model(
                    vec![
                        value(11, "X", 7, &shape),
                        value(11, "axis", 7, &[]),
                        value(11, "k", 7, &[]),
                        node(
                            "CumSum",
                            &["X", "axis"],
                            "Y",
                            vec![
                                attr("reverse", i64::from(reverse)),
                                attr("exclusive", i64::from(exclusive)),
                            ],
                        ),
                        node(
                            "Trilu",
                            &["Y", "k"],
                            "Z",
                            vec![attr("upper", i64::from(upper))],
                        ),
                        value(12, "Y", 7, &shape),
                        value(12, "Z", 7, &shape),
                    ],
                    14,
                );
                let parsed = import_typed(&raw, &tg::Limits::default()).unwrap();
                let mut session =
                    TypedOnnxSession::new(parsed, Default::default(), Default::default()).unwrap();
                for axis in [-3_i64, -2, -1, 0, 1, 2] {
                    let canonical = axis.rem_euclid(3) as usize;
                    let dims = [2, 2, 3];
                    for k in [i64::MIN, -2, -1, 0, 1, 2, i64::MAX] {
                        let out = session.run_binary(&binary(axis, k)).unwrap();
                        let expected: Vec<i64> = (0..12)
                            .map(|i| {
                                let coord = [i / 6, (i / 3) % 2, i % 3];
                                (0..dims[canonical])
                                    .filter(|&j| {
                                        if reverse {
                                            j > coord[canonical]
                                                || (!exclusive && j == coord[canonical])
                                        } else {
                                            j < coord[canonical]
                                                || (!exclusive && j == coord[canonical])
                                        }
                                    })
                                    .map(|j| {
                                        let mut c = coord;
                                        c[canonical] = j;
                                        vals[c[0] * 6 + c[1] * 3 + c[2]]
                                    })
                                    .sum()
                            })
                            .collect();
                        assert_eq!(read(&out["Y"]), expected);
                        let triangle: Vec<_> = expected
                            .iter()
                            .enumerate()
                            .map(|(i, &v)| {
                                let d = (i % 3) as i64 - ((i / 3) % 2) as i64;
                                if if upper { d >= k } else { d <= k } {
                                    v
                                } else {
                                    0
                                }
                            })
                            .collect();
                        assert_eq!(read(&out["Z"]), triangle);
                    }
                }
                assert!(session.run_binary(&binary(-4, 0)).is_err());
                assert!(session.run_binary(&binary(3, 0)).is_err());
                assert_eq!(session.stats().resident_plans, 1);
            }
        }
    }
    // Omitted optional offset defaults to the main diagonal; opset 13 must
    // reject Trilu, which was introduced in opset 14.
    let model_fields = vec![
        value(11, "X", 7, &shape),
        node("Trilu", &["X"], "Z", vec![]),
        value(12, "Z", 7, &shape),
    ];
    assert!(import_typed(&w22_model(model_fields.clone(), 13), &tg::Limits::default()).is_err());
    let m = import_typed(&w22_model(model_fields, 14), &tg::Limits::default()).unwrap();
    let mut session = TypedOnnxSession::new(m, Default::default(), Default::default()).unwrap();
    let mut only_x = binary(0, 0);
    only_x.remove("axis");
    only_x.remove("k");
    assert_eq!(
        read(&session.run_binary(&only_x).unwrap()["Z"]),
        vec![1, 2, 3, 0, 5, 6, 7, 8, 9, 0, 11, 12]
    );
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_vulkan_cumsum_trilu_dynamic_onnx_graph() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices().unwrap().remove(0);
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let shape = [D::N(2), D::N(3)];
    let raw = w22_model(
        vec![
            value(11, "X", 7, &shape),
            value(11, "axis", 7, &[]),
            value(11, "k", 7, &[]),
            node(
                "CumSum",
                &["X", "axis"],
                "Y",
                vec![attr("reverse", 1), attr("exclusive", 1)],
            ),
            node("Trilu", &["Y", "k"], "Z", vec![attr("upper", 0)]),
            value(12, "Z", 7, &shape),
        ],
        14,
    );
    let model = import_typed(&raw, &tg::Limits::default()).unwrap();
    let mut session = TypedOnnxSession::new(
        import_typed(&raw, &tg::Limits::default()).unwrap(),
        Default::default(),
        Default::default(),
    )
    .unwrap();
    let a = vec![9_007_199_254_740_993, 2, 3, -4, 5, 6];
    let mut cases = 0;
    for axis in [-2, -1, 0, 1] {
        for k in [i64::MIN, -1, 0, 1, i64::MAX] {
            let feed = BTreeMap::from([
                (
                    "X".into(),
                    tg::Literal {
                        shape: vec![2, 3],
                        data: tg::Data::I64(a.clone()),
                    },
                ),
                (
                    "axis".into(),
                    tg::Literal {
                        shape: vec![],
                        data: tg::Data::I64(vec![axis]),
                    },
                ),
                (
                    "k".into(),
                    tg::Literal {
                        shape: vec![],
                        data: tg::Data::I64(vec![k]),
                    },
                ),
            ]);
            let cpu = session.run(&feed).unwrap();
            let out = model
                .run_vulkan_graph(&feed, &BTreeMap::new(), &gpu, 1 << 20)
                .unwrap();
            assert!(!out.fallback_used);
            assert_eq!(out.stats.dispatches, 2);
            assert_eq!(
                serde_json::to_value(&cpu.outputs).unwrap(),
                serde_json::to_value(&out.outputs).unwrap()
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 20);
}

fn one_hot_fixture(axis: i64, scalar_depth: bool, depth_type: i64) -> Vec<u8> {
    let mut out = vec![D::N(2), D::N(3)];
    out.insert(axis.rem_euclid(3) as usize, D::Any);
    w22_model(
        vec![
            value(11, "indices", 7, &[D::N(2), D::N(3)]),
            value(
                11,
                "depth",
                depth_type,
                if scalar_depth { &[] } else { &[D::N(1)] },
            ),
            value(11, "values", 7, &[D::N(2)]),
            node(
                "OneHot",
                &["indices", "depth", "values"],
                "Y",
                vec![attr("axis", axis)],
            ),
            value(12, "Y", 7, &out),
        ],
        13,
    )
}
fn one_hot_feed(depth: i64, scalar: bool, depth_type: i64) -> tg::TensorSet {
    BTreeMap::from([
        (
            "indices".into(),
            tg::Literal {
                shape: vec![2, 3],
                data: tg::Data::I64(vec![i64::MIN, -1, 0, 2, 3, i64::MAX]),
            },
        ),
        (
            "depth".into(),
            tg::Literal {
                shape: if scalar { vec![] } else { vec![1] },
                data: if depth_type == 6 {
                    tg::Data::I32(vec![depth as i32])
                } else {
                    tg::Data::I64(vec![depth])
                },
            },
        ),
        (
            "values".into(),
            tg::Literal {
                shape: vec![2],
                data: tg::Data::I64(vec![i64::MIN + 1, i64::MAX]),
            },
        ),
    ])
}
#[test]
fn one_hot_dynamic_scalar_and_vector_depth_specialization() {
    let l = tg::Limits::default();
    let labels = [i64::MIN, -1, 0, 2, 3, i64::MAX];
    for axis in [-3, -2, -1, 0, 1, 2] {
        for (scalar, dt) in [(true, 6), (false, 7)] {
            let raw = one_hot_fixture(axis, scalar, dt);
            let model = import_typed(&raw, &l).unwrap();
            let mut session =
                TypedOnnxSession::new(model, Default::default(), Default::default()).unwrap();
            for depth in [1, 3, 5, 1] {
                let out = session.run(&one_hot_feed(depth, scalar, dt)).unwrap();
                let axis = axis.rem_euclid(3) as usize;
                let mut s = vec![2, 3];
                s.insert(axis, depth as usize);
                let expected: Vec<_> = (0..6 * depth as usize)
                    .map(|i| {
                        let c = [i / (s[1] * s[2]), i / s[2] % s[1], i % s[2]];
                        let ix: Vec<_> = c
                            .into_iter()
                            .enumerate()
                            .filter_map(|(j, v)| (j != axis).then_some(v))
                            .collect();
                        let label = labels[ix[0] * 3 + ix[1]];
                        if label == c[axis] as i64 || label == c[axis] as i64 - depth {
                            i64::MAX
                        } else {
                            i64::MIN + 1
                        }
                    })
                    .collect();
                assert_eq!(out.outputs["Y"].shape, s);
                match &out.outputs["Y"].data {
                    tg::Data::I64(v) => assert_eq!(v, &expected),
                    _ => panic!(),
                }
            }
            assert_eq!(session.stats().resident_plans, 3);
            assert!(session.run(&one_hot_feed(0, scalar, dt)).is_err());
            assert!(session.run(&one_hot_feed(-1, scalar, dt)).is_err());
        }
    }
}
#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_vulkan_one_hot_dynamic_depth_graph() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices().unwrap().remove(0);
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    for axis in [-3, -2, -1, 0, 1, 2] {
        let raw = one_hot_fixture(axis, true, 7);
        let model = import_typed(&raw, &tg::Limits::default()).unwrap();
        let mut cpu = TypedOnnxSession::new(
            import_typed(&raw, &tg::Limits::default()).unwrap(),
            Default::default(),
            Default::default(),
        )
        .unwrap();
        for depth in [1, 3, 7] {
            let f = one_hot_feed(depth, true, 7);
            let result = model
                .run_vulkan_graph(&f, &BTreeMap::new(), &gpu, 1 << 20)
                .unwrap();
            let expect = cpu.run(&f).unwrap();
            assert!(!result.fallback_used);
            assert_eq!(result.stats.dispatches, 1);
            assert_eq!(
                serde_json::to_value(result.outputs).unwrap(),
                serde_json::to_value(expect.outputs).unwrap()
            );
        }
    }
}

#[test]
#[ignore = "requires official ONNX Runtime 1.22 artifact adapter"]
fn actual_ort_one_hot_same_input_integer_profile() {
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").expect("set official ORT adapter");
    let mut total = 0;
    for axis in [-3, -2, -1, 0, 1, 2] {
        for scalar in [false, true] {
            let raw = one_hot_fixture(axis, scalar, 7);
            let parsed = import_typed(&raw, &tg::Limits::default()).unwrap();
            let mut native =
                TypedOnnxSession::new(parsed, Default::default(), Default::default()).unwrap();
            for depth in [1, 3, 5] {
                let f = tg::BinaryTensorSet::from([
                    (
                        "indices".to_owned(),
                        tensor_nums(
                            tg::DType::I64,
                            vec![2, 3],
                            &[i64::MIN, -1, 0, 2, 3, i64::MAX],
                        ),
                    ),
                    (
                        "depth".to_owned(),
                        tensor_nums(
                            tg::DType::I64,
                            if scalar { vec![] } else { vec![1] },
                            &[depth],
                        ),
                    ),
                    (
                        "values".to_owned(),
                        tensor_nums(tg::DType::I64, vec![2], &[i64::MIN + 1, i64::MAX]),
                    ),
                ]);
                let actual = native.run_binary(&f).unwrap();
                let reference = reference_case(&driver, &raw, &f);
                assert_eq!(actual, reference);
                total += depth * 6;
            }
        }
    }
    println!("{total} exact I64 scalars against official ORT 1.22");
}

fn range_fixture(dt: i64) -> Vec<u8> {
    w22_model(
        vec![
            value(11, "start", dt, &[]),
            value(11, "limit", dt, &[]),
            value(11, "delta", dt, &[]),
            node("Range", &["start", "limit", "delta"], "Y", vec![]),
            value(12, "Y", dt, &[D::Any]),
        ],
        13,
    )
}
fn range_feed(dt: i64, start: i64, limit: i64, delta: i64) -> tg::TensorSet {
    [("start", start), ("limit", limit), ("delta", delta)]
        .into_iter()
        .map(|(name, v)| {
            (
                name.to_owned(),
                tg::Literal {
                    shape: vec![],
                    data: if dt == 6 {
                        tg::Data::I32(vec![v as i32])
                    } else {
                        tg::Data::I64(vec![v])
                    },
                },
            )
        })
        .collect()
}
#[test]
fn native_range_dynamic_integer_specialization_and_extremes() {
    for dt in [6, 7] {
        let raw = range_fixture(dt);
        let model = import_typed(&raw, &tg::Limits::default()).unwrap();
        let mut session =
            TypedOnnxSession::new(model, Default::default(), Default::default()).unwrap();
        let cases = [
            (3, 9, 3, vec![3, 6]),
            (10, 4, -2, vec![10, 8, 6]),
            (2, 5, -1, vec![]),
            (4, 4, 1, vec![]),
            (0, 3, 2, vec![0, 2]),
            (3, 9, 3, vec![3, 6]),
        ];
        for (a, b, d, expected) in cases {
            let actual = session.run(&range_feed(dt, a, b, d)).unwrap();
            assert_eq!(actual.outputs["Y"].shape, &[expected.len()]);
            let v = match &actual.outputs["Y"].data {
                tg::Data::I32(v) => v.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
                tg::Data::I64(v) => v.clone(),
                _ => panic!(),
            };
            assert_eq!(v, expected);
        }
        assert!(session.run(&range_feed(dt, 0, 1, 0)).is_err());
        assert_eq!(session.stats().resident_plans, 5);
        let (a, b, d) = if dt == 6 {
            (
                i64::from(i32::MIN),
                i64::from(i32::MAX),
                i64::from(i32::MAX),
            )
        } else {
            (i64::MIN, i64::MAX, i64::MAX)
        };
        let actual = session.run(&range_feed(dt, a, b, d)).unwrap();
        let v = match &actual.outputs["Y"].data {
            tg::Data::I32(v) => v.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
            tg::Data::I64(v) => v.clone(),
            _ => panic!(),
        };
        assert_eq!(v, vec![a, -1, b - 1]);
    }
}
#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_vulkan_integer_range_dynamic_graph() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices().unwrap().remove(0);
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    for dt in [6, 7] {
        let raw = range_fixture(dt);
        let model = import_typed(&raw, &tg::Limits::default()).unwrap();
        let mut cpu = TypedOnnxSession::new(
            import_typed(&raw, &tg::Limits::default()).unwrap(),
            Default::default(),
            Default::default(),
        )
        .unwrap();
        for (a, b, d) in [(3, 9, 3), (10, 4, -2), (2, 5, -1), (4, 4, 1), (0, 3, 2)] {
            let feed = range_feed(dt, a, b, d);
            let expected = cpu.run(&feed).unwrap();
            let actual = model
                .run_vulkan_graph(&feed, &BTreeMap::new(), &gpu, 1 << 20)
                .unwrap();
            assert_eq!(actual.stats.dispatches, 1);
            assert!(!actual.fallback_used);
            assert_eq!(
                serde_json::to_value(actual.outputs).unwrap(),
                serde_json::to_value(expected.outputs).unwrap()
            );
        }
    }
}
#[test]
#[ignore = "requires official ONNX Runtime 1.22 artifact adapter"]
fn actual_ort_native_integer_range_profile() {
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").expect("set official ORT adapter");
    for dt in [tg::DType::I32, tg::DType::I64] {
        let raw = range_fixture(if dt == tg::DType::I32 { 6 } else { 7 });
        for (a, b, d) in [
            (3, 9, 3),
            (10, 4, -2),
            (2, 5, -1),
            (4, 4, 1),
            (0, 3, 2),
            (-11, 14, 3),
            (7, -10, -3),
        ] {
            let f = BTreeMap::from([
                ("start".into(), tensor_nums(dt, vec![], &[a])),
                ("limit".into(), tensor_nums(dt, vec![], &[b])),
                ("delta".into(), tensor_nums(dt, vec![], &[d])),
            ]);
            assert_eq!(w22_run(&raw, &f), reference_case(&driver, &raw, &f));
        }
    }
}

fn float_range_binary(dt: tg::DType, a: f64, b: f64, d: f64) -> tg::BinaryTensorSet {
    [("start", a), ("limit", b), ("delta", d)]
        .into_iter()
        .map(|(name, v)| {
            let bytes = if dt == tg::DType::F32 {
                (v as f32).to_le_bytes().to_vec()
            } else {
                v.to_le_bytes().to_vec()
            };
            (
                name.to_owned(),
                tg::BinaryLiteral {
                    dtype: dt,
                    shape: vec![],
                    bytes,
                },
            )
        })
        .collect()
}
#[test]
#[ignore = "requires official ORT artifact adapter"]
fn actual_ort_native_float_range_profile() {
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").expect("set ORT adapter");
    let mut count = 0;
    for dt in [tg::DType::F32, tg::DType::F64] {
        let raw = range_fixture(if dt == tg::DType::F32 { 1 } else { 11 });
        for (a, b, d) in [
            (0.1, 1.1, 0.1),
            (1.25, -0.5, -0.125),
            (-2.5, 3.2, 0.3),
            (2., 1., 1.),
            (0., 0., 1.),
            (-0., 2., 0.5),
        ] {
            let f = float_range_binary(dt, a, b, d);
            let actual = w22_run(&raw, &f);
            assert_eq!(actual, reference_case(&driver, &raw, &f));
            count += actual["Y"].shape[0];
        }
    }
    println!("{count} bit-exact float range values vs official ORT");
}
#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_vulkan_float_range_dynamic_graph() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let d = enumerate_devices().unwrap().remove(0);
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    for dt in [tg::DType::F32, tg::DType::F64] {
        if dt == tg::DType::F64 && !gpu.info().shader_float64 {
            continue;
        }
        let raw = range_fixture(if dt == tg::DType::F32 { 1 } else { 11 });
        let model = import_typed(&raw, &tg::Limits::default()).unwrap();
        let mut session = TypedOnnxSession::new(
            import_typed(&raw, &tg::Limits::default()).unwrap(),
            Default::default(),
            Default::default(),
        )
        .unwrap();
        for (a, b, d) in [
            (0.1, 1.1, 0.1),
            (1.25, -0.5, -0.125),
            (-2.5, 3.2, 0.3),
            (2., 1., 1.),
            (0., 0., 1.),
            (-0., 2., 0.5),
        ] {
            let feed: BTreeMap<_, _> = [("start", a), ("limit", b), ("delta", d)]
                .into_iter()
                .map(|(name, v)| {
                    (
                        name.to_owned(),
                        tg::Literal {
                            shape: vec![],
                            data: if dt == tg::DType::F32 {
                                tg::Data::F32(vec![tg::FloatScalar::from_value(f64::from(
                                    v as f32,
                                ))])
                            } else {
                                tg::Data::F64(vec![tg::FloatScalar::from_value(v)])
                            },
                        },
                    )
                })
                .collect();
            let want = session.run(&feed).unwrap();
            let got = model
                .run_vulkan_graph(&feed, &BTreeMap::new(), &gpu, 1 << 20)
                .unwrap();
            assert!(!got.fallback_used);
            assert_eq!(got.stats.dispatches, 1);
            assert_eq!(
                serde_json::to_value(got.outputs).unwrap(),
                serde_json::to_value(want.outputs).unwrap()
            );
        }
    }
}

fn w41_selection_graph(
    op: &str,
    dt: tg::DType,
    shape: &[usize],
    axis: Option<i64>,
    mask_len: usize,
) -> Enc {
    let mut fields = vec![w22_decl(11, "x", dt, shape)];
    if op == "NonZero" {
        fields.extend([
            node(op, &["x"], "y", vec![]),
            value(12, "y", 7, &[D::N(shape.len() as i64), D::Any]),
        ]);
    } else {
        fields.push(w22_decl(11, "mask", tg::DType::Bool, &[mask_len]));
        fields.push(node(
            op,
            &["x", "mask"],
            "y",
            axis.map(|a| vec![attr("axis", a)]).unwrap_or_default(),
        ));
        let output = match axis {
            None => vec![D::Any],
            Some(a) => {
                let a = a.rem_euclid(shape.len() as i64) as usize;
                shape
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| if i == a { D::Any } else { D::N(n as i64) })
                    .collect()
            }
        };
        fields.push(value(12, "y", onnx_type(dt), &output));
    }
    w22_model(fields, 13)
}
#[test]
fn w41_dynamic_selection_native_exact_and_compose() {
    use tg::DType::*;
    let l = tg::Limits::default();
    // Reuse one model with unchanged input shapes but different masks and
    // output cardinalities, then consume dynamic coordinates in Transpose.
    let model = w22_model(
        vec![
            w22_decl(11, "x", I64, &[2, 3]),
            w22_decl(11, "mask", Bool, &[3]),
            node("Compress", &["x", "mask"], "packed", vec![attr("axis", -1)]),
            node("NonZero", &["packed"], "coords", vec![]),
            node("Transpose", &["coords"], "y", vec![attrs("perm", &[1, 0])]),
            value(13, "packed", 7, &[D::N(2), D::S("columns")]),
            value(13, "coords", 7, &[D::N(2), D::S("hits")]),
            value(12, "y", 7, &[D::S("hits"), D::N(2)]),
        ],
        13,
    );
    let mut session = TypedOnnxSession::new(
        import_typed(&model, &l).unwrap(),
        BTreeMap::new(),
        PlanLimits::default(),
    )
    .unwrap();
    let mut input = tg::BinaryTensorSet::from([
        (
            "x".into(),
            tensor_nums(I64, vec![2, 3], &[0, 7, 0, 9, 0, 11]),
        ),
        ("mask".into(), tensor_nums(Bool, vec![3], &[1, 0, 1])),
    ]);
    let out = session.run_binary(&input).unwrap();
    assert_eq!(out["y"], tensor_nums(I64, vec![2, 2], &[1, 0, 1, 1]));
    input.insert("mask".into(), tensor_nums(Bool, vec![3], &[0, 1, 0]));
    assert_eq!(
        session.run_binary(&input).unwrap()["y"],
        tensor_nums(I64, vec![1, 2], &[0, 0])
    );
    input.insert("mask".into(), tensor_nums(Bool, vec![3], &[0, 0, 0]));
    assert_eq!(
        session.run_binary(&input).unwrap()["y"],
        tensor_nums(I64, vec![0, 2], &[])
    );
    assert_eq!(session.stats().resident_plans, 0);
    assert_eq!(session.stats().misses, 3);
    // Exact raw payload selection, including negative zero and signaling NaN.
    let x = tg::BinaryLiteral {
        shape: vec![5],
        dtype: F32,
        bytes: [0u32, 0x80000000, 0x7f800001, 0xff800000, 0x3f800000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
    };
    let model = w41_selection_graph("NonZero", F32, &[5], None, 0);
    assert_eq!(
        w22_run(
            &model,
            &tg::BinaryTensorSet::from([("x".into(), x.clone())])
        )["y"],
        tensor_nums(I64, vec![1, 3], &[2, 3, 4])
    );
    let model = w41_selection_graph("Compress", F32, &[5], None, 7);
    let input = tg::BinaryTensorSet::from([
        ("x".into(), x.clone()),
        (
            "mask".into(),
            tensor_nums(Bool, vec![7], &[0, 1, 1, 0, 0, 1, 1]),
        ),
    ]);
    let out = w22_run(&model, &input);
    assert_eq!(out["y"].shape, [2]);
    assert_eq!(out["y"].bytes, &x.bytes[4..12]);
    // Rank-zero ONNX specification: shape [0, nonzero_count].
    for (v, hits) in [(0, 0), (1, 1)] {
        let model = w41_selection_graph("NonZero", I32, &[], None, 0);
        let out = w22_run(
            &model,
            &tg::BinaryTensorSet::from([("x".into(), tensor_nums(I32, vec![], &[v]))]),
        );
        assert_eq!(out["y"], tensor_nums(I64, vec![0, hits], &[]));
    }
    // Real literal entry point and declaration bounds.
    let model = w41_selection_graph("NonZero", Bool, &[2, 2], None, 0);
    let m = import_typed(&model, &l).unwrap();
    let external = tg::TensorSet::from([(
        "x".into(),
        tg::Literal {
            shape: vec![2, 2],
            data: tg::Data::Bool(vec![false, true, true, false]),
        },
    )]);
    assert!(m.specialize(&external, &BTreeMap::new()).is_err());
    let mut session = TypedOnnxSession::new(m, BTreeMap::new(), PlanLimits::default()).unwrap();
    let out = session.run(&external).unwrap();
    assert!(!out.fallback_used);
    assert!(matches!(&out.outputs["y"].data,tg::Data::I64(v) if v==&[0,1,1,0]));
}
#[test]
fn w41_dynamic_selection_admission() {
    use tg::DType::*;
    let model = w41_selection_graph("NonZero", I64, &[2, 3], None, 0);
    let input = tg::BinaryTensorSet::from([("x".into(), tensor_nums(I64, vec![2, 3], &[1; 6]))]);
    for limits in [
        tg::Limits {
            max_elements: 8,
            ..Default::default()
        },
        tg::Limits {
            max_scalar_work: 10,
            ..Default::default()
        },
        tg::Limits {
            max_logical_bytes: 80,
            ..Default::default()
        },
    ] {
        let mut s = TypedOnnxSession::new(
            import_typed(&model, &limits).unwrap(),
            BTreeMap::new(),
            PlanLimits::default(),
        )
        .unwrap();
        assert!(s.run_binary(&input).is_err());
        assert_eq!(s.stats().resident_plans, 0);
    }
    let model = w41_selection_graph("Compress", I32, &[4], None, 2);
    let bad = tg::BinaryTensorSet::from([
        ("x".into(), tensor_nums(I32, vec![4], &[1, 2, 3, 4])),
        (
            "mask".into(),
            tg::BinaryLiteral {
                shape: vec![2],
                dtype: Bool,
                bytes: vec![2, 0],
            },
        ),
    ]);
    let mut s = TypedOnnxSession::new(
        import_typed(&model, &tg::Limits::default()).unwrap(),
        BTreeMap::new(),
        PlanLimits::default(),
    )
    .unwrap();
    assert!(s.run_binary(&bad).is_err());
}
#[test]
#[ignore = "requires official ONNX Runtime typed binary reference driver"]
fn actual_ort_w41_dynamic_selection() {
    use tg::DType::*;
    let driver = std::env::var("AIXR_TYPED_DYNAMIC_ORT").expect("ORT reference driver");
    let mut cases = 0;
    let mut scalars = 0;
    for dt in [F32, F64, I32, I64, U8, Bool] {
        for shape in [vec![7], vec![2, 3, 2], vec![2, 0, 4]] {
            let values: Vec<_> = (0..shape.iter().product::<usize>())
                .map(|i| if i % 3 == 0 { 0 } else { (i + 1) as i64 })
                .collect();
            let x = tensor_nums(dt, shape.clone(), &values);
            let model = w41_selection_graph("NonZero", dt, &shape, None, 0);
            let input = tg::BinaryTensorSet::from([("x".into(), x.clone())]);
            let got = w22_run(&model, &input);
            // ORT 1.22 registers NonZero only for F32, I32, I64,
            // U8 and BOOL; test F64 independently with coordinate math.
            let selected: Vec<_> = values
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v != 0).then_some(i))
                .collect();
            let mut coordinates = Vec::new();
            for (axis, &extent) in shape.iter().enumerate() {
                let stride = shape[axis + 1..].iter().product::<usize>();
                coordinates.extend(selected.iter().map(|&i| ((i / stride) % extent) as i64));
            }
            assert_eq!(
                got["y"],
                tensor_nums(I64, vec![shape.len(), selected.len()], &coordinates)
            );
            if dt != F64 {
                assert_eq!(got, reference_case(&driver, &model, &input));
                cases += 1;
                scalars += got["y"].bytes.len() / 8;
            }
            for axis in [None, Some(0), Some(-1)] {
                // ONNX ignores excess condition values and drops trailing
                // unmentioned data; cover both lengths and empty output.
                for mask in [vec![1, 0, 1, 1, 0, 1, 0, 1], vec![1], vec![0, 0]] {
                    let model = w41_selection_graph("Compress", dt, &shape, axis, mask.len());
                    let input = tg::BinaryTensorSet::from([
                        ("x".into(), x.clone()),
                        ("mask".into(), tensor_nums(Bool, vec![mask.len()], &mask)),
                    ]);
                    let got = w22_run(&model, &input);
                    assert_eq!(
                        got,
                        reference_case(&driver, &model, &input),
                        "dtype={dt:?} shape={shape:?} axis={axis:?} mask={mask:?}"
                    );
                    cases += 1;
                    scalars += got["y"].bytes.len() / dt.bytes();
                }
            }
        }
    }
    println!("NATIVE_DYNAMIC_SELECTION_ORT cases={cases} exact_scalars={scalars}");
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_vulkan_dynamic_selection_graphs() {
    use aixr_vulkan::{enumerate_devices, AdapterPolicy, VulkanBackend};
    use tg::DType::*;
    let d = enumerate_devices().unwrap().remove(0);
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let limits = tg::Limits::default();
    let mut cases = 0;
    let mut scalars = 0;
    for dt in [F32, F64, I32, I64, U8, Bool] {
        for shape in [vec![2, 3, 2], vec![2, 0, 4], vec![]] {
            let values: Vec<_> = (0..shape.iter().product::<usize>())
                .map(|i| if i % 3 == 1 { 0 } else { (i + 1) as i64 })
                .collect();
            let x = tensor_nums(dt, shape.clone(), &values);
            let model = w41_selection_graph("NonZero", dt, &shape, None, 0);
            let input = tg::BinaryTensorSet::from([("x".into(), x.clone())]);
            let m = import_typed(&model, &limits).unwrap();
            let got = m
                .run_selection_vulkan_binary(&input, &BTreeMap::new(), &gpu, 1 << 20)
                .unwrap();
            assert_eq!(got, w22_run(&model, &input));
            cases += 1;
            scalars += got["y"].bytes.len() / 8;
            let axes = if shape.is_empty() {
                vec![None]
            } else {
                vec![None, Some(0), Some(-1)]
            };
            for axis in axes {
                let mask = [1, 0, 1, 1, 0, 1];
                let model = w41_selection_graph("Compress", dt, &shape, axis, mask.len());
                let input = tg::BinaryTensorSet::from([
                    ("x".into(), x.clone()),
                    ("mask".into(), tensor_nums(Bool, vec![mask.len()], &mask)),
                ]);
                let m = import_typed(&model, &limits).unwrap();
                let got = m
                    .run_selection_vulkan_binary(&input, &BTreeMap::new(), &gpu, 1 << 20)
                    .unwrap();
                assert_eq!(got, w22_run(&model, &input));
                cases += 1;
                scalars += got["y"].bytes.len() / dt.bytes();
            }
        }
    }
    println!(
        "NATIVE_VULKAN_DYNAMIC_SELECTION cases={cases} scalars={scalars} dispatches={}",
        gpu.stats().dispatches
    );
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_vulkan_composed_dynamic_selection_graph() {
    use aixr_vulkan::{enumerate_devices, AdapterPolicy, VulkanBackend};
    use tg::DType::*;
    let d = enumerate_devices().unwrap().remove(0);
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let model = w22_model(
        vec![
            w22_decl(11, "x", I64, &[2, 3]),
            w22_decl(11, "mask", Bool, &[3]),
            node("Compress", &["x", "mask"], "packed", vec![attr("axis", -1)]),
            node("NonZero", &["packed"], "coords", vec![]),
            node("Transpose", &["coords"], "y", vec![attrs("perm", &[1, 0])]),
            value(13, "packed", 7, &[D::N(2), D::S("columns")]),
            value(13, "coords", 7, &[D::N(2), D::S("hits")]),
            value(12, "y", 7, &[D::S("hits"), D::N(2)]),
        ],
        13,
    );
    let l = tg::Limits::default();
    let m = import_typed(&model, &l).unwrap();
    for mask in [[1, 0, 1], [0, 1, 0], [0, 0, 0]] {
        let input = tg::BinaryTensorSet::from([
            (
                "x".into(),
                tensor_nums(I64, vec![2, 3], &[0, 7, 0, 9, 0, 11]),
            ),
            ("mask".into(), tensor_nums(Bool, vec![3], &mask)),
        ]);
        let before = gpu.stats();
        let out = m
            .run_selection_vulkan_binary(&input, &BTreeMap::new(), &gpu, 1 << 20)
            .unwrap();
        let after = gpu.stats();
        assert_eq!(out, w22_run(&model, &input));
        assert_eq!(after.tensor_upload_bytes - before.tensor_upload_bytes, 52);
        assert_eq!(
            after.download_bytes - before.download_bytes,
            after.validation_download_bytes - before.validation_download_bytes
                + out["y"].bytes.len() as u64
        );
        assert!(m
            .run_selection_vulkan_binary(&input, &BTreeMap::new(), &gpu, 32)
            .is_err());
        let cancel = tg::CancellationToken::new();
        cancel.cancel();
        assert!(m
            .run_selection_vulkan_composed(&input, &BTreeMap::new(), &gpu, 1 << 20, &cancel)
            .is_err());
    }
}

#[test]
fn index_extrema_axes_and_ties_native() {
    let mut compared = 0;
    for dt in [
        tg::DType::F32,
        tg::DType::F64,
        tg::DType::I32,
        tg::DType::I64,
        tg::DType::U8,
    ] {
        let shape = vec![3, 4, 2];
        let data: Vec<i64> = (0..24)
            .map(|i| {
                let v = (i * 7 + i / 5) % 4;
                if dt == tg::DType::I64 {
                    i64::MAX - v
                } else {
                    v
                }
            })
            .collect();
        for axis in 0..3 {
            for keep in [false, true] {
                for last in [false, true] {
                    for largest in [false, true] {
                        let mut outshape = shape.clone();
                        if keep {
                            outshape[axis] = 1;
                        } else {
                            outshape.remove(axis);
                        }
                        let m = w22_model(
                            vec![
                                w22_decl(11, "X", dt, &shape),
                                node(
                                    if largest { "ArgMax" } else { "ArgMin" },
                                    &["X"],
                                    "Y",
                                    vec![
                                        attr("axis", axis as i64 - 3),
                                        attr("keepdims", i64::from(keep)),
                                        attr("select_last_index", i64::from(last)),
                                    ],
                                ),
                                w22_decl(12, "Y", tg::DType::I64, &outshape),
                            ],
                            13,
                        );
                        let inputs = tg::BinaryTensorSet::from([(
                            "X".into(),
                            tensor_nums(dt, shape.clone(), &data),
                        )]);
                        let result = w22_run(&m, &inputs);
                        let inner: usize = shape[axis + 1..].iter().product();
                        let outer: usize = shape[..axis].iter().product();
                        let width = shape[axis];
                        let mut expected = vec![];
                        for o in 0..outer {
                            for i in 0..inner {
                                let mut jbest = 0;
                                for j in 1..width {
                                    let v = data[(o * width + j) * inner + i];
                                    let b = data[(o * width + jbest) * inner + i];
                                    if (largest && v > b) || (!largest && v < b) || (last && v == b)
                                    {
                                        jbest = j;
                                    }
                                }
                                expected.push(jbest as i64);
                            }
                        }
                        compared += expected.len();
                        assert_eq!(
                            result["Y"],
                            tensor_nums(tg::DType::I64, outshape, &expected)
                        );
                        if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
                            if matches!(dt, tg::DType::F32 | tg::DType::I64) {
                                assert_eq!(reference_case(&driver, &m, &inputs), result);
                            }
                        }
                    }
                }
            }
        }
    }
    println!("ArgMax/ArgMin independent exact indices {compared}");
}

#[test]
fn index_extrema_nan_and_empty_contract() {
    let dt = tg::DType::F64;
    let input = tg::BinaryTensorSet::from([(
        "X".into(),
        w22_float(
            dt,
            &[2, 3],
            &[f64::NAN, 3., 3., f64::NAN, f64::NAN, f64::NAN],
        ),
    )]);
    for last in [false, true] {
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &[2, 3]),
                node(
                    "ArgMax",
                    &["X"],
                    "Y",
                    vec![
                        attr("axis", 1),
                        attr("keepdims", 0),
                        attr("select_last_index", i64::from(last)),
                    ],
                ),
                w22_decl(12, "Y", tg::DType::I64, &[2]),
            ],
            13,
        );
        let result = w22_run(&m, &input);
        assert_eq!(
            result["Y"],
            tensor_nums(
                tg::DType::I64,
                vec![2],
                if last { &[2, 2] } else { &[1, 0] }
            )
        );
    }
    let m = w22_model(
        vec![
            w22_decl(11, "X", dt, &[2, 0]),
            node(
                "ArgMin",
                &["X"],
                "Y",
                vec![attr("axis", 1), attr("keepdims", 0)],
            ),
            w22_decl(12, "Y", tg::DType::I64, &[2]),
        ],
        13,
    );
    let limits = tg::Limits::default();
    let model = import_typed(&m, &limits).unwrap();
    let mut session = TypedOnnxSession::new(model, BTreeMap::new(), PlanLimits::default()).unwrap();
    assert!(session
        .run_binary(&tg::BinaryTensorSet::from([(
            "X".into(),
            w22_float(dt, &[2, 0], &[])
        )]))
        .is_err());
}

#[test]
fn composite_norm_reductions_versions_and_empty_axes() {
    let mut compared = 0;
    for dt in [tg::DType::F32, tg::DType::F64] {
        for opset in [13, 18] {
            for kind in ["ReduceL1", "ReduceL2", "ReduceSumSquare"] {
                for (axes, noop, keep) in [
                    (vec![-1], false, false),
                    (vec![0, 1], false, true),
                    (vec![], false, true),
                    (vec![], true, false),
                ] {
                    if opset == 13 && noop {
                        continue;
                    }
                    let shape = [2, 3];
                    let data = [-3., 4., 0., -1., 2., -2.];
                    let canonical: Vec<_> = if axes.is_empty() && !noop {
                        vec![0, 1]
                    } else {
                        axes.iter()
                            .map(|&i| if i < 0 { (i + 2) as usize } else { i as usize })
                            .collect()
                    };
                    let outshape: Vec<_> = shape
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &d)| {
                            if canonical.contains(&i) {
                                keep.then_some(1)
                            } else {
                                Some(d)
                            }
                        })
                        .collect();
                    let mut attrs_v = vec![attr("keepdims", i64::from(keep))];
                    let mut fields = vec![
                        w22_decl(11, "X", dt, &shape),
                        w22_decl(12, "Y", dt, &outshape),
                    ];
                    let input =
                        tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &shape, &data))]);
                    if opset == 13 {
                        attrs_v.push(attrs("axes", &axes));
                        fields.push(node(kind, &["X"], "Y", attrs_v));
                    } else {
                        attrs_v.push(attr("noop_with_empty_axes", i64::from(noop)));
                        fields.push(c64("AX", &axes));
                        fields.push(node(kind, &["X", "AX"], "Y", attrs_v));
                    }
                    let m = w22_model(fields, opset);
                    let output = w22_run(&m, &input);
                    let mut expected = vec![0.; outshape.iter().product()];
                    for (i, &v) in data.iter().enumerate() {
                        let coord = [i / 3, i % 3];
                        let mut flat = 0;
                        for j in 0..2 {
                            if !canonical.contains(&j) {
                                flat = flat * shape[j] + coord[j];
                            }
                        }
                        expected[flat] += if kind == "ReduceL1" { v.abs() } else { v * v };
                    }
                    if kind == "ReduceL2" {
                        for v in &mut expected {
                            *v = v.sqrt();
                        }
                    }
                    let vals = w22_values(&output["Y"]);
                    assert_eq!(output["Y"].shape, outshape);
                    for (a, b) in vals.iter().zip(&expected) {
                        assert!((a - b).abs() < 1e-5);
                    }
                    if !noop {
                        if let Ok(driver) = std::env::var("AIXR_TYPED_DYNAMIC_ORT") {
                            let reference = reference_case(&driver, &m, &input);
                            assert_eq!(reference["Y"].shape, outshape);
                            for (a, b) in vals.iter().zip(w22_values(&reference["Y"])) {
                                assert!((a - b).abs() < 1e-5);
                            }
                        }
                    }
                    compared += vals.len();
                }
            }
        }
    }
    println!("Composite norms independent values {compared}");
}

#[test]
fn composite_norm_dynamic_axes_cache_scalar_empty_and_overflow() {
    let dt = tg::DType::F64;
    let bytes = w22_model(
        vec![
            w22_decl(11, "X", dt, &[2, 3]),
            w22_decl(11, "AX", tg::DType::I64, &[1]),
            value(12, "Y", onnx_type(dt), &[D::Any]),
            node("ReduceL2", &["X", "AX"], "Y", vec![attr("keepdims", 0)]),
        ],
        18,
    );
    let model = import_typed(&bytes, &tg::Limits::default()).unwrap();
    let mut session = TypedOnnxSession::new(model, BTreeMap::new(), PlanLimits::default()).unwrap();
    for axis in [0, 1, 0] {
        let input = tg::BinaryTensorSet::from([
            (
                "X".into(),
                w22_float(dt, &[2, 3], &[3., 4., 0., 0., 0., 5.]),
            ),
            ("AX".into(), axis_tensor(&[axis])),
        ]);
        let output = session.run_binary(&input).unwrap();
        assert_eq!(
            w22_values(&output["Y"]),
            if axis == 0 {
                vec![3., 4., 5.]
            } else {
                vec![5., 5.]
            }
        );
    }
    assert!(session.stats().hits >= 1);
    for (shape, data, outshape, expected) in [
        (vec![], vec![-2.], vec![], vec![2.]),
        (vec![2, 0], vec![], vec![1, 1], vec![0.]),
        (vec![1], vec![f64::MAX], vec![1], vec![f64::INFINITY]),
    ] {
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &shape),
                node("ReduceL2", &["X"], "Y", vec![]),
                w22_decl(12, "Y", dt, &outshape),
            ],
            13,
        );
        let output = w22_run(
            &m,
            &tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &shape, &data))]),
        );
        assert_eq!(w22_values(&output["Y"]), expected);
    }
}

#[test]
fn typed_integer_composite_norms_checked_and_exact() {
    for dt in [tg::DType::I32, tg::DType::I64] {
        for opset in [13, 18] {
            for (op, expected) in [
                ("ReduceL1", vec![7, 5]),
                ("ReduceL2", vec![5, 3]),
                ("ReduceSumSquare", vec![25, 9]),
            ] {
                let mut fields = vec![w22_decl(11, "X", dt, &[2, 3]), w22_decl(12, "Y", dt, &[2])];
                if opset == 13 {
                    fields.push(node(
                        op,
                        &["X"],
                        "Y",
                        vec![attrs("axes", &[1]), attr("keepdims", 0)],
                    ));
                } else {
                    fields.push(c64("AX", &[1]));
                    fields.push(node(op, &["X", "AX"], "Y", vec![attr("keepdims", 0)]));
                }
                let m = w22_model(fields, opset);
                let got = w22_run(
                    &m,
                    &tg::BinaryTensorSet::from([(
                        "X".into(),
                        tensor_nums(dt, vec![2, 3], &[-3, 4, 0, -1, 2, -2]),
                    )]),
                );
                assert_eq!(got["Y"], tensor_nums(dt, vec![2], &expected));
            }
        }
        let limit = if dt == tg::DType::I32 {
            i64::from(i32::MAX)
        } else {
            i64::MAX
        };
        let m = w22_model(
            vec![
                w22_decl(11, "X", dt, &[1]),
                node("ReduceL2", &["X"], "Y", vec![]),
                w22_decl(12, "Y", dt, &[1]),
            ],
            13,
        );
        let parsed = import_typed(&m, &tg::Limits::default()).unwrap();
        let mut session =
            TypedOnnxSession::new(parsed, BTreeMap::new(), PlanLimits::default()).unwrap();
        let v = if dt == tg::DType::I32 {
            46340
        } else {
            3037000499
        };
        let input = tg::BinaryTensorSet::from([("X".into(), tensor_nums(dt, vec![1], &[v]))]);
        assert_eq!(
            session.run_binary(&input).unwrap()["Y"],
            tensor_nums(dt, vec![1], &[v])
        );
        assert!(session
            .run_binary(&tg::BinaryTensorSet::from([(
                "X".into(),
                tensor_nums(dt, vec![1], &[limit])
            )]))
            .is_err());
    }
}

#[test]
fn typed_log_reductions_stable_and_infinite() {
    let dt = tg::DType::F64;
    for opset in [13, 18] {
        for op in ["ReduceLogSum", "ReduceLogSumExp"] {
            let mut fields = vec![w22_decl(11, "X", dt, &[3, 2]), w22_decl(12, "Y", dt, &[3])];
            if opset == 13 {
                fields.push(node(
                    op,
                    &["X"],
                    "Y",
                    vec![attrs("axes", &[-1]), attr("keepdims", 0)],
                ));
            } else {
                fields.push(c64("AX", &[-1]));
                fields.push(node(op, &["X", "AX"], "Y", vec![attr("keepdims", 0)]));
            }
            let m = w22_model(fields, opset);
            let data = if op == "ReduceLogSum" {
                vec![1., 2., 0., 0., f64::INFINITY, 0.]
            } else {
                vec![
                    1000.,
                    1000.,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    1.,
                ]
            };
            let expected = if op == "ReduceLogSum" {
                vec![3_f64.ln(), f64::NEG_INFINITY, f64::INFINITY]
            } else {
                vec![1000. + 2_f64.ln(), f64::NEG_INFINITY, f64::INFINITY]
            };
            let got = w22_run(
                &m,
                &tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &[3, 2], &data))]),
            );
            for (a, b) in w22_values(&got["Y"]).iter().zip(expected) {
                assert!(*a == b || (a - b).abs() < 1e-12, "{op}: {a} vs {b}");
            }
        }
    }
    let m = w22_model(
        vec![
            w22_decl(11, "X", dt, &[3, 0]),
            node(
                "ReduceLogSumExp",
                &["X"],
                "Y",
                vec![attrs("axes", &[1]), attr("keepdims", 0)],
            ),
            w22_decl(12, "Y", dt, &[3]),
        ],
        13,
    );
    let got = w22_run(
        &m,
        &tg::BinaryTensorSet::from([("X".into(), w22_float(dt, &[3, 0], &[]))]),
    );
    assert_eq!(w22_values(&got["Y"]), vec![f64::NEG_INFINITY; 3]);
}

#[cfg(feature = "vulkan-coverage")]
#[test]
#[ignore = "requires actual Vulkan backend; no CPU fallback"]
fn native_vulkan_index_extrema_strict_graph() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let dev = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .expect("software Vulkan adapter");
    let gpu =
        VulkanBackend::new_expected_uuid(dev.index, dev.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let l = tg::Limits::default();
    for dt in [tg::DType::F32, tg::DType::I32, tg::DType::I64] {
        for (kind, last, expected) in [
            ("ArgMax", false, vec![1, 0]),
            ("ArgMax", true, vec![2, 1]),
            ("ArgMin", false, vec![0, 2]),
            ("ArgMin", true, vec![0, 3]),
        ] {
            let base = if dt == tg::DType::I64 {
                9_007_199_254_740_993
            } else {
                0
            };
            let m = w22_model(
                vec![
                    w22_decl(11, "X", dt, &[2, 4]),
                    node(
                        kind,
                        &["X"],
                        "Y",
                        vec![
                            attr("axis", -1),
                            attr("keepdims", 0),
                            attr("select_last_index", i64::from(last)),
                        ],
                    ),
                    w22_decl(12, "Y", tg::DType::I64, &[2]),
                ],
                13,
            );
            let data: Vec<_> = [1, 7, 7, 2, 8, 8, 0, 0]
                .into_iter()
                .map(|v| v + base)
                .collect();
            let lit = match dt {
                tg::DType::F32 => tg::Data::F32(
                    data.iter()
                        .map(|&v| tg::FloatScalar::from_value(v as f64))
                        .collect(),
                ),
                tg::DType::I32 => tg::Data::I32(data.iter().map(|&v| v as i32).collect()),
                tg::DType::I64 => tg::Data::I64(data),
                _ => unreachable!(),
            };
            let input = tg::TensorSet::from([(
                "X".into(),
                tg::Literal {
                    shape: vec![2, 4],
                    data: lit,
                },
            )]);
            let parsed = import_typed(&m, &l).unwrap();
            let result = parsed
                .run_vulkan_graph(&input, &BTreeMap::new(), &gpu, 1 << 20)
                .unwrap();
            assert!(!result.fallback_used);
            assert!(result.stats.dispatches > 0);
            assert_eq!(result.outputs["Y"].shape, [2]);
            let tg::Data::I64(actual) = &result.outputs["Y"].data else {
                panic!("I64 index expected")
            };
            assert_eq!(actual, &expected);
        }
    }
}
