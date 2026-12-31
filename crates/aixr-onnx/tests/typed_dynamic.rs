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
