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
