use aixr_typed_graph::{self as t, functional::*};
use t::{DType, Data, FloatScalar as F, Input, Literal, Node, Op};
fn input(id: &str, dtype: DType, shape: &[usize]) -> Input {
    Input {
        id: id.into(),
        dtype,
        shape: shape.into(),
        constant: None,
    }
}
fn lit(shape: &[usize], data: Data) -> Literal {
    Literal {
        shape: shape.into(),
        data,
    }
}
fn n(id: &str, op: Op, inputs: &[&str]) -> Node {
    Node {
        id: id.into(),
        op,
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
    }
}
fn f(x: f64) -> F {
    F::from_value(x)
}
#[test]
fn actual_lane_errors_and_lazy_branches() {
    let common = vec![
        input("choice", DType::Bool, &[]),
        input("a", DType::F64, &[3]),
        input("b", DType::F64, &[3]),
        input("ix", DType::I64, &[1]),
    ];
    let graph = |op| t::Graph {
        version: 1,
        inputs: common.clone(),
        nodes: vec![
            n("math", op, &["a", "b"]),
            n(
                "sqrt",
                Op::FloatUnary {
                    op: t::FloatUnary::Sqrt,
                },
                &["math"],
            ),
            n("index", Op::Gather { axis: 0 }, &["sqrt", "ix"]),
        ],
        outputs: vec!["index".into()],
    };
    let yes = graph(Op::FloatBinary { op: t::Binary::Div });
    let no = graph(Op::FloatBinary { op: t::Binary::Add });
    let region = Region::If {
        id: "branch".into(),
        predicate: "choice".into(),
        yes: Box::new(Region::Graph(yes.clone())),
        no: Box::new(Region::Graph(no)),
    };
    let mut exact = 0;
    let mut errors = 0;
    for batches in 1..=48 {
        let mut a = vec![f(0.); 3 * batches];
        let mut b = a.clone();
        let mut ix = vec![];
        let mut choose = vec![];
        for lane in 0..batches {
            let typ = lane % 6;
            choose.push(typ != 4);
            ix.push(if typ == 3 { 5 } else { 1 });
            for k in 0..3 {
                a[k * batches + lane] = f(if typ == 1 { -4. } else { 4. });
                b[k * batches + lane] = f(if typ == 0 || typ == 4 { 0. } else { 1. });
            }
            if typ == 2 {
                a[lane] = f(f64::NAN);
            }
        }
        let axes = [
            ("a".into(), Some(1)),
            ("b".into(), Some(1)),
            ("choice".into(), Some(0)),
            ("ix".into(), Some(0)),
        ]
        .into_iter()
        .collect();
        let p = compile(
            &region,
            BatchSpec {
                lanes: batches,
                axes,
                check_nan: true,
                check_float_division: true,
            },
            Default::default(),
        )
        .unwrap();
        let inputs = [
            ("a".into(), lit(&[3, batches], Data::F64(a))),
            ("b".into(), lit(&[3, batches], Data::F64(b))),
            ("choice".into(), lit(&[batches], Data::Bool(choose))),
            ("ix".into(), lit(&[batches, 1], Data::I64(ix))),
        ]
        .into_iter()
        .collect();
        let result = p.execute(&inputs).unwrap();
        assert_eq!(result.branch_visits.values().sum::<usize>(), batches);
        for (lane, value) in result.lanes.iter().enumerate() {
            match lane % 6 {
                0..=3 => {
                    let LaneValue::Error(e) = value else {
                        panic!("expected lane failure")
                    };
                    let (kind, source) = match lane % 6 {
                        0 => (ErrorKind::DivideByZero, "math"),
                        1 => (ErrorKind::NaN, "sqrt"),
                        2 => (ErrorKind::NaN, "a"),
                        _ => (ErrorKind::OutOfBounds, "index"),
                    };
                    assert_eq!(
                        (e.lane, &e.kind, e.source.as_str()),
                        (lane, &kind, source),
                        "detail {}",
                        e.detail
                    );
                    assert_eq!(e.branch_path, vec![("branch".into(), true)]);
                    errors += 1;
                }
                _ => {
                    let LaneValue::Output(v) = value else {
                        panic!("expected output")
                    };
                    let Data::F64(vals) = &v["index"].data else {
                        panic!("dtype")
                    };
                    assert_eq!(vals[0].value(), 2.);
                    exact += 1;
                }
            }
        }
        assert!(result.completed_nodes <= result.attempted_nodes);
    }
    println!("functional lane oracle {exact} exact outputs / {errors} exact error values");
    let one = [
        ("a".into(), lit(&[3], Data::F64(vec![f(4.); 3]))),
        ("b".into(), lit(&[3], Data::F64(vec![f(0.); 3]))),
        ("choice".into(), lit(&[], Data::Bool(vec![true]))),
        ("ix".into(), lit(&[1], Data::I64(vec![1]))),
    ]
    .into_iter()
    .collect();
    // Ordinary IEEE behavior remains unchanged. Without opt-in checks, the
    // division produces infinity, not a lane error.
    let old = t::execute(&yes, &one, &Default::default()).unwrap();
    let Data::F64(v) = &old.outputs["index"].data else {
        panic!()
    };
    assert!(v[0].value().is_infinite());
}
#[test]
fn checked_integer_and_admission() {
    let g = t::Graph {
        version: 1,
        inputs: vec![input("x", DType::I64, &[]), input("y", DType::I64, &[])],
        nodes: vec![n(
            "div",
            Op::IntegerBinary {
                op: t::IntegerBinary::Div,
                overflow: t::Overflow::Checked,
            },
            &["x", "y"],
        )],
        outputs: vec!["div".into()],
    };
    let axes = [("x".into(), Some(0)), ("y".into(), None)]
        .into_iter()
        .collect();
    let spec = BatchSpec {
        lanes: 2,
        axes,
        check_nan: false,
        check_float_division: false,
    };
    let region = Region::Graph(g.clone());
    let p = compile(&region, spec.clone(), Default::default()).unwrap();
    let inputs = [
        ("x".into(), lit(&[2], Data::I64(vec![i64::MIN, 8]))),
        ("y".into(), lit(&[], Data::I64(vec![-1]))),
    ]
    .into_iter()
    .collect();
    let out = p.execute(&inputs).unwrap();
    assert!(matches!(
        &out.lanes[0],
        LaneValue::Error(LaneError {
            kind: ErrorKind::Overflow,
            ..
        })
    ));
    let LaneValue::Output(v) = &out.lanes[1] else {
        panic!()
    };
    let Data::I64(v) = &v["div"].data else {
        panic!()
    };
    assert_eq!(v, &[-8]);
    assert!(compile(
        &region,
        spec,
        BatchLimits {
            max_total_work: 1,
            ..Default::default()
        }
    )
    .is_err());
    let fail = [
        ("x".into(), lit(&[], Data::I64(vec![8]))),
        ("y".into(), lit(&[], Data::I64(vec![0]))),
    ]
    .into_iter()
    .collect();
    assert!(t::execute(&g, &fail, &Default::default()).is_err());
    assert!(p.execute(&fail).is_err());
}
