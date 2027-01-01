use aixr_onnx::{CustomKey, CustomRegistry, TypedOnnxSession};
use aixr_typed_graph as tg;

fn var(mut n: u64) -> Vec<u8> {
    let mut b = vec![];
    while n >= 128 {
        b.push(n as u8 | 128);
        n >>= 7;
    }
    b.push(n as u8);
    b
}
fn int(f: u32, v: u64) -> Vec<u8> {
    [var(u64::from(f) << 3), var(v)].concat()
}
fn field(f: u32, b: &[u8]) -> Vec<u8> {
    [
        var((u64::from(f) << 3) | 2),
        var(b.len() as u64),
        b.to_vec(),
    ]
    .concat()
}
fn s(f: u32, t: &str) -> Vec<u8> {
    field(f, t.as_bytes())
}
fn msg(f: u32, b: Vec<Vec<u8>>) -> Vec<u8> {
    field(f, &b.concat())
}
fn value(f: u32, n: &str, size: u64) -> Vec<u8> {
    msg(
        f,
        vec![
            s(1, n),
            msg(
                2,
                vec![msg(
                    1,
                    vec![int(1, 11), msg(2, vec![msg(1, vec![int(1, size)])])],
                )],
            ),
        ],
    )
}
fn model(version: u64, size: u64, attrs: bool, local_func: bool) -> Vec<u8> {
    let mut node = vec![
        s(1, "X"),
        s(2, "Y"),
        s(4, "SquarePlusInput"),
        s(7, "trusted.customer"),
        s(8, "fast"),
    ];
    if attrs {
        node.push(msg(5, vec![s(1, "unexpected"), int(20, 2), int(3, 1)]));
    }
    let mut bytes = [
        int(1, 9),
        msg(8, vec![int(2, 13)]),
        msg(8, vec![s(1, "trusted.customer"), int(2, version)]),
        msg(
            7,
            vec![value(11, "X", size), value(12, "Y", size), msg(1, node)],
        ),
    ]
    .concat();
    if local_func {
        bytes.extend(msg(
            25,
            vec![s(1, "SquarePlusInput"), s(10, "trusted.customer")],
        ));
    }
    bytes
}
fn key() -> CustomKey {
    CustomKey {
        domain: "trusted.customer".into(),
        operator: "SquarePlusInput".into(),
        overload: "fast".into(),
        version: 1,
    }
}
fn graph(op: tg::Binary) -> tg::Graph {
    tg::Graph {
        version: 1,
        inputs: vec![tg::Input {
            id: "x".into(),
            shape: vec![3],
            dtype: tg::DType::F64,
            constant: None,
        }],
        nodes: vec![
            tg::Node {
                id: "square".into(),
                inputs: vec!["x".into(), "x".into()],
                op: tg::Op::FloatBinary {
                    op: tg::Binary::Mul,
                },
            },
            tg::Node {
                id: "answer".into(),
                inputs: vec!["square".into(), "x".into()],
                op: tg::Op::FloatBinary { op },
            },
        ],
        outputs: vec!["answer".into()],
    }
}
fn input() -> tg::Literal {
    tg::Literal {
        shape: vec![3],
        data: tg::Data::F64(
            vec![-2., 0.5, 3.]
                .into_iter()
                .map(tg::FloatScalar::from_value)
                .collect(),
        ),
    }
}
fn run(m: aixr_onnx::TypedOnnxModel) -> Vec<f64> {
    let mut s = TypedOnnxSession::new(m, Default::default(), Default::default()).unwrap();
    let o = s
        .run(&tg::TensorSet::from([("X".into(), input())]))
        .unwrap();
    match &o.outputs["Y"].data {
        tg::Data::F64(v) => v.iter().map(|x| x.value()).collect(),
        _ => panic!(),
    }
}
#[test]
fn caller_registered_native_typed_graph_exact_and_snapshot() {
    let mut reg = CustomRegistry::new(Default::default(), 4).unwrap();
    let g = graph(tg::Binary::Add);
    let h = reg.register(key(), g.clone()).unwrap();
    let bytes = model(1, 3, false, false);
    let old = reg.import(&bytes, std::slice::from_ref(&h)).unwrap();
    let native = tg::validate(&g, &Default::default()).unwrap();
    let direct =
        tg::execute_validated(&native, &tg::TensorSet::from([("x".into(), input())])).unwrap();
    let expected = match &direct.outputs["answer"].data {
        tg::Data::F64(v) => v.iter().map(|x| x.value()).collect::<Vec<_>>(),
        _ => panic!(),
    };
    assert_eq!(expected, vec![2., 0.75, 12.]);
    assert_eq!(
        run(reg.import(&bytes, std::slice::from_ref(&h)).unwrap()),
        expected
    );
    let h2 = reg.register(key(), graph(tg::Binary::Sub)).unwrap();
    assert!(h2.generation() > h.generation());
    assert!(reg.import(&bytes, std::slice::from_ref(&h)).is_err());
    assert_eq!(run(old), expected);
    assert_eq!(
        run(reg.import(&bytes, std::slice::from_ref(&h2)).unwrap()),
        vec![6., -0.25, 6.]
    );
    reg.revoke(&h2).unwrap();
    assert!(reg.import(&bytes, &[h2]).is_err());
}
#[test]
fn reject_unknown_version_foreign_generation_and_bad_schema() {
    let mut reg = CustomRegistry::new(Default::default(), 2).unwrap();
    let h = reg.register(key(), graph(tg::Binary::Add)).unwrap();
    assert!(reg.import(&model(1, 3, false, false), &[]).is_err());
    for b in [
        model(2, 3, false, false),
        model(1, 4, false, false),
        model(1, 3, true, false),
        model(1, 3, false, true),
    ] {
        assert!(reg.import(&b, std::slice::from_ref(&h)).is_err());
    }
    let mut foreign = CustomRegistry::new(Default::default(), 2).unwrap();
    let foreign_h = foreign.register(key(), graph(tg::Binary::Add)).unwrap();
    assert!(reg
        .import(&model(1, 3, false, false), &[foreign_h])
        .is_err());
    assert!(reg
        .import(&model(1, 3, false, false), &[h.clone(), h.clone()])
        .is_err());
    let mut g = graph(tg::Binary::Add);
    g.nodes[0].op = tg::Op::FloatAssertFinite;
    assert!(reg.register(key(), g).is_err());
    assert_eq!(
        run(reg.import(&model(1, 3, false, false), &[h]).unwrap()),
        vec![2., 0.75, 12.]
    );
}
