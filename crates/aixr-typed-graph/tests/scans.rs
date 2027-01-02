use aixr_typed_graph::*;

fn graph(data: Data, shape: Vec<usize>, axis: i64, op: Op) -> Graph {
    Graph {
        version: 1,
        inputs: vec![
            Input {
                id: "x".into(),
                dtype: data.dtype(),
                shape,
                constant: Some(data),
            },
            Input {
                id: "axis".into(),
                dtype: DType::I64,
                shape: vec![],
                constant: Some(Data::I64(vec![axis])),
            },
        ],
        nodes: vec![Node {
            id: "y".into(),
            inputs: vec!["x".into(), "axis".into()],
            op,
        }],
        outputs: vec!["y".into()],
    }
}
fn execute_one(g: &Graph) -> Result<Literal> {
    Ok(execute(g, &TensorSet::new(), &Limits::default())?.outputs["y"].clone())
}
fn get_i64(l: Literal) -> Vec<i64> {
    match l.data {
        Data::I64(v) => v,
        _ => panic!("wrong dtype"),
    }
}
#[test]
fn scan_checked_wrapping_saturating_and_exclusive_boundary() {
    let mut g = graph(
        Data::I64(vec![i64::MAX, 1]),
        vec![2],
        0,
        Op::CumulativeSum {
            leading_axes: 0,
            exclusive: false,
            reverse: false,
            overflow: Overflow::Checked,
        },
    );
    assert!(execute_one(&g).is_err());
    g.nodes[0].op = Op::CumulativeSum {
        leading_axes: 0,
        exclusive: true,
        reverse: false,
        overflow: Overflow::Checked,
    };
    assert_eq!(get_i64(execute_one(&g).unwrap()), vec![0, i64::MAX]);
    g.nodes[0].op = Op::CumulativeSum {
        leading_axes: 0,
        exclusive: false,
        reverse: false,
        overflow: Overflow::Wrapping,
    };
    assert_eq!(get_i64(execute_one(&g).unwrap()), vec![i64::MAX, i64::MIN]);
    g.nodes[0].op = Op::CumulativeSum {
        leading_axes: 0,
        exclusive: false,
        reverse: false,
        overflow: Overflow::Saturating,
    };
    assert_eq!(get_i64(execute_one(&g).unwrap()), vec![i64::MAX, i64::MAX]);
    let g = graph(
        Data::I64(vec![9_007_199_254_740_993, 2, 3]),
        vec![3],
        0,
        Op::CumulativeSum {
            leading_axes: 0,
            exclusive: false,
            reverse: true,
            overflow: Overflow::Checked,
        },
    );
    assert_eq!(
        get_i64(execute_one(&g).unwrap()),
        vec![9_007_199_254_740_998, 5, 3]
    );
}
#[test]
fn bool_triangular_and_float_scan_empty() {
    let g = graph(
        Data::Bool(vec![true; 6]),
        vec![2, 3],
        1,
        Op::Triangular { upper: true },
    );
    match execute_one(&g).unwrap().data {
        Data::Bool(v) => assert_eq!(v, vec![false, true, true, false, false, true]),
        _ => panic!("wrong dtype"),
    }
    let g = graph(
        Data::F32(vec![]),
        vec![2, 0, 3],
        1,
        Op::CumulativeSum {
            leading_axes: 0,
            exclusive: true,
            reverse: true,
            overflow: Overflow::Checked,
        },
    );
    assert!(execute_one(&g).unwrap().data.is_empty());
    let g = graph(
        Data::F64(vec![
            FloatScalar::Number(1.),
            FloatScalar::Number(2.),
            FloatScalar::Number(3.),
            FloatScalar::Number(4.),
        ]),
        vec![2, 2],
        -1,
        Op::CumulativeSum {
            leading_axes: 0,
            exclusive: false,
            reverse: false,
            overflow: Overflow::Checked,
        },
    );
    match execute_one(&g).unwrap().data {
        Data::F64(v) => assert_eq!(
            v.into_iter().map(FloatScalar::value).collect::<Vec<_>>(),
            vec![1., 3., 3., 7.]
        ),
        _ => panic!("wrong dtype"),
    }
}
