use aixr_onnx::{import_typed, import_typed_functions, TypedOnnxSession};
use aixr_typed_graph::{Data, Limits, Literal, TensorSet};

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
fn value(f: u32, n: &str, shape: &[u64]) -> Vec<u8> {
    msg(
        f,
        vec![
            s(1, n),
            msg(
                2,
                vec![msg(
                    1,
                    vec![
                        int(1, 7),
                        msg(2, shape.iter().map(|x| msg(1, vec![int(1, *x)])).collect()),
                    ],
                )],
            ),
        ],
    )
}
fn opset(f: u32, domain: &str, version: u64) -> Vec<u8> {
    msg(f, vec![s(1, domain), int(2, version)])
}
fn node(
    f: u32,
    domain: &str,
    op: &str,
    inputs: &[&str],
    output: &str,
    attrs: Vec<Vec<u8>>,
) -> Vec<u8> {
    let mut v = inputs.iter().map(|x| s(1, x)).collect::<Vec<_>>();
    v.extend([s(2, output), s(4, op), s(7, domain)]);
    v.extend(attrs);
    msg(f, v)
}
fn function(
    name: &str,
    inputs: &[&str],
    output: &str,
    mut nodes: Vec<Vec<u8>>,
    extra: Vec<Vec<u8>>,
    version: u64,
) -> Vec<u8> {
    let mut f = vec![
        s(1, name),
        s(10, "local"),
        s(5, output),
        opset(9, "", version),
        opset(9, "local", 1),
    ];
    f.extend(inputs.iter().map(|x| s(4, x)));
    f.append(&mut nodes);
    f.extend(extra);
    msg(25, f)
}
fn model(g: Vec<Vec<u8>>, defs: Vec<Vec<u8>>) -> Vec<u8> {
    let mut f = vec![int(1, 9), opset(8, "", 13), opset(8, "local", 1), msg(7, g)];
    f.extend(defs);
    f.concat()
}
fn run(b: &[u8], shape: Vec<usize>) -> Literal {
    let m = import_typed_functions(b, &Limits::default()).unwrap();
    let mut s = TypedOnnxSession::new(m, Default::default(), Default::default()).unwrap();
    let n = shape.iter().product::<usize>();
    let x = Literal {
        shape,
        data: Data::I64((1..=n as i64).collect()),
    };
    s.run(&TensorSet::from([("X".into(), x)]))
        .unwrap()
        .outputs
        .remove("Y")
        .unwrap()
}
#[test]
fn nested_repeated_function_specialization_and_hygiene() {
    let add = function(
        "Pair",
        &["A", "B"],
        "O",
        vec![
            node(7, "", "Add", &["A", "B"], "__aixr_fn_1", vec![]),
            node(7, "", "Mul", &["__aixr_fn_1", "A"], "O", vec![]),
        ],
        vec![],
        13,
    );
    let nested = function(
        "Nested",
        &["A"],
        "O",
        vec![
            node(7, "local", "Pair", &["A", "A"], "T", vec![]),
            node(7, "local", "Pair", &["T", "A"], "O", vec![]),
        ],
        vec![],
        13,
    );
    let g = vec![
        value(11, "X", &[3]),
        value(12, "Y", &[3]),
        node(1, "local", "Nested", &["X"], "__aixr_fn_1", vec![]),
        node(1, "", "Add", &["__aixr_fn_1", "X"], "Y", vec![]),
    ];
    let b = model(g, vec![add, nested]);
    assert!(import_typed(&b, &Limits::default()).is_err());
    let result = run(&b, vec![3]);
    assert!(matches!(result.data,Data::I64(v) if v==[7,82,381]));
}
fn axis_attribute(f: u32, name: &str, value: u64) -> Vec<u8> {
    msg(f, vec![s(1, name), int(20, 2), int(3, value)])
}
#[test]
fn default_and_callsite_reference_attributes() {
    for (override_axis, out_shape, expected) in [
        (None, vec![4, 2], vec![1, 2, 3, 4, 1, 2, 3, 4]),
        (Some(1), vec![2, 4], vec![1, 2, 1, 2, 3, 4, 3, 4]),
    ] {
        let rf = msg(5, vec![s(1, "axis"), int(20, 2), s(21, "dim")]);
        let f = function(
            "Cat",
            &["A"],
            "O",
            vec![node(7, "", "Concat", &["A", "A"], "O", vec![rf])],
            vec![axis_attribute(11, "dim", 0)],
            13,
        );
        let attrs = override_axis
            .map(|v| vec![axis_attribute(5, "dim", v)])
            .unwrap_or_default();
        let g = vec![
            value(11, "X", &[2, 2]),
            value(12, "Y", &out_shape),
            node(1, "local", "Cat", &["X"], "Y", attrs),
        ];
        let r = run(&model(g, vec![f]), vec![2, 2]);
        assert_eq!(
            r.shape,
            out_shape.iter().map(|x| *x as usize).collect::<Vec<_>>()
        );
        assert!(matches!(r.data,Data::I64(v) if v==expected));
    }
}
#[test]
fn recursion_version_missing_attrs_duplicate_and_expansion_limits() {
    let g = || {
        vec![
            value(11, "X", &[3]),
            value(12, "Y", &[3]),
            node(1, "local", "F", &["X"], "Y", vec![]),
        ]
    };
    for f in [
        function(
            "F",
            &["A"],
            "O",
            vec![node(7, "local", "F", &["A"], "O", vec![])],
            vec![],
            13,
        ),
        function(
            "F",
            &["A"],
            "O",
            vec![node(7, "", "Identity", &["A"], "O", vec![])],
            vec![],
            14,
        ),
        function(
            "F",
            &["A"],
            "O",
            vec![node(7, "", "Identity", &["A"], "O", vec![])],
            vec![s(6, "missing")],
            13,
        ),
        function(
            "F",
            &["A"],
            "O",
            vec![node(7, "", "Identity", &["unknown"], "O", vec![])],
            vec![],
            13,
        ),
        function(
            "F",
            &["A"],
            "O",
            vec![
                node(7, "", "Identity", &["A"], "O", vec![]),
                node(7, "", "Identity", &["A"], "O", vec![]),
            ],
            vec![],
            13,
        ),
    ] {
        assert!(import_typed_functions(&model(g(), vec![f]), &Limits::default()).is_err());
    }
    let b = model(
        g(),
        vec![function(
            "F",
            &["A"],
            "O",
            vec![
                node(7, "", "Identity", &["A"], "T", vec![]),
                node(7, "", "Identity", &["T"], "O", vec![]),
            ],
            vec![],
            13,
        )],
    );
    assert!(import_typed_functions(
        &b,
        &Limits {
            max_nodes: 1,
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn actual_same_file_function_specialization_120_cases() {
    use std::{fs, process::Command};
    let reference = std::env::var_os("AIXR_FUNCTION_ORT");
    let root = std::env::temp_dir().join(format!("aixr-functions-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let mut scalar_count = 0;
    let mut reference_count = 0;
    for case in 0..120usize {
        let rows = 1 + case % 10;
        let cols = 1 + (case / 10) % 6;
        let shape = vec![rows, cols];
        let dims = [rows as u64, cols as u64];
        let axis = (case / 30) % 2;
        let values: Vec<i64> = (1..=(rows * cols) as i64).collect();
        let (b, expected, out_shape) = if case < 60 {
            let add = function(
                "Pair",
                &["A", "B"],
                "O",
                vec![
                    node(7, "", "Add", &["A", "B"], "__aixr_fn_1", vec![]),
                    node(7, "", "Mul", &["__aixr_fn_1", "A"], "O", vec![]),
                ],
                vec![],
                13,
            );
            let nested = function(
                "Nested",
                &["A"],
                "O",
                vec![
                    node(7, "local", "Pair", &["A", "A"], "T", vec![]),
                    node(7, "local", "Pair", &["T", "A"], "O", vec![]),
                ],
                vec![],
                13,
            );
            let g = vec![
                s(2, "functions"),
                value(11, "X", &dims),
                value(12, "Y", &dims),
                node(1, "local", "Nested", &["X"], "__aixr_fn_1", vec![]),
                node(1, "", "Add", &["__aixr_fn_1", "X"], "Y", vec![]),
            ];
            (
                model(g, vec![add, nested]),
                values
                    .iter()
                    .map(|x| (2 * x * x + x) * 2 * x * x + x)
                    .collect::<Vec<_>>(),
                shape.clone(),
            )
        } else {
            let rf = msg(5, vec![s(1, "axis"), int(20, 2), s(21, "dim")]);
            let f = function(
                "Cat",
                &["A"],
                "O",
                vec![node(7, "", "Concat", &["A", "A"], "O", vec![rf])],
                vec![axis_attribute(11, "dim", 0)],
                13,
            );
            let mut out = dims;
            out[axis] *= 2;
            let attrs = if axis == 1 {
                vec![axis_attribute(5, "dim", 1)]
            } else {
                vec![]
            };
            let g = vec![
                s(2, "functions"),
                value(11, "X", &dims),
                value(12, "Y", &out),
                node(1, "local", "Cat", &["X"], "Y", attrs),
            ];
            let mut expected = vec![];
            for r in 0..out[0] as usize {
                for c in 0..out[1] as usize {
                    expected.push(values[(r % rows) * cols + c % cols]);
                }
            }
            (
                model(g, vec![f]),
                expected,
                out.iter().map(|&v| v as usize).collect(),
            )
        };
        let native = run(&b, shape.clone());
        assert_eq!(native.shape, out_shape);
        assert!(matches!(native.data,Data::I64(ref v) if v==&expected));
        scalar_count += expected.len();
        if let Some(ref exe) = reference {
            let m = root.join("model.onnx");
            let input = root.join("in.bin");
            let output = root.join("out.bin");
            fs::write(&m, &b).unwrap();
            let mut fixture = b"AXTBIN01".to_vec();
            fixture.extend(1u32.to_le_bytes());
            fixture.extend(1u32.to_le_bytes());
            fixture.extend([4, 2, 0, 0]);
            fixture.extend((values.len() as u64 * 8).to_le_bytes());
            fixture.push(b'X');
            for dim in &shape {
                fixture.extend((*dim as u64).to_le_bytes());
            }
            for v in values {
                fixture.extend(v.to_le_bytes());
            }
            fs::write(&input, fixture).unwrap();
            let status = Command::new(exe)
                .arg(&m)
                .arg(&input)
                .arg(&output)
                .output()
                .unwrap();
            assert!(
                status.status.success(),
                "case {case}: {}",
                String::from_utf8_lossy(&status.stderr)
            );
            let r = fs::read(output).unwrap();
            assert_eq!(&r[..8], b"AXTBIN01");
            assert_eq!(&r[16..20], &[4, 2, 0, 0]);
            assert_eq!(r[28], b'Y');
            for (i, d) in out_shape.iter().enumerate() {
                assert_eq!(
                    u64::from_le_bytes(r[29 + i * 8..37 + i * 8].try_into().unwrap()) as usize,
                    *d
                );
            }
            let actual: Vec<_> = r[45..]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|x| i64::from_le_bytes(*x))
                .collect();
            assert_eq!(actual, expected);
            reference_count += actual.len();
        }
    }
    fs::remove_dir_all(root).unwrap();
    println!("120 function models, {scalar_count} native oracle scalars; {reference_count} actual ORT scalars (0 if reference unavailable)");
}

#[test]
fn overload_and_domain_resolution_and_multiple_outputs() {
    let defs = || {
        ["sum", "square"]
            .into_iter()
            .map(|overload| {
                function(
                    "Choose",
                    &["A"],
                    "O",
                    vec![node(
                        7,
                        "",
                        if overload == "sum" { "Add" } else { "Mul" },
                        &["A", "A"],
                        "O",
                        vec![],
                    )],
                    vec![s(13, overload)],
                    13,
                )
            })
            .collect::<Vec<_>>()
    };
    for (overload, expected) in [("sum", vec![2, 4, 6]), ("square", vec![1, 4, 9])] {
        let g = vec![
            s(2, "overload"),
            value(11, "X", &[3]),
            value(12, "Y", &[3]),
            node(1, "local", "Choose", &["X"], "Y", vec![s(8, overload)]),
        ];
        let b = model(g, defs());
        assert!(matches!(run(&b,vec![3]).data,Data::I64(v) if v==expected));
    }
    for (domain, overload) in [("local", "unknown"), ("wrong", "sum")] {
        let g = vec![
            value(11, "X", &[3]),
            value(12, "Y", &[3]),
            node(1, domain, "Choose", &["X"], "Y", vec![s(8, overload)]),
        ];
        assert!(import_typed_functions(&model(g, defs()), &Limits::default()).is_err());
    }
    // Formal output names bind independently to call-site output names.
    let f = msg(
        25,
        vec![
            s(1, "Both"),
            s(10, "local"),
            s(4, "A"),
            s(5, "S"),
            s(5, "P"),
            opset(9, "", 13),
            node(7, "", "Add", &["A", "A"], "S", vec![]),
            node(7, "", "Mul", &["A", "A"], "P", vec![]),
        ],
    );
    let call = msg(
        1,
        vec![s(1, "X"), s(2, "A"), s(2, "B"), s(4, "Both"), s(7, "local")],
    );
    let g = vec![
        value(11, "X", &[3]),
        value(12, "Y", &[3]),
        call,
        node(1, "", "Add", &["A", "B"], "Y", vec![]),
    ];
    assert!(matches!(run(&model(g,vec![f]),vec![3]).data,Data::I64(v) if v==[3,8,15]));
}
