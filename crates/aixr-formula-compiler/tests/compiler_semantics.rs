use aixr_formula_compiler::{
    parse_formula, BinaryOp, CompileOptions, DomainGuard, DomainPolicy, FormulaBuilder,
    FormulaError, FormulaSpec, InputSpec, Interval, Limits, Node, NodeId, Operation, Result, Type,
    UnaryOp, Value,
};

fn compile(
    source: &str,
    inputs: Vec<InputSpec>,
    options: CompileOptions,
) -> Result<aixr_formula_compiler::CompiledFormula> {
    parse_formula(source, inputs, Limits::default())?.compile(options, Limits::default())
}
fn f64_input(name: &str) -> InputSpec {
    InputSpec::new(name, Type::F64)
}

#[test]
fn cse_shared_expression_reduces_actual_instructions_preserving_bits() -> Result<()> {
    let spec = parse_formula(
        "(x*x+y)*(x*x+y); x*x+y",
        vec![f64_input("x"), f64_input("y")],
        Limits::default(),
    )?;
    let a = spec.compile(
        CompileOptions {
            cse: false,
            constant_fold: false,
            ..Default::default()
        },
        Limits::default(),
    )?;
    let b = spec.compile(Default::default(), Limits::default())?;
    assert!(b.stats().cse_hits >= 4);
    assert!(b.stats().executable_nodes < a.stats().executable_nodes);
    assert_eq!(
        *b.outputs().last().unwrap(),
        b.instructions()
            .iter()
            .enumerate()
            .find(|(_, n)| matches!(
                n.op,
                Operation::Binary {
                    kind: BinaryOp::Add,
                    ..
                }
            ))
            .map(|(i, _)| NodeId(i))
            .unwrap()
    );
    let rows: Vec<Vec<Value>> = (0..1000)
        .map(|i| {
            vec![
                Value::f64(i as f64 * 0.01 - 3.),
                Value::f64((i as f64 * 0.2).sin()),
            ]
        })
        .collect();
    let r = a.evaluate_batch(&rows)?;
    let s = b.evaluate_batch(&rows)?;
    assert_eq!(r, s);
    for (row, out) in rows.iter().zip(r) {
        let x = row[0].as_f64().unwrap();
        let y = row[1].as_f64().unwrap();
        let expected = x * x + y;
        assert_eq!(
            out,
            vec![Value::f64(expected * expected), Value::f64(expected)]
        );
    }
    println!("Actual same-input native CSE batch: {}→{} instructions, {} rows bit-identical, {} CSE hits",a.stats().executable_nodes,b.stats().executable_nodes,rows.len(),b.stats().cse_hits);
    Ok(())
}

#[test]
fn cse_preserves_operand_order_and_exact_typed_literal_bits() -> Result<()> {
    let mut b = FormulaBuilder::new(vec![f64_input("x"), f64_input("y")], Limits::default())?;
    let x = b.input("x")?;
    let y = b.input("y")?;
    let xy = b.binary(BinaryOp::Add, x, y)?;
    let yx = b.binary(BinaryOp::Add, y, x)?;
    let xy2 = b.binary(BinaryOp::Add, x, y)?;
    let literals = [
        Value::f64(0.),
        Value::f64(-0.),
        Value::f32(0.),
        Value::boolean(false),
        Value::F64Bits(0x7ff8_0000_0000_0001),
        Value::F64Bits(0x7ff8_0000_0000_0002),
        Value::f64(0.),
    ];
    let ids = literals
        .iter()
        .map(|&v| b.constant(v))
        .collect::<Result<Vec<_>>>()?;
    let output = [vec![xy, yx, xy2], ids].concat();
    let program = b.finish(output)?.compile(
        CompileOptions {
            policy: DomainPolicy::Ieee,
            ..Default::default()
        },
        Limits::default(),
    )?;
    assert_ne!(program.outputs()[0], program.outputs()[1]);
    assert_eq!(program.outputs()[0], program.outputs()[2]);
    assert_eq!(program.outputs()[3], program.outputs()[9]);
    for i in 3..9 {
        for j in i + 1..9 {
            assert_ne!(program.outputs()[i], program.outputs()[j]);
        }
    }
    let result = program.evaluate(&[Value::f64(1.), Value::f64(2.)])?;
    assert_eq!(&result[3..], &literals);
    Ok(())
}

#[test]
fn dead_invalid_domain_not_evaluated_and_constant_folding_prunes_constants() -> Result<()> {
    let mut b = FormulaBuilder::new(vec![f64_input("x")], Limits::default())?;
    let x = b.input("x")?;
    let bad = b.constant(Value::f64(-1.))?;
    let _dead = b.unary(UnaryOp::Log, bad)?;
    let a = b.constant(Value::f64(2.))?;
    let c = b.constant(Value::f64(3.))?;
    let product = b.binary(BinaryOp::Mul, a, c)?;
    let out = b.binary(BinaryOp::Add, x, product)?;
    let p = b
        .finish(vec![out])?
        .compile(Default::default(), Limits::default())?;
    assert_eq!(p.evaluate(&[Value::f64(4.)])?, vec![Value::f64(10.)]);
    assert_eq!(p.stats().dead_original_nodes, 2);
    assert_eq!(p.stats().folded_operations, 1);
    assert_eq!(p.stats().dead_after_folding, 2);
    assert_eq!(p.stats().executable_nodes, 3);
    assert!(compile("log(-1)", vec![], Default::default()).is_err());
    Ok(())
}

#[test]
fn strict_domain_guard_reports_interval_proof_and_runtime_checks() -> Result<()> {
    let inputs = vec![
        f64_input("x").bounded(Interval::new(1., 3.)?),
        f64_input("y").bounded(Interval::new(-1., 1.)?),
    ];
    let p = compile("log(x)+sqrt(x)+1/y", inputs, Default::default())?;
    assert_eq!(p.stats().proven_domain_guards, 2);
    assert_eq!(p.stats().runtime_domain_guards, 1);
    assert!(p
        .domain_guards()
        .iter()
        .any(|(_, g)| *g == DomainGuard::Runtime));
    assert!(matches!(
        p.evaluate(&[Value::f64(2.), Value::f64(0.)]),
        Err(FormulaError::Domain { .. })
    ));
    assert!(matches!(
        p.evaluate(&[Value::f64(0.5), Value::f64(0.3)]),
        Err(FormulaError::Input { .. })
    ));
    let inputs = vec![f64_input("x").bounded(Interval::new(-3., -1.)?)];
    assert!(matches!(
        compile("sqrt(x)", inputs.clone(), Default::default()),
        Err(FormulaError::Domain { .. })
    ));
    let ieee = compile(
        "sqrt(x)",
        inputs,
        CompileOptions {
            policy: DomainPolicy::Ieee,
            ..Default::default()
        },
    )?;
    assert_eq!(ieee.stats().impossible_domain_guards, 1);
    assert!(ieee.evaluate(&[Value::f64(-2.)])?[0]
        .as_f64()
        .unwrap()
        .is_nan());
    Ok(())
}

#[test]
fn checked_and_ieee_semantics_are_explicit_for_degeneracy_and_signed_zero() -> Result<()> {
    let source = "1/x; log(x); sqrt(x); exp(x); min(x,0); max(x,0); relu(x); x<x";
    let inputs = vec![f64_input("x")];
    let checked = compile(source, inputs.clone(), Default::default())?;
    assert!(matches!(
        checked.evaluate(&[Value::f64(0.)]),
        Err(FormulaError::Domain { .. })
    ));
    assert!(matches!(
        checked.evaluate(&[Value::f64(1000.)]),
        Err(FormulaError::Domain { .. })
    ));
    let ieee = compile(
        source,
        inputs,
        CompileOptions {
            policy: DomainPolicy::Ieee,
            ..Default::default()
        },
    )?;
    let zero = ieee.evaluate(&[Value::f64(-0.)])?;
    assert_eq!(zero[0], Value::f64(f64::NEG_INFINITY));
    assert_eq!(zero[1], Value::f64(f64::NEG_INFINITY));
    assert_eq!(zero[2], Value::f64(-0.));
    assert_eq!(zero[4], Value::f64(-0.));
    assert_eq!(zero[5], Value::f64(0.));
    assert_eq!(zero[6], Value::f64(0.));
    assert_eq!(zero[7], Value::boolean(false));
    let nan = ieee.evaluate(&[Value::f64(f64::NAN)])?;
    assert!(nan[..7].iter().all(|v| v.as_f64().unwrap().is_nan()));
    assert_eq!(nan[7], Value::boolean(false));
    Ok(())
}

#[test]
fn select_is_eager_and_does_not_hide_checked_domain_failures() -> Result<()> {
    let p = compile(
        "select(flag,log(x),0)",
        vec![InputSpec::new("flag", Type::Bool), f64_input("x")],
        Default::default(),
    )?;
    assert!(matches!(
        p.evaluate(&[Value::boolean(false), Value::f64(-1.)]),
        Err(FormulaError::Domain { .. })
    ));
    assert_eq!(
        p.evaluate(&[Value::boolean(false), Value::f64(2.)])?,
        vec![Value::f64(0.)]
    );
    Ok(())
}

#[test]
fn f32_rounding_and_explicit_cast_do_not_silently_promote() -> Result<()> {
    let p = compile(
        "x+1f32; f64(x)+1; x==16777216f32",
        vec![InputSpec::new("x", Type::F32)],
        Default::default(),
    )?;
    let r = p.evaluate(&[Value::f32(16_777_216.)])?;
    assert_eq!(
        r,
        vec![
            Value::f32(16_777_216.),
            Value::f64(16_777_217.),
            Value::boolean(true)
        ]
    );
    assert!(compile(
        "x+1",
        vec![InputSpec::new("x", Type::F32)],
        Default::default()
    )
    .is_err());
    assert!(p.evaluate(&[Value::f64(16_777_216.)]).is_err());
    let cast = compile("f32(x)", vec![f64_input("x")], Default::default())?;
    assert!(cast.evaluate(&[Value::f64(1e100)]).is_err());
    Ok(())
}

#[test]
fn parser_precedence_function_and_boolean_semantics() -> Result<()> {
    let p = compile(
        "x+2*3;-x*x; select(x>0 && !flag,sin(x),0); powi(x,-2); f32(.25e1); true==false",
        vec![f64_input("x"), InputSpec::new("flag", Type::Bool)],
        Default::default(),
    )?;
    let r = p.evaluate(&[Value::f64(2.), Value::boolean(false)])?;
    assert_eq!(r[0], Value::f64(8.));
    assert_eq!(r[1], Value::f64(-4.));
    assert!((r[2].as_f64().unwrap() - 2.0f64.sin()).abs() < 1e-15);
    assert_eq!(r[3], Value::f64(0.25));
    assert_eq!(r[4], Value::f32(2.5));
    assert_eq!(r[5], Value::boolean(false));
    assert_eq!(
        p.evaluate(&[Value::f64(2.), Value::boolean(true)])?[2],
        Value::f64(0.)
    );
    Ok(())
}

#[test]
fn parser_limits_and_malformed_input_fail_cleanly() {
    let malformed = [
        "",
        "x+",
        "foo(x)",
        "x; ;x",
        "1e+",
        "1e999",
        "powi(x,1.2)",
        "powi(x,1025)",
        "select(x,1,2)",
        "x=1",
        "x**2",
        "(x",
        "x && true",
        "+true",
        "x < 1 < 2",
        "powi(x,)",
        "x@1",
        "f32(true)",
    ];
    for source in malformed {
        assert!(
            parse_formula(source, vec![f64_input("x")], Limits::default()).is_err(),
            "accepted {source}"
        );
    }
    let lim = Limits {
        max_parse_depth: 8,
        ..Default::default()
    };
    assert!(parse_formula("((((((((((x))))))))))", vec![f64_input("x")], lim).is_err());
    let lim = Limits {
        max_tokens: 3,
        ..Default::default()
    };
    assert!(parse_formula("x+x+x", vec![f64_input("x")], lim).is_err());
    let lim = Limits {
        max_source_bytes: 2,
        ..Default::default()
    };
    assert!(parse_formula("x+x", vec![f64_input("x")], lim).is_err());
    let lim = Limits {
        max_nodes: 2,
        ..Default::default()
    };
    assert!(parse_formula("x+x+x", vec![f64_input("x")], lim).is_err());
}

#[test]
fn raw_ir_verifier_rejects_cycles_forward_missing_and_forged_types() {
    let limits = Limits::default();
    let bad = FormulaSpec {
        inputs: vec![],
        nodes: vec![Node {
            ty: Type::F64,
            op: Operation::Unary {
                kind: UnaryOp::Neg,
                x: NodeId(0),
            },
        }],
        outputs: vec![NodeId(0)],
    };
    assert!(bad.verify(limits).is_err());
    let bad = FormulaSpec {
        inputs: vec![],
        nodes: vec![
            Node {
                ty: Type::F64,
                op: Operation::Unary {
                    kind: UnaryOp::Neg,
                    x: NodeId(1),
                },
            },
            Node {
                ty: Type::F64,
                op: Operation::Constant(Value::f64(2.)),
            },
        ],
        outputs: vec![NodeId(0)],
    };
    assert!(bad.verify(limits).is_err());
    let bad = FormulaSpec {
        inputs: vec![],
        nodes: vec![Node {
            ty: Type::F32,
            op: Operation::Constant(Value::f64(1.)),
        }],
        outputs: vec![NodeId(0)],
    };
    assert!(bad.verify(limits).is_err());
    let bad = FormulaSpec {
        inputs: vec![],
        nodes: vec![Node {
            ty: Type::F64,
            op: Operation::Input(0),
        }],
        outputs: vec![NodeId(0)],
    };
    assert!(bad.verify(limits).is_err());
    let bad = FormulaSpec {
        inputs: vec![],
        nodes: vec![Node {
            ty: Type::F64,
            op: Operation::Constant(Value::f64(1.)),
        }],
        outputs: vec![NodeId(2)],
    };
    assert!(bad.verify(limits).is_err());
    assert!(FormulaBuilder::new(vec![f64_input("x"), f64_input("x")], limits).is_err());
    assert!(FormulaBuilder::new(vec![f64_input("bad name")], limits).is_err());
    assert!(FormulaBuilder::new(
        vec![InputSpec::new("b", Type::Bool).bounded(Interval { lo: 0., hi: 1. })],
        limits
    )
    .is_err());
}

#[test]
fn work_limits_and_deep_iterative_graph_execution() -> Result<()> {
    let mut b = FormulaBuilder::new(vec![f64_input("x")], Limits::default())?;
    let x = b.input("x")?;
    let one = b.constant(Value::f64(1.))?;
    let mut y = x;
    for _ in 0..20_000 {
        y = b.binary(BinaryOp::Add, y, one)?;
    }
    let p = b
        .finish(vec![y])?
        .compile(Default::default(), Limits::default())?;
    assert_eq!(p.evaluate(&[Value::f64(2.)])?, vec![Value::f64(20_002.)]);
    assert_eq!(
        p.vjp(&[Value::f64(2.)], &[Some(Value::f64(1.))])?
            .input_gradients,
        vec![Some(Value::f64(1.))]
    );
    let limits = Limits {
        max_batch_rows: 2,
        max_work: 15,
        ..Default::default()
    };
    let p =
        parse_formula("x+x", vec![f64_input("x")], limits)?.compile(Default::default(), limits)?;
    assert!(p
        .evaluate_batch(&[
            vec![Value::f64(1.)],
            vec![Value::f64(2.)],
            vec![Value::f64(3.)]
        ])
        .is_err());
    assert!(p.vjp(&[Value::f64(1.)], &[None]).is_err());
    Ok(())
}
