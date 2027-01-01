use aixr_opt::{
    typed::{optimize_typed, TypedOptimizationOptions},
    typed_fusion::{fuse_unary_chains, DeclineReason, UnaryFusionLimits},
};
use aixr_runtime::{Runtime, RuntimeConfig};
use aixr_typed_graph as t;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

fn n(id: &str, arg: &str, op: t::Op) -> t::Node {
    t::Node {
        id: id.into(),
        inputs: vec![arg.into()],
        op,
    }
}
fn u(op: t::FloatUnary) -> t::Op {
    t::Op::FloatUnary { op }
}
fn chain(shape: &[usize], dtype: t::DType) -> t::Graph {
    use t::FloatUnary::*;
    t::Graph {
        version: 1,
        inputs: vec![t::Input {
            id: "x".into(),
            shape: shape.to_vec(),
            dtype,
            constant: None,
        }],
        nodes: vec![
            n("neg", "x", u(Neg)),
            n("sin", "neg", u(Sin)),
            n("cos", "sin", u(Cos)),
            n("sigmoid", "cos", u(Sigmoid)),
            n("softplus", "sigmoid", u(Softplus)),
            n("power", "softplus", t::Op::FloatPowI { exponent: 3 }),
            n("out", "power", u(Tanh)),
        ],
        outputs: vec!["out".into()],
    }
}
fn feed32(shape: &[usize], v: &[f32]) -> t::TensorSet {
    BTreeMap::from([(
        "x".into(),
        t::Literal {
            shape: shape.to_vec(),
            data: t::Data::F32(
                v.iter()
                    .map(|x| t::FloatScalar::Number(f64::from(*x)))
                    .collect(),
            ),
        },
    )])
}
fn feed64(shape: &[usize], v: &[f64]) -> t::TensorSet {
    BTreeMap::from([(
        "x".into(),
        t::Literal {
            shape: shape.to_vec(),
            data: t::Data::F64(v.iter().copied().map(t::FloatScalar::Number).collect()),
        },
    )])
}
fn vals32(r: &t::ExecutionReport) -> Vec<u32> {
    let t::Data::F32(v) = &r.outputs["out"].data else {
        panic!("wrong dtype")
    };
    v.iter().map(|x| (x.value() as f32).to_bits()).collect()
}
fn vals64(r: &t::ExecutionReport) -> Vec<u64> {
    let t::Data::F64(v) = &r.outputs["out"].data else {
        panic!("wrong dtype")
    };
    v.iter().map(|x| x.value().to_bits()).collect()
}
fn ref32(x: f32) -> f32 {
    let c = (-x).sin().cos();
    let g = 1. / (1. + (-c).exp());
    (g + (-g).exp().ln_1p()).powi(3).tanh()
}
fn ref64(x: f64) -> f64 {
    let c = (-x).sin().cos();
    let g = 1. / (1. + (-c).exp());
    (g + (-g).exp().ln_1p()).powi(3).tanh()
}
fn backing(p: &t::ExecutionProgress) -> (usize, usize) {
    p.events.iter().fold((0, 0), |(count, bytes), event| {
        if let t::NodeEvent::Completed {
            new_result_backing: true,
            new_result_storage_bytes,
            ..
        } = event
        {
            (count + 1, bytes + new_result_storage_bytes)
        } else {
            (count, bytes)
        }
    })
}
fn actual_runtime(g: &t::Graph, inputs: t::TensorSet) -> t::ExecutionReport {
    let runtime = Runtime::new(RuntimeConfig::bounded(8 * 1024 * 1024, 2)).unwrap();
    let session = runtime
        .open_typed_session(
            runtime.cpu_device(),
            g,
            &Default::default(),
            t::SessionConfig {
                workers: t::WorkerConfig {
                    workers: 1,
                    queue_capacity: 2,
                },
                max_inflight_jobs: 2,
                max_inflight_logical_bytes: 4 * 1024 * 1024,
            },
        )
        .unwrap();
    let job = runtime.submit_typed_job(session, inputs).unwrap();
    runtime
        .wait_typed_job(session, job, Duration::from_secs(10))
        .unwrap();
    let report = runtime.take_typed_result(session, job).unwrap();
    assert!(!report.report.worker_thread.is_empty());
    runtime.release_typed_job(session, job).unwrap();
    runtime.close_session(session).unwrap();
    runtime.validate_accounting().unwrap();
    assert_eq!(report.report.execution.device, "cpu:typed_native");
    assert!(!report.report.execution.fallback_used);
    report.report.execution
}
#[test]
fn actual_fused_kernel_matches_separate_scalar_oracle_and_runtime() {
    let l = t::Limits::default();
    let mut x: Vec<_> = (0..4096)
        .map(|i| ((i * 7919 % 65537) as f64 - 32768.) / 1024.)
        .collect();
    x[0] = -0.;
    x[1] = 0.;
    x[2] = 1e20;
    x[3] = -1e20;
    let shape = [64, 64];
    let mut total = 0;
    for dtype in [t::DType::F32, t::DType::F64] {
        let g = chain(&shape, dtype);
        let p = optimize_typed(
            &g,
            &l,
            &TypedOptimizationOptions {
                unary_fusion: Some(UnaryFusionLimits::default()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.report().unary_fusion.regions.len(), 1);
        assert_eq!(p.report().unary_fusion.removed_dispatches, 6);
        assert_eq!(p.graph().nodes.len(), 1);
        let ref_plan = t::validate(&g, &l).unwrap();
        let values = x.iter().map(|x| *x as f32).collect::<Vec<_>>();
        let inputs = if dtype == t::DType::F32 {
            feed32(&shape, &values)
        } else {
            feed64(&shape, &x)
        };
        let separate = t::execute_observed(&ref_plan, &inputs);
        let fused = p.execute_observed(&inputs);
        assert_eq!(separate.progress.completed_nodes, 7);
        assert_eq!(fused.progress.completed_nodes, 1);
        assert_eq!(
            backing(&separate.progress),
            (7, 7 * x.len() * dtype.bytes())
        );
        assert_eq!(backing(&fused.progress), (1, x.len() * dtype.bytes()));
        let a = separate.result.unwrap();
        let b = fused.result.unwrap();
        let runtime = actual_runtime(p.graph(), inputs);
        if dtype == t::DType::F32 {
            let expected = values
                .iter()
                .map(|&v| ref32(v).to_bits())
                .collect::<Vec<_>>();
            assert_eq!(vals32(&a), expected);
            assert_eq!(vals32(&b), expected);
            assert_eq!(vals32(&runtime), expected);
        } else {
            let expected = x.iter().map(|&v| ref64(v).to_bits()).collect::<Vec<_>>();
            assert_eq!(vals64(&a), expected);
            assert_eq!(vals64(&b), expected);
            assert_eq!(vals64(&runtime), expected);
        }
        assert_eq!(runtime.executed_nodes, 1);
        total += x.len();
        println!("actual {dtype:?} unary region: 7->1 native dispatches, observed owned output storage {}->{} bytes, common Runtime exact {}",backing(&separate.progress).1,backing(&fused.progress).1,x.len());
    }
    assert_eq!(total, 8192);
}
#[test]
fn guard_fanout_and_named_output_decline_without_data_domain_changes() {
    use t::FloatUnary::*;
    let mut g = chain(&[2], t::DType::F64);
    g.nodes = vec![
        n("log", "x", u(Log)),
        n("guard", "log", t::Op::FloatAssertFinite),
        n("tanh", "guard", u(Tanh)),
        n("neg", "tanh", u(Neg)),
        n("abs", "neg", u(Abs)),
        n("branch", "tanh", u(Sin)),
        n("out", "abs", u(Cos)),
    ];
    // Public tanh and branch prevent upstream fusion of tanh; explicit
    // guard remains observable, even though live uses later mask NaN.
    g.outputs = vec!["out".into(), "branch".into(), "tanh".into()];
    let l = t::Limits::default();
    let (opt, report) = fuse_unary_chains(&g, &l, Default::default()).unwrap();
    assert!(report
        .declines
        .iter()
        .any(|d| d.reason == DeclineReason::ObservableGuard));
    assert!(report
        .declines
        .iter()
        .any(|d| d.reason == DeclineReason::NamedOutput));
    g.outputs.pop();
    let (_, fanout) = fuse_unary_chains(&g, &l, Default::default()).unwrap();
    assert!(fanout
        .declines
        .iter()
        .any(|d| d.reason == DeclineReason::Fanout));
    assert!(opt
        .nodes
        .iter()
        .any(|n| n.id == "guard" && matches!(n.op, t::Op::FloatAssertFinite)));
    let a = t::execute(&g, &feed64(&[2], &[1., -1.]), &l).unwrap_err();
    let b = t::execute(&opt, &feed64(&[2], &[1., -1.]), &l).unwrap_err();
    assert_eq!(a, b);
    let mut long = chain(&[2], t::DType::F64);
    let (bounded, r) = fuse_unary_chains(
        &long,
        &l,
        UnaryFusionLimits {
            max_steps: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r
        .declines
        .iter()
        .any(|d| d.reason == DeclineReason::StepLimit));
    assert!(bounded
        .nodes
        .iter()
        .all(|node| !matches!(&node.op,t::Op::FloatUnaryChain{steps} if steps.len()>3)));
    let (_, r) = fuse_unary_chains(
        &long,
        &l,
        UnaryFusionLimits {
            max_region_output_bytes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.regions.is_empty());
    assert!(r
        .declines
        .iter()
        .any(|d| d.reason == DeclineReason::OutputBudget));
    long.nodes[0].op = t::Op::FloatUnaryChain {
        steps: vec![t::FloatUnaryStep::Unary { op: Neg }; 65],
    };
    assert!(t::validate(&long, &l).is_err());
}
#[test]
fn fused_native_noncontiguous_view_empty_and_special_ieee_categories() {
    use t::FloatUnary::*;
    let l = t::Limits::default();
    for shape in [[2, 3], [2, 0]] {
        let mut g = chain(&shape, t::DType::F32);
        g.nodes = vec![
            n("p", "x", t::Op::Permute { axes: vec![1, 0] }),
            n("a", "p", u(Neg)),
            n("b", "a", u(Abs)),
            n("out", "b", u(Neg)),
        ];
        let (fused, _) = fuse_unary_chains(&g, &l, Default::default()).unwrap();
        let pattern = [0u32, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc1_2345, 1];
        let input = t::BinaryTensorSet::from([(
            "x".into(),
            t::BinaryLiteral {
                shape: shape.to_vec(),
                dtype: t::DType::F32,
                bytes: pattern[..shape[0] * shape[1]]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
            },
        )]);
        let a = t::execute_binary(&g, &input, &l).unwrap();
        let b = t::execute_binary(&fused, &input, &l).unwrap();
        // Unary chain uses the same native sign/absolute operations; exact
        // non-arithmetic sign/payload propagation here (not a claim for NaN
        // generated by transcendental/arithmetic instructions).
        assert_eq!(a, b);
        assert_eq!(a["out"].shape, [shape[1], shape[0]]);
        if shape[1] > 0 {
            let expected = [
                pattern[0], pattern[3], pattern[1], pattern[4], pattern[2], pattern[5],
            ]
            .map(|bits| (-f32::from_bits(bits).abs()).to_bits());
            assert_eq!(
                a["out"].bytes,
                expected
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// Observed timing only, not a threshold assertion or cross-library speed
/// claim. Alternate source/fused order to limit warm-cache/order bias.
#[test]
#[ignore = "release-mode local CPU timing"]
fn benchmark_actual_fused_native_kernel() {
    let g = chain(&[256, 256], t::DType::F32);
    let l = t::Limits::default();
    let a = t::validate(&g, &l).unwrap();
    let (opt, _) = fuse_unary_chains(&g, &l, Default::default()).unwrap();
    let b = t::validate(&opt, &l).unwrap();
    let values = (0..65536)
        .map(|i| ((i * 7919 % 65537) as f32 - 32768.) / 1024.)
        .collect::<Vec<_>>();
    let input = feed32(&[256, 256], &values);
    let expected = vals32(&t::execute_validated(&a, &input).unwrap());
    assert_eq!(expected, vals32(&t::execute_validated(&b, &input).unwrap()));
    let mut ta = Vec::new();
    let mut tb = Vec::new();
    for i in 0..21 {
        for (plan, times) in if i % 2 == 0 {
            [(&a, &mut ta), (&b, &mut tb)]
        } else {
            [(&b, &mut tb), (&a, &mut ta)]
        } {
            let now = Instant::now();
            let actual = t::execute_validated(plan, &input).unwrap();
            times.push(now.elapsed());
            assert_eq!(vals32(&actual), expected);
        }
    }
    ta.sort();
    tb.sort();
    println!("actual release CPU graph 21 alternating samples, 65,536 outputs: separate median {:?} p95 {:?}; fused median {:?} p95 {:?}",ta[10],ta[19],tb[10],tb[19]);
}
