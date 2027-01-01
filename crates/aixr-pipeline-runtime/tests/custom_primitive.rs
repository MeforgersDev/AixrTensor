use aixr_pipeline_runtime::{
    custom_primitive::{BatchRule, Definition, Registry, RegistryLimits, Rule},
    owned_layout::OwnedTensor,
    typed_provider::{Feeds, Policy, ProviderLimits, Session},
};
use aixr_typed_graph as tg;
use std::collections::BTreeMap;
use tg::{Binary, DType, Op};
fn input(id: &str, shape: &[usize], dtype: DType) -> tg::Input {
    tg::Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype,
        constant: None,
    }
}
fn n(id: &str, a: &[&str], op: Op) -> tg::Node {
    tg::Node {
        id: id.into(),
        inputs: a.iter().map(|x| (*x).into()).collect(),
        op,
    }
}
fn b(id: &str, a: &str, c: &str, op: Binary) -> tg::Node {
    n(id, &[a, c], Op::FloatBinary { op })
}
fn graph(inputs: Vec<tg::Input>, nodes: Vec<tg::Node>, outputs: &[&str]) -> tg::Graph {
    tg::Graph {
        version: 1,
        inputs,
        nodes,
        outputs: outputs.iter().map(|s| (*s).into()).collect(),
    }
}
fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(a, b)| ((*a).into(), (*b).into()))
        .collect()
}
fn definition(dtype: DType, batch: usize) -> Definition {
    // Independently written primal/JVP/VJP/batch bodies.
    // p=x*x+y; q=x*y; x vector, y shared scalar.
    let primal_inputs = vec![input("x", &[3], dtype), input("y", &[], dtype)];
    let primal_nodes = vec![
        b("sq", "x", "x", Binary::Mul),
        b("p", "sq", "y", Binary::Add),
        b("q", "x", "y", Binary::Mul),
    ];
    let primal = graph(primal_inputs.clone(), primal_nodes.clone(), &["p", "q"]);
    let mut j_in = primal_inputs.clone();
    j_in.extend([input("dx", &[3], dtype), input("dy", &[], dtype)]);
    let jvp = graph(
        j_in,
        vec![
            b("xx", "x", "dx", Binary::Mul),
            b("twice", "xx", "xx", Binary::Add),
            b("dp", "twice", "dy", Binary::Add),
            b("dyx", "x", "dy", Binary::Mul),
            b("ydx", "y", "dx", Binary::Mul),
            b("dq", "dyx", "ydx", Binary::Add),
        ],
        &["dp", "dq"],
    );
    let mut v_in = primal_inputs;
    v_in.extend([input("cp", &[3], dtype), input("cq", &[3], dtype)]);
    let vjp = graph(
        v_in,
        vec![
            b("px", "cp", "x", Binary::Mul),
            b("twice", "px", "px", Binary::Add),
            b("qy", "cq", "y", Binary::Mul),
            b("gx", "twice", "qy", Binary::Add),
            b("qx", "cq", "x", Binary::Mul),
            b("ys", "qx", "cp", Binary::Add),
            n(
                "gy",
                &["ys"],
                Op::FloatReduce {
                    op: tg::FloatReduce::Sum,
                    axis: None,
                },
            ),
        ],
        &["gx", "gy"],
    );
    let batch_graph = graph(
        vec![input("x", &[batch, 3], dtype), input("y", &[], dtype)],
        primal_nodes,
        &["p", "q"],
    );
    Definition {
        symbol: "example.polynomial_pair".into(),
        primal,
        jvp,
        vjp,
        tangent_inputs: map(&[("x", "dx"), ("y", "dy")]),
        tangent_outputs: map(&[("p", "dp"), ("q", "dq")]),
        cotangent_inputs: map(&[("p", "cp"), ("q", "cq")]),
        cotangent_outputs: map(&[("x", "gx"), ("y", "gy")]),
        batches: vec![BatchRule {
            batch,
            input_axes: BTreeMap::from([("x".into(), Some(0)), ("y".into(), None)]),
            output_axes: BTreeMap::from([("p".into(), 0), ("q".into(), 0)]),
            outputs: map(&[("p", "p"), ("q", "q")]),
            graph: batch_graph,
        }],
    }
}
fn f64lit(shape: &[usize], v: &[f64]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: DType::F64,
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn f64s(v: &tg::BinaryLiteral) -> Vec<f64> {
    v.bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_le_bytes(*x))
        .collect()
}
fn feeds(l: &ProviderLimits, raw: &tg::BinaryTensorSet) -> Feeds {
    raw.iter()
        .map(|(k, v)| {
            (
                k.clone(),
                OwnedTensor::host_binary(v.clone(), &l.layout).unwrap(),
            )
        })
        .collect()
}
#[test]
fn custom_multi_output_rules_math_and_versioned_cache_invalidation() {
    let registry = Registry::new(RegistryLimits::default()).unwrap();
    let foreign = Registry::new(RegistryLimits::default()).unwrap();
    let d = definition(DType::F64, 7);
    let h = registry.register(d.clone(), None).unwrap();
    let fh = foreign.register(d.clone(), None).unwrap();
    assert_eq!(fh.digest(), h.digest());
    assert!(registry.graph(&fh, Rule::Primal).is_err());
    assert!(registry.register(d.clone(), None).is_err());
    assert!(registry.graph(&h, Rule::Batch(1)).is_err());
    let l = ProviderLimits::default();
    let s = Session::cpu(l.clone());
    let t = tg::CancellationToken::new();
    let mut tested = 0;
    let mut max_fd = 0f64;
    for step in -12..13 {
        let x = [step as f64 / 16., 0.25, -0.5];
        let y = step as f64 / 32. + 0.375;
        let dx = [0.125, -0.25, 0.5];
        let dy = 0.75;
        let cp = [0.5, -1., 0.25];
        let cq = [-0.25, 0.5, 0.75];
        let base = BTreeMap::from([
            ("x".into(), f64lit(&[3], &x)),
            ("y".into(), f64lit(&[], &[y])),
        ]);
        let f = feeds(&l, &base);
        let p = registry
            .compile(&h, Rule::Primal, &s, Policy::CpuOnly, &f)
            .unwrap();
        let out = registry.execute(&p, &s, &f, &t).unwrap();
        let mut j = base.clone();
        j.insert("dx".into(), f64lit(&[3], &dx));
        j.insert("dy".into(), f64lit(&[], &[dy]));
        let jf = feeds(&l, &j);
        let jp = registry
            .compile(&h, Rule::Jvp, &s, Policy::CpuOnly, &jf)
            .unwrap();
        let j = registry.execute(&jp, &s, &jf, &t).unwrap();
        let mut v = base.clone();
        v.insert("cp".into(), f64lit(&[3], &cp));
        v.insert("cq".into(), f64lit(&[3], &cq));
        let vf = feeds(&l, &v);
        let vp = registry
            .compile(&h, Rule::Vjp, &s, Policy::CpuOnly, &vf)
            .unwrap();
        let v = registry.execute(&vp, &s, &vf, &t).unwrap();
        let mut gy = 0.;
        let fobj = |x: [f64; 3], y: f64| -> f64 {
            (0..3)
                .map(|i| cp[i] * (x[i] * x[i] + y) + cq[i] * x[i] * y)
                .sum()
        };
        for i in 0..3 {
            assert_eq!(f64s(&out.outputs["p"])[i], x[i] * x[i] + y);
            assert_eq!(f64s(&out.outputs["q"])[i], x[i] * y);
            assert_eq!(f64s(&j.outputs["dp"])[i], 2. * x[i] * dx[i] + dy);
            assert_eq!(f64s(&j.outputs["dq"])[i], x[i] * dy + y * dx[i]);
            assert_eq!(f64s(&v.outputs["gx"])[i], 2. * cp[i] * x[i] + cq[i] * y);
            let mut xx = x;
            let h = 1e-6;
            xx[i] += h;
            let fp = fobj(xx, y);
            xx[i] -= 2. * h;
            let fm = fobj(xx, y);
            max_fd = max_fd.max(((fp - fm) / (2. * h) - f64s(&v.outputs["gx"])[i]).abs());
            gy += cq[i] * x[i] + cp[i];
            tested += 5;
        }
        assert_eq!(f64s(&v.outputs["gy"]), vec![gy]);
        tested += 1;
        let h = 1e-6;
        max_fd = max_fd.max(((fobj(x, y + h) - fobj(x, y - h)) / (2. * h) - gy).abs());
    }
    assert!(max_fd < 2e-9);
    let x = (0..21).map(|i| i as f64 / 8. - 1.).collect::<Vec<_>>();
    let y = 0.5;
    let f = feeds(
        &l,
        &BTreeMap::from([
            ("x".into(), f64lit(&[7, 3], &x)),
            ("y".into(), f64lit(&[], &[y])),
        ]),
    );
    let bp = registry
        .compile(&h, Rule::Batch(0), &s, Policy::CpuOnly, &f)
        .unwrap();
    let got = registry.execute(&bp, &s, &f, &t).unwrap();
    assert_eq!(
        f64s(&got.outputs["p"]),
        x.iter().map(|x| x * x + y).collect::<Vec<_>>()
    );
    assert_eq!(
        f64s(&got.outputs["q"]),
        x.iter().map(|x| x * y).collect::<Vec<_>>()
    );
    let mut broken = d.clone();
    broken.vjp.inputs[2].shape = vec![2];
    assert!(registry.register(broken, Some(&h)).is_err());
    let mut effect = d.clone();
    effect.primal.nodes[0].op = Op::FloatAssertFinite;
    effect.primal.nodes[0].inputs = vec!["x".into()];
    assert!(registry.register(effect, Some(&h)).is_err());
    let mut duplicate = d.clone();
    let mut same = duplicate.batches[0].clone();
    same.input_axes.insert("x".into(), Some(-2));
    duplicate.batches.push(same);
    assert!(registry.register(duplicate, Some(&h)).is_err());
    let mut changed = d;
    changed.primal.nodes[1].op = Op::FloatBinary { op: Binary::Sub };
    let new = registry.register(changed, Some(&h)).unwrap();
    assert_ne!(new.digest(), h.digest());
    assert!(new.generation() > h.generation());
    assert!(
        registry.execute(&bp, &s, &f, &t).is_err(),
        "already compiled stale generation"
    );
    assert!(registry.graph(&h, Rule::Primal).is_err());
    assert!(registry
        .register(definition(DType::F64, 7), Some(&h))
        .is_err());
    println!("{} analytic tuple/JVP/VJP scalars plus 42 native custom batch results; max FD {:e}; stale/foreign/signature/effect rejects",tested,max_fd);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan driver"]
fn native_registered_custom_tuple_jvp_vjp_batch() {
    let l = ProviderLimits::default();
    let registry = Registry::new(RegistryLimits::default()).unwrap();
    let h = registry.register(definition(DType::F32, 9), None).unwrap();
    let gpu = aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let s = Session::with_vulkan(l.clone(), gpu.clone());
    let t = tg::CancellationToken::new();
    let lit = |shape: &[usize], v: &[f32]| tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: DType::F32,
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let mut checked = 0;
    for rule in [Rule::Primal, Rule::Jvp, Rule::Vjp, Rule::Batch(0)] {
        let g = registry.graph(&h, rule).unwrap();
        let raw = g
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .enumerate()
            .map(|(n, i)| {
                let len = i.shape.iter().product::<usize>();
                let v = (0..len)
                    .map(|j| (j as f32 + n as f32 * 3.) / 8. - 1.)
                    .collect::<Vec<_>>();
                (i.id.clone(), lit(&i.shape, &v))
            })
            .collect::<tg::BinaryTensorSet>();
        let expected = tg::execute_binary(&g, &raw, &l.graph).unwrap();
        let f = feeds(&l, &raw);
        let p = registry
            .compile(&h, rule, &s, Policy::StrictVulkan, &f)
            .unwrap();
        let result = registry.execute(&p, &s, &f, &t).unwrap();
        assert_eq!(result.outputs, expected);
        checked += expected.values().map(|v| v.bytes.len() / 4).sum::<usize>();
    }
    assert!(gpu.stats().dispatches > 0);
    println!("actual {:?} registered rules: {checked} exact native CPU parity scalars, {} native dispatches",gpu.info().kind,gpu.stats().dispatches);
}

#[test]
fn registered_native_symbol_artifact_relocation_and_rule_binding() {
    use aixr_pipeline_runtime::typed_provider::ArtifactLimits;
    let l = ProviderLimits::default();
    let a = ArtifactLimits::default();
    let one = Registry::new(RegistryLimits::default()).unwrap();
    let h = one.register(definition(DType::F64, 3), None).unwrap();
    let s = Session::cpu(l.clone());
    let raw = BTreeMap::from([
        ("x".into(), f64lit(&[3], &[0.25, -0.5, 2.])),
        ("y".into(), f64lit(&[], &[0.75])),
    ]);
    let f = feeds(&l, &raw);
    let p = one
        .compile(&h, Rule::Primal, &s, Policy::CpuOnly, &f)
        .unwrap();
    let blob = one.export_artifact(&p, &a).unwrap();
    let expected = one
        .execute(&p, &s, &f, &tg::CancellationToken::new())
        .unwrap()
        .outputs;
    drop(p);
    drop(s);
    drop(one);
    let two = Registry::new(RegistryLimits::default()).unwrap();
    let h2 = two.register(definition(DType::F64, 3), None).unwrap();
    assert_eq!(h.digest(), h2.digest());
    assert_ne!(h, h2);
    let s = Session::cpu(l.clone());
    assert!(two
        .load_artifact(&blob, &h, &s, Policy::CpuOnly, &f, &a)
        .is_err());
    let p = two
        .load_artifact(&blob, &h2, &s, Policy::CpuOnly, &f, &a)
        .unwrap();
    assert_eq!(
        two.execute(&p, &s, &f, &tg::CancellationToken::new())
            .unwrap()
            .outputs,
        expected
    );
    assert_eq!(two.export_artifact(&p, &a).unwrap(), blob);
    for i in (0..blob.len()).step_by(7) {
        let mut broken = blob.clone();
        broken[i] ^= 0x80;
        assert!(two
            .load_artifact(&broken, &h2, &s, Policy::CpuOnly, &f, &a)
            .is_err());
    }
    // Same symbol, same shape, different implementation digest.
    let mut def = definition(DType::F64, 3);
    def.primal.nodes[1].op = Op::FloatBinary { op: Binary::Sub };
    let h3 = two.register(def, Some(&h2)).unwrap();
    assert!(two
        .load_artifact(&blob, &h3, &s, Policy::CpuOnly, &f, &a)
        .is_err());
    assert!(two
        .execute(&p, &s, &f, &tg::CancellationToken::new())
        .is_err());
    assert!(two.export_artifact(&p, &a).is_err());
    println!("registered symbol relocated to new immutable registry and CPU context; {} sampled corrupt envelopes rejected",blob.len().div_ceil(7));
}

#[test]
fn registered_tuple_calls_link_single_native_graph_and_validate_arguments() {
    use aixr_pipeline_runtime::custom_primitive::Call;
    let r = Registry::new(RegistryLimits::default()).unwrap();
    let h = r.register(definition(DType::F64, 4), None).unwrap();
    let l = ProviderLimits::default();
    let s = Session::cpu(l.clone());
    let inputs = vec![input("x", &[3], DType::F64), input("y", &[], DType::F64)];
    let calls = [
        Call {
            handle: h.clone(),
            rule: Rule::Primal,
            arguments: map(&[("x", "x"), ("y", "y")]),
            results: map(&[("p", "p1"), ("q", "q1")]),
        },
        Call {
            handle: h.clone(),
            rule: Rule::Primal,
            arguments: map(&[("x", "p1"), ("y", "y")]),
            results: map(&[("p", "p2"), ("q", "q2")]),
        },
    ];
    let outputs = vec!["p2".into(), "q1".into(), "q2".into()];
    let program = r.link(inputs.clone(), &calls, outputs.clone()).unwrap();
    assert_eq!(program.graph().nodes.len(), 10);
    let x = [-0.25, 1.5, 0.5];
    let y = 0.75;
    let raw = BTreeMap::from([
        ("x".into(), f64lit(&[3], &x)),
        ("y".into(), f64lit(&[], &[y])),
    ]);
    let f = feeds(&l, &raw);
    let p = r.compile_linked(&program, &s, Policy::CpuOnly, &f).unwrap();
    let result = r
        .execute_linked(&p, &s, &f, &tg::CancellationToken::new())
        .unwrap();
    assert_eq!(result.trace.regions.len(), 1);
    for (i, &a) in x.iter().enumerate() {
        let p1 = a * a + y;
        assert_eq!(f64s(&result.outputs["p2"])[i], p1 * p1 + y);
        assert_eq!(f64s(&result.outputs["q1"])[i], a * y);
        assert_eq!(f64s(&result.outputs["q2"])[i], p1 * y);
    }
    let mut wrong = calls.clone();
    wrong[0].arguments.insert("x".into(), "y".into());
    assert!(
        r.link(inputs.clone(), &wrong, outputs.clone()).is_err(),
        "broadcast compatible wrong input shape"
    );
    let mut hidden = calls.clone();
    hidden[1].arguments.insert("x".into(), "__call0".into());
    assert!(
        r.link(inputs.clone(), &hidden, outputs.clone()).is_err(),
        "private generated ID"
    );
    let mut dup = calls.clone();
    dup[1].results.insert("p".into(), "q1".into());
    assert!(r.link(inputs, &dup, outputs).is_err());
    r.register(definition(DType::F64, 4), Some(&h)).unwrap();
    assert!(r
        .execute_linked(&p, &s, &f, &tg::CancellationToken::new())
        .is_err());
    assert!(r.compile_linked(&program, &s, Policy::CpuOnly, &f).is_err());
    println!("linked two registered tuple calls into one native region; 9 exact scalars and strict argument/SSA/epoch rejection");
}
