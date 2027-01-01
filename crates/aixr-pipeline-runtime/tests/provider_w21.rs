use aixr_pipeline_runtime::{
    layout_negotiation::{
        negotiate, Layout, LayoutProfile, LayoutRegistry, Negotiation, Preference,
    },
    owned_layout::{Axis, CheckedLayout, LayoutLimits, LayoutSpec, OwnedTensor, Scalar},
    provider_lifecycle::{ManagedProvider, Observation},
    quant_ancillary::{QuantMatrix, QuantRequest},
    typed_provider::{Feeds, Policy, Provider, ProviderLimits, Session},
};
use aixr_typed_graph as tg;
use std::time::Duration;
fn nested(lo: usize, n: usize, b: [usize; 2], strides: [i64; 3]) -> LayoutSpec {
    LayoutSpec {
        shape: vec![n],
        axes: vec![Axis::Nested {
            blocks: b.to_vec(),
            inner_strides: strides[..2].to_vec(),
            outer_stride: strides[2],
            origin: lo,
            padded_extent: b[0] * b[1] * 5,
        }],
        offset: 128,
    }
}
fn addresses(lo: usize, n: usize, b: [usize; 2], s: [i64; 3]) -> Vec<usize> {
    (lo..lo + n)
        .map(|x| {
            (128 + (x % b[0]) as i64 * s[0]
                + ((x / b[0]) % b[1]) as i64 * s[1]
                + (x / (b[0] * b[1])) as i64 * s[2]) as usize
        })
        .collect()
}
#[test]
fn nested_signed_interval_extrema_and_payload_oracle() {
    let l = LayoutLimits::default();
    let mut cases = 0;
    let raw = (0..256).map(|i| i as u8).collect::<Vec<_>>();
    for b in [[2, 2], [2, 3], [3, 3], [3, 4]] {
        for s in [[1, 7, 19], [-3, 8, -9], [3, -4, 5], [-5, -3, 21]] {
            let extent = b[0] * b[1] * 5;
            for lo in 0..extent {
                for n in 0..=extent - lo {
                    let spec = nested(lo, n, b, s);
                    let a = addresses(lo, n, b, s);
                    let c = CheckedLayout::new(spec.clone(), Scalar::U8, 256, &l).unwrap();
                    if n > 0 {
                        assert_eq!(
                            c.byte_span(),
                            *a.iter().min().unwrap()..*a.iter().max().unwrap() + 1
                        );
                    } else {
                        assert_eq!(c.byte_span(), 128..128);
                    }
                    for (i, &p) in a.iter().enumerate() {
                        assert_eq!(c.linear_offset(i).unwrap(), p);
                    }
                    let host = OwnedTensor::host(raw.clone(), Scalar::U8, spec, &l).unwrap();
                    assert_eq!(
                        host.materialize_host(&l).unwrap().host_bytes().unwrap(),
                        a.iter().map(|p| raw[*p]).collect::<Vec<_>>()
                    );
                    cases += 1;
                }
            }
        }
    }
    let invalid = nested(19, 2, [2, 2], [1, 2, 4]);
    assert!(CheckedLayout::new(invalid, Scalar::U8, 256, &l).is_err());
    println!("nested exact interval cases {cases}");
}
fn graph() -> (tg::Graph, Feeds, Vec<f32>) {
    let shape = vec![2, 3, 2, 5];
    let n = shape.iter().product();
    let a: Vec<f32> = (0..n).map(|x| x as f32 - 30.).collect();
    let b: Vec<f32> = (0..n).map(|x| ((x % 7) as f32) - 3.).collect();
    let expected = a
        .iter()
        .zip(&b)
        .map(|(a, b)| -((a + b) * b))
        .collect::<Vec<_>>();
    let mut feeds = Feeds::new();
    let mut inputs = Vec::new();
    for (id, v) in [("x", a), ("y", b)] {
        let lit = tg::BinaryLiteral {
            shape: shape.clone(),
            dtype: tg::DType::F32,
            bytes: v.into_iter().flat_map(f32::to_le_bytes).collect(),
        };
        feeds.insert(
            id.into(),
            OwnedTensor::host_binary(lit, &LayoutLimits::default()).unwrap(),
        );
        inputs.push(tg::Input {
            id: id.into(),
            shape: shape.clone(),
            dtype: tg::DType::F32,
            constant: None,
        });
    }
    let node = |id: &str, ins: &[&str], op| tg::Node {
        id: id.into(),
        inputs: ins.iter().map(|x| (*x).into()).collect(),
        op,
    };
    let g = tg::Graph {
        version: 1,
        inputs,
        nodes: vec![
            node(
                "sum",
                &["x", "y"],
                tg::Op::FloatBinary {
                    op: tg::Binary::Add,
                },
            ),
            node(
                "prod",
                &["sum", "y"],
                tg::Op::FloatBinary {
                    op: tg::Binary::Mul,
                },
            ),
            node(
                "z",
                &["prod"],
                tg::Op::FloatUnary {
                    op: tg::FloatUnary::Neg,
                },
            ),
        ],
        outputs: vec!["z".into()],
    };
    (g, feeds, expected)
}
fn negotiate_math(session: &Session, policy: Policy) {
    let (g, feeds, expected) = graph();
    let l = tg::Limits::default();
    let cancel = tg::CancellationToken::new();
    let baseline = session.compile(&g, policy, &feeds).unwrap();
    let before = session.execute(&baseline, &feeds, &cancel).unwrap();
    let plan = negotiate(
        session,
        &g,
        policy,
        &feeds,
        &l,
        Negotiation {
            preference: Preference::Require(Layout::Nhwc),
            max_reorder_bytes: 1024,
            estimated_saved_bytes: 0,
        },
    )
    .unwrap();
    let after = plan.execute(session, &feeds, &cancel).unwrap();
    assert_eq!(plan.layout, Layout::Nhwc);
    assert_eq!(plan.conversion_bytes, 720);
    assert_eq!(plan.baseline_capabilities, 3);
    assert_eq!(plan.rewritten_capabilities, 6);
    assert_eq!(after.outputs, before.outputs);
    assert_eq!(
        after.outputs["z"].bytes,
        expected
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    );
    let p = negotiate(
        session,
        &g,
        policy,
        &feeds,
        &l,
        Negotiation {
            preference: Preference::Prefer(Layout::Nhwc),
            max_reorder_bytes: 1024,
            estimated_saved_bytes: 1,
        },
    )
    .unwrap();
    assert_eq!(p.layout, Layout::Nchw);
    let mut registry = LayoutRegistry::default();
    let provider = if policy == Policy::CpuOnly {
        Provider::Cpu
    } else {
        Provider::Vulkan
    };
    let profile = LayoutProfile {
        accepts_nchw: false,
        accepts_nhwc: true,
        preference: Preference::Require(Layout::Nhwc),
    };
    registry.register(provider, profile).unwrap();
    assert!(registry.register(provider, profile).is_err());
    let budget = Negotiation {
        preference: Preference::Accept,
        max_reorder_bytes: 1024,
        estimated_saved_bytes: 0,
    };
    let registered = registry
        .compile(session, &g, policy, &feeds, &l, budget)
        .unwrap();
    assert_eq!(registered.layout, Layout::Nhwc);
    assert_eq!(
        registered
            .execute(session, &feeds, &cancel)
            .unwrap()
            .outputs,
        after.outputs
    );

    assert!(negotiate(
        session,
        &g,
        policy,
        &feeds,
        &l,
        Negotiation {
            preference: Preference::Require(Layout::Nhwc),
            max_reorder_bytes: 1,
            estimated_saved_bytes: 0
        }
    )
    .is_err());
    let native_before: u64 = before
        .trace
        .regions
        .iter()
        .map(|r| r.native_dispatches)
        .sum();
    let native_after: u64 = after
        .trace
        .regions
        .iter()
        .map(|r| r.native_dispatches)
        .sum();
    println!("layout same-file {policy:?}: 60 exact scalars, conversion 720B, dispatch {native_before}->{native_after}");
    let mut reduced = g.clone();
    reduced.nodes.push(tg::Node {
        id: "channel".into(),
        inputs: vec!["z".into()],
        op: tg::Op::FloatReduceAxes {
            op: tg::FloatReduce::Sum,
            axes: vec![1],
            keepdim: true,
        },
    });
    reduced.outputs = vec!["channel".into()];
    let base = session.compile(&reduced, policy, &feeds).unwrap();
    let old = session.execute(&base, &feeds, &cancel).unwrap();
    let p = negotiate(
        session,
        &reduced,
        policy,
        &feeds,
        &l,
        Negotiation {
            preference: Preference::Require(Layout::Nhwc),
            max_reorder_bytes: 1024,
            estimated_saved_bytes: 0,
        },
    )
    .unwrap();
    let new = p.execute(session, &feeds, &cancel).unwrap();
    let expected_channel: Vec<f32> = (0..20)
        .map(|i| {
            (0..3)
                .map(|c| expected[(i / 10) * 30 + c * 10 + i % 10])
                .sum()
        })
        .collect();
    assert_eq!(old.outputs, new.outputs);
    assert_eq!(new.outputs["channel"].shape, vec![2, 1, 2, 5]);
    let mut max_error = 0f32;
    for (bytes, expected) in new.outputs["channel"]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected_channel)
    {
        let actual = f32::from_le_bytes(*bytes);
        max_error = max_error.max((actual - expected).abs());
        assert!((actual - expected).abs() <= 2. * f32::EPSILON * expected.abs().max(1.));
    }
    assert_eq!(p.conversion_bytes, 560);
    println!("layout channel-axis reduction {policy:?}: 20 baseline-bit-exact, independent max abs {max_error:e}, reorder 560B");
}
fn quant_math(session: &Session, policy: Policy) {
    let mut checked = 0;
    for (m, k, n) in [(1, 1, 1), (3, 7, 5), (4, 11, 9), (2, 17, 13)] {
        let w: Vec<i8> = (0..k * n)
            .map(|i| ((i * 17 % 251) as i16 - 125) as i8)
            .collect();
        let a: Vec<u8> = (0..m * k).map(|i| (i * 23 % 256) as u8).collect();
        let z: Vec<i8> = (0..n).map(|i| i as i8 - 5).collect();
        let s: Vec<f32> = (0..n).map(|i| (i as f32 + 1.) / 16.).collect();
        let q = QuantMatrix::encode(k, n, &w, &z, &s).unwrap();
        assert_eq!(q.scales(), s);
        let expected: Vec<i32> = (0..m * n)
            .map(|i| {
                (0..k)
                    .map(|p| {
                        (a[(i / n) * k + p] as i32 - 127)
                            * (w[p * n + i % n] as i32 - z[i % n] as i32)
                    })
                    .sum()
            })
            .collect();
        let r = q
            .execute(
                session,
                policy,
                &a,
                QuantRequest {
                    rows: m,
                    activation_zero: 127,
                    scaled: true,
                },
                &LayoutLimits::default(),
                &tg::CancellationToken::new(),
            )
            .unwrap();
        assert_eq!(
            r.outputs["result"].bytes,
            expected
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            r.outputs["scaled"].bytes,
            expected
                .iter()
                .enumerate()
                .flat_map(|(i, v)| (*v as f32 * s[i % n]).to_le_bytes())
                .collect::<Vec<_>>()
        );
        if policy == Policy::StrictVulkan {
            assert!(
                r.trace
                    .regions
                    .iter()
                    .map(|r| r.native_dispatches)
                    .sum::<u64>()
                    > 0
            );
        }
        let mut corrupt = q.bytes().to_vec();
        corrupt[q.sections().sums.start] ^= 1;
        assert!(QuantMatrix::decode(k, n, corrupt, q.sections().clone()).is_err());
        let mut overlap = q.sections().clone();
        overlap.scales.start = 0;
        assert!(QuantMatrix::decode(k, n, q.bytes().to_vec(), overlap).is_err());
        checked += m * n;
    }
    println!("quant native {policy:?}: {checked} exact compensation scalar outputs");
}
#[test]
fn cpu_layout_quant_and_lifecycle() {
    let s = Session::cpu(ProviderLimits::default());
    negotiate_math(&s, Policy::CpuOnly);
    quant_math(&s, Policy::CpuOnly);
    let (g, f, _) = graph();
    let p = ManagedProvider::cpu(ProviderLimits::default(), Duration::from_millis(10)).unwrap();
    let plan = p.compile(&g, Policy::CpuOnly, &f).unwrap();
    assert_eq!(
        p.poll().unwrap().unwrap().temperature_milli_c,
        Observation::Unsupported
    );
    assert!(p.poll().unwrap().is_none());
    p.release();
    assert!(p.execute(&plan, &f, &tg::CancellationToken::new()).is_err());
    let replacement =
        ManagedProvider::cpu(ProviderLimits::default(), Duration::from_millis(10)).unwrap();
    assert_ne!(p.generation(), replacement.generation());
    assert!(replacement
        .execute(&plan, &f, &tg::CancellationToken::new())
        .is_err());
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "actual Vulkan ICD"]
fn real_vulkan_nested_remap_quant_layout_generation() {
    use aixr_vulkan::{AdapterKind, AdapterPolicy, VulkanBackend};
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let limits = LayoutLimits::default();
    let raw: Vec<u8> = (0..256).map(|i| i as u8).collect();
    let host = OwnedTensor::host(
        raw.clone(),
        Scalar::U8,
        LayoutSpec::contiguous(&[256], &limits).unwrap(),
        &limits,
    )
    .unwrap();
    let native = host.upload_backing(&gpu, &limits).unwrap();
    let mut checked = 0;
    for lo in 0..13 {
        for n in [0, 1, 2, 7, 11] {
            let spec = nested(lo, n, [2, 3], [-3, 8, -9]);
            let expected: Vec<_> = addresses(lo, n, [2, 3], [-3, 8, -9])
                .iter()
                .map(|&i| raw[i])
                .collect();
            let v = native.view(spec, &limits).unwrap();
            let d = v
                .materialize_vulkan(&gpu, &limits)
                .unwrap()
                .download(&gpu, &limits)
                .unwrap();
            assert_eq!(d.host_bytes().unwrap(), expected);
            checked += n;
        }
    }
    println!("actual Vulkan nested same-axis remap {checked} exact words");
    let session = Session::with_vulkan(ProviderLimits::default(), gpu.clone());
    negotiate_math(&session, Policy::StrictVulkan);
    quant_math(&session, Policy::StrictVulkan);
    let p = ManagedProvider::vulkan(
        ProviderLimits::default(),
        gpu.clone(),
        Duration::from_millis(10),
    )
    .unwrap();
    let (g, f, _) = graph();
    let plan = p.compile(&g, Policy::StrictVulkan, &f).unwrap();
    let before = p.poll().unwrap().unwrap();
    p.execute(&plan, &f, &tg::CancellationToken::new()).unwrap();
    std::thread::sleep(Duration::from_millis(11));
    let after = p.poll().unwrap().unwrap();
    match (before.dispatches, after.dispatches) {
        (Observation::Actual(a), Observation::Actual(b)) => assert!(b > a),
        _ => panic!("actual counter missing"),
    }
    assert_eq!(after.temperature_milli_c, Observation::Unsupported);
    // Native execution and polling use distinct locks. Observe actual
    // progress while a worker issues a sequence of real GPU graphs.
    use std::sync::atomic::{AtomicBool, Ordering};
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            for _ in 0..12 {
                p.execute(&plan, &f, &tg::CancellationToken::new()).unwrap();
            }
            finished.store(true, Ordering::Release);
        });
        let mut samples = 0;
        let mut calls = 0;
        while !finished.load(Ordering::Acquire) && calls < 10000 {
            if let Some(sample) = p.poll().unwrap() {
                assert!(matches!(sample.dispatches, Observation::Actual(_)));
                samples += 1;
            }
            calls += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        worker.join().unwrap();
        assert!(samples > 0);
        println!("actual concurrent native provider telemetry: {samples} capped samples / {calls} polls, no fence wait in polling path");
    });
    p.release();
    assert!(p.poll().is_err());
    let foreign = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    let fresh = ManagedProvider::vulkan(
        ProviderLimits::default(),
        foreign.clone(),
        Duration::from_millis(10),
    )
    .unwrap();
    assert!(fresh
        .execute(&plan, &f, &tg::CancellationToken::new())
        .is_err());
    assert!(native.download(&foreign, &limits).is_err());
    assert_eq!(
        native
            .download(&gpu, &limits)
            .unwrap()
            .host_bytes()
            .unwrap(),
        raw
    );
}
#[test]
#[ignore = "actual native shared-library compiler"]
fn dynamic_provider_graph_entrypoint() {
    use aixr_native_provider::Registry;
    use aixr_pipeline_runtime::external_provider;
    use std::{path::PathBuf, process::Command, sync::atomic::AtomicBool};
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../aixr-native-provider");
    let file = std::env::temp_dir().join(format!(
        "aixr-provider-graph-{}{}",
        std::process::id(),
        std::env::consts::DLL_SUFFIX
    ));
    let cc = std::env::var("CC").unwrap_or_else(|_| {
        if cfg!(windows) {
            "clang".into()
        } else {
            "cc".into()
        }
    });
    let mut cmd = Command::new(cc);
    cmd.args(["-shared", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2"]);
    if !cfg!(windows) {
        cmd.arg("-fPIC");
    }
    assert!(cmd
        .arg("-I")
        .arg(root.join("include"))
        .arg(root.join("tests/provider.c"))
        .arg("-o")
        .arg(&file)
        .status()
        .unwrap()
        .success());
    let mut registry = Registry::new();
    let provider = unsafe { registry.register_trusted(&file) }.unwrap();
    let (mut g, feeds, e) = graph();
    g.nodes[2].op = tg::Op::FloatUnary {
        op: tg::FloatUnary::Relu,
    };
    let inputs: tg::BinaryTensorSet = feeds
        .iter()
        .map(|(id, t)| {
            (
                id.clone(),
                t.host_literal(&LayoutLimits::default()).unwrap(),
            )
        })
        .collect();
    let p = external_provider::compile(provider.clone(), &g, &tg::Limits::default()).unwrap();
    let result = p.execute(&inputs, &AtomicBool::new(false)).unwrap();
    let expected = e
        .iter()
        .map(|v| (-v).max(0.))
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(result["z"].bytes, expected);
    // Actual fresh process uses the same external shared library and native
    // binary graph entry point, not the process-local registry.
    let graph_path = file.with_extension("graph.json");
    let input_path = file.with_extension("input.axtbin");
    let output_path = file.with_extension("output.axtbin");
    std::fs::write(&graph_path, serde_json::to_vec(&g).unwrap()).unwrap();
    std::fs::write(
        &input_path,
        tg::encode_binary(&inputs, &tg::Limits::default()).unwrap(),
    )
    .unwrap();
    let invoke = || {
        Command::new(env!("CARGO_BIN_EXE_aixr-external-provider"))
            .arg("--trusted-library")
            .arg(&file)
            .arg(&graph_path)
            .arg(&input_path)
            .arg(&output_path)
            .output()
            .unwrap()
    };
    let cli = invoke();
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    assert_eq!(
        tg::decode_binary(
            &std::fs::read(&output_path).unwrap(),
            &tg::Limits::default()
        )
        .unwrap(),
        result
    );
    assert!(
        !invoke().status.success(),
        "existing output must not be overwritten"
    );
    for path in [graph_path, input_path, output_path] {
        std::fs::remove_file(path).unwrap();
    }
    registry.release(&provider).unwrap();
    assert!(p.execute(&inputs, &AtomicBool::new(false)).is_err());
    drop(p);
    drop(provider);
    drop(registry);
    std::fs::remove_file(file).unwrap();
    println!("actual external C provider full graph: 60 scalar outputs, stale plan rejected");
}
