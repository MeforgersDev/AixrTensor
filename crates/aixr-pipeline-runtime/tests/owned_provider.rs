use aixr_pipeline_runtime::{
    owned_layout::{Axis, CheckedLayout, LayoutLimits, LayoutSpec, OwnedTensor, Scalar},
    typed_provider::{Feeds, Policy, Provider, ProviderLimits, Session},
};
use aixr_typed_graph as tg;
use std::sync::{Arc, Barrier};

fn payload(s: Scalar, n: usize) -> Vec<u8> {
    (0..n * s.bytes())
        .map(|i| {
            if s == Scalar::Bool {
                (i % 2) as u8
            } else {
                ((i * 97 + 11) % 256) as u8
            }
        })
        .collect()
}
const SCALARS: [Scalar; 11] = [
    Scalar::F32,
    Scalar::F64,
    Scalar::I8,
    Scalar::I16,
    Scalar::I32,
    Scalar::I64,
    Scalar::U8,
    Scalar::U16,
    Scalar::U32,
    Scalar::U64,
    Scalar::Bool,
];
fn independent_raw(
    raw: &[u8],
    dtype: Scalar,
    spec: &LayoutSpec,
) -> (Vec<u8>, std::ops::Range<usize>) {
    let n = spec.shape.iter().product::<usize>();
    let mut positions = vec![];
    for logical in 0..n {
        let mut coords = vec![0; spec.shape.len()];
        let mut x = logical;
        for (i, &d) in spec.shape.iter().enumerate().rev() {
            coords[i] = x % d;
            x /= d;
        }
        let mut p = spec.offset as i128;
        for (a, i) in spec.axes.iter().zip(coords) {
            p += match *a {
                Axis::Linear { stride } => i as i128 * stride as i128,
                Axis::Blocked {
                    block,
                    outer_stride,
                    inner_stride,
                } => {
                    ((i / block) as i128) * outer_stride as i128
                        + ((i % block) as i128) * inner_stride as i128
                }
                Axis::Nested {
                    ref blocks,
                    ref inner_strides,
                    outer_stride,
                    origin,
                    ..
                } => {
                    let mut x = i + origin;
                    let mut total = 0i128;
                    for (b, s) in blocks.iter().zip(inner_strides) {
                        total += (x % b) as i128 * (*s as i128);
                        x /= b;
                    }
                    total + x as i128 * outer_stride as i128
                }
            };
        }
        positions.push(usize::try_from(p).unwrap() * dtype.bytes());
    }
    let span = match (positions.iter().min(), positions.iter().max()) {
        (Some(min), Some(max)) => *min..max + dtype.bytes(),
        _ => spec.offset * dtype.bytes()..spec.offset * dtype.bytes(),
    };
    let mut out = vec![];
    for p in positions {
        out.extend_from_slice(&raw[p..p + dtype.bytes()]);
    }
    (out, span)
}
fn cases() -> Vec<LayoutSpec> {
    vec![
        LayoutSpec::affine(vec![2, 3], vec![7, 1], 2),
        LayoutSpec::affine(vec![2, 4], vec![0, -2], 8),
        LayoutSpec::affine(vec![3, 4], vec![-6, 1], 18),
        LayoutSpec {
            shape: vec![2, 5],
            axes: vec![
                Axis::Linear { stride: 22 },
                Axis::Blocked {
                    block: 4,
                    outer_stride: 2,
                    inner_stride: 4,
                },
            ],
            offset: 1,
        },
        LayoutSpec {
            shape: vec![3, 5],
            axes: vec![
                Axis::Blocked {
                    block: 2,
                    outer_stride: 7,
                    inner_stride: -3,
                },
                Axis::Blocked {
                    block: 3,
                    outer_stride: -6,
                    inner_stride: 4,
                },
            ],
            offset: 12,
        },
        LayoutSpec {
            shape: vec![3, 5],
            axes: vec![
                Axis::Blocked {
                    block: 2,
                    outer_stride: -7,
                    inner_stride: 3,
                },
                Axis::Blocked {
                    block: 3,
                    outer_stride: 6,
                    inner_stride: -4,
                },
            ],
            offset: 20,
        },
        LayoutSpec::affine(vec![0, 3], vec![i64::MIN, i64::MAX], 48),
        LayoutSpec::affine(vec![], vec![], 47),
        LayoutSpec::affine(vec![1, 1], vec![i64::MAX, i64::MIN], 10),
    ]
}
#[test]
fn layout_owned_host_all_widths_padding_blocks_and_aliases() {
    let l = LayoutLimits::default();
    let mut checked = 0;
    for dtype in SCALARS {
        let raw = payload(dtype, 48);
        let parent = OwnedTensor::host(
            raw.clone(),
            dtype,
            LayoutSpec::contiguous(&[48], &l).unwrap(),
            &l,
        )
        .unwrap();
        for spec in cases() {
            let view = parent.view(spec.clone(), &l).unwrap();
            assert!(parent.shares_storage(&view));
            let (expected, span) = independent_raw(&raw, dtype, &spec);
            assert_eq!(view.descriptor().byte_span, span);
            assert!(view.host_bytes().is_err());
            let dense = view.materialize_host(&l).unwrap();
            assert_eq!(dense.host_bytes().unwrap(), expected);
            assert!(!dense.shares_storage(&parent));
            assert!(dense.shares_storage(&dense.materialize_host(&l).unwrap()));
            checked += expected.len() / dtype.bytes();
            drop(view);
            assert_eq!(parent.host_bytes().unwrap(), raw);
        }
    }
    eprintln!("owned host fixed cases: {checked} bit-exact scalars");
}
#[test]
fn signed_block_extrema_independent_random_occupancy() {
    let l = LayoutLimits::default();
    let mut seed = 0x1bad_beefu64;
    let mut valid = 0;
    let mut rejected = 0;
    let mut exact = 0;
    let mut rand = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize
    };
    for _ in 0..8192 {
        let shape = vec![rand() % 7, rand() % 8];
        let stride = |n: usize| ((n % 13) as i64) - 6;
        let axes = vec![
            Axis::Blocked {
                block: rand() % 5 + 1,
                outer_stride: stride(rand()),
                inner_stride: stride(rand()),
            },
            Axis::Linear {
                stride: stride(rand()),
            },
        ];
        let offset = rand() % 42;
        let spec = LayoutSpec {
            shape: shape.clone(),
            axes,
            offset,
        };
        let mut coords = vec![];
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                let coords_pair = [i, j];
                let mut p = offset as i128;
                for (a, c) in spec.axes.iter().zip(coords_pair) {
                    p += match *a {
                        Axis::Blocked {
                            block,
                            outer_stride,
                            inner_stride,
                        } => {
                            ((c / block) as i128) * outer_stride as i128
                                + ((c % block) as i128) * inner_stride as i128
                        }
                        Axis::Linear { stride } => c as i128 * stride as i128,
                        Axis::Nested {
                            ref blocks,
                            ref inner_strides,
                            outer_stride,
                            origin,
                            ..
                        } => {
                            let mut x = c + origin;
                            let mut total = 0i128;
                            for (b, s) in blocks.iter().zip(inner_strides) {
                                total += (x % b) as i128 * (*s as i128);
                                x /= b;
                            }
                            total + x as i128 * outer_stride as i128
                        }
                    };
                }
                coords.push(p);
            }
        }
        let admissible = offset <= 40 && coords.iter().all(|p| *p >= 0 && *p < 40);
        let checked = CheckedLayout::new(spec.clone(), Scalar::I16, 40, &l);
        assert_eq!(checked.is_ok(), admissible, "{spec:?}");
        if admissible {
            valid += 1;
            let checked = checked.unwrap();
            for (i, x) in coords.iter().enumerate() {
                assert_eq!(checked.linear_offset(i).unwrap(), *x as usize);
                exact += 1;
            }
            let span = if coords.is_empty() {
                offset * 2..offset * 2
            } else {
                *coords.iter().min().unwrap() as usize * 2
                    ..(*coords.iter().max().unwrap() as usize + 1) * 2
            };
            assert_eq!(checked.byte_span(), span);
        } else {
            rejected += 1;
        }
    }
    assert_eq!(valid + rejected, 8192);
    eprintln!("layout occupancy: {valid} accepted / {rejected} rejected / {exact} exact addresses");
    for spec in [
        LayoutSpec {
            shape: vec![2],
            axes: vec![Axis::Blocked {
                block: 0,
                outer_stride: 1,
                inner_stride: 1,
            }],
            offset: 0,
        },
        LayoutSpec::affine(vec![3], vec![i64::MAX], 1),
        LayoutSpec::affine(vec![3], vec![i64::MIN], 1),
        LayoutSpec {
            shape: vec![5],
            axes: vec![Axis::Blocked {
                block: 4,
                outer_stride: 1,
                inner_stride: 10,
            }],
            offset: 0,
        },
        LayoutSpec::affine(vec![0, 2], vec![1, 1], 41),
    ] {
        assert!(CheckedLayout::new(spec, Scalar::F32, 20, &l).is_err());
    }
}
fn graph() -> tg::Graph {
    tg::Graph {
        version: 1,
        inputs: vec![
            tg::Input {
                id: "x".into(),
                shape: vec![2, 3],
                dtype: tg::DType::I32,
                constant: None,
            },
            tg::Input {
                id: "bias".into(),
                shape: vec![],
                dtype: tg::DType::I32,
                constant: Some(tg::Data::I32(vec![2])),
            },
            tg::Input {
                id: "one".into(),
                shape: vec![],
                dtype: tg::DType::I32,
                constant: Some(tg::Data::I32(vec![1])),
            },
        ],
        nodes: vec![
            node(
                "last",
                &["back", "one"],
                tg::Op::IntegerBinary {
                    op: tg::IntegerBinary::Add,
                    overflow: tg::Overflow::Checked,
                },
            ),
            node(
                "back",
                &["scaled"],
                tg::Op::Cast {
                    to: tg::DType::I32,
                    mode: tg::CastMode::Exact,
                },
            ),
            node(
                "scaled",
                &["as_f"],
                // A deliberately unsupported native F64 rule, rather
                // than using Mul now that it has actual native coverage.
                tg::Op::FloatPowI { exponent: 2 },
            ),
            node(
                "as_f",
                &["twice"],
                tg::Op::Cast {
                    to: tg::DType::F64,
                    mode: tg::CastMode::Exact,
                },
            ),
            node(
                "twice",
                &["sum", "bias"],
                tg::Op::IntegerBinary {
                    op: tg::IntegerBinary::Mul,
                    overflow: tg::Overflow::Checked,
                },
            ),
            node(
                "sum",
                &["x", "bias"],
                tg::Op::IntegerBinary {
                    op: tg::IntegerBinary::Add,
                    overflow: tg::Overflow::Checked,
                },
            ),
        ],
        outputs: vec!["last".into(), "sum".into(), "x".into(), "bias".into()],
    }
}
fn node(id: &str, inputs: &[&str], op: tg::Op) -> tg::Node {
    tg::Node {
        id: id.into(),
        inputs: inputs.iter().map(|s| (*s).into()).collect(),
        op,
    }
}
fn feed(seed: i32, reverse: bool) -> Feeds {
    let l = LayoutLimits::default();
    let raw = (0..20).flat_map(|n| (n + seed).to_le_bytes()).collect();
    let spec = if reverse {
        LayoutSpec::affine(vec![2, 3], vec![-5, 1], 10)
    } else {
        LayoutSpec::affine(vec![2, 3], vec![5, 1], 2)
    };
    BTreeMap::from([(
        "x".to_string(),
        OwnedTensor::host(raw, Scalar::I32, spec, &l).unwrap(),
    )])
}
use std::collections::BTreeMap;
fn nums(out: &tg::BinaryLiteral) -> Vec<i32> {
    out.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| i32::from_le_bytes(*x))
        .collect()
}
fn oracle(feed: &Feeds, result: &tg::BinaryTensorSet) {
    let original = feed["x"].host_literal(&LayoutLimits::default()).unwrap();
    let x = nums(&original);
    assert_eq!(
        nums(&result["sum"]),
        x.iter().map(|a| a + 2).collect::<Vec<_>>()
    );
    assert_eq!(
        nums(&result["last"]),
        x.iter()
            .map(|a| ((a + 2) * 2).pow(2) + 1)
            .collect::<Vec<_>>()
    );
    assert_eq!(result["x"], original);
    assert_eq!(nums(&result["bias"]), [2]);
}
#[test]
fn cpu_provider_exact_native_plan_cache_layout_and_lease_pressure() {
    let config = ProviderLimits {
        max_cache_entries: 2,
        max_nodes_per_region: 3,
        ..Default::default()
    };
    let session = Arc::new(Session::cpu(config));
    let graph = graph();
    let feed1 = feed(-3, false);
    let first = session.compile(&graph, Policy::CpuOnly, &feed1).unwrap();
    assert_eq!(first.regions().len(), 2);
    assert_eq!(first.capabilities().len(), 6);
    assert!(first
        .capabilities()
        .iter()
        .all(|p| p.selected == Provider::Cpu));
    let mut clients = vec![];
    let barrier = Arc::new(Barrier::new(8));
    for k in 0..8 {
        let session = session.clone();
        let graph = graph.clone();
        let first = first.clone();
        let b = barrier.clone();
        clients.push(std::thread::spawn(move || {
            b.wait();
            let f = feed(k, false);
            let p = session.compile(&graph, Policy::CpuOnly, &f).unwrap();
            assert!(Arc::ptr_eq(&first, &p));
            let out = session
                .execute(&p, &f, &tg::CancellationToken::new())
                .unwrap();
            oracle(&f, &out.outputs);
            assert!(out.trace.regions.iter().all(|r| r.native_dispatches == 0));
        }));
    }
    for c in clients {
        c.join().unwrap();
    }
    let f2 = feed(4, true);
    let second = session.compile(&graph, Policy::CpuOnly, &f2).unwrap();
    assert!(!Arc::ptr_eq(&first, &second));
    assert!(session
        .execute(&first, &f2, &tg::CancellationToken::new())
        .is_err());
    let mut changed = graph.clone();
    changed.outputs.pop();
    assert!(session.compile(&changed, Policy::CpuOnly, &f2).is_err());
    let stats = session.cache_stats().unwrap();
    assert_eq!(stats.compilations, 2);
    assert_eq!(stats.hits, 8);
    assert_eq!(stats.entries, 2);
    assert_eq!(stats.evictions, 0);
    drop(second);
    session.compile(&changed, Policy::CpuOnly, &f2).unwrap();
    assert_eq!(session.cache_stats().unwrap().evictions, 1);
    let token = tg::CancellationToken::new();
    token.cancel();
    assert!(session
        .execute(&first, &feed1, &token)
        .unwrap_err()
        .trace
        .regions
        .is_empty());
}
#[cfg(feature = "vulkan")]
fn gpu() -> aixr_vulkan::VulkanBackend {
    let gpu = aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    gpu
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan adapter"]
fn real_vulkan_owned_layout_all_scalar_widths_and_signed_multiblocked() {
    let gpu = gpu();
    let l = LayoutLimits::default();
    let mut checked = 0;
    assert!(gpu.info().shader_int64, "test requires native I64 indices");
    for dtype in SCALARS {
        let raw = payload(dtype, 48);
        let host = OwnedTensor::host(
            raw.clone(),
            dtype,
            LayoutSpec::contiguous(&[48], &l).unwrap(),
            &l,
        )
        .unwrap();
        let native = host.upload_backing(&gpu, &l).unwrap();
        let dense = native.materialize_vulkan(&gpu, &l).unwrap();
        assert!(native.shares_storage(&dense));
        for spec in cases() {
            let view = native.view(spec.clone(), &l).unwrap();
            assert!(native.shares_storage(&view));
            let (expected, span) = independent_raw(&raw, dtype, &spec);
            assert_eq!(view.descriptor().byte_span, span);
            let before = gpu.stats();
            let result = view.materialize_vulkan(&gpu, &l).unwrap();
            let after = gpu.stats();
            // Negative strides/multiple inner-blocks transfer address metadata
            // only. All real tensor values stay native until explicit readback.
            assert_eq!(
                after.download_bytes - before.download_bytes,
                after.validation_download_bytes - before.validation_download_bytes
            );
            assert!(!result.shares_storage(&native));
            assert_eq!(
                result.download(&gpu, &l).unwrap().host_bytes().unwrap(),
                expected
            );
            checked += expected.len() / dtype.bytes();
        }
        assert_eq!(
            native.download(&gpu, &l).unwrap().host_bytes().unwrap(),
            raw
        );
    }
    let other = gpu.clone();
    assert_eq!(other.session_id(), gpu.session_id());
    let foreign =
        aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    let native = feed(0, false)["x"].upload_backing(&gpu, &l).unwrap();
    let before = foreign.stats();
    assert!(native.materialize_vulkan(&foreign, &l).is_err());
    assert_eq!(before.dispatches, foreign.stats().dispatches);
    eprintln!(
        "actual Vulkan {:?}: {checked} exact remap scalars",
        gpu.info().kind
    );
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan adapter"]
fn actual_typed_provider_mixed_multi_op_regions_explicit_transfers_and_errors() {
    let gpu = gpu();
    assert!(gpu.info().shader_int64);
    let config = ProviderLimits::default();
    let session = Session::with_vulkan(config.clone(), gpu.clone());
    let cpu = Session::cpu(config);
    let graph = graph();
    let f = feed(-3, true);
    let before = gpu.stats();
    assert!(session.compile(&graph, Policy::StrictVulkan, &f).is_err());
    assert_eq!(before.dispatches, gpu.stats().dispatches);
    assert_eq!(before.tensor_upload_bytes, gpu.stats().tensor_upload_bytes);
    let plan = session
        .compile(&graph, Policy::VulkanWithExplicitCpu, &f)
        .unwrap();
    assert_eq!(
        plan.regions()
            .iter()
            .map(|r| (r.provider, r.nodes.len()))
            .collect::<Vec<_>>(),
        [
            (Provider::Vulkan, 3),
            (Provider::Cpu, 1),
            (Provider::Vulkan, 2)
        ]
    );
    assert!(plan.capabilities().iter().any(|c| c.effect
        == aixr_pipeline_runtime::typed_provider::Effect::CheckedArithmetic
        && c.selected == Provider::Cpu));
    let cpu_plan = cpu.compile(&graph, Policy::CpuOnly, &f).unwrap();
    let mut count = 0;
    for i in 0..32 {
        let feed = feed(i - 10, true);
        let mixed = session
            .execute(&plan, &feed, &tg::CancellationToken::new())
            .unwrap();
        let host = cpu
            .execute(&cpu_plan, &feed, &tg::CancellationToken::new())
            .unwrap();
        oracle(&feed, &mixed.outputs);
        assert_eq!(mixed.outputs, host.outputs);
        assert_eq!(mixed.trace.regions.len(), 3);
        assert!(
            mixed.trace.regions[0].native_dispatches >= 3
                && mixed.trace.regions[2].native_dispatches >= 2
        );
        assert!(mixed
            .trace
            .transfers
            .iter()
            .any(|t| t.source == Provider::Vulkan
                && t.destination == Provider::Cpu
                && t.actual_download_bytes >= 24));
        assert!(mixed
            .trace
            .transfers
            .iter()
            .any(|t| t.source == Provider::Cpu
                && t.destination == Provider::Vulkan
                && t.actual_upload_bytes >= 24));
        count += mixed
            .outputs
            .values()
            .map(|v| v.bytes.len() / 4)
            .sum::<usize>();
    }
    // A checked overflow is observed on the first native region, no CPU
    // retry, and no partial outputs. A subsequent valid run succeeds.
    let raw = vec![i32::MAX; 20]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let overflow = BTreeMap::from([(
        "x".into(),
        OwnedTensor::host(
            raw,
            Scalar::I32,
            LayoutSpec::affine(vec![2, 3], vec![-5, 1], 10),
            &LayoutLimits::default(),
        )
        .unwrap(),
    )]);
    let failed = session
        .execute(&plan, &overflow, &tg::CancellationToken::new())
        .unwrap_err();
    assert_eq!(failed.region, Some(0));
    assert!(failed.trace.regions.is_empty());
    let reason = failed.trace.failed_region.as_ref().unwrap();
    assert_eq!(reason.provider, Provider::Vulkan);
    assert!(reason.native_dispatches >= 1);
    assert!(reason.validation_download_bytes >= 4);
    oracle(
        &f,
        &session
            .execute(&plan, &f, &tg::CancellationToken::new())
            .unwrap()
            .outputs,
    );
    // Real native feed keeps noncontiguous backing; the compile key is not
    // interchangeable with a host feed, and no host transfer precedes the
    // first native dispatch except address metadata/validation.
    let native_feed = BTreeMap::from([(
        "x".into(),
        f["x"]
            .upload_backing(&gpu, &LayoutLimits::default())
            .unwrap(),
    )]);
    let native_plan = session
        .compile(&graph, Policy::VulkanWithExplicitCpu, &native_feed)
        .unwrap();
    assert!(!Arc::ptr_eq(&plan, &native_plan));
    let native_out = session
        .execute(&native_plan, &native_feed, &tg::CancellationToken::new())
        .unwrap();
    let pure = cpu
        .execute(&cpu_plan, &f, &tg::CancellationToken::new())
        .unwrap();
    assert_eq!(native_out.outputs, pure.outputs);
    assert!(native_out.trace.transfers.iter().any(|t| t.value == "x"
        && t.source == Provider::Vulkan
        && t.destination == Provider::Vulkan
        && t.actual_download_bytes == t.actual_validation_bytes));
    eprintln!("actual mixed native regions: {count} exact outputs across 32 runs, resident feed and rejected overflow");
}

#[test]
fn provider_cli_exact_backing_layout_and_nonclobber() {
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let path = std::env::temp_dir().join(format!("aixr-owned-provider-{}-cli", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let _cleanup = Cleanup(path.clone());
    let g = graph();
    let graph_file = path.join("graph.json");
    std::fs::write(&graph_file, serde_json::to_vec(&g).unwrap()).unwrap();
    let raw = tg::BinaryLiteral {
        shape: vec![20],
        dtype: tg::DType::I32,
        bytes: (0..20i32).flat_map(i32::to_le_bytes).collect(),
    };
    let input_file = path.join("input.bin");
    let output_file = path.join("output.bin");
    let layout_file = path.join("layouts.json");
    let input_bytes =
        tg::encode_binary(&BTreeMap::from([("x".into(), raw)]), &tg::Limits::default()).unwrap();
    std::fs::write(&input_file, &input_bytes).unwrap();
    let spec = LayoutSpec::affine(vec![2, 3], vec![5, 1], 2);
    std::fs::write(
        &layout_file,
        serde_json::to_vec(&BTreeMap::from([("x", spec)])).unwrap(),
    )
    .unwrap();
    let call = || {
        std::process::Command::new(env!("CARGO_BIN_EXE_aixr-provider"))
            .arg(&graph_file)
            .arg(&input_file)
            .arg(&output_file)
            .arg("--provider")
            .arg("cpu")
            .arg("--layouts")
            .arg(&layout_file)
            .output()
            .unwrap()
    };
    let result = call();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["regions"][0]["provider"], "cpu");
    let expected = std::fs::read(&output_file).unwrap();
    let outputs = tg::decode_binary(&expected, &tg::Limits::default()).unwrap();
    oracle(&feed(0, false), &outputs);
    assert!(!call().status.success());
    assert_eq!(std::fs::read(&output_file).unwrap(), expected);
    assert_eq!(std::fs::read(&input_file).unwrap(), input_bytes);
}

/// Independent ModelProto authoring for the same original graph. This is
/// not exporting the provider executable or loading ORT through Aixr.
#[cfg(feature = "vulkan")]
mod ort_reference {
    use super::*;
    fn var(mut n: u64, out: &mut Vec<u8>) {
        while n >= 128 {
            out.push(n as u8 | 128);
            n >>= 7;
        }
        out.push(n as u8);
    }
    #[derive(Default)]
    struct Proto(Vec<u8>);
    impl Proto {
        fn int(&mut self, f: u64, n: u64) {
            var(f * 8, &mut self.0);
            var(n, &mut self.0);
        }
        fn bytes(&mut self, f: u64, b: &[u8]) {
            var(f * 8 + 2, &mut self.0);
            var(b.len() as u64, &mut self.0);
            self.0.extend_from_slice(b);
        }
        fn text(&mut self, f: u64, v: &str) {
            self.bytes(f, v.as_bytes());
        }
        fn msg(&mut self, f: u64, build: impl FnOnce(&mut Self)) {
            let mut sub = Self::default();
            build(&mut sub);
            self.bytes(f, &sub.0);
        }
        fn value(&mut self, f: u64, id: &str, dtype: u64, shape: &[u64]) {
            self.msg(f, |v| {
                v.text(1, id);
                v.msg(2, |ty| {
                    ty.msg(1, |t| {
                        t.int(1, dtype);
                        t.msg(2, |s| {
                            for &d in shape {
                                s.msg(1, |axis| axis.int(1, d));
                            }
                        });
                    })
                });
            });
        }
        fn constant(&mut self, id: &str, dtype: u64, payload: &[u8]) {
            self.msg(5, |v| {
                v.int(2, dtype);
                v.text(8, id);
                v.bytes(9, payload);
            });
        }
        fn node(&mut self, op: &str, args: &[&str], result: &str, cast: Option<u64>) {
            self.msg(1, |n| {
                for a in args {
                    n.text(1, a);
                }
                n.text(2, result);
                n.text(4, op);
                if let Some(to) = cast {
                    n.msg(5, |a| {
                        a.text(1, "to");
                        a.int(3, to);
                        a.int(20, 2);
                    });
                }
            });
        }
    }
    fn onnx_model() -> Vec<u8> {
        let mut model = Proto::default();
        model.int(1, 7);
        model.msg(8, |opset| opset.int(2, 13));
        model.msg(7, |g| {
            g.text(2, "provider_reference");
            g.value(11, "x", 6, &[2, 3]);
            g.constant("bias", 6, &2i32.to_le_bytes());
            g.constant("scale", 11, &2f64.to_le_bytes());
            g.constant("one", 6, &1i32.to_le_bytes());
            g.node("Add", &["x", "bias"], "sum", None);
            g.node("Mul", &["sum", "bias"], "twice", None);
            g.node("Cast", &["twice"], "as_f", Some(11));
            g.node("Pow", &["as_f", "scale"], "scaled", None);
            g.node("Cast", &["scaled"], "back", Some(6));
            g.node("Add", &["back", "one"], "last", None);
            for name in ["last", "sum", "x"] {
                g.value(12, name, 6, &[2, 3]);
            }
            g.value(12, "bias", 6, &[]);
        });
        model.0
    }
    #[test]
    #[ignore = "requires actual pinned external ORT runtime and Vulkan"]
    fn actual_provider_ort_same_model() {
        let driver = std::env::var("AIXR_PROVIDER_ORT").expect("independent ORT C runner required");
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!("aixr-providers-ort-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let _cleanup = Cleanup(dir.clone());
        let model = dir.join("graph.onnx");
        std::fs::write(&model, onnx_model()).unwrap();
        let in_file = dir.join("input.bin");
        let out_file = dir.join("output.bin");
        let graph = graph();
        let gpu = gpu();
        let session = Session::with_vulkan(ProviderLimits::default(), gpu);
        let mut total = 0;
        for i in 0..12 {
            let f = feed(i - 6, i % 2 == 0);
            let p = session
                .compile(&graph, Policy::VulkanWithExplicitCpu, &f)
                .unwrap();
            let native = session
                .execute(&p, &f, &tg::CancellationToken::new())
                .unwrap();
            oracle(&f, &native.outputs);
            let input = BTreeMap::from([(
                "x".into(),
                f["x"].host_literal(&LayoutLimits::default()).unwrap(),
            )]);
            std::fs::write(
                &in_file,
                tg::encode_binary(&input, &tg::Limits::default()).unwrap(),
            )
            .unwrap();
            let reference = std::process::Command::new(&driver)
                .arg(&model)
                .arg(&in_file)
                .arg(&out_file)
                .output()
                .unwrap();
            assert!(
                reference.status.success(),
                "{}",
                String::from_utf8_lossy(&reference.stderr)
            );
            let result =
                tg::decode_binary(&std::fs::read(&out_file).unwrap(), &tg::Limits::default())
                    .unwrap();
            assert_eq!(native.outputs, result);
            total += result.values().map(|v| v.bytes.len() / 4).sum::<usize>();
        }
        eprintln!("actual separate ORT same fixture: 12 mixed provider runs, {total} exact scalar outputs");
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan adapter"]
fn six_dtype_region_specialization_exact_storage_and_same_native_boundary_lease() {
    let gpu = gpu();
    assert!(gpu.info().shader_int64);
    let limits = ProviderLimits {
        max_nodes_per_region: 1,
        ..Default::default()
    };
    let session = Session::with_vulkan(limits.clone(), gpu.clone());
    let cpu = Session::cpu(limits.clone());
    let mut checked = 0;
    for dtype in [
        Scalar::F32,
        Scalar::F64,
        Scalar::I32,
        Scalar::I64,
        Scalar::U8,
        Scalar::Bool,
    ] {
        let data = match dtype {
            Scalar::F32 => [
                0x80000000u32,
                0,
                0x7f800001,
                0xffc12345,
                0x7f800000,
                0xff800000,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
            Scalar::F64 => [
                0x8000000000000000u64,
                0,
                0x7ff0000000000001,
                0xfff8000012345678,
                0x7ff0000000000000,
                0xfff0000000000000,
            ]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect(),
            _ => payload(dtype, 6),
        };
        let x = OwnedTensor::host(
            data,
            dtype,
            LayoutSpec::contiguous(&[2, 3], &limits.layout).unwrap(),
            &limits.layout,
        )
        .unwrap();
        let feeds = BTreeMap::from([("input".into(), x)]);
        let graph = tg::Graph {
            version: 1,
            inputs: vec![tg::Input {
                id: "input".into(),
                shape: vec![2, 3],
                dtype: dtype.graph_dtype().unwrap(),
                constant: None,
            }],
            nodes: vec![
                node("permute", &["input"], tg::Op::Permute { axes: vec![1, 0] }),
                node(
                    "reshape",
                    &["permute"],
                    tg::Op::Reshape { shape: vec![1, 6] },
                ),
                node(
                    "broadcast",
                    &["reshape"],
                    tg::Op::Broadcast { shape: vec![4, 6] },
                ),
            ],
            outputs: vec!["broadcast".into()],
        };
        let original = feeds["input"].host_bytes().unwrap();
        let width = dtype.bytes();
        let row = [0usize, 3, 1, 4, 2, 5]
            .into_iter()
            .flat_map(|i| original[i * width..(i + 1) * width].iter().copied())
            .collect::<Vec<_>>();
        let wanted = row.repeat(4);
        let plan = session
            .compile(&graph, Policy::StrictVulkan, &feeds)
            .unwrap();
        let c = cpu.compile(&graph, Policy::CpuOnly, &feeds).unwrap();
        let native = session
            .execute(&plan, &feeds, &tg::CancellationToken::new())
            .unwrap();
        let host = cpu
            .execute(&c, &feeds, &tg::CancellationToken::new())
            .unwrap();
        assert_eq!(native.outputs, host.outputs);
        assert_eq!(native.outputs["broadcast"].bytes, wanted);
        checked += 24;
        assert_eq!(native.trace.regions.len(), 3);
        assert_eq!(
            native.trace.regions[1].native_dispatches, 0,
            "reshape is metadata-only"
        );
        assert_eq!(
            native.trace.transfers.len(),
            2,
            "same-provider boundary must not transfer/rematerialize"
        );
        assert_eq!(native.trace.transfers[0].value, "input");
        assert_eq!(native.trace.transfers[1].value, "broadcast");
    }
    eprintln!("six actual typed native regions: {checked} exact payloads, preserved IEEE bits, no same-provider transfer");
}
