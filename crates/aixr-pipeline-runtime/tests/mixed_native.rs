use aixr_native_provider::Registry;
use aixr_pipeline_runtime::{
    mixed_native::{MixedSession, ProviderKind},
    typed_provider::ProviderLimits,
};
use aixr_typed_graph as tg;
use std::{collections::BTreeMap, path::PathBuf, process::Command, sync::atomic::AtomicBool};
struct LibraryFile(PathBuf);
impl Drop for LibraryFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn plugin() -> LibraryFile {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../aixr-native-provider");
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let lib = LibraryFile(std::env::temp_dir().join(format!(
        "aixr-mixed-provider-{}-{seq}{}",
        std::process::id(),
        std::env::consts::DLL_SUFFIX
    )));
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
        .arg(&lib.0)
        .status()
        .unwrap()
        .success());
    lib
}
fn graph() -> (tg::Graph, tg::BinaryTensorSet, Vec<f32>) {
    let a = [-4f32, -3., 2., 1., -1., 4.];
    let b = [2f32, 1., -3., -1., 2., 3.];
    let expected = a
        .iter()
        .zip(b)
        .map(|(a, b)| {
            let v = -((a + b) * b);
            v * v + b
        })
        .collect::<Vec<_>>();
    let feeds = BTreeMap::from([
        (
            "x".into(),
            tg::BinaryLiteral {
                shape: vec![2, 3],
                dtype: tg::DType::F32,
                bytes: a.into_iter().flat_map(f32::to_le_bytes).collect(),
            },
        ),
        (
            "y".into(),
            tg::BinaryLiteral {
                shape: vec![2, 3],
                dtype: tg::DType::F32,
                bytes: b.into_iter().flat_map(f32::to_le_bytes).collect(),
            },
        ),
    ]);
    let inputs = ["x", "y"]
        .into_iter()
        .map(|id| tg::Input {
            id: id.into(),
            shape: vec![2, 3],
            dtype: tg::DType::F32,
            constant: None,
        })
        .collect();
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
                "neg",
                &["prod"],
                tg::Op::FloatUnary {
                    op: tg::FloatUnary::Neg,
                },
            ),
            node("pow", &["neg"], tg::Op::FloatPowI { exponent: 2 }),
            node(
                "result",
                &["pow", "y"],
                tg::Op::FloatBinary {
                    op: tg::Binary::Add,
                },
            ),
        ],
        outputs: vec!["result".into()],
    };
    (g, feeds, expected)
}
#[test]
#[ignore = "actual external C shared library compiler"]
fn actual_mixed_external_cpu_regions() {
    let lib = plugin();
    let mut registry = Registry::new();
    let external = unsafe { registry.register_trusted(&lib.0) }.unwrap();
    let (g, feeds, expected) = graph();
    let s = MixedSession::cpu(external.clone(), ProviderLimits::default());
    let cancel = AtomicBool::new(false);
    assert!(s.compile(&g, &[ProviderKind::External]).is_err());
    let p = s
        .compile(&g, &[ProviderKind::External, ProviderKind::Cpu])
        .unwrap();
    let regions: Vec<_> = p.regions().map(|r| r.provider).collect();
    assert_eq!(
        regions,
        vec![
            ProviderKind::External,
            ProviderKind::Cpu,
            ProviderKind::External
        ]
    );
    let r = s.execute(&p, &feeds, &cancel).unwrap();
    assert_eq!(
        r.outputs["result"].bytes,
        expected
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        r.trace
            .boundaries
            .iter()
            .map(|b| b.host_payload_bytes)
            .sum::<usize>(),
        48
    );
    assert!(r
        .trace
        .regions
        .iter()
        .all(|r| r.counters.native_dispatches == 0));
    let foreign = MixedSession::cpu(external.clone(), ProviderLimits::default());
    assert!(foreign.execute(&p, &feeds, &cancel).is_err());
    registry.release(&external).unwrap();
    assert!(s.execute(&p, &feeds, &cancel).is_err());
    println!("mixed native external/CPU: 3 actual regions, 2 boundaries/48B, 6 exact independent outputs");
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "actual native C compiler/shared library and Vulkan ICD"]
fn actual_mixed_external_vulkan_cpu_regions() {
    use aixr_vulkan::{AdapterKind, AdapterPolicy, VulkanBackend};
    let lib = plugin();
    let mut registry = Registry::new();
    let external = unsafe { registry.register_trusted(&lib.0) }.unwrap();
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let (g, feeds, expected) = graph();
    let s = MixedSession::with_vulkan(external.clone(), ProviderLimits::default(), gpu.clone());
    let before = gpu.stats();
    assert!(s
        .compile(&g, &[ProviderKind::External, ProviderKind::Vulkan])
        .is_err());
    assert_eq!(before, gpu.stats());
    let p = s
        .compile(
            &g,
            &[
                ProviderKind::External,
                ProviderKind::Vulkan,
                ProviderKind::Cpu,
            ],
        )
        .unwrap();
    assert_eq!(
        p.regions().map(|r| r.provider).collect::<Vec<_>>(),
        vec![
            ProviderKind::External,
            ProviderKind::Vulkan,
            ProviderKind::Cpu,
            ProviderKind::External
        ]
    );
    let cancel = AtomicBool::new(false);
    let r = s.execute(&p, &feeds, &cancel).unwrap();
    assert_eq!(
        r.outputs["result"].bytes,
        expected
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    );
    let after = gpu.stats();
    assert_eq!(r.trace.boundaries.len(), 3);
    assert_eq!(
        r.trace
            .boundaries
            .iter()
            .map(|b| b.host_payload_bytes)
            .sum::<usize>(),
        72
    );
    let native = &r.trace.regions[1].counters;
    assert_eq!(
        native.native_upload_bytes,
        after.tensor_upload_bytes - before.tensor_upload_bytes
    );
    assert_eq!(
        native.native_download_bytes,
        after.download_bytes - before.download_bytes
    );
    assert_eq!(
        native.native_dispatches,
        after.dispatches - before.dispatches
    );
    assert_eq!(native.native_dispatches, 1);
    assert_eq!(native.native_upload_bytes, 24);
    assert_eq!(native.native_download_bytes, 24);
    assert_eq!(native.native_validation_bytes, 0);
    let graph_path = lib.0.with_extension("graph.json");
    let input_path = lib.0.with_extension("input.axtbin");
    let output_path = lib.0.with_extension("output.axtbin");
    std::fs::write(&graph_path, serde_json::to_vec(&g).unwrap()).unwrap();
    std::fs::write(
        &input_path,
        tg::encode_binary(&feeds, &tg::Limits::default()).unwrap(),
    )
    .unwrap();
    let uuid = gpu
        .info()
        .uuid
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let cli = Command::new(env!("CARGO_BIN_EXE_aixr-mixed-provider"))
        .arg("--trusted-library")
        .arg(&lib.0)
        .args([
            "--order",
            "external,vulkan,cpu",
            "--device-uuid",
            &uuid,
            "--allow-software-vulkan",
        ])
        .arg(&graph_path)
        .arg(&input_path)
        .arg(&output_path)
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let trace: serde_json::Value = serde_json::from_slice(&cli.stdout).unwrap();
    assert_eq!(trace["regions"].as_array().unwrap().len(), 4);
    assert_eq!(trace["boundaries"].as_array().unwrap().len(), 3);
    assert_eq!(trace["regions"][1]["counters"]["native_dispatches"], 1);
    assert_eq!(
        tg::decode_binary(
            &std::fs::read(&output_path).unwrap(),
            &tg::Limits::default()
        )
        .unwrap(),
        r.outputs
    );
    for file in [graph_path, input_path, output_path] {
        std::fs::remove_file(file).unwrap();
    }

    let bad_feeds = BTreeMap::new();
    let stable = gpu.stats();
    assert!(s.execute(&p, &bad_feeds, &cancel).is_err());
    assert_eq!(stable, gpu.stats());
    cancel.store(true, std::sync::atomic::Ordering::Release);
    assert!(s.execute(&p, &feeds, &cancel).is_err());
    cancel.store(false, std::sync::atomic::Ordering::Release);
    assert_eq!(stable, gpu.stats());
    registry.release(&external).unwrap();
    assert!(s.execute(&p, &feeds, &cancel).is_err());
    assert_eq!(stable, gpu.stats());
    println!("mixed native external/Vulkan/CPU/external: 4 actual regions, 3 boundaries/72B, native upload/download 24/24B, one dispatch, 6 exact independent outputs");
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "actual C/native software and Vulkan ICD"]
fn actual_mixed_fanout_boundary_liveness_and_plugin_failure_no_retry() {
    use aixr_vulkan::{AdapterKind, AdapterPolicy, VulkanBackend};
    let lib = plugin();
    let mut registry = Registry::new();
    let external = unsafe { registry.register_trusted(&lib.0) }.unwrap();
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let caps = ProviderLimits {
        max_cache_entries: 128,
        max_cache_bytes: 256 * 1024 * 1024,
        ..Default::default()
    };
    let s = MixedSession::with_vulkan(external.clone(), caps, gpu.clone());
    let priority = [
        ProviderKind::External,
        ProviderKind::Vulkan,
        ProviderKind::Cpu,
    ];
    let mut scalars = 0;
    let mut all_boundary = 0;
    let mut native_bytes = 0;
    for seed in 0..16 {
        let m = 1 + seed % 4;
        let n = 2 + seed % 7;
        let count = m * n;
        let a: Vec<f32> = (0..count)
            .map(|i| ((i * 7 + seed) % 13) as f32 - 6.)
            .collect();
        let b: Vec<f32> = (0..count)
            .map(|i| ((i * 3 + seed) % 9) as f32 - 4.)
            .collect();
        let feeds = BTreeMap::from([
            (
                "x".into(),
                tg::BinaryLiteral {
                    shape: vec![m, n],
                    dtype: tg::DType::F32,
                    bytes: a.iter().flat_map(|x| x.to_le_bytes()).collect(),
                },
            ),
            (
                "y".into(),
                tg::BinaryLiteral {
                    shape: vec![m, n],
                    dtype: tg::DType::F32,
                    bytes: b.iter().flat_map(|x| x.to_le_bytes()).collect(),
                },
            ),
        ]);
        let inputs = ["x", "y"]
            .into_iter()
            .map(|id| tg::Input {
                id: id.into(),
                shape: vec![m, n],
                dtype: tg::DType::F32,
                constant: None,
            })
            .collect();
        let node = |id: &str, ins: &[&str], op| tg::Node {
            id: id.into(),
            inputs: ins.iter().map(|x| (*x).into()).collect(),
            op,
        };
        // Both initial external values and one GPU result cross distinct
        // regions. The second GPU result is simultaneously a graph output.
        let g = tg::Graph {
            version: 1,
            inputs,
            nodes: vec![
                node(
                    "a_sum",
                    &["x", "y"],
                    tg::Op::FloatBinary {
                        op: tg::Binary::Add,
                    },
                ),
                node(
                    "b_prod",
                    &["a_sum", "y"],
                    tg::Op::FloatBinary {
                        op: tg::Binary::Mul,
                    },
                ),
                node(
                    "c_negprod",
                    &["b_prod"],
                    tg::Op::FloatUnary {
                        op: tg::FloatUnary::Neg,
                    },
                ),
                node(
                    "d_negsum",
                    &["a_sum"],
                    tg::Op::FloatUnary {
                        op: tg::FloatUnary::Neg,
                    },
                ),
                node(
                    "e_powprod",
                    &["c_negprod"],
                    tg::Op::FloatPowI { exponent: 2 },
                ),
                node("f_powsum", &["d_negsum"], tg::Op::FloatPowI { exponent: 2 }),
                node(
                    "g_result",
                    &["e_powprod", "f_powsum"],
                    tg::Op::FloatBinary {
                        op: tg::Binary::Add,
                    },
                ),
                node(
                    "h_result",
                    &["g_result", "a_sum"],
                    tg::Op::FloatBinary {
                        op: tg::Binary::Add,
                    },
                ),
            ],
            outputs: vec!["h_result".into(), "d_negsum".into()],
        };
        let p = s.compile(&g, &priority).unwrap();
        let r = s.execute(&p, &feeds, &AtomicBool::new(false)).unwrap();
        assert_eq!(r.trace.external_identity, "test.external.cpu");
        assert_eq!(r.trace.external_generation, external.generation());
        assert!(r.trace.vulkan_identity.is_some());
        let expected: Vec<f32> = a
            .iter()
            .zip(&b)
            .map(|(a, b)| {
                let sum = a + b;
                let prod = sum * b;
                prod * prod + sum * sum + sum
            })
            .collect();
        let neg: Vec<f32> = a.iter().zip(&b).map(|(a, b)| -(a + b)).collect();
        assert_eq!(
            r.outputs["h_result"].bytes,
            expected
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            r.outputs["d_negsum"].bytes,
            neg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()
        );
        scalars += 2 * count;
        all_boundary += r
            .trace
            .boundaries
            .iter()
            .map(|b| b.host_payload_bytes)
            .sum::<usize>();
        native_bytes += r
            .trace
            .regions
            .iter()
            .map(|r| r.counters.native_upload_bytes + r.counters.native_download_bytes)
            .sum::<u64>();
    }
    let g = tg::Graph {
        version: 1,
        inputs: ["x", "y"]
            .into_iter()
            .map(|id| tg::Input {
                id: id.into(),
                shape: vec![1],
                dtype: tg::DType::I32,
                constant: None,
            })
            .collect(),
        nodes: vec![tg::Node {
            id: "sum".into(),
            inputs: vec!["x".into(), "y".into()],
            op: tg::Op::IntegerBinary {
                op: tg::IntegerBinary::Add,
                overflow: tg::Overflow::Checked,
            },
        }],
        outputs: vec!["sum".into()],
    };
    let p = s.compile(&g, &priority).unwrap();
    assert_eq!(p.regions().next().unwrap().provider, ProviderKind::External);
    let feeds = BTreeMap::from([
        (
            "x".into(),
            tg::BinaryLiteral {
                shape: vec![1],
                dtype: tg::DType::I32,
                bytes: i32::MAX.to_le_bytes().to_vec(),
            },
        ),
        (
            "y".into(),
            tg::BinaryLiteral {
                shape: vec![1],
                dtype: tg::DType::I32,
                bytes: 1i32.to_le_bytes().to_vec(),
            },
        ),
    ]);
    let before = gpu.stats();
    let err = s
        .execute(&p, &feeds, &AtomicBool::new(false))
        .err()
        .expect("external checked failure");
    assert!(err.to_string().contains("Plugin(3)"));
    assert_eq!(before, gpu.stats());
    registry.release(&external).unwrap();
    println!("mixed native fanout: 16 actual workloads, {scalars} exact scalar outputs, {all_boundary} host cross-provider bytes, {native_bytes} native upload/download bytes; plugin failure no retry");
}
