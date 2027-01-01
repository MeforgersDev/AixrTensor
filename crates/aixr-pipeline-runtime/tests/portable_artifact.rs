use aixr_pipeline_runtime::{
    owned_layout::{LayoutSpec, OwnedTensor, Scalar},
    typed_provider::{ArtifactLimits, Feeds, Policy, ProviderLimits, Session},
};
use aixr_typed_graph as tg;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::PathBuf, process::Command};
fn graph() -> tg::Graph {
    use tg::{DType, Op};
    tg::Graph {
        version: 1,
        inputs: vec![
            tg::Input {
                id: "x".into(),
                shape: vec![3, 4],
                dtype: DType::I32,
                constant: None,
            },
            tg::Input {
                id: "bias".into(),
                shape: vec![4],
                dtype: DType::I32,
                constant: Some(tg::Data::I32(vec![1, -4, 2, 7])),
            },
        ],
        nodes: vec![
            tg::Node {
                id: "add".into(),
                inputs: vec!["x".into(), "bias".into()],
                op: Op::IntegerBinary {
                    op: tg::IntegerBinary::Add,
                    overflow: tg::Overflow::Checked,
                },
            },
            tg::Node {
                id: "r".into(),
                inputs: vec!["add".into()],
                op: Op::IntegerReduce {
                    op: tg::IntegerReduce::Sum,
                    axis: Some(1),
                    overflow: tg::Overflow::Checked,
                },
            },
        ],
        outputs: vec!["add".into(), "r".into()],
    }
}
fn lit(shape: Vec<usize>, v: &[i32]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape,
        dtype: tg::DType::I32,
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn raw(n: i32) -> tg::BinaryTensorSet {
    BTreeMap::from([(
        "x".into(),
        lit(vec![3, 4], &(0..12).map(|i| n + i * 5).collect::<Vec<_>>()),
    )])
}
fn feed(raw: &tg::BinaryTensorSet, l: &ProviderLimits) -> Feeds {
    raw.iter()
        .map(|(k, v)| {
            (
                k.clone(),
                OwnedTensor::host_binary(v.clone(), &l.layout).unwrap(),
            )
        })
        .collect()
}
fn expected(n: i32) -> tg::BinaryTensorSet {
    let bias = [1, -4, 2, 7];
    let mut y = vec![];
    let mut sums = vec![];
    for row in 0..3 {
        let mut sum = 0;
        for (col, b) in bias.iter().enumerate() {
            let v = n + (row * 4 + col) as i32 * 5 + b;
            y.push(v);
            sum += v;
        }
        sums.push(sum);
    }
    BTreeMap::from([
        ("add".into(), lit(vec![3, 4], &y)),
        ("r".into(), lit(vec![3], &sums)),
    ])
}
fn forge(bytes: &[u8], mutate: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let mut value: serde_json::Value = serde_json::from_slice(&bytes[52..]).unwrap();
    mutate(&mut value);
    // JSON Value sorts map keys, so preserve canonical top-level envelope
    // field order to exercise semantic checks rather than simple framing.
    let fields = [
        "dialect",
        "graph",
        "graph_sha256",
        "constants",
        "policy",
        "requirements",
    ];
    let payload = format!(
        "{{{}}}",
        fields
            .iter()
            .map(|key| {
                let v = if *key == "graph" {
                    let typed: tg::Graph = serde_json::from_value(value[*key].clone()).unwrap();
                    serde_json::to_string(&typed).unwrap()
                } else {
                    serde_json::to_string(&value[*key]).unwrap()
                };
                format!("{}:{}", serde_json::to_string(key).unwrap(), v)
            })
            .collect::<Vec<_>>()
            .join(",")
    )
    .into_bytes();
    let mut out = bytes[..12].to_vec();
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&Sha256::digest(&payload));
    out.extend_from_slice(&payload);
    out
}
#[test]
fn artifact_cpu_relocation_integrity_and_admission() {
    let l = ProviderLimits::default();
    let a = ArtifactLimits::default();
    let source = graph();
    let first = Session::cpu(l.clone());
    let p = first
        .compile(&source, Policy::CpuOnly, &feed(&raw(0), &l))
        .unwrap();
    let blob = p.export_artifact(&a).unwrap();
    assert_eq!(blob, p.export_artifact(&a).unwrap());
    drop(p);
    drop(first);
    let second = Session::cpu(l.clone());
    for n in -18..19 {
        let f = feed(&raw(n), &l);
        let p = second
            .load_artifact(&blob, Policy::CpuOnly, &f, &a)
            .unwrap();
        let result = second
            .execute(&p, &f, &tg::CancellationToken::new())
            .unwrap();
        assert_eq!(result.outputs, expected(n));
    }
    assert_eq!(second.cache_stats().unwrap().entries, 0);
    let f = feed(&raw(0), &l);
    let mut rejects = 0;
    for at in (0..blob.len()).step_by(1.max(blob.len() / 768)) {
        let mut broken = blob.clone();
        broken[at] ^= 0x80;
        assert!(second
            .load_artifact(&broken, Policy::CpuOnly, &f, &a)
            .is_err());
        rejects += 1;
    }
    for end in [0, 11, 19, 51, 52, blob.len() - 1] {
        assert!(second
            .load_artifact(&blob[..end], Policy::CpuOnly, &f, &a)
            .is_err());
        rejects += 1;
    }
    let mut extra = blob.clone();
    extra.push(0);
    assert!(second
        .load_artifact(&extra, Policy::CpuOnly, &f, &a)
        .is_err());
    rejects += 1;
    assert!(second
        .load_artifact(&blob, Policy::StrictVulkan, &f, &a)
        .is_err());
    rejects += 1;
    assert!(second
        .load_artifact(
            &blob,
            Policy::CpuOnly,
            &f,
            &ArtifactLimits {
                max_bytes: blob.len() - 1
            }
        )
        .is_err());
    rejects += 1;
    let noncanonical = OwnedTensor::host(
        raw(0)["x"].bytes.clone(),
        Scalar::I32,
        LayoutSpec::affine(vec![3, 4], vec![4, -1], 3),
        &l.layout,
    )
    .unwrap();
    let f2 = BTreeMap::from([("x".into(), noncanonical)]);
    assert!(second
        .load_artifact(&blob, Policy::CpuOnly, &f2, &a)
        .is_err());
    rejects += 1;
    for (index, mutate) in [
        (|v: &mut serde_json::Value| v["graph_sha256"] = "0000".into())
            as fn(&mut serde_json::Value),
        |v| v["constants"]["bias"] = "bad".into(),
        |v| v["requirements"]["capabilities"][0]["effect"] = "pure_arithmetic".into(),
        |v| v["requirements"]["regions"][0]["nodes"] = serde_json::json!(["r", "add"]),
        |v| v["requirements"]["inputs"]["x"]["storage_elements"] = 100.into(),
        |v| v["graph"]["inputs"][1]["constant"]["values"][0] = 123.into(),
    ]
    .into_iter()
    .enumerate()
    {
        let forged = forge(&blob, mutate);
        let error = second
            .load_artifact(&forged, Policy::CpuOnly, &f, &a)
            .unwrap_err()
            .to_string();
        if [0, 1, 5].contains(&index) {
            assert!(
                error.contains("graph or constant digest mismatch"),
                "{error}"
            );
        } else {
            assert!(
                error.contains("provider/layout/effect contract mismatch"),
                "{error}"
            );
        }
        rejects += 1;
    }
    assert_eq!(second.cache_stats().unwrap().entries, 0);
    let p = second
        .load_artifact(&blob, Policy::CpuOnly, &f, &a)
        .unwrap();
    assert!(p
        .export_artifact(&ArtifactLimits { max_bytes: 53 })
        .is_err());
    assert_eq!(p.export_artifact(&a).unwrap(), blob);
    println!("portable CPU artifact {} bytes, 555 exact scalars, {rejects} corrupt/forged/policy/layout rejects",blob.len());
}
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn artifact_actual_fresh_process_cli_relocation() {
    let root = Temp(std::env::temp_dir().join(format!(
            "aixr-artifact-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
    fs::create_dir(&root.0).unwrap();
    let source = root.0.join("graph.json");
    let f = root.0.join("input.axtbin");
    let out = root.0.join("out.axtbin");
    let artifact = root.0.join("plan.axrplan");
    let l = tg::Limits::default();
    fs::write(&source, serde_json::to_vec(&graph()).unwrap()).unwrap();
    fs::write(&f, tg::encode_binary(&raw(9), &l).unwrap()).unwrap();
    let cli = env!("CARGO_BIN_EXE_aixr-provider");
    let p = Command::new(cli)
        .args([&source, &f, &out])
        .arg("--save-plan")
        .arg(&artifact)
        .output()
        .unwrap();
    assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
    assert_eq!(
        tg::decode_binary(&fs::read(&out).unwrap(), &l).unwrap(),
        expected(9)
    );
    fs::remove_file(&source).unwrap();
    for i in 0..12 {
        let dst = root.0.join(format!("loaded-{i}.axtbin"));
        fs::write(&f, tg::encode_binary(&raw(i - 6), &l).unwrap()).unwrap();
        let p = Command::new(cli)
            .args([&artifact, &f, &dst])
            .arg("--load-plan")
            .output()
            .unwrap();
        assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
        assert_eq!(
            tg::decode_binary(&fs::read(&dst).unwrap(), &l).unwrap(),
            expected(i - 6)
        );
    }
    println!(
        "13 separate native CLI processes, 195 exact independent scalars, no graph file after save"
    );
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan driver"]
fn portable_artifact_actual_distinct_vulkan_contexts() {
    let l = ProviderLimits::default();
    let a = ArtifactLimits::default();
    let open =
        || aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    let first = open();
    let second = open();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(first.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
        assert_eq!(second.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let f = feed(&raw(-2), &l);
    let session = Session::with_vulkan(l.clone(), first.clone());
    let p = session.compile(&graph(), Policy::StrictVulkan, &f).unwrap();
    let out = session
        .execute(&p, &f, &tg::CancellationToken::new())
        .unwrap();
    assert_eq!(out.outputs, expected(-2));
    let blob = p.export_artifact(&a).unwrap();
    drop(p);
    drop(session);
    drop(first);
    let session = Session::with_vulkan(l.clone(), second.clone());
    let mut n = 0;
    for i in -7..8 {
        let f = feed(&raw(i), &l);
        let p = session
            .load_artifact(&blob, Policy::StrictVulkan, &f, &a)
            .unwrap();
        let result = session
            .execute(&p, &f, &tg::CancellationToken::new())
            .unwrap();
        assert_eq!(result.outputs, expected(i));
        n += 15;
    }
    assert!(second.stats().dispatches > 0);
    println!(
        "actual {:?} second native session: {} exact scalars {} dispatches",
        second.info().kind,
        n,
        second.stats().dispatches
    );
}
