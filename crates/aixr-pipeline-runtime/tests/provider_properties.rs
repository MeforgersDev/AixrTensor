use aixr_native_provider::{PropertyValue as V, Registry};
use aixr_pipeline_runtime::external_provider;
use aixr_typed_graph::{self as tg, BinaryLiteral, BinaryTensorSet, DType, Graph, Input, Node, Op};
use std::{path::PathBuf, process::Command, sync::atomic::AtomicBool};

#[test]
#[ignore = "actual native shared-library compiler"]
fn actual_external_plan_invalidated_by_native_property_generation() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../aixr-native-provider");
    let file = std::env::temp_dir().join(format!(
        "aixr-property-graph-{}{}",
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
    cmd.args([
        "-shared",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        "-DPROPERTY_EXTENSION",
    ]);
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
    let n = 12usize;
    let graph = Graph {
        version: 1,
        inputs: ["a", "b"]
            .into_iter()
            .map(|id| Input {
                id: id.into(),
                shape: vec![n],
                dtype: DType::F32,
                constant: None,
            })
            .collect(),
        nodes: vec![
            Node {
                id: "x".into(),
                inputs: vec!["a".into(), "b".into()],
                op: Op::FloatBinary {
                    op: tg::Binary::Add,
                },
            },
            Node {
                id: "y".into(),
                inputs: vec!["x".into()],
                op: Op::FloatUnary {
                    op: tg::FloatUnary::Relu,
                },
            },
        ],
        outputs: vec!["y".into()],
    };
    let a = (0..n).map(|i| i as f32 - 8.).collect::<Vec<_>>();
    let b = (0..n).map(|i| i as f32 * 0.5 - 2.).collect::<Vec<_>>();
    let feeds = BinaryTensorSet::from([
        (
            "a".into(),
            BinaryLiteral {
                shape: vec![n],
                dtype: DType::F32,
                bytes: a.iter().flat_map(|x| x.to_le_bytes()).collect(),
            },
        ),
        (
            "b".into(),
            BinaryLiteral {
                shape: vec![n],
                dtype: DType::F32,
                bytes: b.iter().flat_map(|x| x.to_le_bytes()).collect(),
            },
        ),
    ]);
    let exact = a
        .iter()
        .zip(&b)
        .flat_map(|(x, y)| (x + y).max(0.).to_le_bytes())
        .collect::<Vec<_>>();
    let limits = tg::Limits::default();
    let cancel = AtomicBool::new(false);
    let mut p = external_provider::compile(provider.clone(), &graph, &limits).unwrap();
    let mut checks = 0;
    for _ in 0..8 {
        assert_eq!(p.execute(&feeds, &cancel).unwrap()["y"].bytes, exact);
        checks += n;
        let revision = provider.property_generation();
        assert!(provider
            .update_properties(revision, &[(1, V::Count(2))])
            .is_err());
        assert_eq!(provider.property_generation(), revision);
        assert_eq!(p.execute(&feeds, &cancel).unwrap()["y"].bytes, exact);
        checks += n;
        provider
            .update_properties(revision, &[(1, V::Count(8)), (2, V::Flag(false))])
            .unwrap();
        assert!(p.execute(&feeds, &cancel).is_err());
        assert!(external_provider::compile(provider.clone(), &graph, &limits).is_err());
        provider
            .update_properties(revision + 1, &[(1, V::Count(64)), (2, V::Flag(true))])
            .unwrap();
        p = external_provider::compile(provider.clone(), &graph, &limits).unwrap();
    }
    registry.release(&provider).unwrap();
    drop(p);
    drop(provider);
    std::fs::remove_file(file).unwrap();
    eprintln!("8 actual native configuration cycles, {checks} exact graph outputs, stale plans and bad cap rejected");
}
