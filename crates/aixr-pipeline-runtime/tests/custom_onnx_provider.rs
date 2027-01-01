use aixr_onnx::{CustomKey, CustomRegistry};
use aixr_typed_graph as tg;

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
fn value(f: u32, n: &str, size: u64) -> Vec<u8> {
    msg(
        f,
        vec![
            s(1, n),
            msg(
                2,
                vec![msg(
                    1,
                    vec![int(1, 1), msg(2, vec![msg(1, vec![int(1, size)])])],
                )],
            ),
        ],
    )
}
fn model(version: u64, size: u64, attrs: bool, local_func: bool) -> Vec<u8> {
    let mut node = vec![
        s(1, "X"),
        s(2, "Y"),
        s(4, "SquarePlusInput"),
        s(7, "trusted.customer"),
    ];
    if attrs {
        node.push(msg(5, vec![s(1, "unexpected"), int(20, 2), int(3, 1)]));
    }
    let mut bytes = [
        int(1, 9),
        msg(8, vec![int(2, 13)]),
        msg(8, vec![s(1, "trusted.customer"), int(2, version)]),
        msg(
            7,
            vec![value(11, "X", size), value(12, "Y", size), msg(1, node)],
        ),
    ]
    .concat();
    if local_func {
        bytes.extend(msg(
            25,
            vec![s(1, "SquarePlusInput"), s(10, "trusted.customer")],
        ));
    }
    bytes
}
fn key() -> CustomKey {
    CustomKey {
        domain: "trusted.customer".into(),
        operator: "SquarePlusInput".into(),
        overload: "".into(),
        version: 1,
    }
}
fn graph(op: tg::Binary, n: usize) -> tg::Graph {
    tg::Graph {
        version: 1,
        inputs: vec![tg::Input {
            id: "x".into(),
            shape: vec![n],
            dtype: tg::DType::F32,
            constant: None,
        }],
        nodes: vec![
            tg::Node {
                id: "square".into(),
                inputs: vec!["x".into(), "x".into()],
                op: tg::Op::FloatBinary {
                    op: tg::Binary::Mul,
                },
            },
            tg::Node {
                id: "answer".into(),
                inputs: vec!["square".into(), "x".into()],
                op: tg::Op::FloatBinary { op },
            },
        ],
        outputs: vec!["answer".into()],
    }
}
#[test]
#[ignore = "actual native C library and optional official ORT C runner"]
fn native_external_onnx_registered_custom_operation() {
    use aixr_native_provider::Registry;
    use aixr_pipeline_runtime::external_provider::compile_custom_onnx;
    use std::{path::PathBuf, process::Command, sync::atomic::AtomicBool};
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../aixr-native-provider");
    let temp = std::env::temp_dir().join(format!("aixr-custom-onnx-{}", std::process::id()));
    std::fs::create_dir(&temp).unwrap();
    let lib = temp.join(format!("provider{}", std::env::consts::DLL_SUFFIX));
    let mut cc = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    cc.args([
        "-shared",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        "-ffp-contract=off",
        "-DPROPERTY_EXTENSION",
    ]);
    if !cfg!(windows) {
        cc.arg("-fPIC");
    }
    assert!(cc
        .arg("-I")
        .arg(path.join("include"))
        .arg(path.join("tests/provider.c"))
        .arg("-o")
        .arg(&lib)
        .status()
        .unwrap()
        .success());
    let mut providers = Registry::new();
    let lease = unsafe { providers.register_trusted(&lib) }.unwrap();
    let mut reg = CustomRegistry::new(Default::default(), 4).unwrap();
    let mut total = 0;
    let mut reference = 0;
    for n in [1, 3, 7, 31, 67, 128, 257] {
        let h = reg.register(key(), graph(tg::Binary::Add, n)).unwrap();
        let bytes = model(1, n as u64, false, false);
        let values = (0..n)
            .map(|j| ((j % 31) as f32 - 15.) * 0.25)
            .collect::<Vec<_>>();
        let input = tg::TensorSet::from([(
            "X".into(),
            tg::Literal {
                shape: vec![n],
                data: tg::Data::F32(
                    values
                        .iter()
                        .map(|x| tg::FloatScalar::from_value(*x as f64))
                        .collect(),
                ),
            },
        )]);
        let feed = tg::BinaryTensorSet::from([(
            "X".into(),
            tg::BinaryLiteral {
                shape: vec![n],
                dtype: tg::DType::F32,
                bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            },
        )]);
        let cancel = AtomicBool::new(false);
        let plan = compile_custom_onnx(
            &reg,
            std::slice::from_ref(&h),
            &bytes,
            &input,
            lease.clone(),
            &Default::default(),
        )
        .unwrap();
        let out = plan.execute(&reg, &feed, &cancel).unwrap();
        let oracle = values
            .iter()
            .flat_map(|x| (*x * *x + *x).to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(out["Y"].bytes, oracle);
        total += n;
        if let Ok(program) = std::env::var("AIXR_CUSTOM_ONNX_ORT") {
            let m = temp.join("model.onnx");
            let o = temp.join("out.bin");
            std::fs::write(&m, &bytes).unwrap();
            let run = Command::new(program)
                .arg(m)
                .arg(n.to_string())
                .arg(&o)
                .output()
                .unwrap();
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
            assert_eq!(std::fs::read(o).unwrap(), oracle);
            reference += n;
        }
        assert!(compile_custom_onnx(
            &reg,
            std::slice::from_ref(&h),
            &model(2, n as u64, false, false),
            &input,
            lease.clone(),
            &Default::default()
        )
        .is_err());
        assert!(compile_custom_onnx(
            &reg,
            std::slice::from_ref(&h),
            &model(1, n as u64, true, false),
            &input,
            lease.clone(),
            &Default::default()
        )
        .is_err());
        assert!(compile_custom_onnx(
            &reg,
            &[],
            &bytes,
            &input,
            lease.clone(),
            &Default::default()
        )
        .is_err());
        let mut malformed = feed.clone();
        malformed.get_mut("X").unwrap().bytes.pop();
        assert!(plan.execute(&reg, &malformed, &cancel).is_err());
        reg.revoke(&h).unwrap();
        assert!(plan.execute(&reg, &feed, &cancel).is_err());
    }
    providers.release(&lease).unwrap();
    println!("7 native C custom ONNX models: {total} exact native scalars; {reference} same-file official ORT scalars");
    drop(lease);
    let _ = std::fs::remove_dir_all(temp);
}
