use aixr_graph::{
    oracle::compare_outputs,
    quant_graph::{parse, reference, run_cpu, validate},
    Limits,
};
fn graph() -> aixr_graph::quant_graph::QuantGraph {
    parse(
        include_bytes!("../fixtures/packed_graph.axtq.json"),
        &Limits::default(),
    )
    .unwrap()
}
#[test]
fn two_packed_layers_native_and_oracle() {
    let g = graph();
    let l = Limits::default();
    let a = run_cpu(&g, &l).unwrap();
    assert_eq!(
        a.outputs["Y"]
            .data
            .iter()
            .map(|v| v.value())
            .collect::<Vec<_>>(),
        vec![24., 4., 15., -5.]
    );
    assert!(
        compare_outputs(&a.outputs, &reference(&g, &l).unwrap(), None)
            .unwrap()
            .passed
    );
    assert_eq!(a.packed_bytes, 24);
}
#[test]
fn malformed_constants_and_limits_rejected() {
    let mut g = graph();
    let l = Limits::default();
    g.constants[0].payload[1] = 0xf3;
    assert!(validate(&g, &l).is_err());
    let mut g = graph();
    g.constants[0].scales[0] = -1.;
    assert!(validate(&g, &l).is_err());
    let mut g = graph();
    g.constants[0].shape[1] = 4;
    assert!(validate(&g, &l).is_err());
    let mut g = graph();
    g.nodes.swap(0, 1);
    assert!(validate(&g, &l).is_err());
    let g = graph();
    assert!(validate(
        &g,
        &Limits {
            max_scalar_work: 1,
            ..l.clone()
        }
    )
    .is_err());
    assert!(parse(
        include_bytes!("../fixtures/packed_graph.axtq.json"),
        &Limits {
            graph_file_bytes: 1,
            ..l
        }
    )
    .is_err());
}
#[test]
fn real_cli() {
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-quant-graph"))
        .args([
            "verify",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/fixtures/packed_graph.axtq.json"
            ),
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap()["passed"],
        true
    );
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires selected qualified Vulkan adapter"]
fn real_vulkan_resident_quant_graph() {
    let g = graph();
    let l = Limits::default();
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let software = std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let r = aixr_graph::quant_graph::run_vulkan(&g, &l, index, software).unwrap();
    assert!(
        compare_outputs(&r.outputs, &reference(&g, &l).unwrap(), None)
            .unwrap()
            .passed
    );
    let s = r.vulkan.unwrap();
    assert_eq!(s.dispatches, 8);
    assert_eq!(s.packed_upload_bytes, 24);
    assert_eq!(s.tensor_upload_bytes, 48);
    assert_eq!(s.validation_download_bytes, 16);
    assert_eq!(s.download_bytes, 32);
}

#[test]
fn f64_short_blocks_and_zero_width() {
    use aixr_graph::{
        quant_graph::{Constant, Format, Node, Qi, QuantGraph},
        schema::{FloatType, Scalar, TensorData},
    };
    let l = Limits::default();
    let g = QuantGraph {
        version: 1,
        inputs: vec![Qi {
            id: "x".into(),
            tensor: TensorData {
                shape: vec![3],
                dtype: FloatType::F64,
                data: vec![Scalar::Number(2.), Scalar::Number(-1.), Scalar::Number(3.)],
            },
        }],
        constants: vec![Constant {
            id: "w".into(),
            shape: vec![1, 3],
            format: Format::Q4,
            block_size: Some(2),
            scales: vec![0.25, 2.],
            payload: vec![0xf2, 0x03],
        }],
        nodes: vec![Node::PackedMatmul {
            id: "y".into(),
            input: "x".into(),
            weights: "w".into(),
        }],
        outputs: vec!["y".into()],
    };
    let a = run_cpu(&g, &l).unwrap();
    assert_eq!(a.outputs["y"].data[0].value(), 19.25);
    assert!(
        compare_outputs(&a.outputs, &reference(&g, &l).unwrap(), None)
            .unwrap()
            .passed
    );
    let mut zero = g;
    zero.inputs[0].tensor.shape = vec![2, 0];
    zero.inputs[0].tensor.data.clear();
    zero.constants[0].shape = vec![3, 0];
    zero.constants[0].scales.clear();
    zero.constants[0].payload.clear();
    let a = run_cpu(&zero, &l).unwrap();
    assert_eq!(a.outputs["y"].shape, vec![2, 3]);
    assert!(a.outputs["y"].data.iter().all(|x| x.value() == 0.));
}

#[test]
fn exact_block32_dot_cross_format_fixture() {
    use aixr_graph::quant_graph::{Constant, Format, Node, Qi, QuantGraph};
    use aixr_graph::schema::{FloatType, Scalar, TensorData};
    let code = |i: usize| (i % 15) as i8 - 7;
    let g = QuantGraph {
        version: 1,
        inputs: vec![Qi {
            id: "x".into(),
            tensor: TensorData {
                shape: vec![1, 32],
                dtype: FloatType::F32,
                data: (0..32)
                    .map(|i| Scalar::Number(f64::from(i % 11 - 5) * 0.25))
                    .collect(),
            },
        }],
        constants: vec![Constant {
            id: "w".into(),
            shape: vec![1, 32],
            format: Format::Q4,
            block_size: Some(32),
            scales: vec![0.5],
            payload: (0..16)
                .map(|i| ((code(2 * i) as u8) & 15) | (((code(2 * i + 1) as u8) & 15) << 4))
                .collect(),
        }],
        nodes: vec![Node::PackedMatmul {
            id: "y".into(),
            input: "x".into(),
            weights: "w".into(),
        }],
        outputs: vec!["y".into()],
    };
    let r = run_cpu(&g, &Limits::default()).unwrap();
    let expected = (0..32)
        .map(|i| f64::from(code(i)) * f64::from((i % 11) as i32 - 5) * 0.125)
        .sum::<f64>();
    assert_eq!(r.outputs["y"].data[0].value(), expected);
}
