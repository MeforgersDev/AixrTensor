#![cfg(feature = "vulkan")]

use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorSet},
    vulkan::execute_vulkan,
    Limits,
};

fn inline(id: &str, shape: Vec<usize>, seed: usize) -> Input {
    let count = shape.iter().product();
    Input {
        id: id.into(),
        shape,
        dtype: FloatType::F32,
        data: Some(
            (0..count)
                .map(|i| Scalar::Number(f64::from(((i * 7 + seed * 3) % 19) as i32 - 9) / 4.0))
                .collect(),
        ),
    }
}

#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn native_attention_multiple_value_tiles_and_empty_key_sequence() {
    let adapter = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .expect("set AIXR_VULKAN_TEST_DEVICE")
        .parse()
        .unwrap();
    let software = std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let l = Limits::default();
    for (key_rows, width) in [(3usize, 129usize), (0, 5)] {
        let g = Graph {
            version: 1,
            inputs: vec![
                inline("Q", vec![2, 7], 1),
                inline("K", vec![key_rows, 7], 2),
                inline("V", vec![key_rows, width], 3),
            ],
            nodes: vec![Node {
                id: "O".into(),
                op: Operation::Attention,
                inputs: vec!["Q".into(), "K".into(), "V".into()],
                attrs: Attributes::default(),
            }],
            outputs: vec!["O".into()],
        };
        let reference = reference_outputs(&g, &TensorSet::new(), &l).unwrap();
        let actual = execute_vulkan(&g, &TensorSet::new(), &l, adapter, software).unwrap();
        assert!(!actual.fallback_used);
        let stats = actual.vulkan.unwrap();
        let check = compare_outputs(&actual.outputs, &reference, None).unwrap();
        assert!(check.passed, "{check:?}");
        assert_eq!(stats.dispatches, 1);
        assert_eq!(stats.mask_upload_bytes, 0);
        assert_eq!(
            stats.tensor_upload_bytes,
            ((2 * 7 + key_rows * 7 + key_rows * width) * 4) as u64
        );
        assert_eq!(stats.download_bytes, (2 * width * 4) as u64);
        assert_eq!(stats.parameter_upload_bytes, 32);
        if key_rows == 0 {
            assert!(actual.outputs["O"]
                .data
                .iter()
                .all(|v| v.value().to_bits() == 0));
        }
    }
}
