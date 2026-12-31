#![cfg(feature = "vulkan")]
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs, Tolerances},
    schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorSet},
    validate::validate,
    vulkan::{execute_vulkan, preflight},
    Limits,
};
fn values(shape: &[usize], phase: usize) -> Vec<f64> {
    let n = shape.iter().product::<usize>();
    (0..n)
        .map(|i| ((i * 13 + phase) % 17) as f64 / 4. - 2.)
        .collect()
}
fn graph(a: &[usize], b: &[usize]) -> Graph {
    let input = |id: &str, shape: &[usize], phase| Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype: FloatType::F32,
        data: Some(
            values(shape, phase)
                .into_iter()
                .map(Scalar::Number)
                .collect(),
        ),
    };
    Graph {
        version: 1,
        inputs: vec![input("a", a, 3), input("b", b, 9)],
        nodes: vec![Node {
            id: "y".into(),
            op: Operation::Matmul,
            inputs: vec!["a".into(), "b".into()],
            attrs: Attributes::default(),
        }],
        outputs: vec!["y".into()],
    }
}
#[test]
fn vector_batch_and_broadcast_preflight_bounded_remap() {
    let limits = Limits::default();
    for (a, b) in [
        (vec![3], vec![3]),
        (vec![3], vec![3, 2]),
        (vec![2, 3], vec![3]),
        (vec![3], vec![2, 3, 4]),
        (vec![2, 3, 4], vec![4]),
        (vec![2, 1, 3, 4], vec![1, 5, 4, 2]),
        (vec![3, 4], vec![2, 4, 5]),
        (vec![0, 2, 3], vec![1, 3, 2]),
        (vec![2, 0], vec![0, 3]),
        (vec![0], vec![0]),
        (vec![1, 3, 2, 4], vec![3, 4, 1]),
    ] {
        let g = graph(&a, &b);
        assert!(preflight(&g, &limits).is_ok(), "{a:?} {b:?}");
    }
    let g = graph(&[2, 1, 3, 4], &[1, 5, 4, 2]);
    let normal = validate(&g, &limits).unwrap();
    let limited = Limits {
        max_total_elements: normal.total_logical_elements,
        ..limits.clone()
    };
    assert!(preflight(&g, &limited).is_err());
    let limited = Limits {
        max_scalar_work: normal.estimated_scalar_work,
        ..limits.clone()
    };
    assert!(preflight(&g, &limited).is_err());
    let limited = Limits {
        max_elements: 100,
        ..limits.clone()
    };
    assert!(preflight(&g, &limited).is_err());
    assert!(preflight(&graph(&[2, 3], &[4, 2]), &limits).is_err());
    assert!(preflight(&graph(&[2, 3, 4], &[3, 4, 2]), &limits).is_err());
    let empty_overflow = graph(&[0, 65537, 65537], &[0, 65537, 1]);
    assert!(validate(&empty_overflow, &limits).is_ok());
    assert!(preflight(&empty_overflow, &limits).is_err());
}
#[test]
#[ignore = "requires explicitly chosen real Vulkan adapter"]
fn native_vector_broadcast_matmul_oracle_and_measured_remap() {
    let limits = Limits::default();
    let idx = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let soft = std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    // Two-sided broadcast: A becomes [2,5,3,4] (120 values),
    // B becomes [2,5,4,2] (80 values): exactly 800 bytes index metadata.
    let cases = [
        (vec![3], vec![3], 0),
        (vec![3], vec![3, 2], 0),
        (vec![2, 3], vec![3], 0),
        (vec![3], vec![2, 3, 4], 24),
        (vec![2, 3, 4], vec![4], 32),
        (vec![2, 1, 3, 4], vec![1, 5, 4, 2], 800),
        (vec![3, 4], vec![2, 4, 5], 96),
        (vec![0, 2, 3], vec![1, 3, 2], 0),
        (vec![2, 0], vec![0, 3], 0),
        (vec![0], vec![0], 0),
        (vec![1, 3, 2, 4], vec![3, 4, 1], 0),
    ];
    for (a, b, map_bytes) in cases {
        let g = graph(&a, &b);
        let out = execute_vulkan(&g, &TensorSet::new(), &limits, idx, soft)
            .unwrap_or_else(|e| panic!("{a:?} {b:?}: {e}"));
        let oracle = reference_outputs(&g, &TensorSet::new(), &limits).unwrap();
        let comp = compare_outputs(
            &out.outputs,
            &oracle,
            Some(Tolerances {
                atol: 1e-5,
                rtol: 1e-5,
            }),
        )
        .unwrap();
        assert!(comp.passed, "{a:?} {b:?}: {:?}", comp.checks);
        assert!(!out.fallback_used);
        let stats = out.vulkan.unwrap();
        assert_eq!(stats.index_upload_bytes, map_bytes, "{a:?} {b:?}");
        assert_eq!(
            stats.download_bytes,
            out.outputs["y"].data.len() as u64 * 4 + stats.validation_download_bytes
        );
        println!(
            "{a:?} × {b:?}: {} dispatches {} bytes index metadata",
            stats.dispatches, stats.index_upload_bytes
        );
    }
}
