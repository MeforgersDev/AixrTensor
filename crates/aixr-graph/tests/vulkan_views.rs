#![cfg(feature = "vulkan")]
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs, Tolerances},
    schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorSet},
    vulkan::{execute_vulkan, preflight},
    Limits,
};

fn input(id: &str, shape: &[usize], values: &[f64]) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype: FloatType::F32,
        data: Some(values.iter().copied().map(Scalar::Number).collect()),
    }
}
fn node(id: &str, op: Operation, inputs: &[&str], attrs: Attributes) -> Node {
    Node {
        id: id.into(),
        op,
        inputs: inputs.iter().map(|x| x.to_string()).collect(),
        attrs,
    }
}
fn fixture() -> Graph {
    use Operation::*;
    let nodes = vec![
        node(
            "trans",
            Transpose,
            &["x"],
            Attributes {
                axes: Some(vec![0, 1]),
                ..Default::default()
            },
        ),
        node(
            "slice",
            Slice,
            &["trans"],
            Attributes {
                axis: Some(0),
                start: Some(0),
                end: Some(3),
                step: Some(2),
                ..Default::default()
            },
        ),
        node("contig", Contiguous, &["slice"], Attributes::default()),
        node(
            "flat",
            Reshape,
            &["contig"],
            Attributes {
                shape: Some(vec![4]),
                ..Default::default()
            },
        ),
        node(
            "gather",
            IndexSelect,
            &["x"],
            Attributes {
                axis: Some(1),
                indices: Some(vec![2, 0, 2]),
                ..Default::default()
            },
        ),
        node(
            "element_gather",
            Gather,
            &["x"],
            Attributes {
                axis: Some(1),
                indices: Some(vec![1, 0, 2, 1]),
                index_shape: Some(vec![2, 2]),
                ..Default::default()
            },
        ),
        node(
            "scatter",
            ScatterAdd,
            &["x", "updates"],
            Attributes {
                axis: Some(1),
                indices: Some(vec![1, 1, 0, 2]),
                ..Default::default()
            },
        ),
        node(
            "concat",
            Concat,
            &["contig", "element_gather", "contig"],
            Attributes {
                axis: Some(1),
                ..Default::default()
            },
        ),
        node(
            "stack",
            Stack,
            &["contig", "element_gather"],
            Attributes {
                axis: Some(0),
                ..Default::default()
            },
        ),
        node(
            "permute",
            Permute,
            &["stack"],
            Attributes {
                axes: Some(vec![1, 2, 0]),
                ..Default::default()
            },
        ),
        node(
            "broadcast",
            BroadcastTo,
            &["column"],
            Attributes {
                shape: Some(vec![2, 3]),
                ..Default::default()
            },
        ),
        node("multiply", Mul, &["x", "column"], Attributes::default()),
        node("scalar_add", Add, &["x", "scalar"], Attributes::default()),
        node(
            "cast",
            Cast,
            &["flat"],
            Attributes {
                dtype: Some(FloatType::F32),
                ..Default::default()
            },
        ),
        node(
            "chain",
            Sub,
            &["scalar_add", "multiply"],
            Attributes::default(),
        ),
    ];
    Graph {
        version: 1,
        inputs: vec![
            input("x", &[2, 3], &[1., 2., 3., 4., 5., 6.]),
            input("updates", &[2, 2], &[8., 9., 10., 11.]),
            input("column", &[2, 1], &[2., 3.]),
            input("scalar", &[], &[1.]),
        ],
        outputs: vec![
            "trans",
            "flat",
            "gather",
            "element_gather",
            "scatter",
            "concat",
            "stack",
            "permute",
            "broadcast",
            "multiply",
            "scalar_add",
            "cast",
            "chain",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        nodes,
    }
}
#[test]
fn indexed_views_preflight_and_cost_budget() {
    let g = fixture();
    let l = Limits::default();
    let v = preflight(&g, &l).unwrap();
    assert_eq!(v.node_order.len(), 15);
    let mut l = l;
    l.max_scalar_work = v.estimated_scalar_work;
    assert!(matches!(
        preflight(&g, &l),
        Err(aixr_graph::GraphError::Limit(_))
    ));
    let mut g = g;
    g.nodes[5].attrs.indices.as_mut().unwrap()[0] = 3;
    assert!(preflight(&g, &Limits::default()).is_err());
}
#[test]
#[ignore = "requires explicitly selected actual Vulkan adapter"]
fn resident_indexed_view_and_broadcast_graph_matches_independent_oracle() {
    let g = fixture();
    let limits = Limits::default();
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let software = std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let out = execute_vulkan(&g, &TensorSet::new(), &limits, index, software).unwrap();
    let r = reference_outputs(&g, &TensorSet::new(), &limits).unwrap();
    let c = compare_outputs(&out.outputs, &r, Some(Tolerances { atol: 0., rtol: 0. })).unwrap();
    assert!(c.passed, "{:?}", c.checks);
    let s = out.vulkan.unwrap();
    assert!(s.dispatches > 15);
    assert!(s.index_upload_bytes > 0 && s.validation_download_bytes > 0);
    assert_eq!(s.mask_upload_bytes, 0);
    assert!(!out.fallback_used);
    let expected_output_bytes: usize = out.outputs.values().map(|x| x.data.len() * 4).sum();
    assert_eq!(
        s.download_bytes,
        expected_output_bytes as u64 + s.validation_download_bytes
    );
    println!("resident indexing graph: uploads={} index_metadata={} download={} validation={} dispatches={} independent outputs exact",s.tensor_upload_bytes,s.index_upload_bytes,s.download_bytes,s.validation_download_bytes,s.dispatches);
}
#[test]
#[ignore = "requires explicitly selected actual Vulkan adapter"]
fn zero_extent_broadcast_and_arbitrary_view_chain() {
    let l = Limits::default();
    let g = Graph {
        version: 1,
        inputs: vec![
            input("empty", &[1, 0, 3], &[]),
            input("scalar", &[], &[-0.]),
        ],
        nodes: vec![
            node(
                "b",
                Operation::BroadcastTo,
                &["empty"],
                Attributes {
                    shape: Some(vec![2, 0, 3]),
                    ..Default::default()
                },
            ),
            node(
                "p",
                Operation::Permute,
                &["b"],
                Attributes {
                    axes: Some(vec![2, 0, 1]),
                    ..Default::default()
                },
            ),
            node(
                "scalar_b",
                Operation::BroadcastTo,
                &["scalar"],
                Attributes {
                    shape: Some(vec![2, 1, 3]),
                    ..Default::default()
                },
            ),
        ],
        outputs: vec!["p".into(), "scalar_b".into()],
    };
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let software = std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let out = execute_vulkan(&g, &TensorSet::new(), &l, index, software).unwrap();
    assert_eq!(out.outputs["p"].shape, vec![3, 2, 0]);
    assert!(out.outputs["p"].data.is_empty());
    assert!(out.outputs["scalar_b"]
        .data
        .iter()
        .all(|s| s.value().is_sign_negative()));
}

#[test]
#[ignore = "requires explicitly selected actual Vulkan adapter"]
fn repeated_session_multirank_materialization_and_broadcast_oracle() {
    use aixr_graph::vulkan::{CancellationToken, JobStatus, SessionSelector, VulkanGraphSession};
    let index: usize = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .unwrap()
        .parse()
        .unwrap();
    let software = std::env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let info = aixr_vulkan::enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.index == index)
        .unwrap();
    let session = VulkanGraphSession::open(
        SessionSelector::ExpectedUuid {
            index,
            uuid: info.uuid,
        },
        software,
        32768,
        32,
    )
    .unwrap();
    let limits = Limits::default();
    for seed in 0..24usize {
        let (a, b, c) = (seed % 3 + 1, (seed / 3) % 4 + 1, (seed / 12) % 2 + 1);
        let n = a * b * c;
        let values = (0..n)
            .map(|i| ((i * 13 + seed * 7) % 31) as f64 - 15.)
            .collect::<Vec<_>>();
        let bias = (0..c).map(|i| i as f64 - 1.).collect::<Vec<_>>();
        let g = Graph {
            version: 1,
            inputs: vec![input("x", &[a, b, c], &values), input("bias", &[c], &bias)],
            nodes: vec![
                node("y", Operation::Add, &["x", "bias"], Attributes::default()),
                node(
                    "p",
                    Operation::Permute,
                    &["y"],
                    Attributes {
                        axes: Some(vec![2, 0, 1]),
                        ..Default::default()
                    },
                ),
                node(
                    "t",
                    Operation::Transpose,
                    &["p"],
                    Attributes {
                        axes: Some(vec![0, 2]),
                        ..Default::default()
                    },
                ),
                node(
                    "s",
                    Operation::Slice,
                    &["t"],
                    Attributes {
                        axis: Some(0),
                        start: Some(0),
                        end: Some(b),
                        step: Some(2),
                        ..Default::default()
                    },
                ),
                node("c", Operation::Contiguous, &["s"], Attributes::default()),
                node(
                    "r",
                    Operation::Reshape,
                    &["c"],
                    Attributes {
                        shape: Some(vec![b.div_ceil(2) * a * c]),
                        ..Default::default()
                    },
                ),
            ],
            outputs: vec!["y".into(), "p".into(), "t".into(), "r".into()],
        };
        let r = reference_outputs(&g, &TensorSet::new(), &limits).unwrap();
        let out = session
            .run(&g, &TensorSet::new(), &limits, &CancellationToken::new())
            .unwrap();
        assert_eq!(out.status, JobStatus::Completed, "{}", seed);
        let report = out.report.unwrap();
        let check =
            compare_outputs(&report.outputs, &r, Some(Tolerances { atol: 0., rtol: 0. })).unwrap();
        assert!(check.passed, "seed {seed}: {:?}", check.checks);
        assert!(!report.fallback_used);
    }
    let stats = session.statistics().unwrap();
    assert_eq!(stats.jobs_completed, 24);
    assert_eq!(stats.jobs_failed, 0);
    println!("native Vulkan persistent multirank lowering: 24 repeated shape/axis/broadcast fixtures independent scalar parity");
}
