use aixr_graph::{
    schema::{
        Attributes, FloatType, Graph, Input, Limits, Node, Operation, Scalar, TensorData, TensorSet,
    },
    validate,
};
use aixr_opt::{analyze_liveness, optimize, OptError, OptimizationOptions};

fn input(id: &str, shape: &[usize], dtype: FloatType, data: Option<&[f64]>) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype,
        data: data.map(|values| values.iter().copied().map(Scalar::from_value).collect()),
    }
}

fn node(id: &str, op: Operation, inputs: &[&str], attrs: Attributes) -> Node {
    Node {
        id: id.into(),
        op,
        inputs: inputs.iter().map(|x| (*x).into()).collect(),
        attrs,
    }
}

fn plain(id: &str, op: Operation, inputs: &[&str]) -> Node {
    node(id, op, inputs, Attributes::default())
}

fn graph(inputs: Vec<Input>, nodes: Vec<Node>, outputs: &[&str]) -> Graph {
    Graph {
        version: 1,
        inputs,
        nodes,
        outputs: outputs.iter().map(|x| (*x).into()).collect(),
    }
}

fn external(id: &str, shape: &[usize], dtype: FloatType, data: &[f64]) -> TensorSet {
    [(
        id.into(),
        TensorData {
            shape: shape.to_vec(),
            dtype,
            data: data.iter().copied().map(Scalar::from_value).collect(),
        },
    )]
    .into()
}

fn assert_output_parity(a: &TensorSet, b: &TensorSet) {
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (id, x) in a {
        let y = &b[id];
        assert_eq!(x.dtype, y.dtype, "{id} dtype");
        assert_eq!(x.shape, y.shape, "{id} shape");
        assert_eq!(x.data.len(), y.data.len(), "{id} length");
        for (index, (u, v)) in x.data.iter().zip(&y.data).enumerate() {
            let (u, v) = (u.value(), v.value());
            if u.is_nan() {
                assert!(v.is_nan(), "{id}[{index}] expected NaN, got {v}");
            } else {
                assert_eq!(u.to_bits(), v.to_bits(), "{id}[{index}] {u} != {v}");
            }
        }
    }
}

fn check(
    graph: &Graph,
    ext: &TensorSet,
    options: &OptimizationOptions,
) -> aixr_opt::OptimizedGraph {
    let limits = Limits::default();
    let original = aixr_graph::execute(graph, ext, &limits).unwrap();
    let optimized = optimize(graph, &limits, options).unwrap();
    let after = optimized.execute(ext, &limits).unwrap();
    assert_output_parity(&original.outputs, &after.outputs);
    assert_eq!(graph.outputs, optimized.graph.outputs);
    assert_eq!(
        graph.inputs.iter().map(|x| &x.id).collect::<Vec<_>>(),
        optimized.graph.inputs[..graph.inputs.len()]
            .iter()
            .map(|x| &x.id)
            .collect::<Vec<_>>()
    );
    validate(&optimized.graph, &limits).unwrap();
    optimized
}

#[test]
fn exact_constant_matmul_bias_relu_and_pruned_intermediates() {
    // Independent analytical golden: matmul [-4,8,-6,3], add bias
    // [5,-4] -> [1,4,-1,-1], ReLU -> [1,4,0,0].
    let g = graph(
        vec![
            input(
                "a",
                &[2, 3],
                FloatType::F32,
                Some(&[1., 2., 3., -1., 0., 2.]),
            ),
            input(
                "b",
                &[3, 2],
                FloatType::F32,
                Some(&[2., -1., 0., 3., -2., 1.]),
            ),
            input("bias", &[2], FloatType::F32, Some(&[5., -4.])),
        ],
        vec![
            plain("result", Operation::Relu, &["biased"]),
            plain("biased", Operation::Add, &["mm", "bias"]),
            plain("mm", Operation::Matmul, &["a", "b"]),
        ],
        &["result"],
    );
    let optimized = check(&g, &TensorSet::new(), &OptimizationOptions::default());
    assert!(optimized.graph.nodes.is_empty());
    assert_eq!(optimized.graph.inputs.len(), 4);
    assert_eq!(optimized.report.folds.len(), 3);
    assert_eq!(
        optimized.report.removed_unused_folded_constants,
        vec!["mm", "biased"]
    );
    let result = optimized
        .execute(&TensorSet::new(), &Limits::default())
        .unwrap();
    assert_eq!(
        result.outputs["result"]
            .data
            .iter()
            .map(|x| x.value())
            .collect::<Vec<_>>(),
        vec![1., 4., 0., 0.]
    );
    assert_eq!(optimized.report.optimized_estimated_scalar_work, 0);
    assert!(optimized.report.charged_folding_work > 0);
    assert_eq!(
        optimized
            .report
            .folds
            .iter()
            .filter(|f| f.retained_in_graph)
            .count(),
        1
    );
}

#[test]
fn dead_nodes_pruned_but_external_input_contract_preserved() {
    let g = graph(
        vec![
            input("x", &[3], FloatType::F64, None),
            input("unused", &[2], FloatType::F64, None),
        ],
        vec![
            plain("dead", Operation::Exp, &["unused"]),
            plain("out", Operation::Add, &["x", "x"]),
        ],
        &["x", "out"],
    );
    let mut ext = external("x", &[3], FloatType::F64, &[1., 2., 3.]);
    ext.extend(external("unused", &[2], FloatType::F64, &[7., 8.]));
    let optimized = check(&g, &ext, &OptimizationOptions::default());
    assert_eq!(optimized.report.pruned_dead_nodes, vec!["dead"]);
    assert_eq!(optimized.graph.inputs.len(), 2);
    assert_eq!(optimized.graph.nodes.len(), 1);
    // Required even if unused, just as with the original execution contract.
    ext.remove("unused");
    assert!(optimized.execute(&ext, &Limits::default()).is_err());
}

#[test]
fn exact_cse_rewrites_internal_consumers_but_retains_named_duplicate_outputs() {
    let g = graph(
        vec![
            input("x", &[3], FloatType::F32, None),
            input("y", &[3], FloatType::F32, None),
        ],
        vec![
            plain("z", Operation::Sub, &["y", "x"]),
            plain("d", Operation::Add, &["x", "y"]),
            plain("c", Operation::Add, &["x", "y"]),
            plain("b", Operation::Add, &["x", "y"]),
            plain("a", Operation::Add, &["x", "y"]),
            plain("result", Operation::Mul, &["a", "d"]),
            plain("rev", Operation::Sub, &["x", "y"]),
        ],
        &["a", "b", "c", "result", "z", "rev"],
    );
    let mut ext = external("x", &[3], FloatType::F32, &[1., 2., 3.]);
    ext.extend(external("y", &[3], FloatType::F32, &[7., 8., 9.]));
    let optimized = check(&g, &ext, &OptimizationOptions::default());
    assert_eq!(
        optimized.report.cse_aliases.get("d").map(String::as_str),
        Some("a")
    );
    assert_eq!(
        optimized.report.retained_named_cse_duplicates,
        vec!["b", "c"]
    );
    assert!(!optimized.report.cse_aliases.contains_key("z"));
    assert!(!optimized.report.cse_aliases.contains_key("rev"));
    let result = optimized
        .graph
        .nodes
        .iter()
        .find(|n| n.id == "result")
        .unwrap();
    assert_eq!(result.inputs, vec!["a", "a"]);
}

#[test]
fn attributes_dtype_operand_order_and_defaults_are_not_conflated() {
    let sum = |id: &str, keepdim: Option<bool>| {
        node(
            id,
            Operation::Sum,
            &["x"],
            Attributes {
                axes: Some(vec![1]),
                keepdim,
                ..Default::default()
            },
        )
    };
    let cast = |id: &str, dtype| {
        node(
            id,
            Operation::Cast,
            &["x"],
            Attributes {
                dtype: Some(dtype),
                ..Default::default()
            },
        )
    };
    let g = graph(
        vec![input("x", &[2, 2], FloatType::F32, None)],
        vec![
            sum("sum_a", None),
            sum("sum_b", Some(false)),
            plain("sum_result", Operation::Add, &["sum_a", "sum_b"]),
            cast("cast_a", FloatType::F32),
            cast("cast_b", FloatType::F64),
            plain("cast_result", Operation::Add, &["cast_a", "cast_b"]),
        ],
        &["sum_result", "cast_result"],
    );
    let ext = external("x", &[2, 2], FloatType::F32, &[1., 2., 3., 4.]);
    let optimized = check(&g, &ext, &OptimizationOptions::default());
    assert!(optimized.report.cse_aliases.is_empty());
    assert_eq!(optimized.graph.nodes.len(), 6);
}

#[test]
fn views_and_layout_sensitive_reshape_are_not_materialized_by_folding() {
    let g = graph(
        vec![input(
            "x",
            &[2, 3],
            FloatType::F64,
            Some(&[1., 2., 3., 4., 5., 6.]),
        )],
        vec![
            node(
                "t0",
                Operation::Transpose,
                &["x"],
                Attributes {
                    axes: Some(vec![0, 1]),
                    ..Default::default()
                },
            ),
            node(
                "t1",
                Operation::Transpose,
                &["x"],
                Attributes {
                    axes: Some(vec![0, 1]),
                    ..Default::default()
                },
            ),
            node(
                "slice",
                Operation::Slice,
                &["t1"],
                Attributes {
                    axis: Some(0),
                    start: Some(0),
                    end: Some(2),
                    ..Default::default()
                },
            ),
            plain("dense", Operation::Contiguous, &["slice"]),
            node(
                "r",
                Operation::Reshape,
                &["dense"],
                Attributes {
                    shape: Some(vec![4]),
                    ..Default::default()
                },
            ),
        ],
        &["t0", "r"],
    );
    let optimized = check(&g, &TensorSet::new(), &OptimizationOptions::default());
    assert_eq!(
        optimized.report.cse_aliases.get("t1").map(String::as_str),
        Some("t0")
    );
    assert!(optimized.report.folds.is_empty());
    assert!(!optimized.validation.values["t0"].contiguous);
    assert!(optimized.validation.values["dense"].contiguous);
    let output = optimized
        .execute(&TensorSet::new(), &Limits::default())
        .unwrap();
    assert_eq!(
        output.outputs["r"]
            .data
            .iter()
            .map(|v| v.value())
            .collect::<Vec<_>>(),
        vec![1., 4., 2., 5.]
    );
}

#[test]
fn nonfinite_domains_runtime_preserved_and_signed_zero_folded_exactly() {
    let g = graph(
        vec![
            input("x", &[3], FloatType::F64, Some(&[-1., 0., 2.])),
            input(
                "nf",
                &[3],
                FloatType::F64,
                Some(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
            ),
            input("zero", &[], FloatType::F32, Some(&[0.0])),
        ],
        vec![
            plain("bad_log", Operation::Log, &["x"]),
            plain("bad_sqrt", Operation::Sqrt, &["x"]),
            plain("nonfinite_relu", Operation::Relu, &["nf"]),
            plain("neg_zero", Operation::Neg, &["zero"]),
        ],
        &["bad_log", "bad_sqrt", "nonfinite_relu", "neg_zero"],
    );
    let optimized = check(&g, &TensorSet::new(), &OptimizationOptions::default());
    assert_eq!(optimized.report.folds.len(), 1);
    assert_eq!(optimized.report.folds[0].node_id, "neg_zero");
    assert_eq!(optimized.report.fold_skips.len(), 3);
    assert!(optimized
        .report
        .fold_skips
        .iter()
        .all(|s| s.reason.contains("nonfinite")));
    let serialized = serde_json::to_vec(&optimized.graph).unwrap();
    let restored: Graph = serde_json::from_slice(&serialized).unwrap();
    let output = aixr_graph::execute(&restored, &TensorSet::new(), &Limits::default()).unwrap();
    assert_eq!(
        output.outputs["neg_zero"].data[0].value().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(output.outputs["bad_log"].data[0].value().is_nan());
    assert_eq!(output.outputs["bad_log"].data[1].value(), f64::NEG_INFINITY);
}

#[test]
fn dtype_rounding_per_fold_matches_actual_f32_kernel() {
    // 16,777,217 cannot be represented by F32. The original graph rounds
    // its input to 16,777,216 and adding 1 rounds back to that value.
    let g = graph(
        vec![
            input("x", &[], FloatType::F32, Some(&[16_777_217.])),
            input("y", &[], FloatType::F32, Some(&[1.])),
        ],
        vec![plain("z", Operation::Add, &["x", "y"])],
        &["z"],
    );
    let optimized = check(&g, &TensorSet::new(), &OptimizationOptions::default());
    let z = optimized
        .graph
        .inputs
        .iter()
        .find(|input| input.id == "z")
        .unwrap();
    assert_eq!(z.dtype, FloatType::F32);
    assert_eq!(z.data.as_ref().unwrap()[0].value(), 16_777_216.0);
}

#[test]
fn folding_each_budget_is_enforced_before_execution() {
    let g = graph(
        vec![input("x", &[2], FloatType::F64, Some(&[1., 2.]))],
        vec![plain("out", Operation::Add, &["x", "x"])],
        &["out"],
    );
    let base = OptimizationOptions::default();
    for options in [
        OptimizationOptions {
            max_fold_elements: 1,
            ..base.clone()
        },
        OptimizationOptions {
            max_fold_input_elements: 1,
            ..base.clone()
        },
        OptimizationOptions {
            max_folded_bytes: 0,
            ..base.clone()
        },
        OptimizationOptions {
            max_fold_node_work: 0,
            ..base.clone()
        },
        OptimizationOptions {
            max_fold_total_work: 0,
            ..base.clone()
        },
    ] {
        let optimized = check(&g, &TensorSet::new(), &options);
        assert!(optimized.report.folds.is_empty());
        assert_eq!(optimized.report.fold_skips.len(), 1);
        assert_eq!(optimized.report.charged_folding_work, 0);
        assert_eq!(optimized.graph.nodes.len(), 1);
    }
    let limits = Limits {
        max_inputs: 1,
        ..Limits::default()
    };
    // The graph v2 validator also bounds input edges per node. A two-edge
    // Add is invalid under this policy, independently of folding.
    assert!(optimize(&g, &limits, &base).is_err());
    let unary = graph(
        vec![input("x", &[2], FloatType::F64, Some(&[1., 2.]))],
        vec![plain("out", Operation::Neg, &["x"])],
        &["out"],
    );
    let optimized = optimize(&unary, &limits, &base).unwrap();
    assert!(optimized.report.fold_skips[0]
        .reason
        .contains("input limit"));
    assert!(optimized.execute(&TensorSet::new(), &limits).is_ok());
}

#[test]
fn canonical_topology_stable_across_declaration_order() {
    let mut g = graph(
        vec![input("x", &[3], FloatType::F64, None)],
        vec![
            plain("result", Operation::Add, &["z", "a"]),
            plain("z", Operation::Exp, &["x"]),
            plain("a", Operation::Neg, &["x"]),
        ],
        &["result"],
    );
    let limits = Limits::default();
    let first = optimize(&g, &limits, &OptimizationOptions::default()).unwrap();
    g.nodes.reverse();
    let second = optimize(&g, &limits, &OptimizationOptions::default()).unwrap();
    assert_eq!(
        serde_json::to_string(&first.graph).unwrap(),
        serde_json::to_string(&second.graph).unwrap()
    );
    assert_eq!(
        first
            .graph
            .nodes
            .iter()
            .map(|x| x.id.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "z", "result"]
    );
    let third = optimize(&first.graph, &limits, &OptimizationOptions::default()).unwrap();
    assert_eq!(
        serde_json::to_string(&first.graph).unwrap(),
        serde_json::to_string(&third.graph).unwrap()
    );
}

#[test]
fn alias_aware_liveness_keeps_backing_until_last_view_output() {
    let g = graph(
        vec![input(
            "x",
            &[2, 3],
            FloatType::F32,
            Some(&[1., 2., 3., 4., 5., 6.]),
        )],
        vec![
            node(
                "t",
                Operation::Transpose,
                &["x"],
                Attributes {
                    axes: Some(vec![0, 1]),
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
                    end: Some(2),
                    ..Default::default()
                },
            ),
            plain("dense", Operation::Contiguous, &["s"]),
        ],
        &["t", "dense"],
    );
    let report = analyze_liveness(&g, &Limits::default()).unwrap();
    assert_eq!(report.view_values, 2);
    assert_eq!(report.peak_live_logical_bytes, 56);
    assert_eq!(report.estimated_peak_unique_backing_bytes, 40);
    assert_eq!(report.cumulative_new_backing_bytes, 40);
    assert_eq!(report.peak_backing_step, 3);
    let t = report.value_lifetimes.iter().find(|v| v.id == "t").unwrap();
    let s = report.value_lifetimes.iter().find(|v| v.id == "s").unwrap();
    assert_eq!(t.backing_root, "x");
    assert_eq!(t.last_use_step, 4);
    assert_eq!(s.backing_root, "x");
    assert_eq!(s.new_backing_bytes, 0);
    assert_eq!(s.logical_bytes, 16);
    assert_eq!(s.backing_bytes, 24);
}

#[test]
fn liveness_estimate_reduces_for_dead_allocation_without_claiming_measurement() {
    let g = graph(
        vec![input("x", &[3], FloatType::F64, None)],
        vec![plain("dead", Operation::Add, &["x", "x"])],
        &["x"],
    );
    let opt = optimize(&g, &Limits::default(), &OptimizationOptions::default()).unwrap();
    assert_eq!(
        opt.report
            .original_liveness
            .estimated_peak_unique_backing_bytes,
        48
    );
    assert_eq!(
        opt.report
            .optimized_liveness
            .estimated_peak_unique_backing_bytes,
        24
    );
    assert!(opt
        .report
        .optimized_liveness
        .methodology
        .contains("not measured peak"));
}

#[test]
fn malformed_original_graph_is_rejected_even_when_node_dead() {
    let input = input("x", &[2], FloatType::F64, Some(&[1., 2.]));
    let invalid = [
        graph(
            vec![input.clone()],
            vec![node(
                "dead",
                Operation::Reshape,
                &["x"],
                Attributes {
                    shape: Some(vec![3]),
                    ..Default::default()
                },
            )],
            &["x"],
        ),
        graph(
            vec![input.clone()],
            vec![plain("dead", Operation::Add, &["x", "missing"])],
            &["x"],
        ),
        graph(
            vec![input.clone()],
            vec![
                plain("a", Operation::Neg, &["b"]),
                plain("b", Operation::Neg, &["a"]),
            ],
            &["x"],
        ),
        graph(vec![input.clone()], vec![], &["x", "x"]),
        graph(
            vec![input.clone()],
            vec![plain("x", Operation::Neg, &["x"])],
            &["x"],
        ),
    ];
    for g in invalid {
        assert!(matches!(
            optimize(&g, &Limits::default(), &OptimizationOptions::default()),
            Err(OptError::Graph(_))
        ));
    }
    let mut unsupported = graph(vec![input], vec![], &["x"]);
    unsupported.version = 2;
    assert!(optimize(
        &unsupported,
        &Limits::default(),
        &OptimizationOptions::default()
    )
    .is_err());
}

struct Seed(u64);
impl Seed {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn values(&mut self, count: usize) -> Vec<f64> {
        (0..count)
            .map(|_| ((self.next() >> 32) as i32) as f64 / (i32::MAX as f64))
            .collect()
    }
}

#[test]
fn randomized_graphs_before_after_exact_parity_and_reordered_declarations() {
    let mut rng = Seed(0xa1d2_7459_7f01_7302);
    for case in 0..128 {
        let rows = 1 + (rng.next() % 5) as usize;
        let cols = 1 + (rng.next() % 7) as usize;
        let dtype = if case % 2 == 0 {
            FloatType::F32
        } else {
            FloatType::F64
        };
        let x = rng.values(rows * cols);
        let bias = rng.values(cols);
        let a = rng.values(1);
        let b = rng.values(1);
        let mut g = graph(
            vec![
                input("x", &[rows, cols], dtype, None),
                input("bias", &[cols], FloatType::F32, Some(&bias)),
                input("a", &[], dtype, Some(&a)),
                input("b", &[], FloatType::F64, Some(&b)),
            ],
            vec![
                plain("constant", Operation::Mul, &["a", "b"]),
                plain("base", Operation::Add, &["x", "bias"]),
                plain("duplicate", Operation::Add, &["x", "bias"]),
                plain("different", Operation::Sub, &["bias", "x"]),
                plain("scaled", Operation::Mul, &["duplicate", "constant"]),
                plain("relu", Operation::Relu, &["scaled"]),
                plain("joined", Operation::Add, &["relu", "base"]),
                node(
                    "reduced",
                    Operation::Sum,
                    &["joined"],
                    Attributes {
                        axes: Some(vec![1]),
                        keepdim: Some(case % 3 == 0),
                        ..Default::default()
                    },
                ),
                plain("dead", Operation::Exp, &["different"]),
            ],
            &["reduced", "base"],
        );
        // Deliberate forward references and varied topological declaration.
        for i in (1..g.nodes.len()).rev() {
            let j = (rng.next() % ((i + 1) as u64)) as usize;
            g.nodes.swap(i, j);
        }
        let ext = external("x", &[rows, cols], dtype, &x);
        let result = check(&g, &ext, &OptimizationOptions::default());
        assert_eq!(
            result
                .report
                .cse_aliases
                .get("duplicate")
                .map(String::as_str),
            Some("base"),
            "case {case}"
        );
        assert_eq!(result.report.folds.len(), 1, "case {case}");
        assert_eq!(
            result.report.pruned_dead_nodes,
            vec!["dead", "different"],
            "case {case}"
        );
    }
}

#[test]
fn all_passes_disabled_still_canonicalizes_and_preserves_graph() {
    let g = graph(
        vec![input("x", &[2], FloatType::F64, Some(&[1., 2.]))],
        vec![
            plain("out", Operation::Mul, &["a", "b"]),
            plain("b", Operation::Add, &["x", "x"]),
            plain("a", Operation::Add, &["x", "x"]),
            plain("dead", Operation::Neg, &["x"]),
        ],
        &["out"],
    );
    let options = OptimizationOptions {
        dead_node_pruning: false,
        structural_cse: false,
        constant_folding: false,
        ..OptimizationOptions::default()
    };
    let result = check(&g, &TensorSet::new(), &options);
    assert_eq!(result.graph.nodes.len(), 4);
    assert!(result.report.pruned_dead_nodes.is_empty());
    assert!(result.report.folds.is_empty());
    assert!(result.report.cse_aliases.is_empty());
    assert_eq!(
        result
            .graph
            .nodes
            .iter()
            .map(|n| n.id.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "b", "dead", "out"]
    );
}

#[test]
fn folded_intermediate_requested_as_output_stays_under_original_name() {
    let g = graph(
        vec![input("x", &[], FloatType::F64, Some(&[2.]))],
        vec![
            plain("a", Operation::Add, &["x", "x"]),
            plain("b", Operation::Mul, &["a", "x"]),
        ],
        &["b", "a"],
    );
    let optimized = check(&g, &TensorSet::new(), &OptimizationOptions::default());
    assert!(optimized.graph.nodes.is_empty());
    assert_eq!(optimized.graph.outputs, vec!["b", "a"]);
    assert!(optimized
        .report
        .folds
        .iter()
        .all(|event| event.retained_in_graph));
    assert!(optimized.report.removed_unused_folded_constants.is_empty());
    let outputs = optimized
        .execute(&TensorSet::new(), &Limits::default())
        .unwrap()
        .outputs;
    assert_eq!(outputs["a"].data[0].value(), 4.);
    assert_eq!(outputs["b"].data[0].value(), 8.);
}

#[test]
fn pipeline_explicit_order_budget_convergence_and_real_output_parity() {
    use aixr_opt::{optimize_pipeline, Pass, PipelineOptions, Stop};
    let g = graph(
        vec![
            input("x", &[4], FloatType::F64, None),
            input("a", &[], FloatType::F64, Some(&[2.])),
            input("b", &[], FloatType::F64, Some(&[3.])),
        ],
        vec![
            plain("out", Operation::Add, &["p", "q"]),
            plain("p", Operation::Mul, &["x", "k"]),
            plain("q", Operation::Mul, &["x", "k"]),
            plain("k", Operation::Add, &["a", "b"]),
            plain("dead", Operation::Mul, &["x", "a"]),
        ],
        &["out"],
    );
    let l = Limits::default();
    let ext = external("x", &[4], FloatType::F64, &[-3., -0., 2., 7.]);
    let before = aixr_graph::execute(&g, &ext, &l).unwrap();
    let c = PipelineOptions {
        passes: vec![Pass::Prune, Pass::StructuralCse, Pass::ConstantFold],
        ..Default::default()
    };
    let optimized = optimize_pipeline(&g, &l, &c).unwrap();
    assert_eq!(optimized.report.stop, Stop::Converged);
    assert_eq!(optimized.report.stages.len(), 6);
    assert_eq!(
        optimized.report.stages[..3]
            .iter()
            .map(|s| s.pass)
            .collect::<Vec<_>>(),
        c.passes
    );
    assert!(optimized.report.final_scalar_work < optimized.report.initial_scalar_work);
    assert_eq!(optimized.graph.nodes.len(), 2);
    let after = optimized.execute(&ext, &l).unwrap();
    assert_output_parity(&before.outputs, &after.outputs);
    assert_eq!(
        after.outputs["out"]
            .data
            .iter()
            .map(|s| s.value().to_bits())
            .collect::<Vec<_>>(),
        [-30f64, -0., 20., 70.].map(f64::to_bits)
    );
    for (opts, stop) in [
        (
            PipelineOptions {
                max_rounds: 1,
                ..c.clone()
            },
            Stop::RoundLimit,
        ),
        (
            PipelineOptions {
                max_pass_runs: 1,
                ..c.clone()
            },
            Stop::PassLimit,
        ),
        (
            PipelineOptions {
                max_total_folding_work: 0,
                max_total_folded_bytes: 0,
                ..c.clone()
            },
            Stop::Converged,
        ),
    ] {
        let r = optimize_pipeline(&g, &l, &opts).unwrap();
        assert_eq!(r.report.stop, stop);
        assert!(r.report.charged_folding_work <= opts.max_total_folding_work);
        assert!(r.report.folded_payload_bytes <= opts.max_total_folded_bytes);
        assert_output_parity(&before.outputs, &r.execute(&ext, &l).unwrap().outputs);
    }
    assert!(optimize_pipeline(
        &g,
        &l,
        &PipelineOptions {
            passes: vec![Pass::Prune, Pass::Prune],
            ..c
        }
    )
    .is_err());
}

#[test]
fn expanded_exact_cse_clamp_bit_attributes_and_native_constant_folding() {
    // Same +/- zero bounds are not structurally identical; clamp's signed
    // zero behavior can be output-visible. Different operand order is never
    // canonicalized either.
    let l = Limits::default();
    let attrs = |lo: f64, hi: f64| Attributes {
        lo: Some(Scalar::Number(lo)),
        hi: Some(Scalar::Number(hi)),
        ..Default::default()
    };
    let g = graph(
        vec![
            input("x", &[3], FloatType::F64, None),
            input("c", &[3], FloatType::F64, Some(&[-2., 0., 2.])),
        ],
        vec![
            node("clamp1", Operation::Clamp, &["x"], attrs(-0., 2.)),
            node("clamp2", Operation::Clamp, &["x"], attrs(-0., 2.)),
            node("clamp3", Operation::Clamp, &["x"], attrs(0., 2.)),
            plain("max1", Operation::Maximum, &["clamp2", "clamp3"]),
            plain("max2", Operation::Maximum, &["clamp2", "clamp3"]),
            plain("v", Operation::Add, &["max1", "max2"]),
            plain("cmp", Operation::Greater, &["c", "c"]),
            node("const_clamp", Operation::Clamp, &["c"], attrs(-1., 1.)),
            plain("const_silu", Operation::Silu, &["const_clamp"]),
        ],
        &["clamp1", "v", "cmp", "const_silu"],
    );
    let ext = external("x", &[3], FloatType::F64, &[-0., 1., 3.]);
    let before = aixr_graph::execute(&g, &ext, &l).unwrap();
    let result = optimize(&g, &l, &OptimizationOptions::default()).unwrap();
    let after = result.execute(&ext, &l).unwrap();
    assert_output_parity(&before.outputs, &after.outputs);
    assert_eq!(result.report.cse_aliases["clamp2"], "clamp1");
    assert_eq!(result.report.cse_aliases["max2"], "max1");
    assert!(!result.report.cse_aliases.contains_key("clamp3"));
    assert!(result
        .report
        .folds
        .iter()
        .any(|f| f.node_id == "const_silu"));
    assert!(result.report.folds.iter().any(|f| f.node_id == "cmp"));
}
