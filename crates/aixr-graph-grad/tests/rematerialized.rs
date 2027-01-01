use aixr_core::{DType, Tensor};
use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{GraphGrad, Limits, OutputSeed, RecomputeConfig, TrainingCancellation};
use serde_json::{Value, json};

fn data(shape: &[usize], values: Vec<f64>) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        dtype: FloatType::F64,
        data: values.into_iter().map(Scalar::Number).collect(),
    }
}
fn plan(n: usize, depth: usize) -> GraphGrad {
    let mut nodes = vec![
        json!({"id":"z","op":"mul","inputs":["p","x"]}),
        json!({"id":"start","op":"add","inputs":["z","s"]}),
    ];
    let mut prev = "start".to_owned();
    for i in 0..depth {
        let m = format!("m{i}");
        let a = format!("a{i}");
        let r = format!("r{i}");
        nodes.extend([
            json!({"id":m,"op":"mul","inputs":[prev,"decay"]}),
            json!({"id":a,"op":"add","inputs":[m,"x"]}),
            json!({"id":r,"op":"tanh","inputs":[a]}),
        ]);
        prev = r;
    }
    nodes.extend([
        json!({"id":"out","op":"add","inputs":[prev,"z"]}),
        json!({"id":"sq","op":"mul","inputs":["out","out"]}),
        json!({"id":"loss","op":"mean","inputs":["sq"],"attrs":{"axes":[0]}}),
        json!({"id":"other","op":"sum","inputs":[prev],"attrs":{"axes":[0]}}),
    ]);
    let input = json!({"version":1,"inputs":[
        {"id":"p","shape":[n],"dtype":"f64"},
        {"id":"x","shape":[n],"dtype":"f64"},
        {"id":"s","shape":[],"dtype":"f64"},
        {"id":"unused","shape":[],"dtype":"f64"},
        {"id":"decay","shape":[],"dtype":"f64","data":[0.9]}
    ],"nodes":Value::Array(nodes),"outputs":["loss","other"]});
    let graph: Graph = serde_json::from_value(input).unwrap();
    GraphGrad::compile(
        graph,
        &["p".into(), "s".into(), "unused".into()],
        Limits::default(),
    )
    .unwrap()
}
fn calc(p: &[f64], x: &[f64], s: f64, depth: usize) -> (f64, f64) {
    let mut loss = 0.;
    let mut other = 0.;
    for (&p, &x) in p.iter().zip(x) {
        let z = p * x;
        let mut r = z + s;
        for _ in 0..depth {
            r = (0.9 * r + x).tanh();
        }
        loss += (r + z).powi(2);
        other += r;
    }
    (loss / p.len() as f64, other)
}
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t * (1. + b.abs()), "{a:e} vs {b:e}")
}
#[test]
fn general_branch_shared_parameter_checkpoint_recomputation_reduces_actual_backing() {
    let n = 128;
    let depth = 28;
    let p = (0..n).map(|i| (i as f64 - 60.) / 100.).collect::<Vec<_>>();
    let x = (0..n)
        .map(|i| ((i % 31) as f64 - 15.) / 20.)
        .collect::<Vec<_>>();
    let s = 0.12;
    let values: TensorSet = [
        ("p".into(), data(&[n], p.clone())),
        ("x".into(), data(&[n], x.clone())),
        ("s".into(), data(&[], vec![s])),
        ("unused".into(), data(&[], vec![2.])),
    ]
    .into();
    let plan = plan(n, depth);
    let normal = plan.forward(&values).unwrap();
    let seed = Tensor::from_f64(vec![0.4], &[]).unwrap();
    let seeds = [
        OutputSeed {
            id: "loss",
            seed: None,
        },
        OutputSeed {
            id: "other",
            seed: Some(&seed),
        },
    ];
    let baseline = normal.backward(&seeds).unwrap();
    let baseline_bytes = normal.retained_activation_backing_bytes().unwrap();
    let config = RecomputeConfig {
        checkpoint_nodes: ["r6".into(), "r13".into(), "r20".into(), "z".into()].into(),
        ..Default::default()
    };
    let c = TrainingCancellation::default();
    let recomputed = plan
        .backward_recomputed(&values, &seeds, &config, &c)
        .unwrap();
    let independent = calc(&p, &x, s, depth);
    close(
        recomputed.outputs["loss"].data[0].value(),
        independent.0,
        1e-13,
    );
    close(
        recomputed.outputs["other"].data[0].value(),
        independent.1,
        1e-13,
    );
    for id in ["p", "s"] {
        let a = recomputed.gradients.trainable[id]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap();
        let b = baseline.trainable[id]
            .as_ref()
            .unwrap()
            .to_vec_f64()
            .unwrap();
        for (a, b) in a.iter().zip(b) {
            close(*a, b, 1e-12);
        }
    }
    assert!(recomputed.gradients.trainable["unused"].is_none());
    let objective = |p: &[f64], s: f64| {
        let (v, w) = calc(p, &x, s, depth);
        v + 0.4 * w
    };
    let derivative = recomputed.gradients.trainable["p"]
        .as_ref()
        .unwrap()
        .to_vec_f64()
        .unwrap();
    for i in [0, 1, 17, 61, 100, 127] {
        let (mut plus, mut minus) = (p.clone(), p.clone());
        plus[i] += 1e-6;
        minus[i] -= 1e-6;
        close(
            derivative[i],
            (objective(&plus, s) - objective(&minus, s)) / 2e-6,
            2e-8,
        );
    }
    let ds = recomputed.gradients.trainable["s"]
        .as_ref()
        .unwrap()
        .to_vec_f64()
        .unwrap()[0];
    close(
        ds,
        (objective(&p, s + 1e-6) - objective(&p, s - 1e-6)) / 2e-6,
        2e-8,
    );
    assert!(recomputed.statistics.recomputed_nodes > depth);
    assert!(recomputed.statistics.peak_activation_backing_bytes < baseline_bytes / 2);
    println!(
        "actual DAG activation backing store-all={} B, rematerialized peak={} B, retained checkpoints={} B, recomputed native nodes={}, reverse tapes={}",
        baseline_bytes,
        recomputed.statistics.peak_activation_backing_bytes,
        recomputed.statistics.retained_checkpoint_backing_bytes,
        recomputed.statistics.recomputed_nodes,
        recomputed.statistics.reverse_node_tapes
    );
    // Actual retained-byte cap and recomputation cap reject before
    // publishing a gradient result, plus cancellation.
    let small = RecomputeConfig {
        max_retained_activation_bytes: 16,
        ..config.clone()
    };
    assert!(
        plan.backward_recomputed(&values, &seeds, &small, &c)
            .is_err()
    );
    let zero = RecomputeConfig {
        max_recomputed_nodes: 0,
        ..config.clone()
    };
    assert!(
        plan.backward_recomputed(&values, &seeds, &zero, &c)
            .is_err()
    );
    let cancel = TrainingCancellation::default();
    cancel.cancel();
    assert!(
        plan.backward_recomputed(&values, &seeds, &config, &cancel)
            .is_err()
    );
}

#[test]
fn storage_alias_measurement_and_zero_extent_dag() {
    let p = Tensor::from_f64(vec![1., 2.], &[2, 1]).unwrap();
    let a = p.broadcast_to(&[2, 3]).unwrap();
    let b = p.transpose(0, 1).unwrap();
    let own = Tensor::ones(&[1], DType::F32).unwrap();
    assert_eq!(
        Tensor::unique_storage_bytes([&p, &a, &b, &own]).unwrap(),
        20
    );
    let graph: Graph = serde_json::from_value(json!({"version":1,
        "inputs":[{"id":"p","shape":[1,0],"dtype":"f64"}],
        "nodes":[{"id":"b","op":"broadcast_to","inputs":["p"],"attrs":{"shape":[3,0]}},
            {"id":"q","op":"mul","inputs":["b","b"]},
            {"id":"loss","op":"sum","inputs":["q"],"attrs":{"axes":[0,1]}}],
        "outputs":["loss"]}))
    .unwrap();
    let plan = GraphGrad::compile(graph, &["p".into()], Limits::default()).unwrap();
    let values = [("p".into(), data(&[1, 0], vec![]))].into();
    let normal = plan
        .forward(&values)
        .unwrap()
        .backward_scalar("loss")
        .unwrap();
    let result = plan
        .backward_recomputed(
            &values,
            &[OutputSeed {
                id: "loss",
                seed: None,
            }],
            &Default::default(),
            &Default::default(),
        )
        .unwrap();
    assert_eq!(normal.trainable["p"].as_ref().unwrap().numel(), 0);
    assert_eq!(result.gradients.trainable["p"].as_ref().unwrap().numel(), 0);
}

#[test]
fn disk_and_hybrid_activation_leases_native_backward() {
    use aixr_graph_grad::OffloadConfig;
    let parent = std::env::temp_dir().join(format!("aixr-offload-test-{}", std::process::id()));
    std::fs::create_dir(&parent).unwrap();
    let n = 29;
    let depth = 7;
    let p = (0..n).map(|i| (i as f64 - 14.) / 20.).collect::<Vec<_>>();
    let x = (0..n)
        .map(|i| ((i % 11) as f64 - 5.) / 8.)
        .collect::<Vec<_>>();
    let s = 0.12;
    let values: TensorSet = [
        ("p".into(), data(&[n], p.clone())),
        ("x".into(), data(&[n], x.clone())),
        ("s".into(), data(&[], vec![s])),
        ("unused".into(), data(&[], vec![2.])),
    ]
    .into();
    let model = plan(n, depth);
    let seed = Tensor::from_f64(vec![0.4], &[]).unwrap();
    let seeds = [
        OutputSeed {
            id: "loss",
            seed: None,
        },
        OutputSeed {
            id: "other",
            seed: Some(&seed),
        },
    ];
    let baseline = model.forward(&values).unwrap().backward(&seeds).unwrap();
    let cancel = TrainingCancellation::default();
    let mut config = OffloadConfig {
        directory: parent.clone(),
        max_ram_bytes: 0,
        max_disk_bytes: 1 << 20,
        max_transfer_bytes: 1 << 22,
        max_working_bytes: 1 << 16,
        max_saved_values: 1000,
    };
    let objective = |p: &[f64], s: f64| {
        let (a, b) = calc(p, &x, s, depth);
        a + 0.4 * b
    };
    let mut comparisons = 0;
    for ram in [0, 1024, usize::MAX] {
        config.max_ram_bytes = ram;
        let result = model
            .backward_offloaded(&values, &seeds, &config, &cancel)
            .unwrap();
        if ram == 0 {
            assert_eq!(result.statistics.ram_saved, 0);
        }
        if ram == usize::MAX {
            assert_eq!(result.statistics.disk_saved, 0);
        } else {
            assert!(result.statistics.disk_saved > 0);
            assert!(result.statistics.read_bytes > result.statistics.written_bytes);
        }
        for id in ["p", "s"] {
            let a = result.gradients.trainable[id]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap();
            let b = baseline.trainable[id]
                .as_ref()
                .unwrap()
                .to_vec_f64()
                .unwrap();
            for (i, (av, bv)) in a.iter().zip(b).enumerate() {
                close(*av, bv, 1e-13);
                let h = 1e-6;
                let derivative = if id == "p" {
                    let mut plus = p.clone();
                    plus[i] += h;
                    let mut minus = p.clone();
                    minus[i] -= h;
                    (objective(&plus, s) - objective(&minus, s)) / (2. * h)
                } else {
                    (objective(&p, s + h) - objective(&p, s - h)) / (2. * h)
                };
                close(*av, derivative, 1e-8);
                comparisons += 1;
            }
        }
        assert!(result.gradients.trainable["unused"].is_none());
        println!("RAM budget {ram}: {:?}", result.statistics);
        assert_eq!(std::fs::read_dir(&parent).unwrap().count(), 0);
    }
    config.max_ram_bytes = 0;
    config.max_transfer_bytes = 10;
    assert!(
        model
            .backward_offloaded(&values, &seeds, &config, &cancel)
            .is_err()
    );
    assert_eq!(std::fs::read_dir(&parent).unwrap().count(), 0);
    config.max_transfer_bytes = 1 << 22;
    config.max_working_bytes = 16;
    assert!(
        model
            .backward_offloaded(&values, &seeds, &config, &cancel)
            .is_err()
    );
    assert_eq!(std::fs::read_dir(&parent).unwrap().count(), 0);
    cancel.cancel();
    assert!(
        model
            .backward_offloaded(&values, &seeds, &config, &cancel)
            .is_err()
    );
    assert_eq!(std::fs::read_dir(&parent).unwrap().count(), 0);
    std::fs::remove_dir(&parent).unwrap();
    println!("{comparisons} exact native gradient and independent finite difference comparisons");
}

#[test]
fn offloaded_noncontiguous_graph_vjp_matches_independent_scatter_gradient() {
    use aixr_graph_grad::OffloadConfig;
    let parent = std::env::temp_dir().join(format!("aixr-offload-view-{}", std::process::id()));
    std::fs::create_dir(&parent).unwrap();
    let mut checked = 0;
    for rows in 2..6 {
        for cols in 3..9 {
            let graph:Graph=serde_json::from_value(json!({"version":1,"inputs":[
                {"id":"p","shape":[rows,cols],"dtype":"f32"},
                {"id":"bias","shape":[],"dtype":"f32"}
            ],"nodes":[
                {"id":"t","op":"transpose","inputs":["p"],"attrs":{"axes":[0,1]}},
                {"id":"s","op":"slice","inputs":["t"],"attrs":{"axis":0,"start":1,"end":cols,"step":2}},
                {"id":"b","op":"broadcast_to","inputs":["bias"],"attrs":{"shape":[cols/2,rows]}},
                {"id":"a","op":"add","inputs":["s","b"]},
                {"id":"q","op":"mul","inputs":["a","a"]},
                {"id":"loss","op":"sum","inputs":["q"],"attrs":{"axes":[0,1]}}
            ],"outputs":["loss"]})).unwrap();
            let model =
                GraphGrad::compile(graph, &["p".into(), "bias".into()], Limits::default()).unwrap();
            let p = (0..rows * cols).map(|i| i as f64 / 8.).collect::<Vec<_>>();
            let bias = 0.25;
            let vals: TensorSet = [
                (
                    "p".into(),
                    TensorData {
                        shape: vec![rows, cols],
                        dtype: FloatType::F32,
                        data: p.iter().copied().map(Scalar::Number).collect(),
                    },
                ),
                (
                    "bias".into(),
                    TensorData {
                        shape: vec![],
                        dtype: FloatType::F32,
                        data: vec![Scalar::Number(bias)],
                    },
                ),
            ]
            .into();
            let cfg = OffloadConfig {
                directory: parent.clone(),
                max_ram_bytes: 0,
                max_disk_bytes: 65536,
                max_transfer_bytes: 1 << 20,
                max_working_bytes: 65536,
                max_saved_values: 32,
            };
            let result = model
                .backward_offloaded(
                    &vals,
                    &[OutputSeed {
                        id: "loss",
                        seed: None,
                    }],
                    &cfg,
                    &TrainingCancellation::default(),
                )
                .unwrap();
            let expected = p
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if i % cols % 2 == 1 {
                        2. * (v + bias)
                    } else {
                        0.
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(
                result.gradients.trainable["p"]
                    .as_ref()
                    .unwrap()
                    .to_vec_f64()
                    .unwrap(),
                expected
            );
            assert_eq!(
                result.gradients.trainable["bias"]
                    .as_ref()
                    .unwrap()
                    .to_vec_f64()
                    .unwrap(),
                [expected.iter().sum::<f64>()]
            );
            checked += expected.len() + 1;
            assert_eq!(std::fs::read_dir(&parent).unwrap().count(), 0);
        }
    }
    std::fs::remove_dir(parent).unwrap();
    println!("{checked} exact independent F32 scatter and broadcast gradients");
}
