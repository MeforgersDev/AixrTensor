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
