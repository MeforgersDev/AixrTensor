//! Two native graph microbatches per update; AdamW state and all parameter
//! bits resume identically from the bounded data-only checkpoint.
use aixr_autograd::AdamWConfig;
use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{
    AccumulatingTrainer, AccumulationConfig, AccumulationLimits, GraphGrad, GraphOptimizer, Limits,
    Microbatch, TrainingCancellation,
};

fn data(shape: &[usize], values: &[f64]) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        dtype: FloatType::F64,
        data: values.iter().copied().map(Scalar::Number).collect(),
    }
}

fn compile() -> Result<GraphGrad, Box<dyn std::error::Error>> {
    let graph: Graph = serde_json::from_str(
        r#"{
      "version":1,
      "inputs":[
        {"id":"x","dtype":"f64","shape":[2,1]},
        {"id":"w","dtype":"f64","shape":[1,1]},
        {"id":"b","dtype":"f64","shape":[1]},
        {"id":"target","dtype":"f64","shape":[2,1]}
      ],
      "nodes":[
        {"id":"mm","op":"matmul","inputs":["x","w"]},
        {"id":"pred","op":"add","inputs":["mm","b"]},
        {"id":"diff","op":"sub","inputs":["pred","target"]},
        {"id":"sq","op":"mul","inputs":["diff","diff"]},
        {"id":"loss","op":"mean","inputs":["sq"],"attrs":{"axes":[0,1]}}
      ],
      "outputs":["loss","pred"]
    }"#,
    )?;
    Ok(GraphGrad::compile(
        graph,
        &["w".into(), "b".into()],
        Limits::default(),
    )?)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parameters: TensorSet = [
        ("w".into(), data(&[1, 1], &[0.])),
        ("b".into(), data(&[1], &[0.])),
    ]
    .into();
    let first: TensorSet = [
        ("x".into(), data(&[2, 1], &[-2., -1.])),
        ("target".into(), data(&[2, 1], &[-3., -1.])),
    ]
    .into();
    let second: TensorSet = [
        ("x".into(), data(&[2, 1], &[1., 2.])),
        ("target".into(), data(&[2, 1], &[3., 5.])),
    ]
    .into();
    let batches = [
        Microbatch {
            feed: &first,
            weight: 2.,
        },
        Microbatch {
            feed: &second,
            weight: 2.,
        },
    ];
    let mut model = AccumulatingTrainer::new(
        compile()?,
        parameters,
        AccumulationConfig {
            optimizer: GraphOptimizer::AdamW(AdamWConfig {
                learning_rate: 0.05,
                weight_decay: 0.,
                ..AdamWConfig::default()
            }),
            clip_global_norm: Some(1.),
        },
        AccumulationLimits::default(),
    )?;
    let cancel = TrainingCancellation::default();
    let mut resumed = None;
    let mut loss = f64::NAN;
    for i in 0..250 {
        let report = model.step(&batches, "loss", &cancel)?;
        loss = report.loss;
        if i == 0 || i == 249 {
            println!(
                "step {}: loss={:.9e}, microbatches={}, grad_norm={:.9e}, work={}",
                report.step,
                report.loss,
                report.statistics.microbatches,
                report.unclipped_gradient_norm,
                report.statistics.estimated_step_work
            );
        }
        if let Some(other) = &mut resumed {
            let other: &mut AccumulatingTrainer = other;
            other.step(&batches, "loss", &cancel)?;
            assert_eq!(other.to_bytes()?, model.to_bytes()?);
        }
        if i == 99 {
            let bytes = model.to_bytes()?;
            println!(
                "checkpoint: {} bytes at native step {}",
                bytes.len(),
                model.steps()
            );
            resumed = Some(AccumulatingTrainer::from_bytes(
                compile()?,
                &bytes,
                AccumulationLimits::default(),
            )?);
        }
    }
    assert!(loss < 1e-5, "native training failed to converge");
    let w = model.parameters()["w"].data[0].value();
    let b = model.parameters()["b"].data[0].value();
    println!("w={w:.9}, b={b:.9}; 150 checkpoint replay steps bit-identical");
    Ok(())
}
