use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{GraphGrad, Limits, SgdConfig, Trainer};
fn data(shape: &[usize], v: &[f64]) -> TensorData {
    TensorData {
        dtype: FloatType::F64,
        shape: shape.to_vec(),
        data: v.iter().copied().map(Scalar::Number).collect(),
    }
}
fn model() -> Result<Graph, serde_json::Error> {
    serde_json::from_str(
        r#"{
        "version":1,
        "inputs":[{"id":"x","shape":[4,1],"dtype":"f64"},
                  {"id":"w","shape":[1,1],"dtype":"f64"},
                  {"id":"b","shape":[1],"dtype":"f64"},
                  {"id":"target","shape":[4,1],"dtype":"f64"}],
        "nodes":[{"id":"mm","op":"matmul","inputs":["x","w"]},
                 {"id":"pred","op":"add","inputs":["mm","b"]},
                 {"id":"error","op":"sub","inputs":["pred","target"]},
                 {"id":"square","op":"mul","inputs":["error","error"]},
                 {"id":"loss","op":"mean","inputs":["square"],"attrs":{"axes":[0,1]}}],
        "outputs":["loss","pred"]}"#,
    )
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ids = ["w".to_owned(), "b".to_owned()];
    let plan = GraphGrad::compile(model()?, &ids, Limits::default())?;
    let p: TensorSet = [
        ("w".into(), data(&[1, 1], &[0.])),
        ("b".into(), data(&[1], &[0.])),
    ]
    .into();
    let feed: TensorSet = [
        ("x".into(), data(&[4, 1], &[-2., -1., 1., 2.])),
        ("target".into(), data(&[4, 1], &[-3., -1., 3., 5.])),
    ]
    .into();
    let mut t = Trainer::new(
        plan,
        p,
        SgdConfig {
            learning_rate: 0.1,
            weight_decay: 0.,
        },
    )?;
    let start = t.forward(&feed)?.output("loss")?.to_vec_f64()?[0];
    for _ in 0..40 {
        t.step(&feed, "loss")?;
    }
    let checkpoint = t.to_bytes()?;
    let mut resumed = Trainer::from_bytes(
        GraphGrad::compile(model()?, &ids, Limits::default())?,
        &checkpoint,
    )?;
    for _ in 40..100 {
        let a = t.step(&feed, "loss")?;
        let b = resumed.step(&feed, "loss")?;
        assert_eq!(a.loss.to_bits(), b.loss.to_bits());
    }
    assert_eq!(t.to_bytes()?, resumed.to_bytes()?);
    let loss = t.forward(&feed)?.output("loss")?.to_vec_f64()?[0];
    println!(
        "Graph native SGD {start:.12e} -> {loss:.12e}, parameters {:?}; {} checkpoint bytes, exact resumed 60 steps",
        t.parameters(),
        checkpoint.len()
    );
    Ok(())
}
