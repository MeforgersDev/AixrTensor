use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{GraphGrad, Limits, SgdConfig, Trainer};
fn data(shape: &[usize], v: &[f64]) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        dtype: FloatType::F64,
        data: v.iter().copied().map(Scalar::Number).collect(),
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let g: Graph = serde_json::from_str(
        r#"{
      "version":1,
      "inputs":[{"id":"x","shape":[2,1,3,3],"dtype":"f64"},
                {"id":"w","shape":[1,1,2,2],"dtype":"f64"},
                {"id":"b","shape":[1],"dtype":"f64"},
                {"id":"target","shape":[2,1,2,2],"dtype":"f64"}],
      "nodes":[{"id":"pred","op":"conv2d","inputs":["x","w","b"]},
               {"id":"err","op":"sub","inputs":["pred","target"]},
               {"id":"sq","op":"mul","inputs":["err","err"]},
               {"id":"loss","op":"mean","inputs":["sq"],"attrs":{"axes":[0,1,2,3]}}],
      "outputs":["loss","pred"]}"#,
    )?;
    let mut x = vec![0.; 18];
    x[4] = 2.;
    let desired = [0.5, -0.25, 0.75, 1.];
    let mut target = Vec::new();
    for n in 0..2 {
        for r in 0..2 {
            for c in 0..2 {
                let base = n * 9 + r * 3 + c;
                target.push(
                    x[base] * desired[0]
                        + x[base + 1] * desired[1]
                        + x[base + 3] * desired[2]
                        + x[base + 4] * desired[3]
                        + 0.2,
                );
            }
        }
    }
    let ids = ["w".to_owned(), "b".to_owned()];
    let plan = || GraphGrad::compile(g.clone(), &ids, Limits::default());
    let parameters = TensorSet::from([
        ("w".into(), data(&[1, 1, 2, 2], &[0.; 4])),
        ("b".into(), data(&[1], &[0.])),
    ]);
    let feed = TensorSet::from([
        ("x".into(), data(&[2, 1, 3, 3], &x)),
        ("target".into(), data(&[2, 1, 2, 2], &target)),
    ]);
    let mut t = Trainer::new(
        plan()?,
        parameters,
        SgdConfig {
            learning_rate: 0.08,
            weight_decay: 0.,
        },
    )?;
    let initial = t.forward(&feed)?.output("loss")?.to_vec_f64()?[0];
    for _ in 0..100 {
        t.step(&feed, "loss")?;
    }
    let checkpoint = t.to_bytes()?;
    let mut resumed = Trainer::from_bytes(plan()?, &checkpoint)?;
    for _ in 100..500 {
        let a = t.step(&feed, "loss")?;
        let b = resumed.step(&feed, "loss")?;
        assert_eq!(a.loss.to_bits(), b.loss.to_bits());
    }
    assert_eq!(t.to_bytes()?, resumed.to_bytes()?);
    println!(
        "Conv graph MSE {initial:.12e} -> {:.12e}, params {:?}, {} checkpoint bytes, 400 exact resumed steps",
        t.forward(&feed)?.output("loss")?.to_vec_f64()?[0],
        t.parameters(),
        checkpoint.len()
    );
    Ok(())
}
