use aixr_core::Tensor;
use aixr_formula_compiler::{
    parse_formula, CompileOptions, InputSpec, Interval, Limits, Result, Type, Value,
};

fn main() -> Result<()> {
    let limits = Limits::default();
    let spec = parse_formula(
        "(x*x+y)*(x*x+y)+log(y); x*x+y",
        vec![
            InputSpec::new("x", Type::F64),
            InputSpec::new("y", Type::F64).bounded(Interval::new(0.1, 10.)?),
        ],
        limits,
    )?;
    let base = spec.compile(
        CompileOptions {
            cse: false,
            constant_fold: false,
            ..Default::default()
        },
        limits,
    )?;
    let compiled = spec.compile(Default::default(), limits)?;
    let inputs = [Value::f64(2.), Value::f64(3.)];
    let output = compiled.evaluate(&inputs)?;
    assert_eq!(output, base.evaluate(&inputs)?);
    let jvp = compiled.jvp(&inputs, &[Some(Value::f64(1.)), None])?;
    let vjp = compiled.vjp(&inputs, &[Some(Value::f64(1.)), Some(Value::f64(0.5))])?;
    println!("native formula outputs = {output:?}");
    println!(
        "instruction counts: {} -> {}, CSE hits {}",
        base.stats().executable_nodes,
        compiled.stats().executable_nodes,
        compiled.stats().cse_hits
    );
    println!("JVP direction (1,0): {:?}", jvp.tangents);
    println!("VJP seed (1,0.5): {:?}", vjp.input_gradients);
    let x = Tensor::from_f64(vec![1., 2., 3.], &[3])?;
    let y = Tensor::from_f64(vec![2., 3., 4.], &[3])?;
    let tensors = compiled.evaluate_tensors(&[x, y])?;
    println!(
        "native pointwise Tensor outputs {:?}",
        tensors
            .iter()
            .map(Tensor::to_vec_f64)
            .collect::<aixr_core::Result<Vec<_>>>()?
    );
    Ok(())
}
