use aixr_formula_compiler::{CompileOptions, InputSpec, Limits, Type, parse_formula};
use aixr_formula_numeric::{
    NumericFormula, NumericLimits,
    experiments::{sigmoid_gate, softsign},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let f = parse_formula(
        "powi(x,3)-2*x*y-powi(y,6)",
        vec![
            InputSpec::new("x", Type::F64),
            InputSpec::new("y", Type::F64),
        ],
        Limits::default(),
    )?
    .compile(CompileOptions::default(), Limits::default())?;
    let numeric = NumericFormula::new(&f, NumericLimits::default())?;
    let r = numeric.directional(&[1., 2.], &[3., -1.], &[1.])?;
    let d = numeric.dense(&[1., 2.], &[1.])?;
    println!(
        "value {}, gradient {:?}, Hessian {:?}, HVP {:?}, directional curvature {}",
        r.objective, r.gradient, d.hessian, r.hvp, r.second_directional
    );
    for x in [-20., -3., -0.5, 0.5, 3., 20.] {
        println!(
            "x={x}: softsign {:?}, sigmoid gate {:?}",
            softsign(x)?,
            sigmoid_gate(x)?
        );
    }
    Ok(())
}
