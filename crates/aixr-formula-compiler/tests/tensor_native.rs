use aixr_core::{DType, Tensor};
use aixr_formula_compiler::{parse_formula, InputSpec, Interval, Limits, Result, Type};

#[test]
fn native_pointwise_tensor_noncontiguous_logical_order_and_dtype() -> Result<()> {
    let inputs = vec![
        InputSpec::new("x", Type::F32),
        InputSpec::new("y", Type::F32),
    ];
    let p = parse_formula("select(x>0f32,x*y,-x);f64(x+y)", inputs, Limits::default())?
        .compile(Default::default(), Limits::default())?;
    let x = Tensor::from_f32(vec![1., -4., 2., 5., -3., 6.], &[3, 2])?.transpose(0, 1)?;
    let y = Tensor::from_f32(vec![2., 3., 4., 5., 6., 7.], &[2, 3])?;
    let outputs = p.evaluate_tensors(&[x, y])?;
    assert_eq!(outputs[0].dtype(), DType::F32);
    assert_eq!(outputs[0].shape(), &[2, 3]);
    assert_eq!(outputs[0].to_vec_f32()?, vec![2., 6., 3., 4., 30., 42.]);
    assert_eq!(outputs[1].dtype(), DType::F64);
    assert_eq!(outputs[1].to_vec_f64()?, vec![3., 5., 1., 1., 11., 13.]);
    Ok(())
}

#[test]
fn tensor_scalar_empty_and_constant_shape_native_storage() -> Result<()> {
    let p = parse_formula(
        "x*x+1",
        vec![InputSpec::new("x", Type::F64)],
        Limits::default(),
    )?
    .compile(Default::default(), Limits::default())?;
    let scalar = Tensor::from_f64(vec![3.], &[])?;
    assert_eq!(p.evaluate_tensors(&[scalar])?[0].to_vec_f64()?, vec![10.]);
    let empty = Tensor::zeros(&[2, 0, 3], DType::F64)?;
    let o = p.evaluate_tensors(&[empty])?;
    assert_eq!(o[0].shape(), &[2, 0, 3]);
    assert!(o[0].to_vec_f64()?.is_empty());
    let c = parse_formula("2f32*3f32", vec![], Limits::default())?
        .compile(Default::default(), Limits::default())?;
    let out = c.evaluate_tensors_with_shape(&[], &[2, 2])?;
    assert_eq!(out[0].dtype(), DType::F32);
    assert_eq!(out[0].to_vec_f32()?, vec![6.; 4]);
    Ok(())
}

#[test]
fn tensor_invalid_dtype_shape_bool_result_and_row_domain_fail() -> Result<()> {
    let input = InputSpec::new("x", Type::F64).bounded(Interval::new(1., 3.)?);
    let p = parse_formula("log(x)", vec![input], Limits::default())?
        .compile(Default::default(), Limits::default())?;
    let good = Tensor::from_f64(vec![1., 2.], &[2])?;
    let out = p.evaluate_tensors(std::slice::from_ref(&good))?;
    assert_eq!(out[0].to_vec_f64()?, vec![0., 2.0f64.ln()]);
    assert!(p
        .evaluate_tensors(&[Tensor::from_f64(vec![1., 0.], &[2])?])
        .is_err());
    assert!(p
        .evaluate_tensors(&[Tensor::from_f32(vec![1., 2.], &[2])?])
        .is_err());
    assert!(p.evaluate_tensors_with_shape(&[good], &[1, 2]).is_err());
    let b = parse_formula(
        "x>0",
        vec![InputSpec::new("x", Type::F64)],
        Limits::default(),
    )?
    .compile(Default::default(), Limits::default())?;
    assert!(b
        .evaluate_tensors(&[Tensor::from_f64(vec![1.], &[1])?])
        .is_err());
    Ok(())
}
