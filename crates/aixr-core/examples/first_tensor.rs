//! A minimal native tensor computation for the repository quick start.
use aixr_core::{ops, Result, Tensor};

fn main() -> Result<()> {
    let a = Tensor::from_f32(vec![1., 2., 3., -1., 0., 2.], &[2, 3])?;
    let b = Tensor::from_f32(vec![2., -1., 0., 3., -2., 1.], &[3, 2])?;
    let bias = Tensor::from_f32(vec![5., -4.], &[2])?;
    let y = ops::relu(&ops::add(&ops::matmul(&a, &b)?, &bias)?)?;
    assert_eq!(y.shape(), &[2, 2]);
    assert_eq!(y.to_vec_f32()?, vec![1., 4., 0., 0.]);
    println!("{:?}: {:?}", y.shape(), y.to_vec_f32()?);
    Ok(())
}
