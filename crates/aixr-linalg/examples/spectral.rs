use aixr_linalg::{Result, SymmetricEigen, SymmetricEigenOptions, Tensor, Tolerance};

fn main() -> Result<()> {
    let a = Tensor::from_f64(vec![4., 1., 1., 3.], &[2, 2])?;
    let factor = SymmetricEigen::factor(&a, SymmetricEigenOptions::default())?;
    println!("Eigenvalues: {:?}", factor.eigenvalues());
    let root = factor.psd_sqrt(Tolerance::default(), 1_000)?;
    println!("Principal square root: {:?}", root.to_vec_f64()?);
    Ok(())
}
