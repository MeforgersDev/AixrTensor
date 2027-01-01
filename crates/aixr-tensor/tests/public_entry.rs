use aixr_tensor::{build_features, prelude::*};

#[test]
fn native_tensor_type_and_result_identity() -> Result<()> {
    let x = Tensor::from_f64(vec![1., 2., 3., 4.], &[2, 2])?;
    let original: aixr_tensor::core::Tensor = x.clone();
    assert_eq!(
        ops::matmul(&original, &x)?.to_vec_f64()?,
        vec![7., 10., 15., 22.]
    );
    let features = build_features();
    assert_eq!(features.math, cfg!(feature = "math"));
    assert_eq!(features.graph, cfg!(feature = "graph"));
    assert_eq!(features.grad, cfg!(feature = "grad"));
    assert_eq!(features.vulkan, cfg!(feature = "vulkan"));
    assert!(!features.runtime || features.graph);
    assert!(!features.model || features.formats);
    assert!(!features.training || features.grad);
    Ok(())
}

#[cfg(feature = "math")]
#[test]
fn public_math_consumes_the_same_tensor() -> Result<()> {
    use aixr_tensor::math::linalg::{SymmetricEigen, SymmetricEigenOptions};
    let x = Tensor::from_f64(vec![3., 1., 1., 3.], &[2, 2])?;
    let f = SymmetricEigen::factor(&x, SymmetricEigenOptions::default())?;
    assert!((f.eigenvalues()[0] - 2.).abs() < 1e-14);
    assert!((f.eigenvalues()[1] - 4.).abs() < 1e-14);
    let q: Tensor = f.eigenvectors()?;
    assert_eq!(q.shape(), &[2, 2]);
    Ok(())
}
