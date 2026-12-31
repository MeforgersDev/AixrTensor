//! Native checked F64 iterative matrix routines.
mod cg;
mod eigen;
pub use aixr_core::{DType, Error, Result, Tensor};
pub use cg::{conjugate_gradient, CgConfig, CgResult, CgStatus, LinearOperator, Preconditioner};
pub use eigen::{symmetric_eigen, EigenConfig, EigenResult};
fn err(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}
fn finite(x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(err("nonfinite intermediate"))
    }
}
fn zeros(n: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    v.resize(n, 0.);
    Ok(v)
}
fn values(t: &Tensor) -> Result<Vec<f64>> {
    if t.dtype() != DType::F64 {
        return Err(Error::DType("explicit F64 input required".into()));
    }
    let v = t.to_vec_f64()?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err(err("nonfinite input"));
    }
    Ok(v)
}
fn norm(v: &[f64]) -> Result<f64> {
    finite(v.iter().fold(0_f64, |s, &x| s.hypot(x)))
}
fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    a.iter()
        .zip(b)
        .try_fold(0., |s, (&x, &y)| finite(s + finite(x * y)?))
}
