//! Checked native F64 dense linear algebra. Input must be explicitly cast to F64.
//! All factorization and solution intermediates are checked for finiteness.
mod chol;
mod lu;
mod pivoted_qr;
mod qr;
mod svd;
mod symmetric_eigen;
mod triangular;
pub use aixr_core::{DType, Error, Result, Tensor};
pub use chol::Cholesky;
pub use lu::{LogDet, Lu};
pub use pivoted_qr::PivotedQr;
pub use qr::Qr;
pub use svd::{least_squares_min_norm, pseudo_inverse, Svd, SvdOptions};
pub use symmetric_eigen::{
    batched_symmetric_eigen, BatchedEigenOptions, BatchedSymmetricEigen, SymmetricEigen,
    SymmetricEigenOptions,
};
pub use triangular::{triangular_solve, Triangle};

/// A pivot is numerically unacceptable when |pivot| <= abs + rel*scale.
/// Scale is the maximum absolute input entry (not the current pivot).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance {
    pub absolute: f64,
    pub relative: f64,
}
impl Default for Tolerance {
    fn default() -> Self {
        Self {
            absolute: 0.,
            relative: 32. * f64::EPSILON,
        }
    }
}
impl Tolerance {
    pub const EXACT: Self = Self {
        absolute: 0.,
        relative: 0.,
    };
    fn threshold(self, scale: f64) -> Result<f64> {
        if !self.absolute.is_finite()
            || !self.relative.is_finite()
            || self.absolute < 0.
            || self.relative < 0.
        {
            return Err(Error::InvalidArgument(
                "invalid factorization tolerance".into(),
            ));
        }
        finite(self.absolute + self.relative * scale)
    }
}
fn invalid(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}
fn finite(x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(invalid("nonfinite linear algebra intermediate"))
    }
}
fn zeros(n: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    v.resize(n, 0.);
    Ok(v)
}
fn area(m: usize, n: usize) -> Result<usize> {
    m.checked_mul(n).ok_or(Error::Overflow)
}
fn data(t: &Tensor) -> Result<Vec<f64>> {
    if t.dtype() != DType::F64 {
        return Err(Error::DType(
            "linear algebra requires explicit F64 input".into(),
        ));
    }
    let v = t.to_vec_f64()?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err(invalid("matrix contains NaN or infinity"));
    }
    Ok(v)
}
fn matrix(t: &Tensor) -> Result<(usize, usize, Vec<f64>)> {
    let &[m, n] = t.shape() else {
        return Err(Error::Shape("expected rank-two matrix".into()));
    };
    Ok((m, n, data(t)?))
}
fn rhs(t: &Tensor, rows: usize) -> Result<(usize, bool, Vec<f64>)> {
    let (r, n, vec) = match *t.shape() {
        [r] => (r, 1, true),
        [r, n] => (r, n, false),
        _ => return Err(Error::Shape("expected vector or matrix RHS".into())),
    };
    if r != rows {
        return Err(Error::Shape("RHS row count differs".into()));
    }
    Ok((n, vec, data(t)?))
}
fn output(v: Vec<f64>, r: usize, c: usize, vector: bool) -> Result<Tensor> {
    if vector {
        Tensor::from_f64(v, &[r])
    } else {
        Tensor::from_f64(v, &[r, c])
    }
}
fn scale(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0., f64::max)
}
