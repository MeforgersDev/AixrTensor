//! Small single-sequence decoder-only inference and native causal training.
//! F32/F64 inference; F64 training. No model-format compatibility implied.
mod model;
mod numeric;
mod session;
pub mod training;
pub use model::{Config, LayerWeights, Model, Weights};
pub use numeric::Real;
pub use session::Session;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Shape(&'static str),
    Overflow,
    Limit,
    Allocation,
    Token(usize),
    Nonfinite,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn zeros<T: Real>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize(n, T::zero());
    Ok(v)
}
