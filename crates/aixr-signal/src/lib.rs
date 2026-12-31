//! Native checked complex signal transforms using f64 arithmetic.
mod complex;
mod convolution;
mod fft;
mod tensor;

pub use complex::Complex;
pub use convolution::{convolve, correlate, ConvolutionMode};
pub use fft::{transform, Algorithm, Direction, TransformConfig};
pub use tensor::ComplexTensor;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SignalError {
    ShapeOverflow,
    LengthMismatch { expected: usize, actual: usize },
    InvalidAxis { axis: usize, rank: usize },
    DuplicateAxis(usize),
    NonfiniteInput,
    NonfiniteOutput,
    Allocation,
    WorkLimit,
    EmptySignal,
    Core(String),
}
impl std::fmt::Display for SignalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for SignalError {}
pub type Result<T> = std::result::Result<T, SignalError>;

fn zeros(n: usize) -> Result<Vec<Complex>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .map_err(|_| SignalError::Allocation)?;
    data.resize(n, Complex::ZERO);
    Ok(data)
}
