use crate::fft::{transform_in_place, work};
use crate::{zeros, Complex, Direction, Result, SignalError, TransformConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvolutionMode {
    Full,
    /// Output length of the first input, starting at floor((kernel length-1)/2).
    Same,
    /// Only full-overlap output, length |lhs.len()-rhs.len()|+1.
    Valid,
}

/// Linear real convolution via zero-padded radix-2 FFT, no circular wrap.
pub fn convolve(
    lhs: &[f64],
    rhs: &[f64],
    mode: ConvolutionMode,
    config: TransformConfig,
) -> Result<Vec<f64>> {
    compute(lhs, rhs, mode, config, false)
}

/// Linear real cross-correlation. Full output lags -(rhs.len()-1)..lhs.len()-1,
/// equivalent to convolution of lhs and reversed rhs; modes slice that ordering.
pub fn correlate(
    lhs: &[f64],
    rhs: &[f64],
    mode: ConvolutionMode,
    config: TransformConfig,
) -> Result<Vec<f64>> {
    compute(lhs, rhs, mode, config, true)
}
fn compute(
    lhs: &[f64],
    rhs: &[f64],
    mode: ConvolutionMode,
    config: TransformConfig,
    reverse: bool,
) -> Result<Vec<f64>> {
    if lhs.is_empty() || rhs.is_empty() {
        return Err(SignalError::EmptySignal);
    }
    if lhs.iter().chain(rhs).any(|x| !x.is_finite()) {
        return Err(SignalError::NonfiniteInput);
    }
    let full = lhs
        .len()
        .checked_add(rhs.len() - 1)
        .ok_or(SignalError::ShapeOverflow)?;
    let n = full
        .checked_next_power_of_two()
        .ok_or(SignalError::ShapeOverflow)?;
    let terms = work(n)?
        .checked_mul(3)
        .and_then(|x| x.checked_add(n))
        .ok_or(SignalError::ShapeOverflow)?;
    config.require(terms)?;
    let mut a = zeros(n)?;
    let mut b = zeros(n)?;
    for (z, &x) in a.iter_mut().zip(lhs) {
        z.re = x;
    }
    for (i, &x) in rhs.iter().enumerate() {
        b[if reverse { rhs.len() - 1 - i } else { i }] = Complex::new(x, 0.0);
    }
    transform_in_place(&mut a, Direction::Forward)?;
    transform_in_place(&mut b, Direction::Forward)?;
    for (x, y) in a.iter_mut().zip(b) {
        *x = *x * y;
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err(SignalError::NonfiniteOutput);
    }
    transform_in_place(&mut a, Direction::Inverse)?;
    let (start, length) = match mode {
        ConvolutionMode::Full => (0, full),
        ConvolutionMode::Same => ((rhs.len() - 1) / 2, lhs.len()),
        ConvolutionMode::Valid => (
            lhs.len().min(rhs.len()) - 1,
            lhs.len().abs_diff(rhs.len()) + 1,
        ),
    };
    let mut result = Vec::new();
    result
        .try_reserve_exact(length)
        .map_err(|_| SignalError::Allocation)?;
    result.extend(a[start..start + length].iter().map(|z| z.re));
    Ok(result)
}
