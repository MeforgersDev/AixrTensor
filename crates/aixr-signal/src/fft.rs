use crate::{zeros, Complex, Result, SignalError};
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Forward,
    Inverse,
}
impl Direction {
    fn sign(self) -> f64 {
        match self {
            Self::Forward => -1.0,
            Self::Inverse => 1.0,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    Identity,
    Radix2,
    DirectDft,
}

/// Limit on butterfly or direct DFT terms per transform call.
/// This bounds arithmetic work, not runtime or peak memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransformConfig {
    pub max_terms: usize,
}
impl Default for TransformConfig {
    fn default() -> Self {
        Self {
            max_terms: 100_000_000,
        }
    }
}
impl TransformConfig {
    pub(crate) fn require(self, terms: usize) -> Result<()> {
        if terms > self.max_terms {
            Err(SignalError::WorkLimit)
        } else {
            Ok(())
        }
    }
}

pub(crate) fn algorithm(n: usize) -> Algorithm {
    if n <= 1 {
        Algorithm::Identity
    } else if n.is_power_of_two() {
        Algorithm::Radix2
    } else {
        Algorithm::DirectDft
    }
}
pub(crate) fn work(n: usize) -> Result<usize> {
    match algorithm(n) {
        Algorithm::Identity => Ok(0),
        Algorithm::Radix2 => (n / 2)
            .checked_mul(n.ilog2() as usize)
            .ok_or(SignalError::ShapeOverflow),
        Algorithm::DirectDft => n.checked_mul(n).ok_or(SignalError::ShapeOverflow),
    }
}

/// Forward uses exp(-2πikn/N); inverse uses positive sign and 1/N normalization.
/// Empty and singleton input are identity. Rejects nonfinite input and output.
pub fn transform(
    input: &[Complex],
    direction: Direction,
    config: TransformConfig,
) -> Result<(Vec<Complex>, Algorithm)> {
    config.require(work(input.len())?)?;
    if !input.iter().all(|x| x.is_finite()) {
        return Err(SignalError::NonfiniteInput);
    }
    let mut result = zeros(input.len())?;
    result.copy_from_slice(input);
    transform_in_place(&mut result, direction)?;
    Ok((result, algorithm(input.len())))
}

pub(crate) fn transform_in_place(data: &mut [Complex], direction: Direction) -> Result<()> {
    let n = data.len();
    match algorithm(n) {
        Algorithm::Identity => {}
        Algorithm::Radix2 => radix2(data, direction),
        Algorithm::DirectDft => direct(data, direction)?,
    }
    if direction == Direction::Inverse && n > 1 {
        let scale = 1.0 / n as f64;
        for item in data.iter_mut() {
            *item = item.scale(scale);
        }
    }
    if !data.iter().all(|x| x.is_finite()) {
        return Err(SignalError::NonfiniteOutput);
    }
    Ok(())
}

fn radix2(data: &mut [Complex], direction: Direction) {
    let n = data.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n / 2;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let mut width = 2;
    loop {
        let half = width / 2;
        // Recompute the unit phase rather than accumulating phase recurrence error.
        for k in 0..half {
            let w = Complex::cis(direction.sign() * TAU * (k as f64) / (width as f64));
            for block in data.chunks_exact_mut(width) {
                let a = block[k];
                let b = block[k + half] * w;
                block[k] = a + b;
                block[k + half] = a - b;
            }
        }
        if width == n {
            break;
        }
        width *= 2; // width < n, both powers of two.
    }
}

fn direct(data: &mut [Complex], direction: Direction) -> Result<()> {
    let n = data.len();
    let mut out = zeros(n)?;
    for (k, value) in out.iter_mut().enumerate() {
        for (j, item) in data.iter().enumerate() {
            // Calculate phase modulo n in integer arithmetic to prevent unbounded angle growth.
            let phase = ((k as u128 * j as u128) % n as u128) as f64;
            *value += *item * Complex::cis(direction.sign() * TAU * phase / n as f64);
        }
    }
    data.copy_from_slice(&out);
    Ok(())
}
