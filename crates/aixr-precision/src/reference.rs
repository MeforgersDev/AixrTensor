//! Independent row/column/contracting-axis scalar reference calculations.
//! These functions never invoke the tiled compact kernel or tensor operators.
use crate::{
    error::{mul, reserve},
    PrecisionError, Result,
};

fn validate<T>(a: &[T], b: &[T], m: usize, n: usize, k: usize) -> Result<usize> {
    let left = mul(m, k, "reference left length")?;
    let right = mul(k, n, "reference right length")?;
    if a.len() != left || b.len() != right {
        return Err(PrecisionError::Shape(format!(
            "reference matmul needs {left}/{right} values, got {}/{}",
            a.len(),
            b.len()
        )));
    }
    mul(m, n, "reference output length")
}

/// Independent FP32 scalar product; use decoded target operands to verify
/// the compact kernel's exact accumulation behavior.
pub fn reference_matmul_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let len = validate(a, b, m, n, k)?;
    let mut out = reserve(len)?;
    if len == 0 {
        return Ok(out);
    }
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0_f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            out.push(acc);
        }
    }
    Ok(out)
}

/// Independent F64 scalar reference on original input values; useful for
/// estimating error attributable to storage and FP32 accumulation.
pub fn reference_matmul_f64(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f64>> {
    let len = validate(a, b, m, n, k)?;
    let mut out = reserve(len)?;
    if len == 0 {
        return Ok(out);
    }
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            out.push(acc);
        }
    }
    Ok(out)
}
