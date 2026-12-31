//! Independent scalar F64 implementations operating on ordinary slices.
//!
//! Reference arithmetic never calls aixr-core operations. Indexing loops
//! are intentionally straightforward and independent of candidate tiling,
//! shape/layout helpers, broadcasting and reduction kernels.

use crate::{checked_mul, reserve, BenchError, Result};

fn expect_size(name: &str, data: &[f64], expected: usize) -> Result<()> {
    if data.len() != expected {
        return Err(BenchError::InvalidConfig(format!(
            "{name} has {} elements, expected {expected}",
            data.len()
        )));
    }
    Ok(())
}

/// Scalar reference for contiguous rank-two A[m,k] and B[k,n].
/// Output is row-major [m,n], with a zero sum for k=0.
pub fn matmul_f64(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Result<Vec<f64>> {
    expect_size("matmul A", a, checked_mul(m, k)?)?;
    expect_size("matmul B", b, checked_mul(k, n)?)?;
    let len = checked_mul(m, n)?;
    let mut out = reserve(len)?;
    if len == 0 {
        return Ok(out);
    }
    for row in 0..m {
        for column in 0..n {
            let mut value = 0.0_f64;
            for p in 0..k {
                value += a[row * k + p] * b[p * n + column];
            }
            out.push(value);
        }
    }
    Ok(out)
}

/// Row-wise last-axis sum of a contiguous rank-two tensor.
/// An empty reduction has the additive identity 0.0.
pub fn row_sum_f64(input: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>> {
    expect_size("row sum input", input, checked_mul(rows, cols)?)?;
    let mut out = reserve(rows)?;
    for row in 0..rows {
        let start = row * cols;
        let mut value = 0.0_f64;
        for &item in &input[start..start + cols] {
            value += item;
        }
        out.push(value);
    }
    Ok(out)
}

/// F64 scalar reference for relu((a + b) * c).
/// NaNs propagate (rather than being silently replaced by zero).
pub fn elementwise_chain_f64(a: &[f64], b: &[f64], c: &[f64]) -> Result<Vec<f64>> {
    expect_size("elementwise B", b, a.len())?;
    expect_size("elementwise C", c, a.len())?;
    let mut out = reserve(a.len())?;
    for i in 0..a.len() {
        let x = (a[i] + b[i]) * c[i];
        out.push(if x.is_nan() { x } else { x.max(0.0) });
    }
    Ok(out)
}
