//! Compare exact packed wire values issued by the pinned independent GGML library.
use aixr_gguf::Type;
use aixr_gguf_matmul::{Config, Limits, Matrix};
use std::io::{Error as IoError, ErrorKind, Read};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("reference file")?;
    let mut raw = Vec::new();
    std::fs::File::open(path)?
        .take(2 * 1024 * 1024)
        .read_to_end(&mut raw)?;
    let rows = 7;
    let cols = 768;
    let mut cursor = 0;
    for dtype in [
        Type::Q2K,
        Type::Q3K,
        Type::Q4K,
        Type::Q5K,
        Type::Q6K,
        Type::Q8K,
    ] {
        let n = rows * cols;
        let payload = n / 256 * dtype.block().1;
        let end = cursor + payload;
        let packed = raw.get(cursor..end).ok_or("truncated packed reference")?;
        cursor = end;
        let reference: Vec<_> = raw
            .get(cursor..cursor + n * 4)
            .ok_or("truncated float reference")?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        cursor += n * 4;
        let matrix = Matrix::new(dtype, rows, cols, packed, Limits::default())?;
        let mut max: f64 = 0.;
        for r in 0..rows {
            for (i, (a, b)) in matrix
                .row(r)?
                .iter()
                .zip(&reference[r * cols..(r + 1) * cols])
                .enumerate()
            {
                if a.to_bits() != b.to_bits() {
                    return Err(format!("{dtype:?} row {r} index {i}: {a} != {b}").into());
                }
            }
        }
        let x: Vec<_> = (0..3 * cols)
            .map(|i| ((i * 17 % 125) as f32 - 62.) / 111.)
            .collect();
        let product = matrix.matmul(&x, 3, Config::default())?;
        for b in 0..3 {
            for r in 0..rows {
                let values = (0..cols)
                    .map(|i| f64::from(x[b * cols + i]) * f64::from(reference[r * cols + i]));
                let expected: f64 = values.clone().sum();
                let abs: f64 = values.map(f64::abs).sum();
                let e = (expected - f64::from(product.values[b * rows + r])).abs();
                max = max.max(e);
                if e > 1e-5 + 2e-5 * abs {
                    return Err(format!("{dtype:?} product {b}/{r}, error {e}").into());
                }
            }
        }
        println!("{dtype:?}: {n} exact GGML decoded bits, 21 independent F64 products, max abs={max:.9e}, packed weight bytes={payload}");
    }
    if cursor != raw.len() {
        return Err(IoError::new(ErrorKind::InvalidData, "trailing reference bytes").into());
    }
    Ok(())
}
