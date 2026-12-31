//! End-to-end multiplication of prebuilt equivalent logical matrices.
//! Conversion to CSR is measured separately, not included in multiplication.
use aixr_core::ops;
use aixr_sparse::{Csr, Tensor};
use std::{hint::black_box, time::Instant};

fn next(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 32
}
fn millis(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}
fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((p * v.len() as f64).ceil() as usize).saturating_sub(1)]
}
fn main() -> aixr_core::Result<()> {
    let (m, k, n) = (257, 251, 129);
    let mut s = 0xb2e61b_u64;
    let b = Tensor::from_f32(
        (0..k * n)
            .map(|_| ((next(&mut s) % 257) as f32 - 128.) / 127.)
            .collect(),
        &[k, n],
    )?;
    for pct in [1, 5, 20, 60, 100] {
        let a = Tensor::from_f32(
            (0..m * k)
                .map(|_| {
                    if next(&mut s) % 100 < pct {
                        ((next(&mut s) % 257) as f32 - 128.) / 127.
                    } else {
                        0.
                    }
                })
                .collect(),
            &[m, k],
        )?;
        let start = Instant::now();
        let csr = Csr::from_dense(&a)?;
        let build = millis(start);
        let report = csr.storage_report()?;
        let dense = ops::matmul(&a, &b)?;
        let sparse = csr.matmul(&b)?;
        let reference = dense.to_vec_f32()?;
        let actual = sparse.to_vec_f32()?;
        let max_error = reference
            .iter()
            .zip(actual)
            .map(|(&x, y)| (x - y).abs())
            .fold(0., f32::max);
        for _ in 0..2 {
            black_box(ops::matmul(&a, &b)?);
            black_box(csr.matmul(&b)?);
        }
        let mut d = [0.; 9];
        let mut sp = [0.; 9];
        for i in 0..9 {
            let dense_run = || -> aixr_core::Result<f64> {
                let start = Instant::now();
                let out = black_box(ops::matmul(black_box(&a), black_box(&b))?);
                let elapsed = millis(start);
                black_box(out);
                Ok(elapsed)
            };
            let sparse_run = || -> aixr_core::Result<f64> {
                let start = Instant::now();
                let out = black_box(csr.matmul(black_box(&b))?);
                let elapsed = millis(start);
                black_box(out);
                Ok(elapsed)
            };
            if i % 2 == 0 {
                d[i] = dense_run()?;
                sp[i] = sparse_run()?;
            } else {
                sp[i] = sparse_run()?;
                d[i] = dense_run()?;
            }
        }
        println!("F32 {m}x{k}x{n} density={:.6} nnz={} CSR={} B dense={} B conversion={build:.4} ms core p50/p95={:.4}/{:.4} ms sparse p50/p95={:.4}/{:.4} ms max_abs_diff={max_error:.9}",
            report.density,report.nonzeros,report.total_bytes,report.dense_bytes,
            percentile(&mut d,0.5),percentile(&mut d,0.95),percentile(&mut sp,0.5),percentile(&mut sp,0.95));
    }
    Ok(())
}
