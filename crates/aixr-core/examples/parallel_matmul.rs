// SPDX-License-Identifier: AGPL-3.0-only
//! Same-input native core serial/worker comparison; no speedup guarantee.
use aixr_core::{
    ops::{matmul_with_execution, MatmulExecution},
    Result, Tensor,
};
use std::{hint::black_box, time::Instant};

fn main() -> Result<()> {
    let make = |m: usize, n: usize, seed: usize| {
        Tensor::from_f32(
            (0..m * n)
                .map(|i| ((i.wrapping_mul(19).wrapping_add(seed) % 101) as f32 - 50.) / 31.)
                .collect(),
            &[m, n],
        )
    };
    println!("M,K,N,requested,actual,median_us");
    for (m, k, n) in [(128, 256, 256), (256, 384, 384), (512, 512, 512)] {
        let a = make(m, k, 3)?;
        let b = make(k, n, 7)?;
        let truth = matmul_with_execution(&a, &b, MatmulExecution::Threads(1))?
            .tensor
            .to_vec_f32()?;
        for threads in [1, 2, 4] {
            let policy = MatmulExecution::Threads(threads);
            let verified = matmul_with_execution(&a, &b, policy)?;
            assert!(verified
                .tensor
                .to_vec_f32()?
                .iter()
                .zip(&truth)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            for _ in 0..3 {
                black_box(matmul_with_execution(&a, &b, policy)?);
            }
            let mut times = [0u128; 11];
            for t in &mut times {
                let start = Instant::now();
                black_box(matmul_with_execution(&a, &b, policy)?);
                *t = start.elapsed().as_micros();
            }
            times.sort_unstable();
            println!(
                "{m},{k},{n},{threads},{},{}",
                verified.worker_partitions, times[5]
            );
        }
    }
    Ok(())
}
