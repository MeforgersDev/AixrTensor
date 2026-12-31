//! End-to-end direct vs packed native GEMM, one worker, identical precision.
use aixr_core::{DType, Tensor};
use aixr_cpu_opt::*;
use std::{hint::black_box, time::Instant};
fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) % 2049) as f64 / 1024. - 1.
        })
        .collect()
}
fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[(p * v.len() as f64).ceil() as usize - 1]
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    println!("{:?}", CpuCapabilities::detect());
    for dt in [DType::F32, DType::F64] {
        for (m, k, n) in [
            (192, 192, 192),
            (257, 251, 259),
            (384, 384, 384),
            (511, 513, 509),
        ] {
            let a = Tensor::from_f64(data(m * k, 1), &[m, k])?.cast(dt)?;
            let b = Tensor::from_f64(data(k * n, 2), &[k, n])?.cast(dt)?;
            for kernel in [KernelPolicy::Auto, KernelPolicy::Avx2Fma] {
                if kernel == KernelPolicy::Avx2Fma && !CpuCapabilities::detect().fma {
                    continue;
                }
                let cfg = GemmConfig {
                    kernel,
                    ..Default::default()
                };
                let packing = PackingConfig::default();
                let o = matmul_packed_with_report(&a, &b, cfg, packing, Epilogue::default())?;
                let direct = matmul(&a, &b, cfg)?;
                let v = o.gemm.tensor.to_vec_f64()?;
                let w = direct.to_vec_f64()?;
                assert!(v.iter().zip(w).all(|(x, y)| x.to_bits() == y.to_bits()));
                for _ in 0..3 {
                    black_box(matmul(&a, &b, cfg)?);
                    black_box(matmul_packed(&a, &b, cfg, packing)?);
                }
                let mut direct = [0.; 11];
                let mut packed = [0.; 11];
                for i in 0..11 {
                    let mut run =
                        |is_packed: bool| -> std::result::Result<(), Box<dyn std::error::Error>> {
                            let now = Instant::now();
                            let output = if is_packed {
                                matmul_packed(black_box(&a), black_box(&b), cfg, packing)?
                            } else {
                                matmul(black_box(&a), black_box(&b), cfg)?
                            };
                            let elapsed = now.elapsed().as_secs_f64() * 1e3;
                            black_box(output);
                            if is_packed {
                                packed[i] = elapsed;
                            } else {
                                direct[i] = elapsed;
                            }
                            Ok(())
                        };
                    run(i % 2 == 0)?;
                    run(i % 2 != 0)?;
                }
                println!("{dt:?} {kernel:?} MKN={m},{k},{n} packed={:?} direct p50/p95={:.4}/{:.4} ms packed p50/p95={:.4}/{:.4} ms exact bits",o.packing,percentile(&mut direct,0.5),percentile(&mut direct,0.95),percentile(&mut packed,0.5),percentile(&mut packed,0.95));
            }
        }
    }
    Ok(())
}
