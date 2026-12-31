//! Standalone optional Candle comparison, not linked by the native runtime.
use aixr_core::{DType, Tensor};
use aixr_cpu_opt::*;
use candle_core::{Device, Tensor as C};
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
fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[(p * v.len() as f64).ceil() as usize - 1]
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    assert_eq!(candle_core::utils::get_num_threads(), 1);
    println!(
        "Candle threads=1; native worker=1; {:?}",
        CpuCapabilities::detect()
    );
    for dt in [DType::F32, DType::F64] {
        for (m, k, n) in [(192, 192, 192), (257, 251, 259), (384, 384, 384)] {
            let av = data(m * k, 1);
            let bv = data(k * n, 2);
            let a = Tensor::from_f64(av.clone(), &[m, k])?.cast(dt)?;
            let b = Tensor::from_f64(bv.clone(), &[k, n])?.cast(dt)?;
            let (ca, cb) = match dt {
                DType::F32 => (
                    C::from_vec(
                        av.iter().map(|&x| x as f32).collect::<Vec<_>>(),
                        (m, k),
                        &Device::Cpu,
                    )?,
                    C::from_vec(
                        bv.iter().map(|&x| x as f32).collect::<Vec<_>>(),
                        (k, n),
                        &Device::Cpu,
                    )?,
                ),
                DType::F64 => (
                    C::from_vec(av, (m, k), &Device::Cpu)?,
                    C::from_vec(bv, (k, n), &Device::Cpu)?,
                ),
            };
            let cfg = GemmConfig::default();
            let fma = GemmConfig {
                kernel: KernelPolicy::Avx2Fma,
                ..cfg
            };
            let packing = PackingConfig::default();
            let r = matmul_packed(&a, &b, cfg, packing)?.to_vec_f64()?;
            let d = matmul(&a, &b, cfg)?.to_vec_f64()?;
            assert!(r.iter().zip(d).all(|(x, y)| x.to_bits() == y.to_bits()));
            let cr = ca.matmul(&cb)?.flatten_all()?;
            let cv: Vec<f64> = match dt {
                DType::F32 => cr.to_vec1::<f32>()?.into_iter().map(f64::from).collect(),
                DType::F64 => cr.to_vec1::<f64>()?,
            };
            let max = r
                .iter()
                .zip(&cv)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            for (&x, &y) in r.iter().zip(&cv) {
                assert!(
                    (x - y).abs()
                        <= if dt == DType::F32 {
                            1e-4 + 2e-5 * y.abs()
                        } else {
                            1e-11 + 1e-12 * y.abs()
                        }
                );
            }
            let modes = if CpuCapabilities::detect().fma { 4 } else { 3 };
            let run = |mode: usize| -> std::result::Result<f64, Box<dyn std::error::Error>> {
                let t = Instant::now();
                if mode == 2 {
                    let o = ca.matmul(&cb)?;
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    black_box(o);
                    Ok(ms)
                } else {
                    let o = if mode == 0 {
                        matmul(&a, &b, cfg)?
                    } else {
                        matmul_packed(&a, &b, if mode == 3 { fma } else { cfg }, packing)?
                    };
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    black_box(o);
                    Ok(ms)
                }
            };
            for _ in 0..3 {
                for j in 0..modes {
                    black_box(run(j)?);
                }
            }
            let mut times = vec![vec![]; modes];
            for i in 0..11 {
                for l in 0..modes {
                    let j = (i + l) % modes;
                    times[j].push(run(j)?);
                }
            }
            let stats: Vec<_> = times
                .iter_mut()
                .map(|v| (pct(v, 0.5), pct(v, 0.95)))
                .collect();
            println!("{dt:?} MKN={m},{k},{n}: direct/packed/Candle/packedFMA p50/p95={stats:?}; max abs vs Candle={max:.9e}");
        }
    }
    Ok(())
}
