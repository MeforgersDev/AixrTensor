//! Same-device warm end-to-end native benchmark against aixr-core matmul.
//! The result includes output allocation, dispatch and scoped-worker launch.
//! This example is deliberately not a universal performance claim.
use aixr_core::{ops, DType, Tensor};
use aixr_cpu_opt::{matmul, matmul_with_report, CpuCapabilities, GemmConfig, KernelPolicy};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

fn make_tensor(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    let mut state = seed;
    let values: Vec<f64> = (0..shape.iter().product())
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 32) % 10_001) as f64 / 5000.0 - 1.0
        })
        .collect();
    Tensor::from_f64(values, shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}
fn stats(mut samples: Vec<Duration>) -> (f64, f64) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2].as_secs_f64() * 1000.0;
    let p95 = (samples.len() * 95).div_ceil(100) - 1;
    (median, samples[p95].as_secs_f64() * 1000.0)
}
fn max_diff(a: &Tensor, b: &Tensor) -> f64 {
    let av = a.to_vec_f64().unwrap();
    let bv = b.to_vec_f64().unwrap();
    av.into_iter()
        .zip(bv)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}
fn timed<F: FnMut() -> Tensor>(mut f: F) -> Duration {
    let start = Instant::now();
    let result = black_box(f());
    let elapsed = start.elapsed();
    black_box(result);
    elapsed
}
fn main() {
    const RUNS: usize = 9;
    let caps = CpuCapabilities::detect();
    println!(
        "CPU capabilities: {caps:?}; release={}; warmup=2 samples={RUNS}",
        !cfg!(debug_assertions)
    );
    if cfg!(debug_assertions) {
        eprintln!("Run with --release for timing evidence");
        return;
    }
    for dtype in [DType::F32, DType::F64] {
        for (m, n, k) in [(192, 192, 192), (257, 259, 251), (384, 384, 384)] {
            let a = make_tensor(&[m, k], dtype, 431);
            let b = make_tensor(&[k, n], dtype, 733);
            let base = ops::matmul(&a, &b).unwrap();
            let config = GemmConfig {
                kernel: KernelPolicy::Auto,
                threads: 1,
                ..Default::default()
            };
            let verified = matmul_with_report(&a, &b, config, Default::default()).unwrap();
            assert_eq!(max_diff(&base, &verified.tensor), 0.0);
            let parallel = GemmConfig {
                threads: caps.available_parallelism.clamp(1, 4),
                ..config
            };
            let pv = matmul_with_report(&a, &b, parallel, Default::default()).unwrap();
            assert_eq!(max_diff(&base, &pv.tensor), 0.0);
            for _ in 0..2 {
                black_box(ops::matmul(&a, &b).unwrap());
                black_box(matmul(&a, &b, config).unwrap());
                black_box(matmul(&a, &b, parallel).unwrap());
            }
            let mut baseline = Vec::new();
            let mut single = Vec::new();
            let mut multi = Vec::new();
            // Rotate order to reduce the effect of host drift.
            for run in 0..RUNS {
                match run % 3 {
                    0 => {
                        baseline.push(timed(|| ops::matmul(&a, &b).unwrap()));
                        single.push(timed(|| matmul(&a, &b, config).unwrap()));
                        multi.push(timed(|| matmul(&a, &b, parallel).unwrap()));
                    }
                    1 => {
                        single.push(timed(|| matmul(&a, &b, config).unwrap()));
                        multi.push(timed(|| matmul(&a, &b, parallel).unwrap()));
                        baseline.push(timed(|| ops::matmul(&a, &b).unwrap()));
                    }
                    _ => {
                        multi.push(timed(|| matmul(&a, &b, parallel).unwrap()));
                        baseline.push(timed(|| ops::matmul(&a, &b).unwrap()));
                        single.push(timed(|| matmul(&a, &b, config).unwrap()));
                    }
                }
            }
            let (bm, bp) = stats(baseline);
            let (sm, sp) = stats(single);
            let (mm, mp) = stats(multi);
            println!("{dtype:?} [{m},{k}]x[{k},{n}] core p50={bm:.3}ms p95={bp:.3}ms; {:?} (SIMD={}) 1 partition p50={sm:.3}ms p95={sp:.3}ms ratio={:.3}x; {} partitions p50={mm:.3}ms p95={mp:.3}ms ratio={:.3}x; exact max_diff=0",verified.report.selected_kernel,verified.report.simd_used,bm/sm,pv.report.worker_partitions,bm/mm);
        }
    }
}
