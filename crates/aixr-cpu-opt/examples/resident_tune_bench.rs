//! Same-process native candidate and compact-weight comparison. Only
//! finite deterministic inputs; check independent F32 accumulation and
//! report raw timings, not cross-host or universal speed claims.
use aixr_core::DType;
use aixr_cpu_opt::{
    CompressedLeft, KernelPolicy, ResidentCompressedRhs, ResidentRhs, ResidentTuneConfig,
    ResidentTuner,
};
use aixr_precision::FloatFormat;
use aixr_quant::{Granularity, PackedWeights, QuantFormat};
use std::time::Instant;

fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((x >> 32) % 2049) as f64 / 1024. - 1.
        })
        .collect()
}
fn oracle(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<u8> {
    let mut expected = Vec::new();
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0f32;
            for p in 0..k {
                sum += a[row * k + p] as f32 * b[p * n + col] as f32;
            }
            expected.extend_from_slice(&sum.to_le_bytes());
        }
    }
    expected
}
fn elapsed(f: impl FnOnce()) -> u128 {
    let start = Instant::now();
    f();
    start.elapsed().as_nanos()
}
fn stats(v: &[u128]) -> (u128, u128) {
    let mut ordered = v.to_vec();
    ordered.sort_unstable();
    (
        ordered[v.len() / 2],
        ordered[(v.len() * 95).div_ceil(100) - 1],
    )
}
fn compare_compressed(
    rhs: &ResidentCompressedRhs,
    decoded: &[f64],
    a: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let lhs: Vec<_> = a.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    let expected = oracle(a, decoded, m, k, n);
    let dense = ResidentRhs::new(
        DType::F32,
        k,
        n,
        decoded.iter().copied(),
        16 << 20,
        KernelPolicy::Auto,
    )?;
    let mut out = vec![0; expected.len()];
    let mut control = out.clone();
    let compact = rhs.multiply_tile(m, CompressedLeft::F32(&lhs), 0..m * n, &mut out, || false)?;
    dense.multiply_tile(m, &lhs, 0..m * n, &mut control, || false)?;
    assert_eq!(out, expected);
    assert_eq!(control, expected);
    let mut c = || {
        std::hint::black_box(
            rhs.multiply_tile(m, CompressedLeft::F32(&lhs), 0..m * n, &mut out, || false)
                .unwrap(),
        );
    };
    let mut d = || {
        std::hint::black_box(
            dense
                .multiply_tile(m, &lhs, 0..m * n, &mut control, || false)
                .unwrap(),
        );
    };
    for _ in 0..5 {
        c();
        d();
    }
    let mut ct = Vec::new();
    let mut dt = Vec::new();
    for i in 0..31 {
        if i % 2 == 0 {
            ct.push(elapsed(&mut c));
            dt.push(elapsed(&mut d));
        } else {
            dt.push(elapsed(&mut d));
            ct.push(elapsed(&mut c));
        }
    }
    assert_eq!(out, expected);
    assert_eq!(control, expected);
    println!("COMPRESSED {:?} shape={m}x{k}x{n} exact={} capacity={} dense_capacity={} dense_conversion_bytes={} vector_groups={} compact_med_p95_ns={:?} dense_med_p95_ns={:?}",rhs.format(),m*n,rhs.capacity_bytes(),dense.capacity_bytes(),compact.dense_conversion_bytes,compact.vector_groups,stats(&ct),stats(&dt));
    println!("RAW_NS compressed={ct:?} dense={dt:?}");
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (m, k, n) = (65, 129, 97);
    let a = values(m * k, 1);
    let b = values(k * n, 2);
    let lhs: Vec<_> = a.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    let expected = oracle(&a, &b, m, k, n);
    let rhs = ResidentRhs::new(
        DType::F32,
        k,
        n,
        b.iter().copied(),
        16 << 20,
        KernelPolicy::Auto,
    )?;
    let mut tuner = ResidentTuner::new(ResidentTuneConfig {
        max_tuning_scalar_terms: 150_000_000,
        max_trial_scratch_bytes: 1 << 20,
        warmups: 2,
        samples: 15,
        ..ResidentTuneConfig::default()
    })?;
    let start = Instant::now();
    let report = tuner.select(&rhs, m, &lhs, 0..m * n, || false)?;
    let cold_tune_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let hit = tuner.select_algorithm(&rhs, m, &lhs, 0..m * n, || false)?;
    let cache_hit_ns = start.elapsed().as_nanos();
    assert!(hit.cache_hit);
    let mut result = vec![0; expected.len()];
    rhs.multiply_tile_algorithm(m, &lhs, 0..m * n, &mut result, || false, report.selected)?;
    assert_eq!(result, expected);
    println!("TUNED shape={m}x{k}x{n} kernel={:?} exact={} selected={:?} terms_bound={} scratch={} cold_tune_ns={cold_tune_ns} cache_hit_ns={cache_hit_ns}",rhs.kernel(),m*n,report.selected,report.scalar_terms_bound,report.trial_scratch_capacity_bytes);
    for candidate in report.candidates {
        println!(
            "CANDIDATE {:?} median_ns={} p95_ns={} raw_ns={:?}",
            candidate.algorithm, candidate.median_ns, candidate.p95_ns, candidate.samples_ns
        );
    }
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        let bits: Vec<_> = b.iter().map(|&x| format.encode_f64(x)).collect();
        let decoded: Vec<_> = bits.iter().map(|&x| format.decode_f64(x)).collect();
        let rhs =
            ResidentCompressedRhs::from_compact(k, n, format, &bits, 16 << 20, KernelPolicy::Auto)?;
        compare_compressed(&rhs, &decoded, &a, m, k, n)?;
    }
    let mut transposed = Vec::new();
    for col in 0..n {
        for p in 0..k {
            transposed.push(b[p * n + col]);
        }
    }
    for format in [QuantFormat::Q4, QuantFormat::Q8] {
        let q = PackedWeights::quantize_f64(
            &transposed,
            &[n, k],
            format,
            Granularity::PerBlock { block_size: 32 },
        )?;
        let mut decoded = vec![0.; k * n];
        for p in 0..k {
            for col in 0..n {
                decoded[p * n + col] = q.value_f64(col, p)?;
            }
        }
        let rhs = ResidentCompressedRhs::from_quantized(&q, 16 << 20, KernelPolicy::Auto)?;
        compare_compressed(&rhs, &decoded, &a, m, k, n)?;
    }
    Ok(())
}
