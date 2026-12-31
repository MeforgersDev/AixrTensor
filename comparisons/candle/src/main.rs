//! Optional out-of-workspace comparison. The native AixrTensor runtime
//! never executes through Candle. Both engines receive identical finite values.
use aixr_core::{ops, Tensor as A};
use aixr_cpu_opt::{matmul_with_report, Activation, Epilogue, GemmConfig};
use candle_core::{DType, Device, Tensor as C};
use std::time::{Duration, Instant};

const REF: &str = "e3e84bdddd7166561f862054a54a82fa49bde1b8";
const SAMPLES: usize = 31;
type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((x >> 33) % 2049) as f64 / 1024.0 - 1.
        })
        .collect()
}
fn native(v: &[f64], shape: &[usize], dt: DType) -> Result<A> {
    Ok(match dt {
        DType::F32 => A::from_f32(v.iter().map(|&x| x as f32).collect(), shape)?,
        DType::F64 => A::from_f64(v.to_vec(), shape)?,
        _ => unreachable!(),
    })
}
fn candle(v: &[f64], shape: &[usize], dt: DType) -> Result<C> {
    Ok(match dt {
        DType::F32 => C::from_vec(
            v.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            shape,
            &Device::Cpu,
        )?,
        DType::F64 => C::from_vec(v.to_vec(), shape, &Device::Cpu)?,
        _ => unreachable!(),
    })
}
fn c_values(t: &C) -> Result<Vec<f64>> {
    let t = t.flatten_all()?;
    Ok(match t.dtype() {
        DType::F32 => t.to_vec1::<f32>()?.into_iter().map(f64::from).collect(),
        DType::F64 => t.to_vec1::<f64>()?,
        _ => unreachable!(),
    })
}
fn assert_close(label: &str, got: &[f64], expected: &[f64], dt: DType) -> Result<f64> {
    if got.len() != expected.len() {
        return Err(format!("{label} length {} != {}", got.len(), expected.len()).into());
    }
    let (atol, rtol) = match dt {
        DType::F32 => (3e-5, 2e-5),
        DType::F64 => (1e-11, 1e-11),
        _ => unreachable!(),
    };
    let mut max: f64 = 0.;
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        let err = (a - b).abs();
        if !a.is_finite() || !b.is_finite() || err > atol + rtol * b.abs() {
            return Err(format!("{label} element {i}: {a} vs {b}, error={err}").into());
        }
        max = max.max(err);
    }
    Ok(max)
}
fn product(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    out
}
fn stable_softmax(x: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(n) {
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<_> = row.iter().map(|v| (v - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        out.extend(exps.into_iter().map(|v| v / sum));
    }
    out
}
fn compare_matrix(
    m: usize,
    k: usize,
    n: usize,
    dt: DType,
    transpose: bool,
    seed: u64,
) -> Result<(f64, f64)> {
    // Use dyadic finite values exactly representable in F32 and F64.
    let x = data(m * k, seed);
    let y = data(k * n, seed ^ 0x91);
    let bias_data = data(n, seed ^ 0x55);
    let (a, c_a, gold_a) = if transpose {
        let ax = native(&x, &[k, m], dt)?.permute(&[1, 0])?;
        let cx = candle(&x, &[k, m], dt)?.transpose(0, 1)?;
        let gx = (0..m)
            .flat_map(|i| {
                let value = &x;
                (0..k).map(move |j| value[j * m + i])
            })
            .collect::<Vec<_>>();
        (ax, cx, gx)
    } else {
        (native(&x, &[m, k], dt)?, candle(&x, &[m, k], dt)?, x)
    };
    let b = native(&y, &[k, n], dt)?;
    let c_b = candle(&y, &[k, n], dt)?;
    let bias = native(&bias_data, &[n], dt)?;
    let c_bias = candle(&bias_data, &[n], dt)?;
    let expected = product(&gold_a, &y, m, k, n);
    let candidate = ops::matmul(&a, &b)?;
    let opt = matmul_with_report(&a, &b, GemmConfig::default(), Epilogue::default())?;
    let c_out = c_a.matmul(&c_b)?;
    if candidate.shape() != [m, n] || opt.tensor.shape() != [m, n] || c_out.dims() != [m, n] {
        return Err("matmul output shape mismatch".into());
    }
    let a_vals = candidate.to_vec_f64()?;
    let opt_vals = opt.tensor.to_vec_f64()?;
    let c_vals = c_values(&c_out)?;
    let mut er = assert_close("native/reference product", &a_vals, &c_vals, dt)?;
    er = er.max(assert_close(
        "SIMD/reference product",
        &opt_vals,
        &c_vals,
        dt,
    )?);
    let mut oracle = assert_close("Candle/F64 oracle product", &c_vals, &expected, dt)?;
    oracle = oracle.max(assert_close(
        "native/F64 oracle product",
        &a_vals,
        &expected,
        dt,
    )?);
    oracle = oracle.max(assert_close(
        "SIMD/F64 oracle product",
        &opt_vals,
        &expected,
        dt,
    )?);
    let c_epilogue = c_out.broadcast_add(&c_bias)?.relu()?;
    let native_epilogue = ops::relu(&ops::add(&candidate, &bias)?)?;
    let fused = matmul_with_report(
        &a,
        &b,
        GemmConfig::default(),
        Epilogue {
            bias: Some(&bias),
            activation: Activation::Relu,
        },
    )?;
    let gold_ep: Vec<_> = expected
        .iter()
        .enumerate()
        .map(|(i, v)| (v + bias_data[i % n]).max(0.))
        .collect();
    let ce = c_values(&c_epilogue)?;
    er = er.max(assert_close(
        "native/reference bias+relu",
        &native_epilogue.to_vec_f64()?,
        &ce,
        dt,
    )?);
    er = er.max(assert_close(
        "fused/reference bias+relu",
        &fused.tensor.to_vec_f64()?,
        &ce,
        dt,
    )?);
    oracle = oracle.max(assert_close(
        "Candle/F64 oracle bias+relu",
        &ce,
        &gold_ep,
        dt,
    )?);
    oracle = oracle.max(assert_close(
        "native/F64 oracle bias+relu",
        &native_epilogue.to_vec_f64()?,
        &gold_ep,
        dt,
    )?);
    oracle = oracle.max(assert_close(
        "fused/F64 oracle bias+relu",
        &fused.tensor.to_vec_f64()?,
        &gold_ep,
        dt,
    )?);
    let native_sm = ops::softmax(&native_epilogue, 1)?;
    let c_sm = candle_nn::ops::softmax(&c_epilogue, 1)?;
    let ce = c_values(&c_sm)?;
    let gold_sm = stable_softmax(&gold_ep, n);
    er = er.max(assert_close(
        "native/reference softmax",
        &native_sm.to_vec_f64()?,
        &ce,
        dt,
    )?);
    oracle = oracle.max(assert_close(
        "Candle/F64 oracle softmax",
        &ce,
        &gold_sm,
        dt,
    )?);
    oracle = oracle.max(assert_close(
        "native/F64 oracle softmax",
        &native_sm.to_vec_f64()?,
        &gold_sm,
        dt,
    )?);
    Ok((er, oracle))
}
fn measure<T>(f: impl FnOnce() -> Result<T>) -> Result<Duration> {
    let start = Instant::now();
    let out = std::hint::black_box(f()?);
    let elapsed = start.elapsed();
    drop(out);
    Ok(elapsed)
}
fn statistics(samples: &[Duration]) -> (f64, f64) {
    let mut ordered = samples.to_vec();
    ordered.sort_unstable();
    let median = ordered[ordered.len() / 2].as_secs_f64() * 1000.;
    let p95 = ordered[(95 * ordered.len()).div_ceil(100) - 1].as_secs_f64() * 1000.;
    (median, p95)
}
fn benchmark(dt: DType, m: usize, k: usize, n: usize) -> Result<()> {
    let a = data(m * k, 1);
    let b = data(k * n, 2);
    let na = native(&a, &[m, k], dt)?;
    let nb = native(&b, &[k, n], dt)?;
    let ca = candle(&a, &[m, k], dt)?;
    let cb = candle(&b, &[k, n], dt)?;
    let native = || -> Result<A> { Ok(ops::matmul(&na, &nb)?) };
    let optimized = || -> Result<A> { Ok(aixr_cpu_opt::matmul(&na, &nb, GemmConfig::default())?) };
    let reference = || -> Result<C> { Ok(ca.matmul(&cb)?) };
    // Qualify the exact timed shapes and seed, not just the smaller
    // conformance suite. Neither implementation defines its own oracle.
    let oracle = product(&a, &b, m, k, n);
    let expected = c_values(&reference()?)?;
    let nativevals = native()?.to_vec_f64()?;
    let optvals = optimized()?.to_vec_f64()?;
    let oracle_err = assert_close("Candle timing oracle", &expected, &oracle, dt)?
        .max(assert_close(
            "native timing oracle",
            &nativevals,
            &oracle,
            dt,
        )?)
        .max(assert_close(
            "optimized timing oracle",
            &optvals,
            &oracle,
            dt,
        )?);
    let parity_err = assert_close("native timing parity", &nativevals, &expected, dt)?.max(
        assert_close("optimized timing parity", &optvals, &expected, dt)?,
    );
    for _ in 0..5 {
        drop(native()?);
        drop(optimized()?);
        drop(reference()?);
    }
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut z = Vec::new();
    for i in 0..SAMPLES {
        match i % 3 {
            0 => {
                x.push(measure(native)?);
                y.push(measure(optimized)?);
                z.push(measure(reference)?);
            }
            1 => {
                y.push(measure(optimized)?);
                z.push(measure(reference)?);
                x.push(measure(native)?);
            }
            _ => {
                z.push(measure(reference)?);
                x.push(measure(native)?);
                y.push(measure(optimized)?);
            }
        }
    }
    let (xn, xp) = statistics(&x);
    let (yn, yp) = statistics(&y);
    let (zn, zp) = statistics(&z);
    let element_bytes = match dt {
        DType::F32 => 4,
        DType::F64 => 8,
        _ => unreachable!(),
    };
    let input_bytes = (m * k + k * n) * element_bytes;
    let output_bytes = m * n * element_bytes;
    println!("TIMING dtype={dt:?} m={m} k={k} n={n} samples={SAMPLES} warmups=5 native_ms={xn:.6} native_p95_ms={xp:.6} optimized_ms={yn:.6} optimized_p95_ms={yp:.6} candle_ms={zn:.6} candle_p95_ms={zp:.6} logical_input_bytes={input_bytes} logical_output_bytes={output_bytes} transfer_bytes=0 max_vs_candle={parity_err:.12e} max_vs_independent_f64={oracle_err:.12e}");
    for (engine, samples) in [("native", x), ("optimized", y), ("candle", z)] {
        let ns = samples
            .iter()
            .map(|sample| sample.as_nanos().to_string())
            .collect::<Vec<_>>()
            .join(",");
        println!("SAMPLE_NS dtype={dt:?} m={m} k={k} n={n} engine={engine} values={ns}");
    }
    Ok(())
}
fn main() -> Result<()> {
    println!("REFERENCE Candle={REF} Cpu; dtype=F32/F64; finite dyadic; comparison tolerance F32 abs=3e-5 rel=2e-5 F64 abs=1e-11 rel=1e-11");
    println!("CPU_CAPS {:?}", aixr_cpu_opt::CpuCapabilities::detect());
    let mut count = 0;
    let mut diff: f64 = 0.;
    let mut oracle: f64 = 0.;
    for dt in [DType::F32, DType::F64] {
        for (i, (m, k, n)) in [
            (1, 1, 1),
            (2, 3, 4),
            (3, 2, 5),
            (7, 11, 9),
            (8, 17, 16),
            (9, 33, 31),
            (27, 7, 39),
            (33, 49, 65),
            (64, 31, 129),
            (17, 63, 3),
            (128, 96, 64),
            (257, 251, 259),
        ]
        .into_iter()
        .enumerate()
        {
            for transpose in [false, true] {
                let (d, o) = compare_matrix(m, k, n, dt, transpose, i as u64 + 19)?;
                diff = diff.max(d);
                oracle = oracle.max(o);
                count += 1;
            }
        }
    }
    println!("PARITY PASS cases={count} pipelines=matmul,bias_relu,softmax max_vs_candle={diff:.12e} max_vs_independent_f64={oracle:.12e}");
    if std::env::args().any(|a| a == "--benchmark") {
        if cfg!(debug_assertions) {
            return Err("benchmark requires release".into());
        }
        for dt in [DType::F32, DType::F64] {
            for (m, k, n) in [(192, 192, 192), (257, 251, 259)] {
                benchmark(dt, m, k, n)?;
            }
        }
    }
    Ok(())
}
