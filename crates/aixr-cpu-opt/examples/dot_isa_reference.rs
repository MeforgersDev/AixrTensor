use aixr_cpu_opt::{
    AffineDotRhs, AffineWeights, Bf16DotRhs, BlockDotRhs, ByteDotLhs, CompactDotKernel as K,
    CompactDotLimits, VnniDotRhs,
};
use std::{fs, path::Path, process::Command};
fn run(
    ref_exe: &Path,
    dir: &Path,
    kind: &str,
    shape: [usize; 3],
    input: &[u8],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let in_path = dir.join("input.bin");
    let out_path = dir.join("output.bin");
    fs::write(&in_path, input)?;
    let _ = fs::remove_file(&out_path);
    let r = Command::new(ref_exe)
        .arg(kind)
        .args(shape.map(|v| v.to_string()))
        .arg(&in_path)
        .arg(&out_path)
        .output()?;
    if !r.status.success() {
        return Err(format!(
            "actual oneDNN failed: {}",
            String::from_utf8_lossy(&r.stderr)
        )
        .into());
    }
    Ok(fs::read(&out_path)?)
}
fn rng(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as u32
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let reference = std::path::PathBuf::from(args.next().ok_or("reference")?);
    let dir = std::path::PathBuf::from(args.next().ok_or("fixture directory")?);
    fs::create_dir_all(&dir)?;
    let cap = aixr_cpu_opt::CompactDotCapabilities::detect();
    if !cap.avx512_vnni || !cap.avx512_bf16 {
        return Err("actual native VNNI and BF16 required for this reference".into());
    }
    let mut seed = 19;
    let mut ints = 0;
    let mut floats = 0;
    let mut cases = 0;
    for [m, k, n] in [
        [1, 1, 1],
        [2, 3, 5],
        [3, 7, 17],
        [5, 32, 16],
        [7, 33, 31],
        [8, 127, 33],
        [9, 256, 65],
        [4, 257, 129],
    ] {
        // Small signed input range also prevents intermediate pair
        // saturation on a reference runtime that lacks VNNI instructions.
        let a = (0..m * k)
            .map(|_| (rng(&mut seed) % 127) as u8)
            .collect::<Vec<_>>();
        let sa = a.iter().map(|v| (*v as i8) - 63).collect::<Vec<_>>();
        let b = (0..k * n)
            .map(|_| (rng(&mut seed) % 127) as i8 - 63)
            .collect::<Vec<_>>();
        let packed = VnniDotRhs::pack(&b, k, n, CompactDotLimits::default())?;
        for (kind, lhs, left_bytes) in [
            ("u8i8", ByteDotLhs::Unsigned(&a), a.clone()),
            (
                "i8i8",
                ByteDotLhs::Signed(&sa),
                sa.iter().map(|&v| v as u8).collect::<Vec<_>>(),
            ),
        ] {
            let input = left_bytes
                .into_iter()
                .chain(b.iter().map(|&v| v as u8))
                .collect::<Vec<_>>();
            let actual = run(&reference, &dir, kind, [m, k, n], &input)?;
            let native = packed.multiply(lhs, m, CompactDotLimits::default(), K::Avx512Vnni)?;
            assert_eq!(actual.len(), m * n * 4);
            let actual = actual
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| i64::from(i32::from_le_bytes(*v)))
                .collect::<Vec<_>>();
            assert_eq!(native.values, actual, "actual oneDNN {kind}, {m} {k} {n}");
            ints += actual.len();
            cases += 1;
        }
        let a = (0..m * k)
            .map(|_| ((((rng(&mut seed) % 65) as f32 - 32.) / 16.).to_bits() >> 16) as u16)
            .collect::<Vec<_>>();
        let b = (0..k * n)
            .map(|_| ((((rng(&mut seed) % 65) as f32 - 32.) / 16.).to_bits() >> 16) as u16)
            .collect::<Vec<_>>();
        let input = a
            .iter()
            .chain(&b)
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let actual = run(&reference, &dir, "bf16", [m, k, n], &input)?;
        let native = Bf16DotRhs::pack(&b, k, n, CompactDotLimits::default())?.multiply(
            &a,
            m,
            CompactDotLimits::default(),
            K::Avx512Bf16,
        )?;
        assert_eq!(actual.len(), m * n * 4);
        let actual = actual
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        assert_eq!(native.values, actual, "actual oneDNN BF16 {m} {k} {n}");
        floats += actual.len();
        cases += 1;
    }
    let mut affine = 0usize;
    for [m, k, n] in [[2, 3, 5], [3, 7, 17], [5, 31, 9], [3, 127, 7]] {
        let a = (0..m * k)
            .map(|_| (rng(&mut seed) % 256) as u8)
            .collect::<Vec<_>>();
        let b = (0..n * k)
            .map(|_| (rng(&mut seed) % 256) as u8)
            .collect::<Vec<_>>();
        let za = (0..m).map(|_| rng(&mut seed) as u8).collect::<Vec<_>>();
        let zb = (0..n).map(|_| rng(&mut seed) as u8).collect::<Vec<_>>();
        let sa = (0..m).map(|i| (i + 1) as f32 / 16.).collect::<Vec<_>>();
        let sb = (0..n).map(|i| (i + 1) as f32 / 32.).collect::<Vec<_>>();
        let mut input = a.clone();
        for p in 0..k {
            for j in 0..n {
                input.push(b[j * k + p] ^ 0x80);
            }
        }
        input.extend_from_slice(&za);
        input.extend_from_slice(&zb);
        let actual = run(&reference, &dir, "affine", [m, k, n], &input)?;
        let actual = actual
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| i64::from(i32::from_le_bytes(*v)))
            .collect::<Vec<_>>();
        let a = AffineWeights::from_parts(m, k, sa, za, a, 1 << 20)?;
        let b = AffineWeights::from_parts(n, k, sb, zb, b, 1 << 20)?;
        let native = AffineDotRhs::from_weights(&b, CompactDotLimits::default())?.multiply(
            &a,
            CompactDotLimits::default(),
            K::Avx512Vnni,
        )?;
        assert_eq!(
            native.integer_accumulators, actual,
            "actual oneDNN affine compensation"
        );
        affine += actual.len();
        cases += 1;
    }
    let mut block_values = 0usize;
    let mut block_calls = 0usize;
    use aixr_quant::{Granularity, PackedWeights, QuantFormat};
    for (m, k, n, block_size) in [(3, 7, 17, 3), (5, 31, 9, 7), (3, 127, 17, 32)] {
        let a = (0..m * k)
            .map(|_| (rng(&mut seed) % 257) as f64 / 64. - 2.)
            .collect::<Vec<_>>();
        let b = (0..n * k)
            .map(|_| (rng(&mut seed) % 257) as f64 / 64. - 2.)
            .collect::<Vec<_>>();
        let granularity = Granularity::PerBlock { block_size };
        for format in [QuantFormat::Q4, QuantFormat::Q8] {
            let activation =
                PackedWeights::quantize_f64(&a, &[m, k], QuantFormat::Q8, granularity)?;
            let weights = PackedWeights::quantize_f64(&b, &[n, k], format, granularity)?;
            let packed = BlockDotRhs::pack(&weights, Default::default())?;
            let actual = packed.multiply(&activation, Default::default(), K::Avx512Vnni)?;
            let mut expected = vec![0f64; m * n];
            for block in 0..weights.blocks_per_row() {
                let bk = weights.block(0, block)?.len();
                let mut input = Vec::new();
                for row in 0..m {
                    let view = activation.block(row, block)?;
                    for p in 0..bk {
                        input.push(view.code(p)? as u8);
                    }
                }
                for p in 0..bk {
                    for col in 0..n {
                        input.push(weights.block(col, block)?.code(p)? as u8);
                    }
                }
                let result = run(&reference, &dir, "i8i8", [m, bk, n], &input)?;
                assert_eq!(result.len(), m * n * 4);
                for i in 0..m {
                    for j in 0..n {
                        let q = i32::from_le_bytes(
                            result[(i * n + j) * 4..(i * n + j + 1) * 4].try_into()?,
                        );
                        expected[i * n + j] += f64::from(q)
                            * f64::from(activation.block(i, block)?.scale())
                            * f64::from(weights.block(j, block)?.scale());
                    }
                }
                block_calls += 1;
            }
            assert_eq!(
                actual.values_f64, expected,
                "external oneDNN canonical block dot"
            );
            block_values += expected.len();
        }
    }
    println!("actual oneDNN 3.7.2 same input compact dots: {cases} matched GEMM cases, {ints} exact integer scalars, {floats} exact dyadic BF16 scalars, {affine} exact centered affine accumulators; {block_calls} actual block GEMMs / {block_values} exact scaled Q4/Q8 outputs");
    Ok(())
}
