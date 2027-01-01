use aixr_gguf::Type;
use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, GgmlWorkLimit, VulkanBackend};
use std::io::Read;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("reference file")?;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(1 << 20)
        .read_to_end(&mut bytes)?;
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(Ok(0), |s| s.parse::<usize>())?;
    let devs = enumerate_devices()?;
    let dev = devs.get(index).ok_or("adapter index")?;
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, dev.uuid, policy)?;
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some()
        && gpu.info().kind != AdapterKind::SoftwareCpu
    {
        return Err("expected software adapter".into());
    }
    let mut cursor = 0usize;
    let (rows, cols) = (3, 768);
    let mut exact = 0;
    let mut dot = 0;
    let mut max = 0f64;
    for dtype in [
        Type::Q4_0,
        Type::Q8_0,
        Type::Q2K,
        Type::Q3K,
        Type::Q4K,
        Type::Q5K,
        Type::Q6K,
        Type::Q8K,
    ] {
        let n = rows * cols;
        let (block, width) = dtype.block();
        let packed = n / block * width;
        let raw = bytes
            .get(cursor..cursor + packed)
            .ok_or("truncated GGML raw")?;
        cursor += packed;
        let decoded = bytes
            .get(cursor..cursor + n * 4)
            .ok_or("truncated GGML decoded")?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        cursor += n * 4;
        let matrix = gpu.upload_ggml_matrix(dtype, rows, cols, raw, GgmlWorkLimit::default())?;
        for r in 0..rows {
            let data = gpu.download(&gpu.ggml_row_buffer(&matrix, r)?)?;
            for (&got, &expected) in data.iter().zip(&decoded[r * cols..(r + 1) * cols]) {
                if got.to_bits() != expected.to_bits() {
                    return Err(format!("{dtype:?}: exact row {r} {got} != {expected}").into());
                }
                exact += 1;
            }
        }
        let batch = 3;
        let x = (0..batch * cols)
            .map(|i| ((i * 17 % 125) as f32 - 62.) / 111.)
            .collect::<Vec<_>>();
        let input = gpu.upload(&x)?;
        let native = gpu.download(&gpu.ggml_matmul_buffers(
            &input,
            &matrix,
            batch,
            GgmlWorkLimit::default(),
        )?)?;
        for b in 0..batch {
            for r in 0..rows {
                let pairs = x[b * cols..(b + 1) * cols]
                    .iter()
                    .zip(&decoded[r * cols..(r + 1) * cols]);
                let expected = pairs
                    .clone()
                    .map(|(&a, &w)| f64::from(a) * f64::from(w))
                    .sum::<f64>();
                let abs = pairs
                    .clone()
                    .map(|(&a, &w)| (f64::from(a) * f64::from(w)).abs())
                    .sum::<f64>();
                let ordered = pairs.fold(0f32, |s, (&a, &w)| s + a * w);
                let got = native[b * rows + r];
                let error = (f64::from(got) - expected).abs();
                if got.to_bits() != ordered.to_bits() || error > 1e-5 + 2e-5 * abs {
                    return Err(format!("{dtype:?} native dot precision").into());
                }
                max = max.max(error);
                dot += 1;
            }
        }
        println!("{dtype:?} actual GGML decoded {n} exact bits, {batch}x{rows} ordered products, resident packed={packed}");
    }
    if cursor != bytes.len() {
        return Err("trailing reference bytes".into());
    }
    println!("Actual upstream GGML vs native {:?}: {exact} exact row bits, {dot} exact ordered dot values/F64 checked, max_abs={max:.12e}",gpu.info().kind);
    Ok(())
}
