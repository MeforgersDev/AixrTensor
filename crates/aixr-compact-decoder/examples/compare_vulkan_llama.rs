//! Independent pinned same-file reference through the actual llama.cpp C API.
use aixr_compact_decoder::vulkan_model::{Limits as DeviceLimits, VulkanModel};
use aixr_compact_decoder::{load_llama, load_qwen2, load_qwen3, Limits};
use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
use std::io::Read;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 4 {
        return Err("reference-exe family file tokens...".into());
    }
    let packed_dense = args[1] == "llama-packed-dense";
    let packed_same = args[1] == "llama-packed-same";
    let reference_path = if packed_dense {
        args.get(3).ok_or("decoded logical reference file")?
    } else {
        &args[2]
    };
    let tokens = args[if packed_dense { 4 } else { 3 }..]
        .iter()
        .map(|x| x.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    if tokens.len() > 128 {
        return Err("token limit".into());
    }
    let limits = Limits::default();
    let mut bytes = Vec::new();
    std::fs::File::open(&args[2])?
        .take(limits.loader.max_file_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limits.loader.max_file_bytes {
        return Err("file bound".into());
    }
    let cpu = match args[1].as_str() {
        "llama" | "llama-packed-dense" | "llama-packed-same" => load_llama(&bytes, &limits)?,
        "qwen2" => load_qwen2(&bytes, &limits)?,
        "qwen3" => load_qwen3(&bytes, &limits)?,
        _ => return Err("unsupported reference family".into()),
    };
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(Ok(0), |v| v.parse::<usize>())?;
    let dev = enumerate_devices()?
        .into_iter()
        .find(|d| d.index == index)
        .ok_or("device index")?;
    if cpu.config().vocab > 4096 {
        return Err("reference vocab limit".into());
    }
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, dev.uuid, policy)?;
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some()
        && gpu.info().kind != AdapterKind::SoftwareCpu
    {
        return Err("software test adapter mismatch".into());
    }
    let model = VulkanModel::upload(&cpu, gpu.clone(), DeviceLimits::default())?;
    let mut session = model.session()?;
    let result = session.append(&tokens)?;
    if packed_dense || packed_same {
        if model.report().ggml_matrix_bytes == 0 || session.report().input_upload_bytes != 0 {
            return Err("packed model residency not established".into());
        }
        let cpu_logits = cpu.session()?.append(&tokens)?;
        let mut cpu_max = 0f32;
        for (&a, &b) in result.iter().flatten().zip(cpu_logits.iter().flatten()) {
            let error = (a - b).abs();
            cpu_max = cpu_max.max(error);
            if error > 2e-5 + 2e-5 * b.abs() {
                return Err("native GPU vs native same-file CPU".into());
            }
        }
        println!("Packed resident payload={}, dense equiv={}, native CPU same-file max_abs={cpu_max:.9e}, input upload={}",model.report().ggml_matrix_bytes,model.report().dense_matrix_equivalent_bytes,session.report().input_upload_bytes);
    }
    let output = std::process::Command::new(&args[0])
        .arg(reference_path)
        .args(tokens.iter().map(usize::to_string))
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "reference execution error: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let content = String::from_utf8(output.stdout)?;
    if content.lines().count() != tokens.len() * 2 {
        return Err("reference result rows".into());
    }
    let mut max = 0f64;
    let mut count = 0;
    for kind in ["full", "step"] {
        let mut i = 0;
        for line in content.lines().filter(|s| s.starts_with(kind)) {
            let mut fields = line.split(',');
            if fields.next() != Some(kind)
                || fields.next().ok_or("reference index")?.parse::<usize>()? != i
                || i >= result.len()
            {
                return Err("reference row mismatch".into());
            }
            let expected = fields
                .map(str::parse::<f32>)
                .collect::<Result<Vec<_>, _>>()?;
            if expected.len() != result[i].len() {
                return Err("vocab mismatch".into());
            }
            for (&a, &b) in result[i].iter().zip(&expected) {
                let err = (f64::from(a) - f64::from(b)).abs();
                // Same-file upstream packed execution rounds activations to
                // Q8_K; keep its predeclared mixed tolerance separate from
                // exact logical decoded-file F32 comparison.
                let tolerance = if packed_same { 5e-3 } else { 3e-6 };
                if !err.is_finite() || err > tolerance + tolerance * f64::from(b).abs() {
                    return Err(format!("native {kind}: {a} vs {b}, {err}").into());
                }
                max = max.max(err);
                count += 1;
            }
            i += 1;
        }
        if i != tokens.len() {
            return Err("reference row count".into());
        }
    }
    println!("{} {:?} UUID={:02x?}: Vulkan vs actual pinned llama.cpp full/step: {count} scalars max_abs={max:.12e}, dispatches={}",args[1],gpu.info().kind,dev.uuid,session.report().native_dispatches);
    Ok(())
}
