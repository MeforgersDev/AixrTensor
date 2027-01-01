//! Explicit actual pretrained GGUF capture comparison to pinned llama.cpp.
use aixr_compact_decoder::recorded_decoder::{Limits as CaptureLimits, RecordedDecoder};
use aixr_compact_decoder::{load_llama, Limits};
use aixr_vulkan::{AdapterKind, AdapterPolicy, GeneratedCompiler, GeneratedLimits, VulkanBackend};
use std::{io::Read, path::Path, process::Command};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn compare(actual: &[Vec<f32>], reference: &[Vec<f32>], label: &str) -> Result<()> {
    if actual.len() != reference.len() {
        return Err("row count mismatch".into());
    }
    let mut n = 0;
    let mut max = 0f64;
    let mut error_sq = 0.;
    let mut ref_sq = 0.;
    for (a, r) in actual.iter().zip(reference) {
        if a.len() != r.len() {
            return Err("vocab mismatch".into());
        }
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
        };
        if argmax(a) != argmax(r) {
            return Err("pretrained argmax mismatch".into());
        }
        for (&v, &r) in a.iter().zip(r) {
            let d = (f64::from(v) - f64::from(r)).abs();
            if !d.is_finite() || d > 3e-4 + 3e-5 * f64::from(r).abs() {
                return Err(format!("{label}: {v} vs {r} ({d})").into());
            }
            n += 1;
            max = max.max(d);
            error_sq += d * d;
            ref_sq += f64::from(r).powi(2);
        }
    }
    let rel = (error_sq / ref_sq.max(f64::MIN_POSITIVE)).sqrt();
    if rel > 2e-5 {
        return Err(format!("{label}: relative L2 {rel}").into());
    }
    println!("{label}: {n} values, max_abs={max:.12e}, relative_l2={rel:.12e}, exact argmax");
    Ok(())
}
fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() < 5 || args.len() > 20 {
        return Err(
            "usage: recorded_pretrained REF_EXE MODEL COMPILER CACHE_DIR TOKEN [TOKEN...]".into(),
        );
    }
    let tokens = args[4..]
        .iter()
        .map(|v| {
            v.to_str()
                .ok_or("UTF-8 token")?
                .parse::<usize>()
                .map_err(|_| "invalid token")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut bytes = Vec::new();
    let max = Limits::default()
        .loader
        .max_file_bytes
        .min(256 * 1024 * 1024);
    std::fs::File::open(&args[1])?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err("model size limit".into());
    }
    let model = load_llama(&bytes, &Limits::default())?;
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan)?;
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some()
        && gpu.info().kind != AdapterKind::SoftwareCpu
    {
        return Err("software adapter expected".into());
    }
    let mut compiler = GeneratedCompiler::new(
        &gpu,
        Path::new(&args[2]),
        Path::new(&args[3]),
        GeneratedLimits::default(),
    )?;
    let capacity = tokens.len().next_power_of_two();
    let model_capture = RecordedDecoder::prepare(
        &model,
        &mut compiler,
        CaptureLimits {
            capacity,
            ..Default::default()
        },
    )?;
    let mut session = model_capture.session()?;
    let actual = session.append(&tokens)?;
    let cpu = model.session()?.append(&tokens)?;
    compare(&actual, &cpu, "Captured native vs native CPU")?;
    let out = Command::new(&args[0])
        .arg(&args[1])
        .args(tokens.iter().map(|v| v.to_string()))
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "actual reference failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    let data = std::str::from_utf8(&out.stdout)?;
    for kind in ["full", "step"] {
        let mut rows = Vec::new();
        for line in data.lines().filter(|r| r.starts_with(kind)) {
            let mut fields = line.split(',');
            if fields.next() != Some(kind)
                || fields.next().ok_or("missing row")?.parse::<usize>()? != rows.len()
            {
                return Err("reference row index".into());
            }
            rows.push(
                fields
                    .map(str::parse::<f32>)
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            );
        }
        compare(
            &actual,
            &rows,
            &format!("Captured native vs actual llama.cpp {kind}"),
        )?;
    }
    println!("actual captured pretrained device {:?}, report {:?}, recording {:?}, compiler {:?}, latest step {:?}",gpu.info().kind,model_capture.report(),model_capture.recording_stats()?,compiler.stats(),session.report());
    Ok(())
}
