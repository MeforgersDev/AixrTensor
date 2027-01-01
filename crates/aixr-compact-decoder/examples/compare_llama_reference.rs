//! Optional actual pinned llama.cpp CPU reference. The independently built
//! C binary is invoked on the same GGUF bytes and input token IDs.
use std::io::Read;
use std::path::Path;

fn read_model(path: &Path, max_bytes: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut data = Vec::new();
    std::fs::File::open(path)?
        .take(max_bytes as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() > max_bytes {
        return Err("model byte limit".into());
    }
    Ok(data)
}

fn rows(
    text: &str,
    n: usize,
    vocab: usize,
    kind: &str,
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let mut result = Vec::with_capacity(n);
    for row in text.lines().filter(|r| r.starts_with(kind)) {
        let mut fields = row.split(',');
        if fields.next() != Some(kind)
            || fields.next().ok_or("missing position")?.parse::<usize>()? != result.len()
        {
            return Err("mismatched reference row index".into());
        }
        let logit = fields
            .map(str::parse::<f32>)
            .collect::<Result<Vec<_>, _>>()?;
        if logit.len() != vocab || logit.iter().any(|x| !x.is_finite()) {
            return Err("invalid reference output".into());
        }
        result.push(logit);
    }
    if result.len() != n {
        return Err("reference row count".into());
    }
    Ok(result)
}
fn close(
    name: &str,
    actual: &[Vec<f32>],
    reference: &[Vec<f32>],
    tolerance: f64,
    pretrained: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut max_abs: f64 = 0.;
    let mut count = 0usize;
    let mut err2 = 0f64;
    let mut ref2 = 0f64;
    if actual.len() != reference.len() {
        return Err("row length mismatch".into());
    }
    for (i, (a, r)) in actual.iter().zip(reference).enumerate() {
        if a.len() != r.len() {
            return Err("vocab length mismatch".into());
        }
        if pretrained {
            let argmax = |values: &[f32]| {
                values
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i)
            };
            if argmax(a) != argmax(r) {
                return Err(format!("{name} row {i}: argmax mismatch").into());
            }
        }
        for (j, (&a, &r)) in a.iter().zip(r).enumerate() {
            let error = (f64::from(a) - f64::from(r)).abs();
            max_abs = max_abs.max(error);
            err2 += error * error;
            ref2 += f64::from(r).powi(2);
            if !error.is_finite() || error > tolerance + tolerance * f64::from(r).abs() {
                return Err(format!("{name} row {i} token {j}: {a} vs {r}, error {error}").into());
            }
            count += 1;
        }
    }
    let relative_l2 = (err2 / ref2.max(f64::MIN_POSITIVE)).sqrt();
    if pretrained && relative_l2 > 2e-5 {
        return Err(format!("{name}: relative L2 {relative_l2}").into());
    }
    println!(
        "{name}: {count} values, max_abs={max_abs:.12e}, relative_l2={relative_l2:.12e}{}",
        if pretrained { "; exact argmax" } else { "" }
    );
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let binary = args
        .next()
        .ok_or("usage: compare_llama_reference REFERENCE_EXE MODEL TOKEN [TOKEN...]")?;
    let first = args.next().ok_or("model path")?;
    let pretrained = first == "--pretrained";
    let qwen2 = first == "--qwen2";
    let qwen3 = first == "--qwen3";
    let gemma = first == "--gemma";
    let packed_k = first == "--k-packed";
    let packed_activation = first == "--packed-activation";
    let bf16_activation = first == "--bf16-activation";
    let path = if pretrained
        || qwen2
        || qwen3
        || gemma
        || packed_k
        || packed_activation
        || bf16_activation
    {
        args.next().ok_or("model path")?
    } else {
        first
    };
    let tokens = args
        .take(129)
        .map(|s| {
            s.to_str()
                .ok_or("token UTF-8")?
                .parse::<usize>()
                .map_err(|_| "invalid token")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if tokens.is_empty() || tokens.len() > 128 {
        return Err("token bound".into());
    }
    let limits = aixr_compact_decoder::Limits::default();
    let bytes = read_model(Path::new(&path), limits.loader.max_file_bytes)?;
    let dense = if qwen2 || qwen3 || gemma {
        None
    } else {
        Some(aixr_model_loader::load_llama(&bytes, &limits.loader)?)
    };
    let native = if qwen3 {
        aixr_compact_decoder::load_qwen3(&bytes, &limits)?
    } else if gemma {
        aixr_compact_decoder::load_gemma(&bytes, &limits)?.with_gemma_fp16_gelu()?
    } else if qwen2 {
        aixr_compact_decoder::load_qwen2(&bytes, &limits)?
    } else {
        aixr_compact_decoder::load_llama(&bytes, &limits)?
    };
    // Keep this independent fixture checker bounded even though the native
    // loader can accept larger models. Upstream output is materialized below.
    let vocab = native.config().vocab;
    if vocab > 65536
        || vocab
            .checked_mul(tokens.len())
            .is_none_or(|n| n > 4 * 1024 * 1024)
    {
        return Err("reference comparison vocabulary bound".into());
    }
    let full = if let Some(dense) = dense {
        Some(dense.model.prefill(&tokens)?)
    } else {
        None
    };
    let step = native.session()?.append(&tokens)?;
    let output = std::process::Command::new(binary)
        .arg(path)
        .args(tokens.iter().map(usize::to_string))
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "upstream execution failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let text = String::from_utf8(output.stdout)?;
    if text.lines().count() != tokens.len() * 2 {
        return Err("unexpected native reference lines".into());
    }
    let ref_full = rows(&text, tokens.len(), vocab, "full")?;
    let ref_step = rows(&text, tokens.len(), vocab, "step")?;
    if gemma {
        let native_fp32 = aixr_compact_decoder::load_gemma(&bytes, &limits)?
            .session()?
            .append(&tokens)?;
        let delta = native_fp32
            .iter()
            .zip(&ref_step)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
            .fold(0., f64::max);
        println!("Gemma native FP32 GELU vs pinned FP16 table max_abs={delta:.12e}; strict reference comparison uses explicit binary16 compatibility mode");
    }
    // CPU GGML's packed dot path quantizes F32 activations to Q8_K,
    // unlike Aixr's strict F32 activation path. Use a separate declared
    // mixed tolerance (0.5%/0.005 absolute) for same-file packed tests;
    // decoded F32 reference comparisons remain strict.
    let external_tolerance = if pretrained {
        2e-4
    } else if packed_k || packed_activation || bf16_activation {
        5e-3
    } else {
        3e-6
    };
    if packed_k {
        println!("Actual same-file packed GGML Q8_K activation dot vs native F32 activation dot, mixed tolerance={external_tolerance}");
    } else if packed_activation {
        println!("Actual same-file packed GGML Q8_0/Q8_K activation dot vs native F32 activation dot, mixed tolerance={external_tolerance}");
    } else if bf16_activation {
        println!("Actual same-file GGML BF16 activation dot vs native F32 activation dot, mixed tolerance={external_tolerance}");
    }
    close(
        "llama.cpp full vs llama.cpp incremental",
        &ref_full,
        &ref_step,
        external_tolerance,
        pretrained,
    )?;
    if let Some(full) = &full {
        close(
            "Aixr dense full vs actual llama.cpp full",
            full,
            &ref_full,
            external_tolerance,
            pretrained,
        )?;
    }
    close(
        "Aixr compact incremental vs actual llama.cpp incremental",
        &step,
        &ref_step,
        external_tolerance,
        pretrained,
    )?;
    if let Some(full) = &full {
        close(
            "Aixr dense full vs Aixr compact incremental",
            full,
            &step,
            if pretrained { 2e-4 } else { 3e-6 },
            pretrained,
        )?;
    }
    if qwen2 || qwen3 || gemma {
        close(
            "Aixr standard family compact incremental vs actual llama.cpp full",
            &step,
            &ref_full,
            if pretrained { 2e-4 } else { 3e-6 },
            pretrained,
        )?;
    }
    Ok(())
}
