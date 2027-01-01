//! Complete independently generated tiny standard Llama model fixtures,
//! converted by native mixed-policy writer and executed through normal
//! native model loading and prefill/step entry points.
use aixr_compact_decoder::{load_llama, Limits};
use aixr_gguf::{
    convert::{prepare, Calibration, ErrorGate, Policy, Rule},
    encoder::EncodeType,
    parse,
    writer::{plan, TensorSpec},
    Type, Value,
};
use std::{collections::BTreeMap, path::Path};
const W: usize = 256;
const H: usize = 256;
const V: usize = 17;
const Q: usize = 8;
const KV: usize = 4;
fn source(path: &Path, tied: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut metadata = BTreeMap::from([
        ("general.architecture", Value::String("llama")),
        ("general.type", Value::String("model")),
        (
            "general.name",
            Value::String("Native Aixr original synthetic converter fixture"),
        ),
        ("general.alignment", Value::U32(32)),
        ("tokenizer.ggml.model", Value::String("none")),
        ("llama.rope.scaling.type", Value::String("none")),
        ("llama.attention.layer_norm_rms_epsilon", Value::F32(0.125)),
        ("llama.rope.freq_base", Value::F32(10000.)),
    ]);
    for (k, v) in [
        ("llama.vocab_size", V),
        ("llama.embedding_length", W),
        ("llama.block_count", 1),
        ("llama.attention.head_count", Q),
        ("llama.attention.head_count_kv", KV),
        ("llama.feed_forward_length", H),
        ("llama.context_length", 32),
        ("llama.rope.dimension_count", W / Q),
        ("llama.attention.key_length", W / Q),
    ] {
        metadata.insert(k, Value::U32(v as u32));
    }
    let mut specs = vec![];
    for (name, shape) in [
        ("token_embd.weight", vec![W, V]),
        ("output_norm.weight", vec![W]),
        ("output.weight", vec![W, V]),
        ("blk.0.attn_norm.weight", vec![W]),
        ("blk.0.attn_q.weight", vec![W, W]),
        ("blk.0.attn_k.weight", vec![W, W / Q * KV]),
        ("blk.0.attn_v.weight", vec![W, W / Q * KV]),
        ("blk.0.attn_output.weight", vec![W, W]),
        ("blk.0.ffn_norm.weight", vec![W]),
        ("blk.0.ffn_gate.weight", vec![W, H]),
        ("blk.0.ffn_up.weight", vec![W, H]),
        ("blk.0.ffn_down.weight", vec![H, W]),
    ] {
        if tied && name == "output.weight" {
            continue;
        }
        specs.push(TensorSpec {
            name,
            dimensions: shape,
            dtype: Type::F32,
        });
    }
    let p = plan(&metadata, specs, &aixr_gguf::Limits::default(), 1 << 24)?;
    let mut seed = 0;
    p.write_atomic(path, |t, out| {
        for j in 0..t.dimensions.iter().product() {
            let value = if t.dimensions.len() == 1 {
                0.875 + (j % 5) as f32 / 32.
            } else {
                let a = ((j * 47 + j / 11 * 31 + seed * 73) % 509) as f32 / 254. - 1.;
                let b = ((j * 17 + j / 19 * 11 + seed * 37) % 113) as f32 / 56. - 1.;
                let amp = if t.name == "token_embd.weight" {
                    0.012
                } else {
                    0.003
                };
                (a * 0.7 + b * 0.3) * amp
            };
            out.write_all(&value.to_le_bytes())?;
        }
        seed += 1;
        Ok(())
    })?;
    Ok(())
}
fn rule(f: EncodeType) -> Rule {
    Rule {
        candidates: vec![f],
        gate: ErrorGate {
            max_abs: 0.01,
            max_relative_l2: 0.5,
            max_weighted_relative_l2: 0.5,
        },
        preserve_on_failure: false,
    }
}
fn check(
    path: &Path,
    source: &[u8],
    original: &[Vec<f32>],
    f: EncodeType,
    mixed: bool,
    tied: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let gl = aixr_gguf::Limits::default();
    let g = parse(source, &gl)?;
    let mut policy = Policy {
        matrix: rule(f),
        per_tensor: BTreeMap::new(),
        per_layer: BTreeMap::new(),
        calibration: BTreeMap::new(),
        max_total_elements: 1 << 23,
        max_candidate_elements: 1 << 23,
        max_output_bytes: 1 << 24,
    };
    if f.dtype().is_iqgrid() {
        // Keep the full network intact while exercising a true packed
        // embedding/output projection through the regular conversion path.
        policy.matrix = rule(EncodeType::F32);
        let mut iq = rule(f);
        iq.gate.max_relative_l2 = 0.85;
        iq.gate.max_weighted_relative_l2 = 0.85;
        policy.per_tensor.insert("token_embd.weight".into(), iq);
    }
    if mixed {
        policy.per_layer.insert(0, rule(EncodeType::Q4K));
        policy
            .per_tensor
            .insert("blk.0.attn_v.weight".into(), rule(EncodeType::Q6K));
        policy
            .per_tensor
            .insert("blk.0.ffn_down.weight".into(), rule(EncodeType::Q5K));
        let profile: Vec<_> = (0..W * 4)
            .map(|i| ((i * 7 % 97) as f32 - 48.) / 48.)
            .collect();
        policy.calibration.insert(
            "blk.0.attn_v.weight".into(),
            Calibration::from_rows(W, &profile, 4)?,
        );
    }
    let converted = prepare(&g, &policy, &gl)?;
    converted.write_atomic(path)?;
    let report = converted.report();
    let bytes = std::fs::read(path)?;
    let re = parse(&bytes, &gl)?;
    assert_eq!(report.output_file_bytes, bytes.len());
    if f.dtype().is_iqgrid() {
        assert_eq!(
            re.tensor("token_embd.weight")?.descriptor().dtype,
            f.dtype()
        );
    }
    assert_eq!(re.tensor("output.weight").is_err(), tied);
    for d in g.descriptors() {
        let other = re.tensor(d.name)?;
        assert_eq!(other.descriptor().dimensions, d.dimensions);
        if d.dimensions.len() == 1 {
            assert_eq!(g.tensor(d.name)?.bytes(), other.bytes());
        }
    }
    let limits = Limits::default();
    let model = load_llama(&bytes, &limits)?;
    let ids = [1, 3, 4, 3, 5, 7];
    let logits = model.session()?.append(&ids)?;
    let mut meta = re.metadata.clone();
    meta.insert("general.file_type", Value::U32(0));
    meta.remove("general.quantization_version");
    let specs = re
        .descriptors()
        .iter()
        .map(|d| TensorSpec {
            name: d.name,
            dimensions: d.dimensions.clone(),
            dtype: Type::F32,
        })
        .collect();
    let decoded_plan = plan(&meta, specs, &gl, 1 << 24)?;
    let decoded_path = path.with_file_name(format!(
        "{}-decoded.gguf",
        path.file_stem()
            .and_then(|s| s.to_str())
            .ok_or("fixture stem")?
    ));
    decoded_plan.write_atomic(&decoded_path, |t, w| {
        for x in re.tensor(t.name)?.decode()? {
            w.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    })?;
    let decoded_bytes = std::fs::read(&decoded_path)?;
    assert_eq!(
        logits,
        load_llama(&decoded_bytes, &limits)?
            .session()?
            .append(&ids)?
    );
    let oracle = aixr_model_loader::load_llama(&bytes, &limits.loader)?
        .model
        .prefill(&ids)?;
    let mut session = model.session()?;
    let mut incremental = Vec::new();
    for i in ids {
        incremental.extend(session.append(&[i])?);
    }
    assert_eq!(incremental, logits);
    let mut max_abs = 0f64;
    let mut residual = 0f64;
    let mut base = 0f64;
    let mut dense_error = 0f64;
    let mut count = 0;
    for ((a, b), c) in logits.iter().zip(original).zip(&oracle) {
        for ((&a, &b), &c) in a.iter().zip(b).zip(c) {
            let a = f64::from(a);
            let b = f64::from(b);
            let c = f64::from(c);
            let e = (a - b).abs();
            max_abs = max_abs.max(e);
            residual += e * e;
            base += b * b;
            dense_error = dense_error.max((a - c).abs());
            count += 1;
        }
    }
    let rel = (residual / base).sqrt();
    // Predeclared limits for the generated tiny model, not a checkpoint or
    // task-level accuracy guarantee. True accuracy is always model-specific.
    let rel_gate = match f {
        EncodeType::Q2K => 0.7,
        EncodeType::Q3K => 0.5,
        EncodeType::Q4K | EncodeType::Q4_0 => 0.35,
        EncodeType::Q5K => 0.2,
        EncodeType::Q6K => 0.1,
        EncodeType::Q8_0 => 0.05,
        EncodeType::F16 | EncodeType::Bf16 => 0.02,
        EncodeType::Tq1_0 | EncodeType::Tq2_0 | EncodeType::Ptq1_0 => 1.0,
        EncodeType::Iq4Nl | EncodeType::Iq4Xs => 0.35,
        EncodeType::Iq2Xxs
        | EncodeType::Iq2Xs
        | EncodeType::Iq3Xxs
        | EncodeType::Iq1S
        | EncodeType::Iq3S
        | EncodeType::Iq2S
        | EncodeType::Iq1M => 0.9,
        _ => 0.,
    };
    assert!(
        rel < rel_gate && max_abs < 0.05,
        "{f:?} relative={rel} abs={max_abs}"
    );
    assert!(dense_error < 3e-6);
    println!("{} tied={tied}: {count} exact same-file native incremental logits, dense-oracle abs={dense_error:.8e}, original-reference rel_l2={rel:.8e}, max_abs={max_abs:.8e}; payload {} -> {}, work={} scalar candidates",path.display(),report.input_payload_bytes,report.output_payload_bytes,report.candidate_elements);
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let folder = std::path::PathBuf::from(std::env::args_os().nth(1).ok_or("output folder")?);
    let lowbit = std::env::args().nth(2).as_deref() == Some("--lowbit");
    let iq_grid = std::env::args().nth(2).as_deref() == Some("--iq-grid");
    std::fs::create_dir_all(&folder)?;
    let modes: &[bool] = if lowbit || iq_grid {
        &[true]
    } else {
        &[true, false]
    };
    for &tied in modes {
        let kind = if tied { "tied" } else { "untied" };
        let source_file = folder.join(format!("{kind}-source.gguf"));
        source(&source_file, tied)?;
        let bytes = std::fs::read(&source_file)?;
        let original = load_llama(&bytes, &Limits::default())?
            .session()?
            .append(&[1, 3, 4, 3, 5, 7])?;
        if tied {
            let formats: &[(EncodeType, &str)] = if iq_grid {
                &[
                    (EncodeType::Iq2Xxs, "iq2_xxs"),
                    (EncodeType::Iq2Xs, "iq2_xs"),
                    (EncodeType::Iq2S, "iq2_s"),
                    (EncodeType::Iq3Xxs, "iq3_xxs"),
                    (EncodeType::Iq3S, "iq3_s"),
                    (EncodeType::Iq1S, "iq1_s"),
                    (EncodeType::Iq1M, "iq1_m"),
                ]
            } else if lowbit {
                &[
                    (EncodeType::Tq1_0, "tq1_0"),
                    (EncodeType::Tq2_0, "tq2_0"),
                    (EncodeType::Ptq1_0, "ptq1_0"),
                    (EncodeType::Iq4Nl, "iq4_nl"),
                    (EncodeType::Iq4Xs, "iq4_xs"),
                ]
            } else {
                &[
                    (EncodeType::Q2K, "q2k"),
                    (EncodeType::Q3K, "q3k"),
                    (EncodeType::Q4K, "q4k"),
                    (EncodeType::Q5K, "q5k"),
                    (EncodeType::Q6K, "q6k"),
                    (EncodeType::Q4_0, "q4_0"),
                    (EncodeType::Q8_0, "q8_0"),
                    (EncodeType::F16, "f16"),
                    (EncodeType::Bf16, "bf16"),
                ]
            };
            for &(f, name) in formats {
                check(
                    &folder.join(format!("tied-{name}.gguf")),
                    &bytes,
                    &original,
                    f,
                    false,
                    true,
                )?;
            }
        } else {
            check(
                &folder.join("untied-mixed.gguf"),
                &bytes,
                &original,
                EncodeType::Q8_0,
                true,
                false,
            )?;
        }
    }
    Ok(())
}
