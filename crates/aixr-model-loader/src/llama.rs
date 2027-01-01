//! Standard GGUF Llama token-ID subset. A separate explicit opt-in keeps the
//! original custom dialect strict. This is not a tokenizer implementation.
use super::{add, float, mul, string, uint, Error, Gguf, Limits, Result, Value};
use aixr_decoder::Config;
use std::collections::BTreeMap;

/// Validated architecture geometry and exact tensor schema. Missing output
/// weight is allowed only for the standard Llama family, and then uses the
/// token embedding matrix as the output projection.
#[derive(Debug, Clone)]
pub struct LlamaLayout {
    pub config: Config,
    pub shapes: BTreeMap<String, Vec<usize>>,
    pub tied_output: bool,
    /// Per-head key/value size; need not equal embedding width / head count.
    pub head_dim: usize,
}

fn optional_uint(g: &Gguf<'_>, key: &'static str, default: usize) -> Result<usize> {
    if g.metadata.contains_key(key) {
        uint(g, key)
    } else {
        Ok(default)
    }
}

fn optional_float(g: &Gguf<'_>, key: &'static str, default: f64) -> Result<f64> {
    // Standard architecture floats use the GGUF F32 metadata field.
    match g.metadata.get(key) {
        None => Ok(default),
        Some(Value::F32(f)) => Ok(f64::from(*f)),
        _ => Err(Error::InvalidMetadata(key)),
    }
}

fn optional_exact_uint(g: &Gguf<'_>, key: &'static str, expected: usize) -> Result<()> {
    if optional_uint(g, key, expected)? != expected {
        return Err(Error::InvalidMetadata(key));
    }
    Ok(())
}

fn optional_exact_float(g: &Gguf<'_>, key: &'static str, expected: f64) -> Result<()> {
    if optional_float(g, key, expected)? != expected {
        return Err(Error::InvalidMetadata(key));
    }
    Ok(())
}

fn array<'a, 'b>(g: &'b Gguf<'a>, key: &'static str, kind: u32) -> Result<Option<&'b [Value<'a>]>> {
    match g.metadata.get(key) {
        None => Ok(None),
        Some(Value::Array { kind: k, items }) if *k == kind => Ok(Some(items)),
        _ => Err(Error::InvalidMetadata(key)),
    }
}

const GEOMETRY: &[&str] = &[
    "llama.vocab_size",
    "llama.embedding_length",
    "llama.block_count",
    "llama.attention.head_count",
    "llama.attention.head_count_kv",
    "llama.feed_forward_length",
    "llama.context_length",
    "llama.rope.dimension_count",
    "llama.rope.freq_base",
    "llama.rope.scaling.type",
    "llama.rope.scaling.factor",
    "llama.rope.scale_linear",
    "llama.rope.scaling.finetuned",
    "llama.rope.scaling.original_context_length",
    "llama.attention.layer_norm_rms_epsilon",
    "llama.attention.key_length",
    "llama.attention.value_length",
    "llama.expert_count",
    "llama.expert_used_count",
];

const INFO_STRINGS: &[&str] = &[
    "general.name",
    "general.description",
    "general.author",
    "general.version",
    "general.organization",
    "general.license",
    "general.basename",
    "general.finetune",
    "general.size_label",
    "general.url",
    "general.repo_url",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.chat_template",
];

const TOKEN_IDS: &[&str] = &[
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.separator_token_id",
    "tokenizer.ggml.seperator_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
];

const TOKEN_FLAGS: &[&str] = &[
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.add_space_prefix",
    "tokenizer.ggml.remove_extra_whitespaces",
    "tokenizer.ggml.clean_spaces",
];

/// Informational GGUF model/dataset provenance is accepted only through
/// bounded, typed, declared indexed records. Never interpret as architecture
/// controls, resolve remote URLs or permit arbitrary general.* keys.
fn provenance_key(g: &Gguf<'_>, key: &str) -> Result<bool> {
    if matches!(key, "general.tags" | "general.languages") {
        return match g.metadata.get(key) {
            Some(Value::Array { kind: 8, items })
                if items.len() <= 4096 && items.iter().all(|v| matches!(v, Value::String(_))) =>
            {
                Ok(true)
            }
            _ => Err(Error::InvalidMetadata("general provenance list")),
        };
    }
    for (prefix, count_key) in [
        ("general.base_model.", "general.base_model.count"),
        ("general.dataset.", "general.dataset.count"),
    ] {
        let Some(rest) = key.strip_prefix(prefix) else {
            continue;
        };
        let count = match g.metadata.get(count_key) {
            Some(Value::U32(n)) if *n <= 4096 => *n as usize,
            _ => return Err(Error::InvalidMetadata("general provenance count")),
        };
        if rest == "count" {
            return Ok(true);
        }
        let (index, field) = rest
            .split_once('.')
            .ok_or(Error::InvalidMetadata("general provenance record"))?;
        let i = index
            .parse::<usize>()
            .map_err(|_| Error::InvalidMetadata("general provenance index"))?;
        if i >= count
            || i.to_string() != index
            || !matches!(
                field,
                "name"
                    | "organization"
                    | "version"
                    | "repo_url"
                    | "url"
                    | "author"
                    | "description"
                    | "doi"
                    | "uuid"
            )
            || !matches!(g.metadata.get(key), Some(Value::String(_)))
        {
            return Err(Error::InvalidMetadata("general provenance record"));
        }
        return Ok(true);
    }
    Ok(false)
}
fn validate_known_keys(g: &Gguf<'_>, architecture: &str) -> Result<()> {
    for &key in g.metadata.keys() {
        let geometry = key
            .strip_prefix(architecture)
            .and_then(|s| s.strip_prefix('.'))
            .is_some_and(|s| GEOMETRY.iter().any(|k| k.strip_prefix("llama.") == Some(s)));
        if !geometry
            && !provenance_key(g, key)?
            && !INFO_STRINGS.contains(&key)
            && !TOKEN_IDS.contains(&key)
            && !TOKEN_FLAGS.contains(&key)
            && !matches!(
                key,
                "general.architecture"
                    | "general.type"
                    | "general.alignment"
                    | "general.file_type"
                    | "general.quantization_version"
                    | "tokenizer.ggml.tokens"
                    | "tokenizer.ggml.scores"
                    | "tokenizer.ggml.token_type"
                    | "tokenizer.ggml.merges"
            )
        {
            return Err(Error::UnknownMetadata(key.to_string()));
        }
    }
    for &key in INFO_STRINGS {
        if g.metadata.contains_key(key) {
            string(g, key)?;
        }
    }
    for key in [
        "general.alignment",
        "general.file_type",
        "general.quantization_version",
    ] {
        if g.metadata.contains_key(key) {
            uint(g, key)?;
        }
    }
    if g.metadata.contains_key("general.type") && string(g, "general.type")? != "model" {
        return Err(Error::InvalidMetadata("general.type"));
    }
    for &key in TOKEN_FLAGS {
        if g.metadata.contains_key(key) && !matches!(g.metadata.get(key), Some(Value::Bool(_))) {
            return Err(Error::InvalidMetadata(key));
        }
    }
    Ok(())
}

fn vocab(g: &Gguf<'_>, key: &'static str) -> Result<usize> {
    // Token IDs are externally supplied; the vocabulary array establishes
    // output cardinality only. No BPE/SentencePiece or template evaluation.
    let tokens = array(g, "tokenizer.ggml.tokens", 8)?;
    let n = if g.metadata.contains_key(key) {
        uint(g, key)?
    } else {
        tokens.map(<[_]>::len).ok_or(Error::MissingMetadata(key))?
    };
    if n == 0 || tokens.is_some_and(|t| t.len() != n) {
        return Err(Error::InvalidMetadata("tokenizer.ggml.tokens"));
    }
    for (key, kind) in [
        ("tokenizer.ggml.scores", 6),
        ("tokenizer.ggml.token_type", 5),
    ] {
        if let Some(items) = array(g, key, kind)? {
            if items.len() != n {
                return Err(Error::InvalidMetadata(key));
            }
            if kind == 6
                && items
                    .iter()
                    .any(|v| !matches!(v, Value::F32(f) if f.is_finite()))
            {
                return Err(Error::InvalidMetadata(key));
            }
        }
    }
    array(g, "tokenizer.ggml.merges", 8)?;
    for &key in TOKEN_IDS {
        if let Some(value) = g.metadata.get(key) {
            let legacy_absent = matches!(
                key,
                "tokenizer.ggml.padding_token_id"
                    | "tokenizer.ggml.separator_token_id"
                    | "tokenizer.ggml.seperator_token_id"
            ) && *value == Value::U32(u32::MAX);
            if !legacy_absent && uint(g, key)? >= n {
                return Err(Error::InvalidMetadata(key));
            }
        }
    }
    if let (Some(a), Some(b)) = (
        g.metadata.get("tokenizer.ggml.separator_token_id"),
        g.metadata.get("tokenizer.ggml.seperator_token_id"),
    ) {
        if a != b {
            return Err(Error::InvalidMetadata("conflicting separator aliases"));
        }
    }
    Ok(n)
}

/// Standard GGUF dense bias-free Llama subset. Requires full adjacent-pair
/// RoPE, unscaled frequencies, uniform per-layer geometry, no MoE, no tensor
/// overrides. Rejects any unknown metadata rather than silently ignoring a
/// potentially semantic extension. Tensor payloads are still checked by the
/// subsequent native dense or compact loader.
pub fn llama_layout(g: &Gguf<'_>, limits: &Limits) -> Result<LlamaLayout> {
    standard_layout(g, limits, Family::Llama)
}
/// Explicit dense Qwen2 token-ID geometry: uniform full split-half RoPE,
/// separate Q/K/V projections and optional individual biases. No tokenizer
/// or scaled/sliding/MoE extension.
pub fn qwen2_layout(g: &Gguf<'_>, limits: &Limits) -> Result<LlamaLayout> {
    standard_layout(g, limits, Family::Qwen2)
}
/// Standard Qwen3 uniform dense token-ID architecture, with independent Q/K per-head RMS norm.
pub fn qwen3_layout(g: &Gguf<'_>, limits: &Limits) -> Result<LlamaLayout> {
    standard_layout(g, limits, Family::Qwen3)
}
/// Original Gemma (not Gemma2/3/4): tied output, split-half RoPE and GELU gated FFN.
pub fn gemma_layout(g: &Gguf<'_>, limits: &Limits) -> Result<LlamaLayout> {
    standard_layout(g, limits, Family::Gemma)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Llama,
    Qwen2,
    Qwen3,
    Gemma,
}
fn standard_layout(g: &Gguf<'_>, limits: &Limits, family: Family) -> Result<LlamaLayout> {
    let architecture = match family {
        Family::Llama => "llama",
        Family::Qwen2 => "qwen2",
        Family::Qwen3 => "qwen3",
        Family::Gemma => "gemma",
    };
    macro_rules! arch_key {
        ($suffix:literal) => {
            match family {
                Family::Llama => concat!("llama.", $suffix),
                Family::Qwen2 => concat!("qwen2.", $suffix),
                Family::Qwen3 => concat!("qwen3.", $suffix),
                Family::Gemma => concat!("gemma.", $suffix),
            }
        };
    }

    if string(g, "general.architecture")? != architecture {
        return Err(Error::InvalidMetadata("general.architecture"));
    }
    validate_known_keys(g, architecture)?;
    let q = uint(g, arch_key!("attention.head_count"))?;
    let eps_key = arch_key!("attention.layer_norm_rms_epsilon");
    if !matches!(g.metadata.get(eps_key), Some(Value::F32(_))) {
        return Err(Error::InvalidMetadata(eps_key));
    }
    let c = Config {
        vocab: vocab(g, arch_key!("vocab_size"))?,
        width: uint(g, arch_key!("embedding_length"))?,
        layers: uint(g, arch_key!("block_count"))?,
        query_heads: q,
        kv_heads: optional_uint(g, arch_key!("attention.head_count_kv"), q)?,
        hidden: uint(g, arch_key!("feed_forward_length"))?,
        max_sequence: uint(g, arch_key!("context_length"))?,
        rope_base: optional_float(g, arch_key!("rope.freq_base"), 10000.)?,
        epsilon: float(g, eps_key)?,
        max_elements: limits.max_weight_elements.max(limits.max_cache_elements),
    };
    if c.max_sequence > limits.max_sequence {
        return Err(Error::Limit("sequence"));
    }
    if c.layers > limits.max_layers {
        return Err(Error::Limit("layers"));
    }
    let explicit_heads = matches!(family, Family::Qwen3 | Family::Gemma);
    let hd = if explicit_heads {
        // Unlike the legacy decoder, these architectures can project wider
        // attention vectors than their embedding width. Every native matrix,
        // cache and logical weight bound below uses the explicit head size.
        if [
            c.vocab,
            c.width,
            c.layers,
            c.query_heads,
            c.kv_heads,
            c.hidden,
            c.max_sequence,
        ]
        .contains(&0)
            || !c.query_heads.is_multiple_of(c.kv_heads)
            || !c.rope_base.is_finite()
            || c.rope_base <= 1.
            || !c.epsilon.is_finite()
            || c.epsilon <= 0.
            || !(c.epsilon as f32).is_finite()
            || c.epsilon as f32 == 0.
        {
            return Err(Error::InvalidMetadata("attention geometry"));
        }
        let fallback = c.width.checked_div(c.query_heads).ok_or(Error::Overflow)?;
        let hd = optional_uint(g, arch_key!("attention.key_length"), fallback)?;
        if hd == 0 || !hd.is_multiple_of(2) {
            return Err(Error::InvalidMetadata("head dimension"));
        }
        hd
    } else {
        c.validate()?;
        c.head_dim()?
    };
    optional_exact_uint(g, arch_key!("attention.key_length"), hd)?;
    optional_exact_uint(g, arch_key!("attention.value_length"), hd)?;
    optional_exact_uint(g, arch_key!("rope.dimension_count"), hd)?;
    optional_exact_uint(g, arch_key!("expert_count"), 0)?;
    optional_exact_uint(g, arch_key!("expert_used_count"), 0)?;
    if g.metadata.contains_key(arch_key!("rope.scaling.type"))
        && !matches!(
            string(g, arch_key!("rope.scaling.type"))?,
            "none" | "linear"
        )
    {
        return Err(Error::InvalidMetadata(arch_key!("rope.scaling.type")));
    }
    optional_exact_float(g, arch_key!("rope.scaling.factor"), 1.)?;
    optional_exact_float(g, arch_key!("rope.scale_linear"), 1.)?;
    if let Some(v) = g.metadata.get(arch_key!("rope.scaling.finetuned")) {
        if !matches!(v, Value::Bool(false)) {
            return Err(Error::InvalidMetadata(arch_key!("rope.scaling.finetuned")));
        }
    }
    optional_exact_uint(
        g,
        arch_key!("rope.scaling.original_context_length"),
        c.max_sequence,
    )?;
    let kw = mul(hd, c.kv_heads)?;
    let qw = mul(hd, c.query_heads)?;
    let cache = mul(mul(mul(2, kw)?, c.max_sequence)?, c.layers)?;
    if cache > limits.max_cache_elements {
        return Err(Error::Limit("cache elements"));
    }

    let tied_output = !g.descriptors().iter().any(|d| d.name == "output.weight");
    if family == Family::Gemma && !tied_output {
        return Err(Error::InvalidMetadata("Gemma tied output"));
    }
    let mut shapes = super::expected_shapes_geometry(&c, hd)?;
    if tied_output {
        shapes.remove("output.weight");
    }
    if family == Family::Qwen3 {
        for layer in 0..c.layers {
            for name in ["attn_q_norm", "attn_k_norm"] {
                shapes.insert(format!("blk.{layer}.{name}.weight"), vec![hd]);
            }
        }
    }
    if family == Family::Qwen2 {
        let mut optional = vec![("output.bias".to_owned(), c.vocab)];
        for layer in 0..c.layers {
            for (name, width) in [("attn_q", qw), ("attn_k", kw), ("attn_v", kw)] {
                optional.push((format!("blk.{layer}.{name}.bias"), width));
            }
        }
        for (name, width) in optional {
            if g.descriptors().iter().any(|d| d.name == name) {
                shapes.insert(name, vec![width]);
            }
        }
    }

    // Also preflight logical dense-equivalent size, counting the tied output
    // once more. Dense materialization needs that extra allocation; compact
    // mode conservatively applies the same logical weight budget.
    let mut total = 0usize;
    for shape in shapes.values() {
        let elements = shape.iter().try_fold(1usize, |n, &d| mul(n, d))?;
        if elements > limits.container.max_elements {
            return Err(Error::Limit("tensor elements"));
        }
        total = add(total, elements)?;
    }
    if tied_output {
        total = add(total, mul(c.width, c.vocab)?)?;
    }
    if total > limits.max_weight_elements {
        return Err(Error::Limit("weight elements"));
    }
    Ok(LlamaLayout {
        config: c,
        shapes,
        tied_output,
        head_dim: hd,
    })
}
