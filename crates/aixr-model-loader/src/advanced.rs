//! Strict standard decoder metadata with heterogeneous layer geometry, native
//! rotary policies, packed QKV and routed/shared expert tensor contracts.
//! Kept separate from the older fixed-geometry decoder admission.
use super::{add, mul, Error, Gguf, Limits, Result, Value};
use aixr_gguf::Type;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Llama,
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Deci,
    Phi3,
    Gemma2,
}
impl Family {
    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen2Moe => "qwen2moe",
            Self::Qwen3 => "qwen3",
            Self::Deci => "deci",
            Self::Phi3 => "phi3",
            Self::Gemma2 => "gemma2",
        }
    }
    pub fn split_half(self) -> bool {
        !matches!(self, Self::Llama | Self::Deci)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scaling {
    None,
    Linear,
    Yarn,
    LongRope,
}
#[derive(Debug, Clone)]
pub struct Rotary {
    pub dimension: usize,
    pub base: f64,
    pub scaling: Scaling,
    pub factor: f64,
    pub original_context: usize,
    pub magnitude: f64,
    pub extrapolation: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub frequency_tensor: Option<String>,
    pub short_tensor: Option<String>,
    pub long_tensor: Option<String>,
}
#[derive(Debug, Clone)]
pub struct LayerGeometry {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub shared_hidden: usize,
    pub expert_scale: f32,
    pub packed_qkv: bool,
    pub attention_window: Option<usize>,
}
impl LayerGeometry {
    pub fn query_width(&self) -> Result<usize> {
        mul(self.query_heads, self.head_dim)
    }
    pub fn kv_width(&self) -> Result<usize> {
        mul(self.kv_heads, self.head_dim)
    }
}
#[derive(Debug, Clone)]
pub struct Layout {
    pub family: Family,
    pub width: usize,
    pub vocab: usize,
    pub layers: Vec<LayerGeometry>,
    pub context: usize,
    pub epsilon: f32,
    pub rotary: Rotary,
    pub rotary_base_swa: Option<f64>,
    pub attention_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    pub attention_scale: Option<f32>,
    pub tied_output: bool,
    pub shapes: BTreeMap<String, Vec<usize>>,
    pub logical_weights: usize,
    pub max_cache_elements: usize,
}

const FIELDS: &[&str] = &[
    "vocab_size",
    "embedding_length",
    "block_count",
    "attention.head_count",
    "attention.head_count_kv",
    "feed_forward_length",
    "context_length",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
    "rope.scaling.finetuned",
    "rope.scaling.original_context_length",
    "rope.scaling.attn_factor",
    "rope.scaling.yarn_ext_factor",
    "rope.scaling.yarn_attn_factor",
    "rope.scaling.yarn_beta_fast",
    "rope.scaling.yarn_beta_slow",
    "attention.layer_norm_rms_epsilon",
    "attention.key_length",
    "attention.value_length",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_feed_forward_length",
    "expert_weights_scale",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base_swa",
    "attn_logit_softcapping",
    "final_logit_softcapping",
];
const GENERAL_TEXT: &[&str] = &[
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
const GENERAL_UINT: &[&str] = &[
    "general.alignment",
    "general.file_type",
    "general.quantization_version",
];
const TOKEN_IDS: &[&str] = &[
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.separator_token_id",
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

fn field_error(key: &str) -> Error {
    Error::UnknownMetadata(key.to_owned())
}
struct Fields<'a, 'b> {
    g: &'b Gguf<'a>,
    family: Family,
}
impl Fields<'_, '_> {
    fn field(&self, name: &str) -> Option<&Value<'_>> {
        self.g
            .metadata
            .get(format!("{}.{}", self.family.name(), name).as_str())
    }
    fn uint(&self, name: &str, default: Option<usize>) -> Result<usize> {
        match self.field(name) {
            Some(Value::U32(n)) => Ok(*n as usize),
            None => default.ok_or_else(|| field_error(name)),
            _ => Err(field_error(name)),
        }
    }
    fn vector(&self, name: &str, n: usize, default: Option<&[usize]>) -> Result<Vec<usize>> {
        match self.field(name) {
            Some(Value::U32(x)) => Ok(vec![*x as usize; n]),
            Some(Value::Array { kind: 4, items }) if items.len() == n => items
                .iter()
                .map(|x| match x {
                    Value::U32(v) => Ok(*v as usize),
                    _ => Err(field_error(name)),
                })
                .collect(),
            None => default.map(<[_]>::to_vec).ok_or_else(|| field_error(name)),
            _ => Err(field_error(name)),
        }
    }
    fn float(&self, name: &str, default: Option<f64>) -> Result<f64> {
        match self.field(name) {
            Some(Value::F32(n)) if n.is_finite() => Ok(f64::from(*n)),
            None => default.ok_or_else(|| field_error(name)),
            _ => Err(field_error(name)),
        }
    }
    fn validate_keys(&self) -> Result<()> {
        for (&key, value) in &self.g.metadata {
            if let Some(s) = key
                .strip_prefix(self.family.name())
                .and_then(|s| s.strip_prefix('.'))
            {
                if FIELDS.contains(&s) {
                    continue;
                }
            }
            let valid = match key {
                "general.architecture" => {
                    matches!(value, Value::String(s) if *s == self.family.name())
                }
                "general.type" => matches!(value, Value::String("model")),
                "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" => {
                    matches!(value, Value::Array { kind: 8, .. })
                }
                "tokenizer.ggml.scores" => {
                    matches!(value, Value::Array { kind:6, items } if items.iter().all(|x| matches!(x,Value::F32(v) if v.is_finite())))
                }
                "tokenizer.ggml.token_type" => matches!(value, Value::Array { kind: 5, .. }),
                _ if GENERAL_TEXT.contains(&key) => matches!(value, Value::String(_)),
                _ if GENERAL_UINT.contains(&key) || TOKEN_IDS.contains(&key) => {
                    matches!(value, Value::U32(_))
                }
                _ if TOKEN_FLAGS.contains(&key) => matches!(value, Value::Bool(_)),
                _ => false,
            };
            if !valid {
                return Err(field_error(key));
            }
        }
        Ok(())
    }
    fn vocab(&self) -> Result<usize> {
        let tokens = match self.g.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Array { kind: 8, items }) => Some(items.len()),
            None => None,
            _ => return Err(field_error("tokenizer.ggml.tokens")),
        };
        let n = self.uint("vocab_size", tokens)?;
        if n == 0 || tokens.is_some_and(|t| t != n) {
            return Err(field_error("vocab size"));
        }
        for key in ["tokenizer.ggml.scores", "tokenizer.ggml.token_type"] {
            if let Some(Value::Array { items, .. }) = self.g.metadata.get(key) {
                if items.len() != n {
                    return Err(field_error(key));
                }
            }
        }
        for &key in TOKEN_IDS {
            if let Some(Value::U32(v)) = self.g.metadata.get(key) {
                if *v as usize >= n {
                    return Err(field_error(key));
                }
            }
        }
        Ok(n)
    }
}

pub fn layout(g: &Gguf<'_>, limits: &Limits) -> Result<Layout> {
    let family = match g.metadata.get("general.architecture") {
        Some(Value::String("llama")) => Family::Llama,
        Some(Value::String("qwen2")) => Family::Qwen2,
        Some(Value::String("qwen2moe")) => Family::Qwen2Moe,
        Some(Value::String("qwen3")) => Family::Qwen3,
        Some(Value::String("deci")) => Family::Deci,
        Some(Value::String("phi3")) => Family::Phi3,
        Some(Value::String("gemma2")) => Family::Gemma2,
        _ => return Err(Error::InvalidMetadata("general.architecture")),
    };
    let f = Fields { g, family };
    f.validate_keys()?;
    let width = f.uint("embedding_length", None)?;
    let n = f.uint("block_count", None)?;
    let context = f.uint("context_length", None)?;
    let vocab = f.vocab()?;
    let eps = f.float("attention.layer_norm_rms_epsilon", None)? as f32;
    if width == 0
        || n == 0
        || n > limits.max_layers
        || context == 0
        || context > limits.max_sequence
        || !eps.is_finite()
        || eps <= 0.
    {
        return Err(Error::Limit("geometry"));
    }
    let q = f.vector("attention.head_count", n, None)?;
    let kv = f.vector("attention.head_count_kv", n, Some(&q))?;
    let hidden = f.vector("feed_forward_length", n, None)?;
    if family != Family::Deci
        && (q.iter().any(|x| *x != q[0])
            || kv.iter().any(|x| *x != kv[0])
            || hidden.iter().any(|x| *x != hidden[0]))
    {
        return Err(Error::InvalidMetadata("nonuniform architecture"));
    }
    if q[0] == 0 || !width.is_multiple_of(q[0]) {
        return Err(Error::InvalidMetadata("head geometry"));
    }
    let hd = f.uint("attention.key_length", Some(width / q[0]))?;
    if hd == 0 || !hd.is_multiple_of(2) || f.uint("attention.value_length", Some(hd))? != hd {
        return Err(Error::InvalidMetadata("head/key/value geometry"));
    }
    let n_exp = f.uint("expert_count", Some(0))?;
    if n_exp > 256
        || (family == Family::Qwen2Moe && n_exp == 0)
        || (n_exp > 0 && !matches!(family, Family::Llama | Family::Qwen2Moe))
    {
        return Err(Error::InvalidMetadata("expert count"));
    }
    let used = f.vector("expert_used_count", n, Some(&vec![0; n]))?;
    let expert_hidden = if f.field("expert_feed_forward_length").is_some() {
        if family != Family::Qwen2Moe {
            return Err(Error::InvalidMetadata("expert feed forward"));
        }
        f.vector("expert_feed_forward_length", n, None)?
    } else if family == Family::Qwen2Moe {
        hidden
            .iter()
            .zip(&used)
            .map(|(&h, &u)| {
                h.checked_div(u)
                    .ok_or(Error::InvalidMetadata("experts used"))
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        hidden.clone()
    };
    let shared = f.uint("expert_shared_feed_forward_length", Some(0))?;
    if shared > 0 && family != Family::Qwen2Moe {
        return Err(Error::InvalidMetadata("shared expert family"));
    }
    let scale = f.float("expert_weights_scale", Some(1.))? as f32;
    if !scale.is_finite() || scale != 1. {
        return Err(Error::InvalidMetadata("expert weight scale"));
    }
    let (windows, rotary_base_swa, attention_softcap, final_softcap, attention_scale) =
        if family == Family::Gemma2 {
            let window = f.uint("attention.sliding_window", Some(4096))?;
            if window == 0 {
                return Err(Error::InvalidMetadata("sliding window"));
            }
            let selected = match f.field("attention.sliding_window_pattern") {
                Some(Value::Array { kind: 4, items }) if items.len() == n => items
                    .iter()
                    .map(|v| match v {
                        Value::U32(0) => Ok(None),
                        Value::U32(1) => Ok(Some(window)),
                        _ => Err(Error::InvalidMetadata("sliding window pattern")),
                    })
                    .collect::<Result<Vec<_>>>()?,
                None | Some(Value::U32(_)) => {
                    let period = f.uint("attention.sliding_window_pattern", Some(2))?;
                    (0..n)
                        .map(|i| {
                            if period == 0 || i % period < period - 1 {
                                Some(window)
                            } else {
                                None
                            }
                        })
                        .collect()
                }
                _ => return Err(Error::InvalidMetadata("sliding window pattern")),
            };
            let swa_base = f.float(
                "rope.freq_base_swa",
                Some(f.float("rope.freq_base", Some(10000.))?),
            )?;
            let a = f.float("attn_logit_softcapping", None)? as f32;
            let z = f.float("final_logit_softcapping", None)? as f32;
            let norm_scale = if n == 46 { width / q[0] } else { hd };
            if swa_base <= 1.
                || !a.is_finite()
                || a <= 0.
                || !z.is_finite()
                || z <= 0.
                || norm_scale == 0
            {
                return Err(Error::InvalidMetadata("Gemma2 softcap/scale"));
            }
            (
                selected,
                Some(swa_base),
                Some(a),
                Some(z),
                Some((norm_scale as f32).sqrt().recip()),
            )
        } else {
            if [
                "attention.sliding_window",
                "attention.sliding_window_pattern",
                "rope.freq_base_swa",
                "attn_logit_softcapping",
                "final_logit_softcapping",
            ]
            .iter()
            .any(|k| f.field(k).is_some())
            {
                return Err(Error::InvalidMetadata("unsupported window/softcap family"));
            }
            (vec![None; n], None, None, None, None)
        };
    let has = |name: &str| g.descriptors().iter().any(|d| d.name == name);
    let mut shapes = BTreeMap::new();
    shapes.insert("token_embd.weight".into(), vec![width, vocab]);
    shapes.insert("output_norm.weight".into(), vec![width]);
    let tied_output = !has("output.weight");
    if family == Family::Gemma2 && !tied_output {
        return Err(Error::InvalidMetadata("Gemma2 tied output"));
    }
    if family == Family::Qwen2Moe && tied_output {
        return Err(Error::MissingTensor("output.weight".into()));
    }
    if !tied_output {
        shapes.insert("output.weight".into(), vec![width, vocab]);
    }
    if family == Family::Qwen2 && has("output.bias") {
        shapes.insert("output.bias".into(), vec![vocab]);
    }
    let mut layers = Vec::with_capacity(n);
    let mut cache = 0usize;
    for i in 0..n {
        if q[i] == 0
            || kv[i] == 0
            || !q[i].is_multiple_of(kv[i])
            || hidden[i] == 0
            || expert_hidden[i] == 0
            || used[i] > n_exp
            || (n_exp > 0 && used[i] == 0)
        {
            return Err(Error::InvalidMetadata("layer geometry"));
        }
        let packed_qkv = has(&format!("blk.{i}.attn_qkv.weight"));
        let l = LayerGeometry {
            query_heads: q[i],
            kv_heads: kv[i],
            head_dim: hd,
            hidden: expert_hidden[i],
            experts: n_exp,
            experts_used: used[i],
            shared_hidden: if family == Family::Qwen2Moe {
                if shared == 0 {
                    hidden[i]
                } else {
                    shared
                }
            } else {
                0
            },
            expert_scale: scale,
            packed_qkv,
            attention_window: windows[i],
        };
        let qw = l.query_width()?;
        let kw = l.kv_width()?;
        cache = add(cache, mul(mul(2, kw)?, context)?)?;
        let mut required = |key: &str, dims: Vec<usize>| {
            shapes.insert(format!("blk.{i}.{key}"), dims);
        };
        required("attn_norm.weight", vec![width]);
        required("ffn_norm.weight", vec![width]);
        if family == Family::Gemma2 {
            required("post_attention_norm.weight", vec![width]);
            required("post_ffw_norm.weight", vec![width]);
        }
        required("attn_output.weight", vec![qw, width]);
        if packed_qkv {
            required("attn_qkv.weight", vec![width, add(qw, mul(2, kw)?)?]);
        } else {
            for (p, d) in [("attn_q", qw), ("attn_k", kw), ("attn_v", kw)] {
                required(&format!("{p}.weight"), vec![width, d]);
            }
        }
        if family == Family::Qwen3 {
            required("attn_q_norm.weight", vec![hd]);
            required("attn_k_norm.weight", vec![hd]);
        }
        if n_exp == 0 {
            if family == Family::Phi3 {
                required("ffn_up.weight", vec![width, mul(2, l.hidden)?]);
            } else {
                required("ffn_gate.weight", vec![width, l.hidden]);
                required("ffn_up.weight", vec![width, l.hidden]);
            }
            required("ffn_down.weight", vec![l.hidden, width]);
        } else {
            required("ffn_gate_inp.weight", vec![width, n_exp]);
            required("ffn_gate_exps.weight", vec![width, l.hidden, n_exp]);
            required("ffn_up_exps.weight", vec![width, l.hidden, n_exp]);
            required("ffn_down_exps.weight", vec![l.hidden, width, n_exp]);
            if l.shared_hidden > 0 {
                required("ffn_gate_inp_shexp.weight", vec![width]);
                required("ffn_gate_shexp.weight", vec![width, l.shared_hidden]);
                required("ffn_up_shexp.weight", vec![width, l.shared_hidden]);
                required("ffn_down_shexp.weight", vec![l.shared_hidden, width]);
            }
        }
        let mut optional = |key: &str, dims: Vec<usize>| {
            if has(&format!("blk.{i}.{key}")) {
                required(key, dims);
            }
        };
        if packed_qkv && has(&format!("blk.{i}.attn_qkv.bias")) {
            optional("attn_qkv.bias", vec![add(qw, mul(2, kw)?)?]);
        } else {
            optional("attn_q.bias", vec![qw]);
            optional("attn_k.bias", vec![kw]);
            optional("attn_v.bias", vec![kw]);
        }
        if matches!(family, Family::Llama | Family::Deci) {
            optional("attn_output.bias", vec![width]);
        }
        if matches!(family, Family::Llama | Family::Deci) && n_exp == 0 {
            optional("ffn_gate.bias", vec![l.hidden]);
            optional("ffn_up.bias", vec![l.hidden]);
            optional("ffn_down.bias", vec![width]);
        }
        layers.push(l);
    }
    let dimension = f.uint("rope.dimension_count", Some(hd))?;
    if dimension == 0
        || dimension > hd
        || !dimension.is_multiple_of(2)
        || (family != Family::Phi3 && dimension != hd)
    {
        return Err(Error::InvalidMetadata("rope dimension"));
    }
    let scaling = match f.field("rope.scaling.type") {
        None | Some(Value::String("linear")) => Scaling::Linear,
        Some(Value::String("none")) => Scaling::None,
        Some(Value::String("yarn")) => Scaling::Yarn,
        Some(Value::String("longrope")) => Scaling::LongRope,
        _ => return Err(Error::InvalidMetadata("rope scaling type")),
    };
    if family == Family::Gemma2 && !matches!(scaling, Scaling::None | Scaling::Linear) {
        return Err(Error::InvalidMetadata("Gemma2 rope policy"));
    }
    let legacy_factor = f.float("rope.scale_linear", Some(1.))?;
    let factor = f.float("rope.scaling.factor", Some(legacy_factor))?;
    let base = f.float("rope.freq_base", Some(10000.))?;
    let original_context = f.uint("rope.scaling.original_context_length", Some(context))?;
    let beta_fast = f.float("rope.scaling.yarn_beta_fast", Some(32.))?;
    let beta_slow = f.float("rope.scaling.yarn_beta_slow", Some(1.))?;
    let ext = f.float(
        "rope.scaling.yarn_ext_factor",
        Some(if scaling == Scaling::Yarn { 1. } else { 0. }),
    )?;
    let attention = f.float("rope.scaling.attn_factor", Some(1.))?;
    let yarn_attention = f.float("rope.scaling.yarn_attn_factor", Some(1.))?;
    if base <= 1.
        || factor <= 0.
        || original_context == 0
        || beta_slow <= 0.
        || beta_fast <= beta_slow
        || !(0. ..=1.).contains(&ext)
        || attention <= 0.
        || yarn_attention <= 0.
        || (scaling == Scaling::None && factor != 1.)
        || (scaling != Scaling::Yarn && ext != 0.)
        || (scaling == Scaling::Yarn && (factor < 1. || ext != 1.))
        || (f.field("rope.scale_linear").is_some()
            && f.field("rope.scaling.factor").is_some()
            && legacy_factor != factor)
    {
        return Err(Error::InvalidMetadata("rope scaling parameters"));
    }
    if let Some(v) = f.field("rope.scaling.finetuned") {
        if !matches!(v, Value::Bool(_)) {
            return Err(Error::InvalidMetadata("rope finetuned"));
        }
    }
    let mut tensor = |name: &str| {
        if has(name) {
            shapes.insert(name.to_owned(), vec![dimension / 2]);
            Some(name.to_owned())
        } else {
            None
        }
    };
    let (freq, short, long) = if scaling == Scaling::LongRope {
        if !matches!(family, Family::Llama | Family::Deci | Family::Phi3) {
            return Err(Error::InvalidMetadata("longrope family"));
        }
        let short = tensor("rope_factors_short.weight")
            .ok_or(Error::MissingTensor("rope_factors_short.weight".into()))?;
        let long = tensor("rope_factors_long.weight")
            .ok_or(Error::MissingTensor("rope_factors_long.weight".into()))?;
        (None, Some(short), Some(long))
    } else {
        (
            if matches!(family, Family::Llama | Family::Deci) {
                tensor("rope_freqs.weight")
            } else {
                None
            },
            None,
            None,
        )
    };
    let magnitude = attention
        * if ext != 0. {
            1. + 0.1 * factor.ln()
        } else {
            yarn_attention
        };
    if !magnitude.is_finite() {
        return Err(Error::InvalidMetadata("rope magnitude"));
    }
    let rotary = Rotary {
        dimension,
        base,
        scaling,
        factor,
        original_context,
        magnitude,
        extrapolation: ext,
        beta_fast,
        beta_slow,
        frequency_tensor: freq,
        short_tensor: short,
        long_tensor: long,
    };
    if cache > limits.max_cache_elements {
        return Err(Error::Limit("cache elements"));
    }
    let mut logical_weights = 0;
    for (name, dims) in &shapes {
        let desc = g
            .descriptors()
            .iter()
            .find(|d| d.name == name)
            .ok_or_else(|| Error::MissingTensor(name.clone()))?;
        if &desc.dimensions != dims {
            return Err(Error::Shape(name.clone()));
        }
        if dims.len() == 1 && !matches!(desc.dtype, Type::F32 | Type::F16 | Type::Bf16) {
            return Err(Error::Dtype(name.clone()));
        }
        if desc.elements > limits.container.max_elements {
            return Err(Error::Limit("tensor elements"));
        }
        logical_weights = add(logical_weights, desc.elements)?;
    }
    if g.descriptors().len() != shapes.len() {
        let unexpected = g
            .descriptors()
            .iter()
            .find(|d| !shapes.contains_key(d.name))
            .map(|d| d.name)
            .unwrap_or("extraneous tensor");
        return Err(Error::UnexpectedTensor(unexpected.to_owned()));
    }
    if tied_output {
        logical_weights = add(logical_weights, mul(width, vocab)?)?;
    }
    if logical_weights > limits.max_weight_elements {
        return Err(Error::Limit("weight elements"));
    }
    Ok(Layout {
        family,
        width,
        vocab,
        layers,
        context,
        epsilon: eps,
        rotary,
        rotary_base_swa,
        attention_softcap,
        final_softcap,
        attention_scale,
        tied_output,
        shapes,
        logical_weights,
        max_cache_elements: cache,
    })
}
