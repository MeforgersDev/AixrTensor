//! Native SafeTensors reader and explicit dense HF Llama model mapping.
//! Own parser (serde for JSON only), zero-copy little-endian payload slices,
//! strict shard index and model metadata. HF projections use split-half
//! RoPE, so GGUF serialization requires explicit row permutation.
use crate::{Error, Limits, Result};
use aixr_gguf::{
    writer::{self, TensorSpec, WriteResult},
    BorrowedTensor, Gguf, Type, Value,
};
use serde::{
    de::{Error as DeError, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::{Map, Number, Value as Json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt, path::Path};

fn bad(msg: &'static str) -> Error {
    Error::InvalidMetadata(msg)
}
struct Unique(Json);
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Unique;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("JSON value with unique object keys")
            }
            fn visit_map<M: MapAccess<'de>>(
                self,
                mut m: M,
            ) -> std::result::Result<Unique, M::Error> {
                let mut entries = Map::new();
                while let Some((k, v)) = m.next_entry::<String, Unique>()? {
                    if entries.insert(k, v.0).is_some() {
                        return Err(M::Error::custom("duplicate JSON object key"));
                    }
                }
                Ok(Unique(Json::Object(entries)))
            }
            fn visit_seq<S: SeqAccess<'de>>(
                self,
                mut s: S,
            ) -> std::result::Result<Unique, S::Error> {
                let mut out = Vec::new();
                while let Some(v) = s.next_element::<Unique>()? {
                    out.push(v.0);
                }
                Ok(Unique(Json::Array(out)))
            }
            fn visit_bool<E: DeError>(self, v: bool) -> std::result::Result<Unique, E> {
                Ok(Unique(Json::Bool(v)))
            }
            fn visit_i64<E: DeError>(self, v: i64) -> std::result::Result<Unique, E> {
                Ok(Unique(Json::Number(v.into())))
            }
            fn visit_u64<E: DeError>(self, v: u64) -> std::result::Result<Unique, E> {
                Ok(Unique(Json::Number(v.into())))
            }
            fn visit_f64<E: DeError>(self, v: f64) -> std::result::Result<Unique, E> {
                Number::from_f64(v)
                    .map(|n| Unique(Json::Number(n)))
                    .ok_or_else(|| E::custom("nonfinite JSON number"))
            }
            fn visit_str<E: DeError>(self, v: &str) -> std::result::Result<Unique, E> {
                Ok(Unique(Json::String(v.into())))
            }
            fn visit_string<E: DeError>(self, v: String) -> std::result::Result<Unique, E> {
                Ok(Unique(Json::String(v)))
            }
            fn visit_unit<E: DeError>(self) -> std::result::Result<Unique, E> {
                Ok(Unique(Json::Null))
            }
            fn visit_none<E: DeError>(self) -> std::result::Result<Unique, E> {
                Ok(Unique(Json::Null))
            }
        }
        d.deserialize_any(V)
    }
}
fn json(raw: &[u8], max: usize) -> Result<Json> {
    if raw.len() > max {
        return Err(Error::Limit("safetensors JSON bytes"));
    }
    serde_json::from_slice::<Unique>(raw)
        .map(|u| u.0)
        .map_err(|_| bad("safetensors JSON syntax/duplicate"))
}
fn object(x: &Json) -> Result<&Map<String, Json>> {
    x.as_object().ok_or(bad("JSON object"))
}
fn number(x: &Json) -> Result<usize> {
    usize::try_from(x.as_u64().ok_or(bad("unsigned JSON integer"))?).map_err(|_| Error::Overflow)
}
fn field<'a>(o: &'a Map<String, Json>, k: &str) -> Result<&'a Json> {
    o.get(k).ok_or(bad("required JSON field"))
}
#[derive(Debug, Clone)]
pub struct TensorView<'a> {
    pub shape: Vec<usize>,
    pub dtype: Type,
    pub bytes: &'a [u8],
}
#[derive(Debug)]
pub struct SafeFile<'a> {
    pub tensors: BTreeMap<String, TensorView<'a>>,
    pub metadata: BTreeMap<String, String>,
    pub header_bytes: usize,
    pub payload_bytes: usize,
}
/// Strict no holes/no overlap/no trailing payload byte. Bounds all source
/// header bytes, tensor count, individual string/shape/element counts.
pub fn parse_file<'a>(bytes: &'a [u8], limits: &Limits) -> Result<SafeFile<'a>> {
    if bytes.len() > limits.max_file_bytes {
        return Err(Error::Limit("safetensors file bytes"));
    }
    let h = usize::try_from(u64::from_le_bytes(
        bytes
            .get(..8)
            .ok_or(bad("safetensors length"))?
            .try_into()
            .unwrap(),
    ))
    .map_err(|_| Error::Overflow)?;
    let end = 8usize.checked_add(h).ok_or(Error::Overflow)?;
    let header = bytes
        .get(8..end)
        .ok_or(bad("safetensors truncated header"))?;
    if header.first() != Some(&b'{') {
        return Err(bad("safetensors header start"));
    }
    let j = json(header, limits.container.max_header_bytes)?;
    let o = object(&j)?;
    let data = &bytes[end..];
    let mut tensors = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    let mut spans = Vec::new();
    for (k, v) in o {
        if k.len() > limits.container.max_string || k.contains('\0') || k.is_empty() {
            return Err(bad("safetensors key"));
        }
        if k == "__metadata__" {
            for (name, value) in object(v)? {
                let s = value
                    .as_str()
                    .ok_or(bad("safetensors user metadata string"))?;
                if metadata.len() >= limits.container.max_metadata
                    || name.len() > limits.container.max_string
                    || s.len() > limits.container.max_string
                {
                    return Err(Error::Limit("safetensors metadata"));
                }
                metadata.insert(name.clone(), s.to_owned());
            }
            continue;
        }
        if tensors.len() >= limits.container.max_tensors {
            return Err(Error::Limit("safetensors tensor count"));
        }
        let t = object(v)?;
        if t.len() != 3 {
            return Err(bad("safetensors tensor keys"));
        }
        let dtype = match field(t, "dtype")?.as_str() {
            Some("F32") => Type::F32,
            Some("F16") => Type::F16,
            Some("BF16") => Type::Bf16,
            _ => return Err(bad("safetensors unsupported dtype")),
        };
        let dims = field(t, "shape")?
            .as_array()
            .ok_or(bad("safetensors shape"))?;
        if dims.len() > 4 {
            return Err(bad("safetensors rank"));
        }
        let shape = dims.iter().map(number).collect::<Result<Vec<_>>>()?;
        let n = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d).ok_or(Error::Overflow))?;
        if n > limits.container.max_elements {
            return Err(Error::Limit("safetensors elements"));
        }
        let offsets = field(t, "data_offsets")?
            .as_array()
            .ok_or(bad("safetensors offsets"))?;
        if offsets.len() != 2 {
            return Err(bad("safetensors offset count"));
        }
        let start = number(&offsets[0])?;
        let stop = number(&offsets[1])?;
        let slice = data
            .get(start..stop)
            .ok_or(bad("safetensors offset bounds"))?;
        if slice.len() != n.checked_mul(dtype.block().1).ok_or(Error::Overflow)? {
            return Err(bad("safetensors payload size"));
        }
        spans.push((start, stop));
        tensors.insert(
            k.clone(),
            TensorView {
                shape,
                dtype,
                bytes: slice,
            },
        );
    }
    spans.sort_unstable();
    let mut next = 0;
    for (a, b) in spans {
        if a != next {
            return Err(bad("safetensors hole/overlap"));
        }
        next = b;
    }
    if next != data.len() {
        return Err(bad("safetensors trailing payload"));
    }
    Ok(SafeFile {
        tensors,
        metadata,
        header_bytes: end,
        payload_bytes: data.len(),
    })
}
#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub width: usize,
    pub vocab: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hidden: usize,
    pub context: usize,
    pub head_dim: usize,
    pub theta: f32,
    pub epsilon: f32,
    pub tied: bool,
}
impl LlamaConfig {
    pub fn parse(raw: &[u8], limits: &Limits) -> Result<Self> {
        let j = json(raw, limits.container.max_header_bytes)?;
        let o = object(&j)?;
        const KNOWN: &[&str] = &[
            "model_type",
            "architectures",
            "hidden_size",
            "vocab_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "max_position_embeddings",
            "head_dim",
            "rope_theta",
            "rms_norm_eps",
            "tie_word_embeddings",
            "attention_bias",
            "mlp_bias",
            "attention_dropout",
            "hidden_act",
            "rope_scaling",
            "pretraining_tp",
            "torch_dtype",
            "dtype",
            "transformers_version",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "use_cache",
            "initializer_range",
            "_name_or_path",
        ];
        if o.keys().any(|k| !KNOWN.contains(&k.as_str())) {
            return Err(bad("unsupported HF config key"));
        }
        if field(o, "model_type")?.as_str() != Some("llama")
            || o.get("architectures").is_some_and(|x| {
                x.as_array()
                    .is_none_or(|a| a.len() != 1 || a[0].as_str() != Some("LlamaForCausalLM"))
            })
        {
            return Err(bad("safetensors model family"));
        }
        if o.get("hidden_act")
            .is_some_and(|x| x.as_str() != Some("silu"))
            || o.get("rope_scaling").is_some_and(|x| !x.is_null())
            || o.get("pretraining_tp")
                .is_some_and(|x| x.as_u64() != Some(1))
            || ["attention_bias", "mlp_bias"]
                .iter()
                .any(|k| o.get(*k).is_some_and(|x| x.as_bool() != Some(false)))
            || o.get("attention_dropout")
                .is_some_and(|x| x.as_f64() != Some(0.))
        {
            return Err(bad("unsupported HF Llama behavior"));
        }
        let u = |k: &str| number(field(o, k)?);
        let f = |k: &str, default: f64| -> Result<f32> {
            let v = match o.get(k) {
                Some(x) => x.as_f64().ok_or(bad("HF float"))?,
                None => default,
            };
            let f = v as f32;
            if !f.is_finite() || f <= 0. {
                return Err(bad("HF float range"));
            }
            Ok(f)
        };
        let width = u("hidden_size")?;
        let heads = u("num_attention_heads")?;
        if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
            return Err(bad("HF head geometry"));
        }
        let hd = width / heads;
        if hd == 0
            || !hd.is_multiple_of(2)
            || o.get("head_dim")
                .is_some_and(|x| x.as_u64() != Some(hd as u64))
        {
            return Err(bad("HF head dimension"));
        }
        let kv = if o.contains_key("num_key_value_heads") {
            u("num_key_value_heads")?
        } else {
            heads
        };
        let tied = match o.get("tie_word_embeddings") {
            Some(x) => x.as_bool().ok_or(bad("HF tie flag"))?,
            None => false,
        };
        let c = Self {
            width,
            vocab: u("vocab_size")?,
            layers: u("num_hidden_layers")?,
            heads,
            kv_heads: kv,
            hidden: u("intermediate_size")?,
            context: u("max_position_embeddings")?,
            head_dim: hd,
            theta: f("rope_theta", 10000.)?,
            epsilon: f("rms_norm_eps", 1e-6)?,
            tied,
        };
        if [c.vocab, c.layers, c.kv_heads, c.hidden, c.context].contains(&0)
            || !heads.is_multiple_of(kv)
            || c.layers > limits.max_layers
            || c.context > limits.max_sequence
            || [
                c.width, c.vocab, c.layers, c.heads, c.kv_heads, c.hidden, c.context, c.head_dim,
            ]
            .iter()
            .any(|x| *x > u32::MAX as usize)
            || c.theta <= 1.
        {
            return Err(bad("HF geometry"));
        }
        Ok(c)
    }
    fn metadata(&self) -> BTreeMap<&'static str, Value<'static>> {
        let mut m = BTreeMap::from([
            ("general.architecture", Value::String("llama")),
            ("general.type", Value::String("model")),
            ("general.alignment", Value::U32(32)),
            ("tokenizer.ggml.model", Value::String("none")),
            ("llama.rope.scaling.type", Value::String("none")),
            (
                "llama.attention.layer_norm_rms_epsilon",
                Value::F32(self.epsilon),
            ),
            ("llama.rope.freq_base", Value::F32(self.theta)),
        ]);
        for (k, v) in [
            ("llama.vocab_size", self.vocab),
            ("llama.embedding_length", self.width),
            ("llama.block_count", self.layers),
            ("llama.attention.head_count", self.heads),
            ("llama.attention.head_count_kv", self.kv_heads),
            ("llama.feed_forward_length", self.hidden),
            ("llama.context_length", self.context),
            ("llama.rope.dimension_count", self.head_dim),
            ("llama.attention.key_length", self.head_dim),
        ] {
            m.insert(k, Value::U32(v as u32));
        }
        m
    }
}
fn mapped_name(name: &str, layer_count: usize) -> Result<String> {
    match name {
        "model.embed_tokens.weight" => return Ok("token_embd.weight".into()),
        "model.norm.weight" => return Ok("output_norm.weight".into()),
        "lm_head.weight" => return Ok("output.weight".into()),
        _ => {}
    }
    let rest = name
        .strip_prefix("model.layers.")
        .ok_or(bad("unsupported HF tensor name"))?;
    let (idx, key) = rest.split_once('.').ok_or(bad("HF layer tensor name"))?;
    let i = idx.parse::<usize>().map_err(|_| bad("HF layer index"))?;
    if i >= layer_count || idx != i.to_string() {
        return Err(bad("HF layer index"));
    }
    let suffix = match key {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        _ => return Err(bad("unsupported HF layer tensor")),
    };
    Ok(format!("blk.{i}.{suffix}"))
}
fn basename(name: &str) -> bool {
    !name.is_empty()
        && name.ends_with(".safetensors")
        && !name.contains(['/', '\\', ':', '\0'])
        && name != ".safetensors"
        && name != "..safetensors"
}
/// Named immutable files supplied explicitly; no filename discovery or
/// trust of unvalidated JSON index paths.
pub struct LlamaSafeModel<'a> {
    config: LlamaConfig,
    weights: BTreeMap<String, TensorView<'a>>,
    fingerprint: [u8; 32],
    file_count: usize,
    source_payload_bytes: usize,
}
impl<'a> LlamaSafeModel<'a> {
    pub fn parse(
        config: &[u8],
        index: Option<&[u8]>,
        files: &[(&str, &'a [u8])],
        limits: &Limits,
        max_shards: usize,
    ) -> Result<Self> {
        if files.is_empty() || files.len() > max_shards || files.len() > 1 && index.is_none() {
            return Err(bad("safetensors shard count/index"));
        }
        let c = LlamaConfig::parse(config, limits)?;
        let mut hash = Sha256::new();
        hash.update(b"AIXR_HF_LLAMA_SPLITHALF_V1");
        hash.update((config.len() as u64).to_le_bytes());
        hash.update(config);
        hash.update([u8::from(index.is_some())]);
        if let Some(index) = index {
            hash.update((index.len() as u64).to_le_bytes());
            hash.update(index);
        }
        let mut sorted = BTreeMap::new();
        for &(name, bytes) in files {
            if !basename(name) || sorted.insert(name, bytes).is_some() {
                return Err(bad("safetensors shard name"));
            }
        }
        let mut map = BTreeMap::new();
        let mut weight_map = BTreeMap::new();
        let mut total_bytes = 0usize;
        let mut header_bytes = 0usize;
        let mut payload = 0usize;
        for (&name, &bytes) in &sorted {
            total_bytes = total_bytes
                .checked_add(bytes.len())
                .ok_or(Error::Overflow)?;
            if total_bytes > limits.max_file_bytes {
                return Err(Error::Limit("safetensors shard bytes"));
            }
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name);
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
            let f = parse_file(bytes, limits)?;
            if f.tensors.is_empty() {
                return Err(bad("empty safetensors model shard"));
            }
            header_bytes = header_bytes
                .checked_add(f.header_bytes)
                .ok_or(Error::Overflow)?;
            payload = payload
                .checked_add(f.payload_bytes)
                .ok_or(Error::Overflow)?;
            if header_bytes > limits.container.max_header_bytes {
                return Err(Error::Limit("safetensors aggregate header bytes"));
            }
            for (k, v) in f.tensors {
                if weight_map.insert(k.clone(), name).is_some() {
                    return Err(bad("duplicate shard tensor"));
                }
                let key = mapped_name(&k, c.layers)?;
                if map.insert(key, v).is_some() || map.len() > limits.container.max_tensors {
                    return Err(bad("duplicate/limited mapped tensor"));
                }
            }
        }
        if let Some(raw) = index {
            let j = json(raw, limits.container.max_header_bytes)?;
            let root = object(&j)?;
            if root.len() != 2 {
                return Err(bad("safetensors index keys"));
            }
            let meta = object(field(root, "metadata")?)?;
            if meta.len() != 1 || number(field(meta, "total_size")?)? != payload {
                return Err(bad("safetensors index total_size"));
            }
            let declared = object(field(root, "weight_map")?)?;
            if declared.len() != weight_map.len() {
                return Err(bad("safetensors index tensor count"));
            }
            for (name, shard) in declared {
                if shard.as_str().is_none() || shard.as_str() != weight_map.get(name).copied() {
                    return Err(bad("safetensors index tensor ownership"));
                }
            }
        }
        if c.tied {
            if let Some(head) = map.remove("output.weight") {
                let emb = map
                    .get("token_embd.weight")
                    .ok_or(bad("missing tied embedding"))?;
                if head.dtype != emb.dtype || head.shape != emb.shape || head.bytes != emb.bytes {
                    return Err(bad("incompatible tied weight"));
                }
            }
        } else if !map.contains_key("output.weight") {
            return Err(bad("missing untied output"));
        }
        let m = Self {
            config: c,
            weights: map,
            fingerprint: hash.finalize().into(),
            file_count: files.len(),
            source_payload_bytes: payload,
        };
        let g = m.borrowed_index(limits)?;
        let l = crate::llama_layout(&g, limits)?;
        if g.descriptors().len() != l.shapes.len()
            || g.descriptors()
                .iter()
                .any(|d| l.shapes.get(d.name) != Some(&d.dimensions))
        {
            return Err(bad("safetensors model tensor shape/set"));
        }
        Ok(m)
    }
    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }
    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
    pub fn file_count(&self) -> usize {
        self.file_count
    }
    pub fn source_payload_bytes(&self) -> usize {
        self.source_payload_bytes
    }
    pub fn payload(&self, name: &str) -> Option<&TensorView<'a>> {
        self.weights.get(name)
    }
    /// Raw HF split-half weights indexed without copying; callers MUST use
    /// native split-half execution, not ordinary GGUF adjacent-pair path.
    pub fn borrowed_index<'b>(&'b self, limits: &Limits) -> Result<Gguf<'b>> {
        let tensors = self
            .weights
            .iter()
            .map(|(name, t)| BorrowedTensor {
                name,
                dimensions: t.shape.iter().rev().copied().collect(),
                dtype: t.dtype,
                bytes: t.bytes,
            })
            .collect();
        Ok(aixr_gguf::borrowed_tensor_index(
            self.config.metadata(),
            tensors,
            &limits.container,
        )?)
    }
    /// Produce standard adjacent-pair Llama GGUF. Actual HF Q/K projection
    /// rows are transformed from split-half to adjacent-pair per head;
    /// other weights and bits remain exact. No dense decoded matrix copy.
    pub fn write_llama_gguf(
        &self,
        path: &Path,
        limits: &Limits,
        max_output: usize,
    ) -> WriteResult<()> {
        let specs = self
            .weights
            .iter()
            .map(|(name, t)| TensorSpec {
                name,
                dimensions: t.shape.iter().rev().copied().collect(),
                dtype: t.dtype,
            })
            .collect();
        let p = writer::plan(
            &self.config.metadata(),
            specs,
            &limits.container,
            max_output,
        )?;
        p.write_atomic(path, |t, w| {
            let x = &self.weights[t.name];
            if t.name.ends_with("attn_q.weight") || t.name.ends_with("attn_k.weight") {
                let row = t.dimensions[0] * t.dtype.block().1;
                let hd = self.config.head_dim;
                let rows = x.shape[0];
                for i in 0..rows {
                    let head = i / hd;
                    let pair = (i % hd) / 2;
                    let component = i % 2;
                    let source = head * hd + component * (hd / 2) + pair;
                    w.write_all(&x.bytes[source * row..(source + 1) * row])?;
                }
            } else {
                w.write_all(x.bytes)?;
            }
            Ok(())
        })
    }
}

/// Bounded standard PEFT LoRA inference configuration. Explicitly reject
/// semantics that are not ordinary A/B low-rank projection scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeftLoraConfig {
    pub rank: usize,
    pub alpha: f32,
}
impl PeftLoraConfig {
    pub fn parse(raw: &[u8], max_bytes: usize) -> Result<Self> {
        let value = json(raw, max_bytes)?;
        let fields = object(&value)?;
        if field(fields, "peft_type")?.as_str() != Some("LORA") {
            return Err(bad("PEFT type"));
        }
        let rank = number(field(fields, "r")?)?;
        let alpha = field(fields, "lora_alpha")?
            .as_f64()
            .ok_or(bad("PEFT alpha"))? as f32;
        if rank == 0 || rank > 65536 || !alpha.is_finite() || alpha <= 0. {
            return Err(bad("PEFT rank/alpha"));
        }
        for key in [
            "use_rslora",
            "use_dora",
            "fan_in_fan_out",
            "lora_bias",
            "use_qalora",
        ] {
            if let Some(v) = fields.get(key) {
                if v.as_bool() != Some(false) {
                    return Err(bad("unsupported PEFT variant"));
                }
            }
        }
        if fields
            .get("bias")
            .is_some_and(|v| v.as_str() != Some("none"))
        {
            return Err(bad("unsupported PEFT bias"));
        }
        for key in [
            "rank_pattern",
            "alpha_pattern",
            "modules_to_save",
            "layer_replication",
            "target_parameters",
            "trainable_token_indices",
        ] {
            if let Some(v) = fields.get(key) {
                if !(v.is_null()
                    || v.as_object().is_some_and(|x| x.is_empty())
                    || v.as_array().is_some_and(|x| x.is_empty()))
                {
                    return Err(bad("unsupported PEFT pattern/module"));
                }
            }
        }
        Ok(Self { rank, alpha })
    }
}
