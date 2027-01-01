use crate::{add, finite, mul, zeros, Error, Result, Session};
use aixr_decoder::Config;
use aixr_gguf::{Gguf, Type, Value};
use aixr_gguf_matmul::{Config as MatrixConfig, Limits as MatrixLimits, Matrix};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone)]
pub struct Limits {
    /// Same container, layout, weight, cache and geometry bounds as dense loader.
    pub loader: aixr_model_loader::Limits,
    /// Aggregate logical dot-product terms over one append call (projections
    /// plus attention score/value accumulation; excludes elementwise work).
    pub max_dot_terms: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            loader: aixr_model_loader::Limits::default(),
            max_dot_terms: 2_000_000_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightReport {
    /// Standard Llama reuses the borrowed token embedding for output projection.
    pub tied_output: bool,
    /// Borrowed encoded matrix payload, including embedding.
    pub borrowed_matrix_bytes: usize,
    /// Owned F32 normalization-vector payload only.
    pub owned_norm_bytes: usize,
    pub owned_bias_bytes: usize,
    /// Total encoded payload in caller-owned GGUF file, excluding padding.
    pub encoded_weight_bytes: usize,
    /// Hypothetical F32 dense payload for every parameter, including norms.
    pub dense_equivalent_bytes: usize,
    pub max_cache_bytes: usize,
    pub f32_matrices: usize,
    pub f16_matrices: usize,
    pub bf16_matrices: usize,
    pub q4_matrices: usize,
    pub q8_matrices: usize,
    pub k_quantized_matrices: [usize; 6],
    pub lowbit_matrices: [usize; 5],
    /// IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ1_M.
    pub iqgrid_matrices: [usize; 7],
}
pub(crate) struct Layer<'a> {
    pub attention_norm: Vec<f32>,
    pub query: Matrix<'a>,
    pub query_bias: Option<Vec<f32>>,
    pub query_norm: Option<Vec<f32>>,
    pub key: Matrix<'a>,
    pub key_bias: Option<Vec<f32>>,
    pub key_norm: Option<Vec<f32>>,
    pub value: Matrix<'a>,
    pub value_bias: Option<Vec<f32>>,
    pub output: Matrix<'a>,
    pub ffn_norm: Vec<f32>,
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}
pub struct Model<'a> {
    pub(crate) config: Config,
    pub(crate) fingerprint: [u8; 32],
    pub(crate) layers: Vec<Layer<'a>>,
    pub(crate) embedding: Matrix<'a>,
    pub(crate) final_norm: Vec<f32>,
    pub(crate) output: Matrix<'a>,
    pub(crate) output_bias: Option<Vec<f32>>,
    pub(crate) split_half_rope: bool,
    pub(crate) head_dim: usize,
    pub(crate) gemma: bool,
    pub(crate) gemma_fp16_gelu: bool,
    pub(crate) frequencies: Vec<f32>,
    pub(crate) matrix_config: MatrixConfig,
    pub(crate) projection_terms: usize,
    pub(crate) max_dot_terms: usize,
    report: WeightReport,
}
const KEYS: &[&str] = &[
    "general.architecture",
    "general.alignment",
    "aixr.dialect_version",
    "aixr.rope_layout",
    "aixr.vocab_size",
    "aixr.embedding_length",
    "aixr.block_count",
    "aixr.attention.head_count",
    "aixr.attention.head_count_kv",
    "aixr.feed_forward_length",
    "aixr.context_length",
    "aixr.rope.freq_base",
    "aixr.rms_epsilon",
];
const TEXT_KEYS: &[&str] = &[
    "aixr.tokenizer.model",
    "aixr.tokenizer.pieces_hex",
    "aixr.tokenizer.special_ids",
    "aixr.tokenizer.special_labels",
    "aixr.tokenizer.merges",
    "aixr.generation.eos_id",
];
fn config(g: &Gguf<'_>, limits: &Limits, allow_text_metadata: bool) -> Result<Config> {
    for &key in g.metadata.keys() {
        if !(KEYS.contains(&key) || allow_text_metadata && TEXT_KEYS.contains(&key)) {
            return Err(Error::UnknownMetadata(key.to_string()));
        }
    }
    let uint = |key: &'static str| match g.metadata.get(key) {
        Some(Value::U32(n)) => Ok(*n as usize),
        _ => Err(Error::Metadata(key)),
    };
    let string = |key: &'static str, expected: &str| match g.metadata.get(key) {
        Some(Value::String(s)) if *s == expected => Ok(()),
        _ => Err(Error::Metadata(key)),
    };
    let float = |key: &'static str| match g.metadata.get(key) {
        Some(Value::F32(n)) => Ok(f64::from(*n)),
        Some(Value::F64(n)) => Ok(*n),
        _ => Err(Error::Metadata(key)),
    };
    string("general.architecture", "aixr-decoder")?;
    if uint("aixr.dialect_version")? != 1 {
        return Err(Error::Metadata("aixr.dialect_version"));
    }
    string("aixr.rope_layout", "adjacent-pairs-unscaled")?;
    let l = &limits.loader;
    let c = Config {
        vocab: uint("aixr.vocab_size")?,
        width: uint("aixr.embedding_length")?,
        layers: uint("aixr.block_count")?,
        query_heads: uint("aixr.attention.head_count")?,
        kv_heads: uint("aixr.attention.head_count_kv")?,
        hidden: uint("aixr.feed_forward_length")?,
        max_sequence: uint("aixr.context_length")?,
        rope_base: float("aixr.rope.freq_base")?,
        epsilon: float("aixr.rms_epsilon")?,
        max_elements: l.max_weight_elements.max(l.max_cache_elements),
    };
    if c.layers > l.max_layers || c.max_sequence > l.max_sequence {
        return Err(Error::Limit("geometry"));
    }
    c.validate()?;
    if !(c.epsilon as f32).is_finite() || c.epsilon as f32 <= 0. {
        return Err(Error::Metadata("aixr.rms_epsilon"));
    }
    Ok(c)
}
pub fn load<'a>(bytes: &'a [u8], limits: &Limits) -> Result<Model<'a>> {
    load_internal(bytes, limits, Dialect::Custom)
}
/// Opt-in: ignores only explicitly named text metadata keys. Caller must validate their values.
pub fn load_allow_text_metadata<'a>(bytes: &'a [u8], limits: &Limits) -> Result<Model<'a>> {
    load_internal(bytes, limits, Dialect::CustomText)
}
/// Explicit standard Llama GGUF token-ID subset, with strict metadata check.
pub fn load_llama<'a>(bytes: &'a [u8], limits: &Limits) -> Result<Model<'a>> {
    load_internal(bytes, limits, Dialect::Llama)
}
/// Strict standard Qwen2 token-ID inference: split-half RoPE, uniform dense layers, optional separate QKV and head biases.
pub fn load_qwen2<'a>(bytes: &'a [u8], limits: &Limits) -> Result<Model<'a>> {
    load_internal(bytes, limits, Dialect::Qwen2)
}
pub fn load_qwen3<'a>(bytes: &'a [u8], limits: &Limits) -> Result<Model<'a>> {
    load_internal(bytes, limits, Dialect::Qwen3)
}
pub fn load_gemma<'a>(bytes: &'a [u8], limits: &Limits) -> Result<Model<'a>> {
    load_internal(bytes, limits, Dialect::Gemma)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dialect {
    Custom,
    CustomText,
    Llama,
    LlamaHf,
    Qwen2,
    Qwen3,
    Gemma,
}
fn load_internal<'a>(bytes: &'a [u8], limits: &Limits, dialect: Dialect) -> Result<Model<'a>> {
    if bytes.len() > limits.loader.max_file_bytes {
        return Err(Error::Limit("file bytes"));
    }
    let g = aixr_gguf::parse(bytes, &limits.loader.container)?;
    load_parsed(g, Sha256::digest(bytes).into(), limits, dialect)
}
/// Exact compact standard family selection for a numbered GGUF shard set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandardFamily {
    Llama,
    Qwen2,
    Qwen3,
    Gemma,
}
pub fn load_shards<'a>(
    files: &[&'a [u8]],
    family: StandardFamily,
    limits: &Limits,
    max_shards: usize,
) -> Result<Model<'a>> {
    let g = aixr_gguf::parse_shards(
        files,
        &limits.loader.container,
        max_shards,
        limits.loader.max_file_bytes,
    )?;
    let mut hash = Sha256::new();
    hash.update(b"AIXR_GGUF_SHARDS_V1");
    for file in files {
        hash.update(
            u64::try_from(file.len())
                .map_err(|_| Error::Overflow)?
                .to_le_bytes(),
        );
        hash.update(file);
    }
    let dialect = match family {
        StandardFamily::Llama => Dialect::Llama,
        StandardFamily::Qwen2 => Dialect::Qwen2,
        StandardFamily::Qwen3 => Dialect::Qwen3,
        StandardFamily::Gemma => Dialect::Gemma,
    };
    load_parsed(g, hash.finalize().into(), limits, dialect)
}
pub fn load_llama_safetensors<'a>(
    source: &'a aixr_model_loader::safetensors::LlamaSafeModel<'_>,
    limits: &Limits,
) -> Result<Model<'a>> {
    let index = source.borrowed_index(&limits.loader)?;
    load_parsed(index, source.fingerprint(), limits, Dialect::LlamaHf)
}
fn load_parsed<'a>(
    g: Gguf<'a>,
    fingerprint: [u8; 32],
    limits: &Limits,
    dialect: Dialect,
) -> Result<Model<'a>> {
    let (c, shapes, tied_output, hd) = if matches!(
        dialect,
        Dialect::Llama | Dialect::LlamaHf | Dialect::Qwen2 | Dialect::Qwen3 | Dialect::Gemma
    ) {
        let layout = match dialect {
            Dialect::Llama | Dialect::LlamaHf => {
                aixr_model_loader::llama_layout(&g, &limits.loader)?
            }
            Dialect::Qwen2 => aixr_model_loader::qwen2_layout(&g, &limits.loader)?,
            Dialect::Qwen3 => aixr_model_loader::qwen3_layout(&g, &limits.loader)?,
            Dialect::Gemma => aixr_model_loader::gemma_layout(&g, &limits.loader)?,
            _ => unreachable!(),
        };
        (
            layout.config,
            layout.shapes,
            layout.tied_output,
            layout.head_dim,
        )
    } else {
        let c = config(&g, limits, dialect == Dialect::CustomText)?;
        let shapes = aixr_model_loader::expected_shapes(&c)?;
        let hd = c.head_dim()?;
        (c, shapes, false, hd)
    };
    if !(c.epsilon as f32).is_finite() || c.epsilon as f32 <= 0. {
        return Err(Error::Metadata("epsilon in F32"));
    }
    let cache = mul(
        mul(mul(mul(2, hd)?, c.kv_heads)?, c.max_sequence)?,
        c.layers,
    )?;
    if cache > limits.loader.max_cache_elements {
        return Err(Error::Limit("cache elements"));
    }
    let mut report = WeightReport {
        tied_output,
        borrowed_matrix_bytes: 0,
        owned_norm_bytes: 0,
        owned_bias_bytes: 0,
        encoded_weight_bytes: 0,
        dense_equivalent_bytes: 0,
        max_cache_bytes: mul(cache, 4)?,
        f32_matrices: 0,
        f16_matrices: 0,
        bf16_matrices: 0,
        q4_matrices: 0,
        q8_matrices: 0,
        k_quantized_matrices: [0; 6],
        lowbit_matrices: [0; 5],
        iqgrid_matrices: [0; 7],
    };
    let mut total = 0;
    let mut projection_terms = 0;
    for d in g.descriptors() {
        if shapes.get(d.name) != Some(&d.dimensions) {
            return Err(Error::Tensor(d.name.to_owned()));
        }
        total = add(total, d.elements)?;
        if total > limits.loader.max_weight_elements
            || d.elements > limits.loader.container.max_elements
        {
            return Err(Error::Limit("weight elements"));
        }
        report.encoded_weight_bytes = add(report.encoded_weight_bytes, d.bytes)?;
        if d.dimensions.len() == 1 {
            if d.dtype.is_quantized() {
                return Err(Error::Tensor(d.name.to_owned()));
            }
            let bytes = mul(d.elements, 4)?;
            if d.name.ends_with(".bias") {
                report.owned_bias_bytes = add(report.owned_bias_bytes, bytes)?;
            } else {
                report.owned_norm_bytes = add(report.owned_norm_bytes, bytes)?;
            }
        } else {
            report.borrowed_matrix_bytes = add(report.borrowed_matrix_bytes, d.bytes)?;
            if d.name != "token_embd.weight" {
                projection_terms = add(projection_terms, d.elements)?;
            }
            match d.dtype {
                Type::F32 => report.f32_matrices += 1,
                Type::F16 => report.f16_matrices += 1,
                Type::Bf16 => report.bf16_matrices += 1,
                Type::Q4_0 => report.q4_matrices += 1,
                Type::Q8_0 => report.q8_matrices += 1,
                Type::Q2K => report.k_quantized_matrices[0] += 1,
                Type::Q3K => report.k_quantized_matrices[1] += 1,
                Type::Q4K => report.k_quantized_matrices[2] += 1,
                Type::Q5K => report.k_quantized_matrices[3] += 1,
                Type::Q6K => report.k_quantized_matrices[4] += 1,
                Type::Q8K => report.k_quantized_matrices[5] += 1,
                Type::Tq1_0 => report.lowbit_matrices[0] += 1,
                Type::Tq2_0 => report.lowbit_matrices[1] += 1,
                Type::Ptq1_0 => report.lowbit_matrices[2] += 1,
                Type::Iq4Nl => report.lowbit_matrices[3] += 1,
                Type::Iq4Xs => report.lowbit_matrices[4] += 1,
                Type::Iq2Xxs => report.iqgrid_matrices[0] += 1,
                Type::Iq2Xs => report.iqgrid_matrices[1] += 1,
                Type::Iq3Xxs => report.iqgrid_matrices[2] += 1,
                Type::Iq1S => report.iqgrid_matrices[3] += 1,
                Type::Iq3S => report.iqgrid_matrices[4] += 1,
                Type::Iq2S => report.iqgrid_matrices[5] += 1,
                Type::Iq1M => report.iqgrid_matrices[6] += 1,
            }
        }
    }
    // Duplicate tensor names are rejected by GGUF; equality of count and
    // membership implies every required descriptor is present.
    if g.descriptors().len() != shapes.len() {
        return Err(Error::Tensor("missing tensor".into()));
    }
    if tied_output {
        let output_elements = mul(c.width, c.vocab)?;
        total = add(total, output_elements)?;
        if total > limits.loader.max_weight_elements {
            return Err(Error::Limit("weight elements"));
        }
        projection_terms = add(projection_terms, output_elements)?;
    }
    report.dense_equivalent_bytes = mul(total, 4)?;
    let matrix_limits = MatrixLimits {
        max_weight_elements: limits.loader.max_weight_elements,
        max_activation_elements: limits.loader.max_weight_elements,
        max_output_elements: limits.loader.max_weight_elements,
        max_multiply_adds: limits.max_dot_terms,
    };
    let read_matrix = |name: &str| -> Result<Matrix<'a>> {
        Ok(Matrix::from_tensor(&g.tensor(name)?, matrix_limits)?)
    };
    let read_norm = |name: &str| -> Result<Vec<f32>> {
        let v = g.tensor(name)?.decode()?;
        finite(&v)?;
        Ok(v)
    };
    let read_bias = |name: &str| -> Result<Option<Vec<f32>>> {
        if shapes.contains_key(name) {
            Ok(Some(read_norm(name)?))
        } else {
            Ok(None)
        }
    };
    let embedding = read_matrix("token_embd.weight")?;
    let output = if tied_output {
        embedding
    } else {
        read_matrix("output.weight")?
    };
    let final_norm = read_norm("output_norm.weight")?;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(c.layers)
        .map_err(|_| Error::Allocation)?;
    for i in 0..c.layers {
        let matrix = |name: &str| read_matrix(&format!("blk.{i}.{name}.weight"));
        let norm = |name: &str| read_norm(&format!("blk.{i}.{name}.weight"));
        layers.push(Layer {
            attention_norm: norm("attn_norm")?,
            query: matrix("attn_q")?,
            query_bias: read_bias(&format!("blk.{i}.attn_q.bias"))?,
            query_norm: read_bias(&format!("blk.{i}.attn_q_norm.weight"))?,
            key: matrix("attn_k")?,
            key_bias: read_bias(&format!("blk.{i}.attn_k.bias"))?,
            key_norm: read_bias(&format!("blk.{i}.attn_k_norm.weight"))?,
            value: matrix("attn_v")?,
            value_bias: read_bias(&format!("blk.{i}.attn_v.bias"))?,
            output: matrix("attn_output")?,
            ffn_norm: norm("ffn_norm")?,
            gate: matrix("ffn_gate")?,
            up: matrix("ffn_up")?,
            down: matrix("ffn_down")?,
        });
    }
    let mut frequencies = zeros(hd / 2)?;
    for (i, f) in frequencies.iter_mut().enumerate() {
        *f = c.rope_base.powf(-2. * i as f64 / hd as f64) as f32;
    }
    Ok(Model {
        fingerprint,
        config: c,
        layers,
        embedding,
        final_norm,
        output,
        frequencies,
        output_bias: read_bias("output.bias")?,
        split_half_rope: matches!(
            dialect,
            Dialect::LlamaHf | Dialect::Qwen2 | Dialect::Qwen3 | Dialect::Gemma
        ),
        head_dim: hd,
        gemma: dialect == Dialect::Gemma,
        gemma_fp16_gelu: false,
        projection_terms,
        max_dot_terms: limits.max_dot_terms,
        matrix_config: MatrixConfig {
            activation_tile: 1,
            limits: matrix_limits,
        },
        report,
    })
}
impl<'data> Model<'data> {
    /// Legacy decoder metadata. Use native head_dim/kv_width/query_width
    /// below for explicit-head standard architectures, not Config's derived
    /// width/head helpers.
    pub fn config(&self) -> &Config {
        &self.config
    }
    /// Versioned model+numerical-policy identity used by native snapshots.
    pub fn identity(&self) -> [u8; 32] {
        self.fingerprint
    }
    /// Explicit compatibility with the pinned GGML CPU's binary16-rounded
    /// GELU gate lookup. Default Gemma uses native FP32 tanh GELU. A changed
    /// numerical policy deliberately invalidates existing native snapshots.
    pub fn with_gemma_fp16_gelu(mut self) -> Result<Self> {
        if !self.gemma {
            return Err(Error::Metadata("Gemma activation policy"));
        }
        if !self.gemma_fp16_gelu {
            let mut hash = Sha256::new();
            hash.update(b"AIXR_GEMMA_F16_GELU_V1");
            hash.update(self.fingerprint);
            self.fingerprint = hash.finalize().into();
            self.gemma_fp16_gelu = true;
        }
        Ok(self)
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
    pub fn kv_width(&self) -> Result<usize> {
        mul(self.head_dim, self.config.kv_heads)
    }
    pub fn query_width(&self) -> Result<usize> {
        mul(self.head_dim, self.config.query_heads)
    }
    pub fn weight_report(&self) -> &WeightReport {
        &self.report
    }
    pub fn session(&self) -> Result<Session<'_, 'data>> {
        Session::new(self)
    }
    pub(crate) fn project(&self, m: &Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        Ok(m.matvec(x, self.matrix_config)?.values)
    }
    /// Decode one selected embedding row only. The Matrix validated storage
    /// and finite data once during load; no other embedding row is expanded.
    pub(crate) fn embed(&self, token: usize) -> Result<Vec<f32>> {
        if token >= self.config.vocab {
            return Err(Error::InvalidToken(token));
        }
        Ok(self.embedding.row(token)?)
    }
}
