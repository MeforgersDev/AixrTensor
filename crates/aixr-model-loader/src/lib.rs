//! Strict Aixr-specific decoder GGUF v1 dialect (container version 2 or 3).
//! All weights materialize as F32. No pretrained model compatibility implied.
use aixr_decoder::{Config, LayerWeights, Model, Weights};
use aixr_gguf::{Gguf, Type, Value};
use std::collections::BTreeMap;
use std::io::Read;
pub mod advanced;
mod llama;
pub mod safetensors;
pub use llama::{gemma_layout, llama_layout, qwen2_layout, qwen3_layout, LlamaLayout};

#[derive(Debug)]
pub enum Error {
    Gguf(aixr_gguf::Error),
    Decoder(aixr_decoder::Error),
    Io(std::io::Error),
    MissingMetadata(&'static str),
    InvalidMetadata(&'static str),
    UnknownMetadata(String),
    MissingTensor(String),
    UnexpectedTensor(String),
    Shape(String),
    Dtype(String),
    Limit(&'static str),
    Overflow,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
impl From<aixr_gguf::Error> for Error {
    fn from(e: aixr_gguf::Error) -> Self {
        Self::Gguf(e)
    }
}
impl From<aixr_decoder::Error> for Error {
    fn from(e: aixr_decoder::Error) -> Self {
        Self::Decoder(e)
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug)]
pub struct Limits {
    pub container: aixr_gguf::Limits,
    pub max_file_bytes: usize,
    pub max_weight_elements: usize,
    pub max_cache_elements: usize,
    pub max_sequence: usize,
    pub max_layers: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            container: aixr_gguf::Limits::default(),
            max_file_bytes: 512 * 1024 * 1024,
            max_weight_elements: 64 * 1024 * 1024,
            max_cache_elements: 32 * 1024 * 1024,
            max_sequence: 4096,
            max_layers: 128,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadReport {
    pub tensor_count: usize,
    /// Standard Llama output borrows token embedding logically, then materializes for dense execution.
    pub tied_output: bool,
    pub encoded_weight_bytes: usize,
    pub dense_weight_bytes: usize,
    pub max_cache_bytes: usize,
    pub f32_tensors: usize,
    pub f16_tensors: usize,
    pub bf16_tensors: usize,
    pub q4_tensors: usize,
    pub q8_tensors: usize,
    pub k_quantized_tensors: [usize; 6],
    pub lowbit_tensors: [usize; 5],
    /// IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ1_M.
    pub iqgrid_tensors: [usize; 7],
}
pub struct Loaded {
    pub model: Model<f32>,
    pub report: LoadReport,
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
fn value<'a, 'b>(g: &'b Gguf<'a>, key: &'static str) -> Result<&'b Value<'a>> {
    g.metadata.get(key).ok_or(Error::MissingMetadata(key))
}
fn string<'a>(g: &Gguf<'a>, key: &'static str) -> Result<&'a str> {
    match value(g, key)? {
        Value::String(s) => Ok(s),
        _ => Err(Error::InvalidMetadata(key)),
    }
}
fn uint(g: &Gguf<'_>, key: &'static str) -> Result<usize> {
    match value(g, key)? {
        Value::U32(n) => Ok(*n as usize),
        _ => Err(Error::InvalidMetadata(key)),
    }
}
fn float(g: &Gguf<'_>, key: &'static str) -> Result<f64> {
    match value(g, key)? {
        Value::F32(n) => Ok(f64::from(*n)),
        Value::F64(n) => Ok(*n),
        _ => Err(Error::InvalidMetadata(key)),
    }
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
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
    if string(g, "general.architecture")? != "aixr-decoder" {
        return Err(Error::InvalidMetadata("general.architecture"));
    }
    if uint(g, "aixr.dialect_version")? != 1 {
        return Err(Error::InvalidMetadata("aixr.dialect_version"));
    }
    if string(g, "aixr.rope_layout")? != "adjacent-pairs-unscaled" {
        return Err(Error::InvalidMetadata("aixr.rope_layout"));
    }
    let c = Config {
        vocab: uint(g, "aixr.vocab_size")?,
        width: uint(g, "aixr.embedding_length")?,
        layers: uint(g, "aixr.block_count")?,
        query_heads: uint(g, "aixr.attention.head_count")?,
        kv_heads: uint(g, "aixr.attention.head_count_kv")?,
        hidden: uint(g, "aixr.feed_forward_length")?,
        max_sequence: uint(g, "aixr.context_length")?,
        rope_base: float(g, "aixr.rope.freq_base")?,
        epsilon: float(g, "aixr.rms_epsilon")?,
        max_elements: limits.max_weight_elements.max(limits.max_cache_elements),
    };
    if c.max_sequence > limits.max_sequence {
        return Err(Error::Limit("sequence"));
    }
    if c.layers > limits.max_layers {
        return Err(Error::Limit("layers"));
    }
    c.validate()?;
    let cache = mul(mul(mul(2, c.kv_width()?)?, c.max_sequence)?, c.layers)?;
    if cache > limits.max_cache_elements {
        return Err(Error::Limit("cache elements"));
    }
    Ok(c)
}
/// Explicit dialect tensor names and shapes; GGUF dimension list is fastest-first.
pub fn expected_shapes(c: &Config) -> Result<BTreeMap<String, Vec<usize>>> {
    c.validate()?;
    expected_shapes_geometry(c, c.head_dim()?)
}
fn expected_shapes_geometry(c: &Config, head_dim: usize) -> Result<BTreeMap<String, Vec<usize>>> {
    let (d, q, k, h) = (
        c.width,
        mul(head_dim, c.query_heads)?,
        mul(head_dim, c.kv_heads)?,
        c.hidden,
    );
    let mut shapes = BTreeMap::new();
    shapes.insert("token_embd.weight".to_string(), vec![d, c.vocab]);
    shapes.insert("output_norm.weight".to_string(), vec![d]);
    shapes.insert("output.weight".to_string(), vec![d, c.vocab]);
    for i in 0..c.layers {
        for (name, shape) in [
            ("attn_norm", vec![d]),
            ("attn_q", vec![d, q]),
            ("attn_k", vec![d, k]),
            ("attn_v", vec![d, k]),
            ("attn_output", vec![q, d]),
            ("ffn_norm", vec![d]),
            ("ffn_gate", vec![d, h]),
            ("ffn_up", vec![d, h]),
            ("ffn_down", vec![h, d]),
        ] {
            shapes.insert(format!("blk.{i}.{name}.weight"), shape);
        }
    }
    Ok(shapes)
}
/// Validates all metadata and tensor descriptors before any dense weight conversion.
pub fn load(data: &[u8], limits: &Limits) -> Result<Loaded> {
    load_internal(data, limits, false, false)
}
/// Opt-in: ignores only the explicitly named text metadata keys. The caller must validate their values.
pub fn load_allow_text_metadata(data: &[u8], limits: &Limits) -> Result<Loaded> {
    load_internal(data, limits, true, false)
}
/// Explicit standard Llama GGUF token-ID subset. No tokenizer is run.
pub fn load_llama(data: &[u8], limits: &Limits) -> Result<Loaded> {
    load_internal(data, limits, false, true)
}
fn load_internal(
    data: &[u8],
    limits: &Limits,
    allow_text_metadata: bool,
    standard_llama: bool,
) -> Result<Loaded> {
    if data.len() > limits.max_file_bytes {
        return Err(Error::Limit("file bytes"));
    }
    let g = aixr_gguf::parse(data, &limits.container)?;
    let (c, shapes, tied_output) = if standard_llama {
        let layout = llama_layout(&g, limits)?;
        (layout.config, layout.shapes, layout.tied_output)
    } else {
        let c = config(&g, limits, allow_text_metadata)?;
        let shapes = expected_shapes(&c)?;
        (c, shapes, false)
    };
    let mut report = LoadReport {
        tensor_count: g.descriptors().len(),
        tied_output,
        encoded_weight_bytes: 0,
        dense_weight_bytes: 0,
        max_cache_bytes: mul(
            mul(mul(mul(2, c.kv_width()?)?, c.max_sequence)?, c.layers)?,
            4,
        )?,
        f32_tensors: 0,
        f16_tensors: 0,
        bf16_tensors: 0,
        q4_tensors: 0,
        q8_tensors: 0,
        k_quantized_tensors: [0; 6],
        lowbit_tensors: [0; 5],
        iqgrid_tensors: [0; 7],
    };
    let mut total = 0;
    for desc in g.descriptors() {
        let expected = shapes
            .get(desc.name)
            .ok_or_else(|| Error::UnexpectedTensor(desc.name.to_string()))?;
        if expected != &desc.dimensions {
            return Err(Error::Shape(desc.name.to_string()));
        }
        if desc.dimensions.len() == 1 && desc.dtype.is_quantized() {
            return Err(Error::Dtype(desc.name.to_string()));
        }
        total = add(total, desc.elements)?;
        if total > limits.max_weight_elements {
            return Err(Error::Limit("weight elements"));
        }
        if desc.elements > limits.container.max_elements {
            return Err(Error::Limit("tensor elements"));
        }
        report.encoded_weight_bytes = add(report.encoded_weight_bytes, desc.bytes)?;
        match desc.dtype {
            Type::F32 => report.f32_tensors += 1,
            Type::F16 => report.f16_tensors += 1,
            Type::Bf16 => report.bf16_tensors += 1,
            Type::Q4_0 => report.q4_tensors += 1,
            Type::Q8_0 => report.q8_tensors += 1,
            Type::Q2K => report.k_quantized_tensors[0] += 1,
            Type::Q3K => report.k_quantized_tensors[1] += 1,
            Type::Q4K => report.k_quantized_tensors[2] += 1,
            Type::Q5K => report.k_quantized_tensors[3] += 1,
            Type::Q6K => report.k_quantized_tensors[4] += 1,
            Type::Q8K => report.k_quantized_tensors[5] += 1,
            Type::Tq1_0 => report.lowbit_tensors[0] += 1,
            Type::Tq2_0 => report.lowbit_tensors[1] += 1,
            Type::Ptq1_0 => report.lowbit_tensors[2] += 1,
            Type::Iq4Nl => report.lowbit_tensors[3] += 1,
            Type::Iq4Xs => report.lowbit_tensors[4] += 1,
            Type::Iq2Xxs => report.iqgrid_tensors[0] += 1,
            Type::Iq2Xs => report.iqgrid_tensors[1] += 1,
            Type::Iq3Xxs => report.iqgrid_tensors[2] += 1,
            Type::Iq1S => report.iqgrid_tensors[3] += 1,
            Type::Iq3S => report.iqgrid_tensors[4] += 1,
            Type::Iq2S => report.iqgrid_tensors[5] += 1,
            Type::Iq1M => report.iqgrid_tensors[6] += 1,
        }
    }
    for name in shapes.keys() {
        if !g.descriptors().iter().any(|d| d.name == name) {
            return Err(Error::MissingTensor(name.clone()));
        }
    }
    if tied_output {
        total = add(total, mul(c.width, c.vocab)?)?;
        if total > limits.max_weight_elements {
            return Err(Error::Limit("weight elements"));
        }
    }
    report.dense_weight_bytes = mul(total, 4)?;
    let read = |name: &str| -> Result<Vec<f32>> { Ok(g.tensor(name)?.decode()?) };
    let embedding = read("token_embd.weight")?;
    let final_norm = read("output_norm.weight")?;
    let output = read(if tied_output {
        "token_embd.weight"
    } else {
        "output.weight"
    })?;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(c.layers)
        .map_err(|_| Error::Limit("allocation"))?;
    for i in 0..c.layers {
        let layer = |name: &str| read(&format!("blk.{i}.{name}.weight"));
        layers.push(LayerWeights {
            attention_norm: layer("attn_norm")?,
            query: layer("attn_q")?,
            key: layer("attn_k")?,
            value: layer("attn_v")?,
            attention_out: layer("attn_output")?,
            ffn_norm: layer("ffn_norm")?,
            gate: layer("ffn_gate")?,
            up: layer("ffn_up")?,
            down: layer("ffn_down")?,
        });
    }
    Ok(Loaded {
        model: Model::new(
            c,
            Weights {
                embedding,
                layers,
                final_norm,
                output,
            },
        )?,
        report,
    })
}
/// Read at most max_file_bytes + 1, so growth during read cannot bypass the limit.
pub fn load_file(path: impl AsRef<std::path::Path>, limits: &Limits) -> Result<Loaded> {
    load(&read_file(path, limits)?, limits)
}
pub fn load_llama_file(path: impl AsRef<std::path::Path>, limits: &Limits) -> Result<Loaded> {
    load_llama(&read_file(path, limits)?, limits)
}
fn read_file(path: impl AsRef<std::path::Path>, limits: &Limits) -> Result<Vec<u8>> {
    let f = std::fs::File::open(path)?;
    let bound = u64::try_from(limits.max_file_bytes)
        .map_err(|_| Error::Overflow)?
        .checked_add(1)
        .ok_or(Error::Overflow)?;
    let mut data = Vec::new();
    f.take(bound).read_to_end(&mut data)?;
    Ok(data)
}
