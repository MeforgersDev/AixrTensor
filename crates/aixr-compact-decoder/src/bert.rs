//! Native encoder-only BERT inference over validated borrowed SafeTensors
//! matrices. Absolute position/type embeddings, bidirectional key mask,
//! post-residual affine LayerNorm, exact GELU approximation and pooling.
use crate::{add, finite, mul, zeros, Error, Result};
use aixr_gguf::Type;
use aixr_gguf_matmul::{Config as MatrixConfig, Matrix};
use aixr_model_loader::safetensors::{parse_file, SafeFile, TensorView};
use aixr_precision::{Bf16, F16};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug)]
pub struct BertConfig {
    pub vocab: usize,
    pub width: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub max_positions: usize,
    pub type_vocab: usize,
    pub layer_norm_epsilon: f64,
    /// Accept explicitly unused auxiliary tensors (e.g. MLM task head).
    /// Required encoder parameters are always shape- and finite-checked.
    pub allow_unused_tensors: bool,
}
#[derive(Clone, Debug)]
pub struct BertLimits {
    pub loader: aixr_model_loader::Limits,
    pub matrix: MatrixConfig,
    pub max_tokens: usize,
    pub max_activation_elements: usize,
    pub max_multiply_adds: usize,
}
impl Default for BertLimits {
    fn default() -> Self {
        Self {
            loader: Default::default(),
            matrix: Default::default(),
            max_tokens: 512,
            max_activation_elements: 16 * 1024 * 1024,
            max_multiply_adds: 2_000_000_000,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BertPooling {
    Cls,
    Mean,
    Pooler,
}
#[derive(Debug)]
pub struct BertOutput {
    pub hidden: Vec<f32>,
    pub embedding: Vec<f32>,
    pub tokens: usize,
    pub width: usize,
    pub unmasked_tokens: usize,
    pub multiply_adds: usize,
}
struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}
struct Linear<'a> {
    weight: Matrix<'a>,
    bias: Vec<f32>,
}
struct Layer<'a> {
    query: Linear<'a>,
    key: Linear<'a>,
    value: Linear<'a>,
    attn_out: Linear<'a>,
    attn_norm: Norm,
    ffn_in: Linear<'a>,
    ffn_out: Linear<'a>,
    ffn_norm: Norm,
}
pub struct BertModel<'a> {
    config: BertConfig,
    limits: BertLimits,
    word: Matrix<'a>,
    position: Matrix<'a>,
    token_type: Matrix<'a>,
    embedding_norm: Norm,
    layers: Vec<Layer<'a>>,
    pooler: Option<Linear<'a>>,
    encoded_weight_bytes: usize,
    unused_tensors: usize,
}
struct Loader<'a, 'b> {
    file: SafeFile<'a>,
    prefix: &'b str,
    used: BTreeSet<String>,
    limits: &'b BertLimits,
}
impl<'a> Loader<'a, '_> {
    fn name(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<TensorView<'a>> {
        let key = self.name(name);
        let view = self
            .file
            .tensors
            .get(&key)
            .ok_or_else(|| Error::Tensor(format!("missing BERT tensor {key}")))?;
        if view.shape != shape {
            return Err(Error::Tensor(format!(
                "BERT shape {key}: {:?}, expected {shape:?}",
                view.shape
            )));
        }
        self.used.insert(key);
        Ok(view.clone())
    }
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix<'a>> {
        let t = self.tensor(name, &[rows, cols])?;
        Ok(Matrix::new(
            t.dtype,
            rows,
            cols,
            t.bytes,
            self.limits.matrix.limits,
        )?)
    }
    fn vector(&mut self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self.tensor(name, &[n])?;
        let mut out = zeros(n)?;
        match t.dtype {
            Type::F32 => {
                for (v, b) in out.iter_mut().zip(t.bytes.as_chunks::<4>().0) {
                    *v = f32::from_le_bytes(*b);
                }
            }
            Type::F16 => {
                for (v, b) in out.iter_mut().zip(t.bytes.as_chunks::<2>().0) {
                    *v = F16::from_bits(u16::from_le_bytes(*b)).to_f32();
                }
            }
            Type::Bf16 => {
                for (v, b) in out.iter_mut().zip(t.bytes.as_chunks::<2>().0) {
                    *v = Bf16::from_bits(u16::from_le_bytes(*b)).to_f32();
                }
            }
            _ => return Err(Error::Metadata("BERT dense vector dtype")),
        }
        finite(&out)?;
        Ok(out)
    }
    fn linear(&mut self, name: &str, rows: usize, cols: usize) -> Result<Linear<'a>> {
        Ok(Linear {
            weight: self.matrix(&format!("{name}.weight"), rows, cols)?,
            bias: self.vector(&format!("{name}.bias"), rows)?,
        })
    }
    fn norm(&mut self, name: &str, width: usize) -> Result<Norm> {
        Ok(Norm {
            weight: self.vector(&format!("{name}.weight"), width)?,
            bias: self.vector(&format!("{name}.bias"), width)?,
        })
    }
}
fn check_config(c: BertConfig, l: &BertLimits) -> Result<()> {
    if c.vocab == 0
        || c.width == 0
        || c.heads == 0
        || !c.width.is_multiple_of(c.heads)
        || c.intermediate == 0
        || c.layers == 0
        || c.layers > l.loader.max_layers
        || c.max_positions == 0
        || c.max_positions > l.loader.max_sequence
        || c.type_vocab == 0
        || !c.layer_norm_epsilon.is_finite()
        || c.layer_norm_epsilon <= 0.
        || l.max_tokens == 0
        || l.max_activation_elements == 0
        || l.max_multiply_adds == 0
    {
        return Err(Error::Metadata("BERT config"));
    }
    // Aggregate expected matrices + vectors, before materializing anything.
    let embeddings = mul(add(add(c.vocab, c.max_positions)?, c.type_vocab)?, c.width)?;
    let layer_matrices = add(
        mul(4, mul(c.width, c.width)?)?,
        mul(2, mul(c.width, c.intermediate)?)?,
    )?;
    let layer_vectors = add(mul(9, c.width)?, c.intermediate)?;
    let expected = add(
        add(embeddings, mul(2, c.width)?)?,
        mul(c.layers, add(layer_matrices, layer_vectors)?)?,
    )?;
    if expected > l.loader.max_weight_elements {
        return Err(Error::Limit("BERT weight elements"));
    }
    Ok(())
}
impl<'a> BertModel<'a> {
    /// HF BERT SafeTensors naming, either bare "embeddings.*" or "bert.*".
    /// Explicit config is caller-supplied; no model-format guessing.
    pub fn load(
        bytes: &'a [u8],
        prefix: &str,
        config: BertConfig,
        limits: BertLimits,
    ) -> Result<Self> {
        check_config(config, &limits)?;
        if !prefix.is_empty() && prefix != "bert." {
            return Err(Error::Metadata("BERT prefix"));
        }
        let file = parse_file(bytes, &limits.loader)?;
        let mut total_elements = 0;
        for (key, tensor) in &file.tensors {
            if key.starts_with(prefix) {
                let elements = tensor
                    .shape
                    .iter()
                    .try_fold(1usize, |total, dim| mul(total, *dim))?;
                total_elements = add(total_elements, elements)?;
                if total_elements > limits.loader.max_weight_elements {
                    return Err(Error::Limit("BERT weight elements"));
                }
            }
        }
        let mut loader = Loader {
            file,
            prefix,
            used: BTreeSet::new(),
            limits: &limits,
        };
        let w = config.width;
        let word = loader.matrix("embeddings.word_embeddings.weight", config.vocab, w)?;
        let position = loader.matrix(
            "embeddings.position_embeddings.weight",
            config.max_positions,
            w,
        )?;
        let token_type = loader.matrix(
            "embeddings.token_type_embeddings.weight",
            config.type_vocab,
            w,
        )?;
        let embedding_norm = loader.norm("embeddings.LayerNorm", w)?;
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(config.layers)
            .map_err(|_| Error::Allocation)?;
        for i in 0..config.layers {
            let p = format!("encoder.layer.{i}");
            layers.push(Layer {
                query: loader.linear(&format!("{p}.attention.self.query"), w, w)?,
                key: loader.linear(&format!("{p}.attention.self.key"), w, w)?,
                value: loader.linear(&format!("{p}.attention.self.value"), w, w)?,
                attn_out: loader.linear(&format!("{p}.attention.output.dense"), w, w)?,
                attn_norm: loader.norm(&format!("{p}.attention.output.LayerNorm"), w)?,
                ffn_in: loader.linear(
                    &format!("{p}.intermediate.dense"),
                    config.intermediate,
                    w,
                )?,
                ffn_out: loader.linear(&format!("{p}.output.dense"), w, config.intermediate)?,
                ffn_norm: loader.norm(&format!("{p}.output.LayerNorm"), w)?,
            });
        }
        let pooler_name = loader.name("pooler.dense.weight");
        let pooler_bias = loader.name("pooler.dense.bias");
        let pooler = if loader.file.tensors.contains_key(&pooler_name)
            || loader.file.tensors.contains_key(&pooler_bias)
        {
            Some(loader.linear("pooler.dense", w, w)?)
        } else {
            None
        };
        let unused_tensors = loader.file.tensors.len() - loader.used.len();
        if unused_tensors > 0 && !config.allow_unused_tensors {
            return Err(Error::Metadata("BERT unexpected auxiliary tensors"));
        }
        let mut encoded_weight_bytes = 0;
        for key in loader.used {
            encoded_weight_bytes =
                add(encoded_weight_bytes, loader.file.tensors[&key].bytes.len())?;
        }
        Ok(Self {
            config,
            limits,
            word,
            position,
            token_type,
            embedding_norm,
            layers,
            pooler,
            encoded_weight_bytes,
            unused_tensors,
        })
    }
    pub fn encoded_weight_bytes(&self) -> usize {
        self.encoded_weight_bytes
    }
    pub fn unused_tensors(&self) -> usize {
        self.unused_tensors
    }
    pub fn config(&self) -> BertConfig {
        self.config
    }
    /// One sequence, explicit token IDs, type IDs and boolean key mask.
    /// Absolute positions are 0..n, not reset at gaps. Masked queries produce
    /// hidden rows but cannot contribute as keys or to mean pooling.
    pub fn encode(
        &self,
        tokens: &[usize],
        types: &[usize],
        mask: &[bool],
        pooling: BertPooling,
        l2_normalize: bool,
    ) -> Result<BertOutput> {
        let c = self.config;
        let n = tokens.len();
        let w = c.width;
        if n == 0
            || n > self.limits.max_tokens
            || n > c.max_positions
            || types.len() != n
            || mask.len() != n
        {
            return Err(Error::Metadata("BERT input geometry"));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= c.vocab) {
            return Err(Error::InvalidToken(t));
        }
        if types.iter().any(|&t| t >= c.type_vocab) {
            return Err(Error::Metadata("BERT type ID"));
        }
        let unmasked = mask.iter().filter(|&&x| x).count();
        if unmasked == 0 || matches!(pooling, BertPooling::Cls | BertPooling::Pooler) && !mask[0] {
            return Err(Error::Metadata("BERT pooling mask"));
        }
        if pooling == BertPooling::Pooler && self.pooler.is_none() {
            return Err(Error::Metadata("BERT absent pooler"));
        }
        let rows = mul(n, w)?;
        let hidden = mul(n, c.intermediate)?;
        // Peak conservative sum of live activations (row buffers, attention
        // outputs, normalized residual, FFN), plus one O(n) score vector.
        let work_elements = add(add(mul(rows, 9)?, mul(hidden, 2)?)?, n)?;
        if work_elements > self.limits.max_activation_elements {
            return Err(Error::Limit("BERT activation elements"));
        }
        let projection = mul(
            n,
            add(mul(4, mul(w, w)?)?, mul(2, mul(w, c.intermediate)?)?)?,
        )?;
        let attention = mul(mul(mul(2, n)?, unmasked)?, w)?;
        let terms = add(
            mul(c.layers, add(projection, attention)?)?,
            if pooling == BertPooling::Pooler {
                mul(w, w)?
            } else {
                0
            },
        )?;
        if terms > self.limits.max_multiply_adds {
            return Err(Error::Limit("BERT multiply-adds"));
        }
        let mut x = zeros(rows)?;
        for i in 0..n {
            let a = self.word.row(tokens[i])?;
            let b = self.position.row(i)?;
            let d = self.token_type.row(types[i])?;
            for j in 0..w {
                x[i * w + j] = a[j] + b[j] + d[j];
            }
        }
        self.embedding_norm.apply(&mut x, w, c.layer_norm_epsilon)?;
        for l in &self.layers {
            let q = l.query.apply(&x, n, self.limits.matrix)?;
            let k = l.key.apply(&x, n, self.limits.matrix)?;
            let v = l.value.apply(&x, n, self.limits.matrix)?;
            let attention = attend(&q, &k, &v, mask, c.heads, w)?;
            let output = l.attn_out.apply(&attention, n, self.limits.matrix)?;
            for (x, y) in x.iter_mut().zip(output) {
                *x += y;
            }
            l.attn_norm.apply(&mut x, w, c.layer_norm_epsilon)?;
            let mut intermediate = l.ffn_in.apply(&x, n, self.limits.matrix)?;
            for v in &mut intermediate {
                *v = gelu(*v);
            }
            finite(&intermediate)?;
            let output = l.ffn_out.apply(&intermediate, n, self.limits.matrix)?;
            for (x, y) in x.iter_mut().zip(output) {
                *x += y;
            }
            l.ffn_norm.apply(&mut x, w, c.layer_norm_epsilon)?;
        }
        let mut embedding = match pooling {
            BertPooling::Cls => x[..w].to_vec(),
            BertPooling::Mean => {
                let mut out = zeros(w)?;
                for j in 0..w {
                    out[j] = (mask
                        .iter()
                        .enumerate()
                        .filter(|(_, m)| **m)
                        .map(|(i, _)| f64::from(x[i * w + j]))
                        .sum::<f64>()
                        / unmasked as f64) as f32;
                }
                out
            }
            BertPooling::Pooler => {
                let mut v = self
                    .pooler
                    .as_ref()
                    .unwrap()
                    .apply(&x[..w], 1, self.limits.matrix)?;
                for x in &mut v {
                    *x = x.tanh();
                }
                v
            }
        };
        if l2_normalize {
            let norm = embedding
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            if !norm.is_finite() || norm == 0. {
                return Err(Error::Nonfinite);
            }
            for x in &mut embedding {
                *x = (f64::from(*x) / norm) as f32;
            }
        }
        finite(&embedding)?;
        Ok(BertOutput {
            hidden: x,
            embedding,
            tokens: n,
            width: w,
            unmasked_tokens: unmasked,
            multiply_adds: terms,
        })
    }
}
impl Linear<'_> {
    fn apply(&self, x: &[f32], n: usize, config: MatrixConfig) -> Result<Vec<f32>> {
        let mut out = self.weight.matmul(x, n, config)?.values;
        for row in out.chunks_exact_mut(self.bias.len()) {
            for (y, b) in row.iter_mut().zip(&self.bias) {
                *y += b;
            }
        }
        finite(&out)?;
        Ok(out)
    }
}
impl Norm {
    fn apply(&self, x: &mut [f32], w: usize, eps: f64) -> Result<()> {
        finite(x)?;
        for row in x.chunks_exact_mut(w) {
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / w as f64;
            let var = row
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / w as f64;
            let inv = (var + eps).sqrt().recip();
            for (j, v) in row.iter_mut().enumerate() {
                *v = ((f64::from(*v) - mean) * inv * f64::from(self.weight[j])
                    + f64::from(self.bias[j])) as f32;
            }
        }
        finite(x)
    }
}
// Abramowitz-Stegun approximation 7.1.26; maximum absolute erf error
// about 1.5e-7. This is the erf GELU, not the tanh approximation.
fn gelu(x: f32) -> f32 {
    let z = f64::from(x) * std::f64::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.3275911 * z.abs());
    let p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let erf = z.signum() * (1. - p * (-z * z).exp());
    (0.5 * f64::from(x) * (1. + erf)) as f32
}
fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mask: &[bool],
    heads: usize,
    w: usize,
) -> Result<Vec<f32>> {
    let n = mask.len();
    let d = w / heads;
    let scale = (d as f64).sqrt().recip();
    let mut out = zeros(q.len())?;
    let mut scores = vec![0f64; n];
    for i in 0..n {
        for h in 0..heads {
            let start = i * w + h * d;
            let mut max = f64::NEG_INFINITY;
            for j in 0..n {
                if mask[j] {
                    let offset = j * w + h * d;
                    scores[j] = q[start..start + d]
                        .iter()
                        .zip(&k[offset..offset + d])
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>()
                        * scale;
                    max = max.max(scores[j]);
                }
            }
            let mut sum = 0.;
            for j in 0..n {
                if mask[j] {
                    scores[j] = (scores[j] - max).exp();
                    sum += scores[j];
                }
            }
            if !sum.is_finite() || sum <= 0. {
                return Err(Error::Nonfinite);
            }
            for dim in 0..d {
                out[start + dim] = (mask
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| **m)
                    .map(|(j, _)| scores[j] / sum * f64::from(v[j * w + h * d + dim]))
                    .sum::<f64>()) as f32;
            }
        }
    }
    finite(&out)?;
    Ok(out)
}
