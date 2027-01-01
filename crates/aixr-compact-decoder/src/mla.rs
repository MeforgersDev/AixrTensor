//! Native Multi-head Latent Attention (MLA) with absorbed key and value
//! projections. The cache holds only normalized latent rows and a single
//! rotated positional key per token, never expanded K/V heads.
use crate::{add, finite, mul, zeros, Error, Result};
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub width: usize,
    pub heads: usize,
    pub content: usize,
    pub rotary: usize,
    pub value: usize,
    pub rank: usize,
    pub theta: f64,
    pub epsilon: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_tokens: usize,
    pub max_cache_bytes: usize,
    pub max_weights: usize,
    pub max_work: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_tokens: 4096,
            max_cache_bytes: 128 << 20,
            max_weights: 64 << 20,
            max_work: 1 << 30,
        }
    }
}
#[derive(Clone)]
pub enum Query {
    Direct(Vec<f32>),
    LowRank {
        rank: usize,
        down: Vec<f32>,
        norm: Vec<f32>,
        up: Vec<f32>,
    },
}
#[derive(Clone)]
pub struct Weights {
    pub query: Query,
    /// [rank + rotary, width], shared positional key.
    pub kv_down: Vec<f32>,
    pub kv_norm: Vec<f32>,
    /// [heads * (content + value), rank], per head content K followed by V.
    pub kv_up: Vec<f32>,
    pub output: Vec<f32>,
}
pub struct Attention {
    g: Geometry,
    w: Weights,
    limits: Limits,
    work: usize,
    row: usize,
}
fn shape(v: &[f32], size: usize, total: &mut usize) -> Result<()> {
    if size != v.len() {
        return Err(Error::Metadata("MLA projection shape"));
    }
    finite(v)?;
    *total = add(*total, size)?;
    Ok(())
}
fn project(w: &[f32], x: &[f32], n: usize) -> Result<Vec<f32>> {
    if w.len() != mul(n, x.len())? || x.is_empty() {
        return Err(Error::Metadata("MLA matvec"));
    }
    let mut y = zeros(n)?;
    for (out, row) in y.iter_mut().zip(w.chunks_exact(x.len())) {
        *out = row
            .iter()
            .zip(x)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>() as f32;
    }
    finite(&y)?;
    Ok(y)
}
fn norm(x: &[f32], w: &[f32], eps: f64) -> Result<Vec<f32>> {
    if x.is_empty() || x.len() != w.len() {
        return Err(Error::Metadata("MLA norm"));
    }
    let r = (x.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>() / x.len() as f64 + eps)
        .sqrt()
        .recip();
    let mut y = zeros(x.len())?;
    for ((v, &a), &b) in y.iter_mut().zip(x).zip(w) {
        *v = (f64::from(a) * r * f64::from(b)) as f32;
    }
    finite(&y)?;
    Ok(y)
}
fn rotate(x: &mut [f32], pos: usize, theta: f64) -> Result<()> {
    let n = x.len();
    for (i, pair) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let phase = pos as f64 * theta.powf(-2. * i as f64 / n as f64);
        let (s, c) = phase.sin_cos();
        let (a, b) = (f64::from(pair[0]), f64::from(pair[1]));
        pair[0] = (a * c - b * s) as f32;
        pair[1] = (a * s + b * c) as f32;
    }
    finite(x)
}
fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}
impl Attention {
    pub fn new(g: Geometry, w: Weights, limits: Limits) -> Result<Self> {
        if [
            g.width,
            g.heads,
            g.rotary,
            g.value,
            g.rank,
            limits.max_tokens,
        ]
        .contains(&0)
            || g.rotary % 2 != 0
            || !g.theta.is_finite()
            || g.theta <= 1.
            || !g.epsilon.is_finite()
            || g.epsilon <= 0.
        {
            return Err(Error::Metadata("MLA geometry"));
        }
        let q = mul(g.heads, add(g.content, g.rotary)?)?;
        let row = add(g.rank, g.rotary)?;
        if mul(mul(row, limits.max_tokens)?, 4)? > limits.max_cache_bytes {
            return Err(Error::Limit("MLA cache"));
        }
        let mut work = 0;
        match &w.query {
            Query::Direct(v) => shape(v, mul(q, g.width)?, &mut work)?,
            Query::LowRank {
                rank,
                down,
                norm,
                up,
            } => {
                if *rank == 0 {
                    return Err(Error::Metadata("MLA query rank"));
                }
                shape(down, mul(*rank, g.width)?, &mut work)?;
                shape(norm, *rank, &mut work)?;
                shape(up, mul(q, *rank)?, &mut work)?;
            }
        }
        shape(&w.kv_down, mul(row, g.width)?, &mut work)?;
        shape(&w.kv_norm, g.rank, &mut work)?;
        shape(
            &w.kv_up,
            mul(mul(g.heads, add(g.content, g.value)?)?, g.rank)?,
            &mut work,
        )?;
        shape(&w.output, mul(g.width, mul(g.heads, g.value)?)?, &mut work)?;
        if work > limits.max_weights {
            return Err(Error::Limit("MLA weights"));
        }
        let per = add(work, mul(mul(g.heads, row)?, mul(limits.max_tokens, 3)?)?)?;
        if per > limits.max_work {
            return Err(Error::Limit("MLA step work"));
        }
        Ok(Self {
            g,
            w,
            limits,
            work: per,
            row,
        })
    }
    pub fn geometry(&self) -> Geometry {
        self.g
    }
    pub fn max_step_work(&self) -> usize {
        self.work
    }
    pub fn session(&self) -> Session<'_> {
        Session {
            model: self,
            rows: Vec::new(),
        }
    }
    fn query(&self, x: &[f32]) -> Result<Vec<f32>> {
        let n = mul(self.g.heads, add(self.g.content, self.g.rotary)?)?;
        match &self.w.query {
            Query::Direct(w) => project(w, x, n),
            Query::LowRank {
                rank,
                down,
                norm: scale,
                up,
            } => project(
                up,
                &norm(&project(down, x, *rank)?, scale, self.g.epsilon)?,
                n,
            ),
        }
    }
    fn row(&self, x: &[f32], pos: usize) -> Result<Vec<f32>> {
        let mut r = project(&self.w.kv_down, x, self.row)?;
        let latent = norm(&r[..self.g.rank], &self.w.kv_norm, self.g.epsilon)?;
        r[..self.g.rank].copy_from_slice(&latent);
        rotate(&mut r[self.g.rank..], pos, self.g.theta)?;
        Ok(r)
    }
    fn attend(&self, x: &[f32], rows: &[Arc<Vec<f32>>], new: &[f32]) -> Result<Vec<f32>> {
        let g = self.g;
        let mut query = self.query(x)?;
        let mut heads = zeros(mul(g.heads, g.value)?)?;
        let qdim = add(g.content, g.rotary)?;
        let block = mul(add(g.content, g.value)?, g.rank)?;
        let scale = (qdim as f64).sqrt().recip();
        for h in 0..g.heads {
            let q = &mut query[h * qdim..(h + 1) * qdim];
            rotate(&mut q[g.content..], rows.len(), g.theta)?;
            let matrix = &self.w.kv_up[h * block..(h + 1) * block];
            let mut absorbed = vec![0f64; g.rank];
            for (k, &qv) in q[..g.content].iter().enumerate() {
                for (i, v) in absorbed.iter_mut().enumerate() {
                    *v += f64::from(qv) * f64::from(matrix[k * g.rank + i]);
                }
            }
            // One pass online softmax: each head accumulates rank-dimensional
            // latent mean, then performs V up-projection exactly once.
            let mut m = f64::NEG_INFINITY;
            let mut z = 0.;
            let mut mean = vec![0f64; g.rank];
            for r in rows
                .iter()
                .map(|v| v.as_slice())
                .chain(std::iter::once(new))
            {
                let score = (absorbed
                    .iter()
                    .zip(&r[..g.rank])
                    .map(|(&a, &b)| a * f64::from(b))
                    .sum::<f64>()
                    + dot(&q[g.content..], &r[g.rank..]))
                    * scale;
                let next = m.max(score);
                let old = (m - next).exp();
                let weight = (score - next).exp();
                z = z * old + weight;
                for (a, &b) in mean.iter_mut().zip(r) {
                    *a = *a * old + weight * f64::from(b);
                }
                m = next;
            }
            for (j, out) in heads[h * g.value..(h + 1) * g.value].iter_mut().enumerate() {
                let v = &matrix[(g.content + j) * g.rank..(g.content + j + 1) * g.rank];
                *out = (mean
                    .iter()
                    .zip(v)
                    .map(|(&a, &b)| a * f64::from(b))
                    .sum::<f64>()
                    / z) as f32;
            }
        }
        finite(&heads)?;
        project(&self.w.output, &heads, g.width)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheReport {
    pub tokens: usize,
    pub logical_bytes: usize,
    pub retained_payload_bytes: usize,
    pub expanded_equivalent_bytes: usize,
    pub shared_rows: usize,
}
pub struct Session<'a> {
    model: &'a Attention,
    rows: Vec<Arc<Vec<f32>>>,
}
impl<'a> Session<'a> {
    pub fn position(&self) -> usize {
        self.rows.len()
    }
    pub fn fork(&self) -> Result<Self> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(self.rows.len())
            .map_err(|_| Error::Allocation)?;
        rows.extend(self.rows.iter().cloned());
        Ok(Self {
            model: self.model,
            rows,
        })
    }
    pub fn rewind(&mut self, pos: usize) -> Result<()> {
        if pos > self.rows.len() {
            return Err(Error::Rewind);
        }
        self.rows.truncate(pos);
        Ok(())
    }
    pub fn report(&self) -> Result<CacheReport> {
        let g = self.model.g;
        let tokens = self.position();
        let retained = self
            .rows
            .iter()
            .try_fold(0usize, |s, r| add(s, mul(r.capacity(), 4)?))?;
        Ok(CacheReport {
            tokens,
            logical_bytes: mul(mul(tokens, self.model.row)?, 4)?,
            retained_payload_bytes: retained,
            expanded_equivalent_bytes: mul(
                mul(
                    mul(tokens, g.heads)?,
                    add(add(g.content, g.rotary)?, g.value)?,
                )?,
                4,
            )?,
            shared_rows: self
                .rows
                .iter()
                .filter(|r| Arc::strong_count(r) > 1)
                .count(),
        })
    }
    pub fn step(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.model.g.width {
            return Err(Error::Metadata("MLA input width"));
        }
        if self.position() >= self.model.limits.max_tokens {
            return Err(Error::Limit("MLA tokens"));
        }
        finite(x)?;
        self.rows.try_reserve(1).map_err(|_| Error::Allocation)?;
        let r = self.model.row(x, self.position())?;
        let output = self.model.attend(x, &self.rows, &r)?;
        self.rows.push(Arc::new(r));
        Ok(output)
    }
    /// Transactional multi-token prefill: errors leave the prior visible prefix.
    pub fn prefill(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        let w = self.model.g.width;
        if !input.len().is_multiple_of(w) {
            return Err(Error::Metadata("MLA input rows"));
        }
        let n = input.len() / w;
        if add(self.position(), n)? > self.model.limits.max_tokens
            || mul(n, self.model.work)? > self.model.limits.max_work
        {
            return Err(Error::Limit("MLA prefill work"));
        }
        finite(input)?;
        let prior = self.position();
        let mut out = zeros(input.len())?;
        for (x, y) in input.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
            match self.step(x) {
                Ok(v) => y.copy_from_slice(&v),
                Err(e) => {
                    self.rows.truncate(prior);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }
}

/// Load the exact HF DeepseekV2 attention projection subset. The caller
/// supplies validated geometry/config (standard, unscaled interleaved RoPE).
/// This intentionally consumes attention tensors only, not MoE or a full HF
/// checkpoint; biases and unknown attention parameters are rejected.
pub fn load_hf_attention(
    file: &aixr_model_loader::safetensors::SafeFile<'_>,
    layer: usize,
    g: Geometry,
    query_rank: Option<usize>,
    limits: Limits,
) -> Result<Attention> {
    let prefix = format!("model.layers.{layer}.self_attn.");
    let mut used = std::collections::BTreeSet::new();
    let mut count = 0usize;
    let mut read = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
        let key = format!("{prefix}{name}.weight");
        let t = file
            .tensors
            .get(&key)
            .ok_or_else(|| Error::Tensor(key.clone()))?;
        if t.shape != shape {
            return Err(Error::Tensor(key));
        }
        let n = shape.iter().try_fold(1usize, |a, &b| mul(a, b))?;
        count = add(count, n)?;
        if count > limits.max_weights {
            return Err(Error::Limit("MLA source weights"));
        }
        let scalar_bytes = match t.dtype {
            aixr_gguf::Type::F32 => 4,
            aixr_gguf::Type::F16 | aixr_gguf::Type::Bf16 => 2,
            _ => return Err(Error::Tensor(key)),
        };
        if t.bytes.len() != mul(n, scalar_bytes)? {
            return Err(Error::Tensor(key));
        }
        let mut data = zeros(n)?;
        match t.dtype {
            aixr_gguf::Type::F32 => {
                for (v, c) in data.iter_mut().zip(t.bytes.as_chunks::<4>().0.iter()) {
                    *v = f32::from_le_bytes(*c);
                }
            }
            aixr_gguf::Type::F16 | aixr_gguf::Type::Bf16 => {
                for (v, c) in data.iter_mut().zip(t.bytes.as_chunks::<2>().0.iter()) {
                    let b = u16::from_le_bytes(*c);
                    *v = if t.dtype == aixr_gguf::Type::F16 {
                        aixr_precision::F16::from_bits(b).to_f32()
                    } else {
                        aixr_precision::Bf16::from_bits(b).to_f32()
                    };
                }
            }
            _ => return Err(Error::Tensor(key)),
        }
        finite(&data)?;
        used.insert(key);
        Ok(data)
    };
    let q = mul(g.heads, add(g.content, g.rotary)?)?;
    let query = match query_rank {
        Some(rank) => Query::LowRank {
            rank,
            down: read("q_a_proj", &[rank, g.width])?,
            norm: read("q_a_layernorm", &[rank])?,
            up: read("q_b_proj", &[q, rank])?,
        },
        None => Query::Direct(read("q_proj", &[q, g.width])?),
    };
    let w = Weights {
        query,
        kv_down: read("kv_a_proj_with_mqa", &[add(g.rank, g.rotary)?, g.width])?,
        kv_norm: read("kv_a_layernorm", &[g.rank])?,
        kv_up: read(
            "kv_b_proj",
            &[mul(g.heads, add(g.content, g.value)?)?, g.rank],
        )?,
        output: read("o_proj", &[g.width, mul(g.heads, g.value)?])?,
    };
    for key in file.tensors.keys().filter(|k| k.starts_with(&prefix)) {
        if !used.contains(key) {
            return Err(Error::Tensor(key.clone()));
        }
    }
    Attention::new(g, w, limits)
}

/// A native dense causal decoder using MLA, RMS pre-norm and SwiGLU.
/// Explicit weights only; no claim of full HF MoE checkpoint support.
pub struct DecoderLayer {
    pub attention: Attention,
    pub input_norm: Vec<f32>,
    pub ff_norm: Vec<f32>,
    pub intermediate: usize,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}
pub struct Decoder {
    width: usize,
    vocab: usize,
    layers: Vec<DecoderLayer>,
    embedding: Vec<f32>,
    final_norm: Vec<f32>,
    output: Vec<f32>,
    limits: Limits,
    eps: f64,
    step_work: usize,
}
impl Decoder {
    #[allow(clippy::too_many_arguments)] // Explicit model weights and resource budget.
    pub fn new(
        width: usize,
        vocab: usize,
        layers: Vec<DecoderLayer>,
        embedding: Vec<f32>,
        final_norm: Vec<f32>,
        output: Vec<f32>,
        eps: f64,
        limits: Limits,
    ) -> Result<Self> {
        if width == 0
            || vocab == 0
            || layers.is_empty()
            || !eps.is_finite()
            || eps <= 0.
            || limits.max_tokens == 0
        {
            return Err(Error::Metadata("MLA decoder geometry"));
        }
        let mut count = 0;
        shape(&embedding, mul(vocab, width)?, &mut count)?;
        shape(&output, mul(vocab, width)?, &mut count)?;
        shape(&final_norm, width, &mut count)?;
        let mut cache = 0;
        let mut work = count;
        for l in &layers {
            if l.attention.g.width != width
                || l.intermediate == 0
                || l.attention.limits.max_tokens < limits.max_tokens
            {
                return Err(Error::Metadata("MLA decoder layer"));
            }
            let row = mul(mul(l.attention.row, limits.max_tokens)?, 4)?;
            cache = add(cache, row)?;
            shape(&l.input_norm, width, &mut count)?;
            shape(&l.ff_norm, width, &mut count)?;
            let n = mul(width, l.intermediate)?;
            shape(&l.gate, n, &mut count)?;
            shape(&l.up, n, &mut count)?;
            shape(&l.down, n, &mut count)?;
            work = add(work, add(l.attention.work, mul(n, 3)?)?)?;
            let a = &l.attention.w;
            count = add(
                count,
                add(
                    add(a.kv_down.len(), a.kv_norm.len())?,
                    add(a.kv_up.len(), a.output.len())?,
                )?,
            )?;
            let q = match &a.query {
                Query::Direct(q) => q.len(),
                Query::LowRank { down, norm, up, .. } => {
                    add(add(down.len(), norm.len())?, up.len())?
                }
            };
            count = add(count, q)?;
        }
        if count > limits.max_weights || cache > limits.max_cache_bytes || work > limits.max_work {
            return Err(Error::Limit("MLA decoder budget"));
        }
        Ok(Self {
            width,
            vocab,
            layers,
            embedding,
            final_norm,
            output,
            limits,
            eps,
            step_work: work,
        })
    }
    pub fn session(&self) -> DecoderSession<'_> {
        DecoderSession {
            model: self,
            layers: self.layers.iter().map(|l| l.attention.session()).collect(),
            position: 0,
        }
    }
}
pub struct DecoderSession<'a> {
    model: &'a Decoder,
    layers: Vec<Session<'a>>,
    position: usize,
}
impl DecoderSession<'_> {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            model: self.model,
            layers: self
                .layers
                .iter()
                .map(Session::fork)
                .collect::<Result<_>>()?,
            position: self.position,
        })
    }
    pub fn rewind(&mut self, pos: usize) -> Result<()> {
        if pos > self.position {
            return Err(Error::Rewind);
        }
        for layer in &mut self.layers {
            layer.rewind(pos)?;
        }
        self.position = pos;
        Ok(())
    }
    pub fn report(&self) -> Result<Vec<CacheReport>> {
        self.layers.iter().map(Session::report).collect()
    }
    pub fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        let m = self.model;
        if token >= m.vocab {
            return Err(Error::InvalidToken(token));
        }
        if self.position >= m.limits.max_tokens {
            return Err(Error::Limit("MLA decoder tokens"));
        }
        let pos = self.position;
        let result = (|| {
            let mut x = m.embedding[token * m.width..(token + 1) * m.width].to_vec();
            for (layer, cache) in m.layers.iter().zip(&mut self.layers) {
                let a = cache.step(&norm(&x, &layer.input_norm, m.eps)?)?;
                for (x, a) in x.iter_mut().zip(a) {
                    *x += a;
                }
                let u = norm(&x, &layer.ff_norm, m.eps)?;
                let mut gated = project(&layer.gate, &u, layer.intermediate)?;
                let up = project(&layer.up, &u, layer.intermediate)?;
                for (g, u) in gated.iter_mut().zip(up) {
                    *g = (*g / (1. + (-*g).exp())) * u;
                }
                let ff = project(&layer.down, &gated, m.width)?;
                for (x, v) in x.iter_mut().zip(ff) {
                    *x += v;
                }
                finite(&x)?;
            }
            project(&m.output, &norm(&x, &m.final_norm, m.eps)?, m.vocab)
        })();
        match result {
            Ok(y) => {
                self.position += 1;
                Ok(y)
            }
            Err(e) => {
                for c in &mut self.layers {
                    c.rewind(pos)?;
                }
                Err(e)
            }
        }
    }
    pub fn prefill(&mut self, tokens: &[usize]) -> Result<Vec<Vec<f32>>> {
        if add(self.position, tokens.len())? > self.model.limits.max_tokens
            || mul(tokens.len(), self.model.step_work)? > self.model.limits.max_work
        {
            return Err(Error::Limit("MLA decoder prefill"));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.model.vocab) {
            return Err(Error::InvalidToken(t));
        }
        let pos = self.position;
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        for &t in tokens {
            match self.step(t) {
                Ok(y) => logits.push(y),
                Err(e) => {
                    self.rewind(pos)?;
                    return Err(e);
                }
            }
        }
        Ok(logits)
    }
}
pub mod moe;
