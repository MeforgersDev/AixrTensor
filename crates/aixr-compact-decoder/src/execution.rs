use crate::pages::{Cache, PAGE_TOKENS};
use crate::{add, finite, mul, zeros, Error, Model, PageReport, Result};
use std::sync::Arc;
#[path = "batch.rs"]
mod batch;
pub use batch::{BatchLimits, BatchOutput, BatchStats, LayerPrefillOptions, LayerPrefillOutput};
#[path = "context_shift.rs"]
mod context_shift;
#[path = "snapshot.rs"]
mod snapshot;
pub use context_shift::ContextShiftReport;
pub struct Session<'model, 'data> {
    pub(crate) model: &'model Model<'data>,
    pub(crate) cache: Vec<Cache>,
    pub(crate) position: usize,
}
impl<'model, 'data> Session<'model, 'data> {
    pub(crate) fn new(model: &'model Model<'data>) -> Result<Self> {
        let mut cache = Vec::new();
        cache
            .try_reserve_exact(model.config.layers)
            .map_err(|_| Error::Allocation)?;
        for _ in 0..model.config.layers {
            cache.push(Cache::empty());
        }
        Ok(Self {
            model,
            cache,
            position: 0,
        })
    }
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn cache_bytes(&self) -> Result<usize> {
        mul(
            mul(
                mul(mul(2, self.position)?, self.model.kv_width()?)?,
                self.cache.len(),
            )?,
            4,
        )
    }
    pub fn reset(&mut self) {
        self.truncate(0);
    }
    pub fn rewind(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(Error::Rewind);
        }
        self.truncate(position);
        Ok(())
    }
    fn truncate(&mut self, position: usize) {
        for c in &mut self.cache {
            c.truncate(position);
        }
        self.position = position;
    }
    /// Fork without replay or copying existing KV pages. Appending to a
    /// shared partial page clones only that tail; complete pages remain shared.
    pub fn fork(&self) -> Result<Self> {
        let mut cache = Vec::new();
        cache
            .try_reserve_exact(self.cache.len())
            .map_err(|_| Error::Allocation)?;
        for c in &self.cache {
            cache.push(c.fork()?);
        }
        Ok(Self {
            model: self.model,
            cache,
            position: self.position,
        })
    }
    pub fn page_report(&self) -> Result<PageReport> {
        let mut report = PageReport {
            page_tokens: PAGE_TOKENS,
            page_count: 0,
            shared_pages: 0,
            backing_bytes: 0,
            logical_payload_bytes: self.cache_bytes()?,
        };
        for page in self.cache.iter().flat_map(|c| c.pages()) {
            report.page_count = add(report.page_count, 1)?;
            report.shared_pages = add(
                report.shared_pages,
                usize::from(Arc::strong_count(page) > 1),
            )?;
            report.backing_bytes = add(report.backing_bytes, page.bytes()?)?;
        }
        Ok(report)
    }
    pub fn decode(&mut self, token: usize) -> Result<Vec<f32>> {
        Ok(self.append(&[token])?.pop().expect("one token"))
    }
    /// Preflight all work and token IDs; roll back all logical cache lengths on error.
    pub fn append(&mut self, tokens: &[usize]) -> Result<Vec<Vec<f32>>> {
        let c = &self.model.config;
        let end = add(self.position, tokens.len())?;
        if end > c.max_sequence || mul(tokens.len(), c.vocab)? > c.max_elements {
            return Err(Error::Limit("sequence/output"));
        }
        for &t in tokens {
            if t >= c.vocab {
                return Err(Error::InvalidToken(t));
            }
        }
        let mut terms = mul(tokens.len(), self.model.projection_terms)?;
        let attention_per_position = mul(mul(2, self.model.query_width()?)?, c.layers)?;
        for i in self.position..end {
            terms = add(terms, mul(i + 1, attention_per_position)?)?;
        }
        if terms > self.model.max_dot_terms {
            return Err(Error::Limit("dot terms"));
        }
        for cache in &mut self.cache {
            cache.reserve_tokens(end)?;
        }
        let start = self.position;
        let mut out = Vec::new();
        out.try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        for &t in tokens {
            match self.step(t) {
                Ok(row) => out.push(row),
                Err(e) => {
                    self.truncate(start);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }
    fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        let x = self.model.embed(token)?;
        self.step_input(x, [self.position; 3])
            .map(|(logits, _)| logits)
    }
    pub(crate) fn step_input(
        &mut self,
        x: Vec<f32>,
        axes: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let result = run_input(self.model, &mut self.cache, x, axes, None)?;
        self.position += 1;
        Ok(result)
    }
}
/// Common projection path for token embeddings, media embeddings and
/// architecture-owned shared KV. Cache slots are never aliased mutably.
pub(crate) fn run_input(
    model: &Model<'_>,
    caches: &mut [Cache],
    mut x: Vec<f32>,
    axes: [usize; 3],
    mapping: Option<&[usize]>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let c = &model.config;
    if mapping
        .is_some_and(|m| m.len() != model.layers.len() || m.iter().any(|s| *s >= caches.len()))
        || mapping.is_none() && caches.len() != model.layers.len()
    {
        return Err(Error::Metadata("decoder KV cache map"));
    }
    if x.len() != c.width {
        return Err(Error::Metadata("decoder embedding size"));
    }
    finite(&x)?;
    if model.gemma {
        for value in &mut x {
            *value *= (c.width as f32).sqrt();
        }
        finite(&x)?;
    }
    for (index, layer) in model.layers.iter().enumerate() {
        let slot = mapping.map_or(index, |m| m[index]);
        let owns = mapping.is_none_or(|m| m[..index].iter().all(|&s| s != slot));
        let cache = &mut caches[slot];
        let n = norm(&x, &layer.attention_norm, c.epsilon as f32)?;
        let mut q = model.project(&layer.query, &n)?;
        bias(&mut q, layer.query_bias.as_deref())?;
        head_norm(
            &mut q,
            layer.query_norm.as_deref(),
            model.head_dim,
            c.epsilon as f32,
        )?;
        rotate_axes(
            &mut q,
            model.head_dim,
            &model.frequencies,
            axes,
            model.split_half_rope,
        )?;
        if owns {
            let mut k = model.project(&layer.key, &n)?;
            let mut v = model.project(&layer.value, &n)?;
            bias(&mut k, layer.key_bias.as_deref())?;
            bias(&mut v, layer.value_bias.as_deref())?;
            head_norm(
                &mut k,
                layer.key_norm.as_deref(),
                model.head_dim,
                c.epsilon as f32,
            )?;
            rotate_axes(
                &mut k,
                model.head_dim,
                &model.frequencies,
                axes,
                model.split_half_rope,
            )?;
            cache.append(&k, &v, model.kv_width()?, c.max_sequence)?;
        }
        if model.gemma {
            for value in &mut q {
                *value *= 1. / (model.head_dim as f32).sqrt();
            }
        }
        let a = attention(c, model.head_dim, model.gemma, &q, cache)?;
        let a = model.project(&layer.output, &a)?;
        for (x, a) in x.iter_mut().zip(a) {
            *x += a;
        }
        finite(&x)?;
        let n = norm(&x, &layer.ffn_norm, c.epsilon as f32)?;
        let mut gate = model.project(&layer.gate, &n)?;
        let up = model.project(&layer.up, &n)?;
        for (g, u) in gate.iter_mut().zip(up) {
            if model.gemma {
                *g = gemma_gelu(*g, model.gemma_fp16_gelu) * u;
                continue;
            }
            let s = if *g >= 0. {
                1. / (1. + (-*g).exp())
            } else {
                let e = g.exp();
                e / (1. + e)
            };
            *g = *g * s * u;
        }
        let down = model.project(&layer.down, &gate)?;
        for (x, d) in x.iter_mut().zip(down) {
            *x += d;
        }
        finite(&x)?;
    }
    let n = norm(&x, &model.final_norm, c.epsilon as f32)?;
    let mut logits = model.project(&model.output, &n)?;
    bias(&mut logits, model.output_bias.as_deref())?;
    Ok((logits, n))
}
fn gemma_gelu(input: f32, binary16: bool) -> f32 {
    // GEMMA standard GEGLU with tanh approximation. The optional CPU
    // compatibility policy reproduces the *precision* of GGML's lookup
    // without copying or allocating its table.
    let native = |x: f32| {
        let a = 0.7978846 * x * (1. + 0.044715 * x * x);
        x * 0.5 * (1. + a.tanh())
    };
    if binary16 {
        if input <= -10. {
            return 0.;
        }
        if input >= 10. {
            return input;
        }
        let input = aixr_precision::F16::from_f32(input).to_f32();
        aixr_precision::F16::from_f32(native(input)).to_f32()
    } else {
        native(input)
    }
}
fn bias(values: &mut [f32], bias: Option<&[f32]>) -> Result<()> {
    if let Some(bias) = bias {
        if values.len() != bias.len() {
            return Err(Error::Metadata("bias shape"));
        }
        for (x, b) in values.iter_mut().zip(bias) {
            *x += b;
        }
        finite(values)?;
    }
    Ok(())
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0., |s, (&x, &y)| s + x * y)
}
/// Arithmetic order for native F32 RMS normalization. The wide policy
/// retains F32-rounded products, sums them in F64, and rounds the mean
/// back to F32 before epsilon, square root, and affine scaling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RmsReduction {
    #[default]
    SequentialF32,
    RoundedSquaresF64,
}

fn rms_inverse(x: &[f32], eps: f32, reduction: RmsReduction) -> Result<f32> {
    if x.is_empty() || !eps.is_finite() || eps < 0.0 {
        return Err(Error::Metadata("RMS normalization geometry/epsilon"));
    }
    let mean = match reduction {
        RmsReduction::SequentialF32 => dot(x, x) / x.len() as f32,
        RmsReduction::RoundedSquaresF64 => {
            (x.iter().map(|&v| f64::from(v * v)).sum::<f64>() / x.len() as f64) as f32
        }
    };
    let adjusted = mean + eps;
    if !adjusted.is_finite() || adjusted <= 0.0 {
        return Err(Error::Nonfinite);
    }
    let inv = 1.0 / adjusted.sqrt();
    if !inv.is_finite() {
        return Err(Error::Nonfinite);
    }
    Ok(inv)
}

/// Native affine RMS normalization with explicit reduction arithmetic.
/// Both modes use F32 input, scale, weight and output storage.
pub fn rms_normalize(x: &[f32], w: &[f32], eps: f32, reduction: RmsReduction) -> Result<Vec<f32>> {
    if x.len() != w.len() {
        return Err(Error::Metadata("RMS normalization weight shape"));
    }
    let inv = rms_inverse(x, eps, reduction)?;
    let mut out = zeros(x.len())?;
    for ((y, &x), &w) in out.iter_mut().zip(x).zip(w) {
        *y = x * inv * w;
    }
    finite(&out)?;
    Ok(out)
}

fn norm(x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>> {
    rms_normalize(x, w, eps, RmsReduction::SequentialF32)
}

fn head_norm(x: &mut [f32], weight: Option<&[f32]>, hd: usize, eps: f32) -> Result<()> {
    head_norm_with_reduction(x, weight, hd, eps, RmsReduction::SequentialF32)
}

fn head_norm_with_reduction(
    x: &mut [f32],
    weight: Option<&[f32]>,
    hd: usize,
    eps: f32,
    reduction: RmsReduction,
) -> Result<()> {
    if let Some(w) = weight {
        if hd == 0 || w.len() != hd || !x.len().is_multiple_of(hd) {
            return Err(Error::Metadata("head norm shape"));
        }
        for chunk in x.chunks_exact_mut(hd) {
            let inv = rms_inverse(chunk, eps, reduction)?;
            for (value, &scale) in chunk.iter_mut().zip(w) {
                *value = *value * inv * scale;
            }
        }
    }
    finite(x)
}
fn rotate(
    x: &mut [f32],
    head: usize,
    freq: &[f32],
    position: usize,
    split_half: bool,
) -> Result<()> {
    rotate_axes(x, head, freq, [position; 3], split_half)
}
fn rotate_axes(
    x: &mut [f32],
    head: usize,
    freq: &[f32],
    axes: [usize; 3],
    split_half: bool,
) -> Result<()> {
    for h in x.chunks_exact_mut(head) {
        if split_half {
            let (first, second) = h.split_at_mut(head / 2);
            for (i, ((a, b), &f)) in first.iter_mut().zip(second).zip(freq).enumerate() {
                let (s, c) = (axes[i % 3] as f32 * f).sin_cos();
                let (x, y) = (*a, *b);
                *a = x * c - y * s;
                *b = x * s + y * c;
            }
            continue;
        }
        for (i, (pair, &f)) in h.as_chunks_mut::<2>().0.iter_mut().zip(freq).enumerate() {
            let (s, c) = (axes[i % 3] as f32 * f).sin_cos();
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    }
    finite(x)
}
/// Numerical evaluation order for the native rotary position transform.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RotaryArithmetic {
    #[default]
    PrecomputedFrequencies,
    RecurrentF32Fma,
}

/// Rotate each head using a binary32 angle recurrence and one fused
/// multiply-add per output. This preserves the reference arithmetic for
/// equal-axis ordinary RoPE; separate axes use the same recurrence per axis.
pub fn rotary_recurrent_f32(
    x: &mut [f32],
    head: usize,
    base: f64,
    axes: [usize; 3],
    split_half: bool,
) -> Result<()> {
    let base = base as f32;
    if head == 0
        || !head.is_multiple_of(2)
        || !x.len().is_multiple_of(head)
        || !base.is_finite()
        || base <= 0.0
    {
        return Err(Error::Metadata("recurrent rotary geometry/base"));
    }
    finite(x)?;
    let step = base.powf(-2.0 / head as f32);
    if !step.is_finite() || step <= 0.0 {
        return Err(Error::Nonfinite);
    }
    for h in x.chunks_exact_mut(head) {
        let mut theta = axes.map(|p| p as f32);
        for i in 0..head / 2 {
            let (s, c) = theta[i % 3].sin_cos();
            let (p, q) = if split_half {
                (i, i + head / 2)
            } else {
                (2 * i, 2 * i + 1)
            };
            let (a, b) = (h[p], h[q]);
            h[p] = a.mul_add(c, -b * s);
            h[q] = a.mul_add(s, b * c);
            for angle in &mut theta {
                *angle *= step;
            }
        }
    }
    finite(x)
}

fn attention(
    c: &aixr_decoder::Config,
    hd: usize,
    pre_scaled_query: bool,
    q: &[f32],
    cache: &Cache,
) -> Result<Vec<f32>> {
    let kw = mul(hd, c.kv_heads)?;
    let count = cache.visible();
    let mut result = zeros(mul(hd, c.query_heads)?)?;
    let mut scores = zeros(count)?;
    let scale = if pre_scaled_query {
        1.
    } else {
        1. / (hd as f32).sqrt()
    };
    for h in 0..c.query_heads {
        let kh = h / (c.query_heads / c.kv_heads);
        let query = &q[h * hd..(h + 1) * hd];
        for (s, k) in scores.iter_mut().zip(cache.keys(kw)) {
            *s = dot(query, &k[kh * hd..(kh + 1) * hd]) * scale;
        }
        finite(&scores)?;
        let max = scores
            .iter()
            .copied()
            .reduce(f32::max)
            .ok_or(Error::Nonfinite)?;
        let mut sum = 0.;
        for s in &mut scores {
            *s = (*s - max).exp();
            sum += *s;
        }
        if !sum.is_finite() || sum <= 0. {
            return Err(Error::Nonfinite);
        }
        for (&s, v) in scores.iter().zip(cache.values(kw)) {
            let p = s / sum;
            for (out, &v) in result[h * hd..(h + 1) * hd]
                .iter_mut()
                .zip(&v[kh * hd..(kh + 1) * hd])
            {
                *out += p * v;
            }
        }
    }
    finite(&result)?;
    Ok(result)
}
