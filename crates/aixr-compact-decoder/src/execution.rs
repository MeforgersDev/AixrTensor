use crate::{add, finite, mul, zeros, Error, Model, Result};
#[path = "snapshot.rs"]
mod snapshot;
struct Cache {
    keys: Vec<f32>,
    values: Vec<f32>,
}
pub struct Session<'model, 'data> {
    model: &'model Model<'data>,
    cache: Vec<Cache>,
    position: usize,
}
impl<'model, 'data> Session<'model, 'data> {
    pub(crate) fn new(model: &'model Model<'data>) -> Result<Self> {
        let mut cache = Vec::new();
        cache
            .try_reserve_exact(model.config.layers)
            .map_err(|_| Error::Allocation)?;
        for _ in 0..model.config.layers {
            cache.push(Cache {
                keys: Vec::new(),
                values: Vec::new(),
            });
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
                mul(mul(2, self.position)?, self.model.config.kv_width()?)?,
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
        let size = position
            * self
                .model
                .config
                .kv_width()
                .expect("validated configuration");
        for c in &mut self.cache {
            c.keys.truncate(size);
            c.values.truncate(size);
        }
        self.position = position;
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
        let attention_per_position = mul(mul(2, c.width)?, c.layers)?;
        for i in self.position..end {
            terms = add(terms, mul(i + 1, attention_per_position)?)?;
        }
        if terms > self.model.max_dot_terms {
            return Err(Error::Limit("dot terms"));
        }
        let reserve = mul(tokens.len(), c.kv_width()?)?;
        for cache in &mut self.cache {
            cache
                .keys
                .try_reserve_exact(reserve)
                .map_err(|_| Error::Allocation)?;
            cache
                .values
                .try_reserve_exact(reserve)
                .map_err(|_| Error::Allocation)?;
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
        let model = self.model;
        let c = &model.config;
        let mut x = model.embed(token)?;
        for (layer, cache) in model.layers.iter().zip(&mut self.cache) {
            let n = norm(&x, &layer.attention_norm, c.epsilon as f32)?;
            let mut q = model.project(&layer.query, &n)?;
            let mut k = model.project(&layer.key, &n)?;
            let mut v = model.project(&layer.value, &n)?;
            bias(&mut q, layer.query_bias.as_deref())?;
            bias(&mut k, layer.key_bias.as_deref())?;
            bias(&mut v, layer.value_bias.as_deref())?;
            rotate(
                &mut q,
                c.head_dim()?,
                &model.frequencies,
                self.position,
                model.split_half_rope,
            )?;
            rotate(
                &mut k,
                c.head_dim()?,
                &model.frequencies,
                self.position,
                model.split_half_rope,
            )?;
            cache.keys.extend(k);
            cache.values.extend(v);
            let a = attention(c, &q, &cache.keys, &cache.values)?;
            let a = model.project(&layer.output, &a)?;
            for (x, a) in x.iter_mut().zip(a) {
                *x += a;
            }
            finite(&x)?;
            let n = norm(&x, &layer.ffn_norm, c.epsilon as f32)?;
            let mut gate = model.project(&layer.gate, &n)?;
            let up = model.project(&layer.up, &n)?;
            for (g, u) in gate.iter_mut().zip(up) {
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
        self.position += 1;
        Ok(logits)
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
fn norm(x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>> {
    let adjusted = dot(x, x) / x.len() as f32 + eps;
    if !adjusted.is_finite() {
        return Err(Error::Nonfinite);
    }
    let inv = 1. / adjusted.sqrt();
    let mut out = zeros(x.len())?;
    for ((y, &x), &w) in out.iter_mut().zip(x).zip(w) {
        *y = x * inv * w;
    }
    finite(&out)?;
    Ok(out)
}
fn rotate(
    x: &mut [f32],
    head: usize,
    freq: &[f32],
    position: usize,
    split_half: bool,
) -> Result<()> {
    for h in x.chunks_exact_mut(head) {
        if split_half {
            let (first, second) = h.split_at_mut(head / 2);
            for ((a, b), &f) in first.iter_mut().zip(second).zip(freq) {
                let (s, c) = (position as f32 * f).sin_cos();
                let (x, y) = (*a, *b);
                *a = x * c - y * s;
                *b = x * s + y * c;
            }
            continue;
        }
        for (pair, &f) in h.as_chunks_mut::<2>().0.iter_mut().zip(freq) {
            let (s, c) = (position as f32 * f).sin_cos();
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    }
    finite(x)
}
fn attention(
    c: &aixr_decoder::Config,
    q: &[f32],
    keys: &[f32],
    values: &[f32],
) -> Result<Vec<f32>> {
    let hd = c.head_dim()?;
    let kw = c.kv_width()?;
    let count = keys.len() / kw;
    let mut result = zeros(c.width)?;
    let mut scores = zeros(count)?;
    let scale = 1. / (hd as f32).sqrt();
    for h in 0..c.query_heads {
        let kh = h / (c.query_heads / c.kv_heads);
        let query = &q[h * hd..(h + 1) * hd];
        for (s, k) in scores.iter_mut().zip(keys.chunks_exact(kw)) {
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
        for (&s, v) in scores.iter().zip(values.chunks_exact(kw)) {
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
