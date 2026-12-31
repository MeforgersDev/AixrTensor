use crate::{add, mul, zeros, Error, Real, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub vocab: usize,
    pub width: usize,
    pub layers: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub hidden: usize,
    pub max_sequence: usize,
    pub rope_base: f64,
    pub epsilon: f64,
    /// Upper bound on scalar elements in weights and the full cache independently.
    pub max_elements: usize,
}
impl Config {
    pub fn head_dim(&self) -> Result<usize> {
        if self.query_heads == 0 || !self.width.is_multiple_of(self.query_heads) {
            return Err(Error::Invalid("query heads"));
        }
        Ok(self.width / self.query_heads)
    }
    pub fn kv_width(&self) -> Result<usize> {
        mul(self.head_dim()?, self.kv_heads)
    }
    pub fn validate(&self) -> Result<()> {
        if [
            self.vocab,
            self.width,
            self.layers,
            self.query_heads,
            self.kv_heads,
            self.hidden,
            self.max_sequence,
        ]
        .contains(&0)
        {
            return Err(Error::Invalid("zero extent"));
        }
        if !self.query_heads.is_multiple_of(self.kv_heads) || !self.head_dim()?.is_multiple_of(2) {
            return Err(Error::Invalid("head grouping or rotary dimension"));
        }
        if !self.rope_base.is_finite()
            || self.rope_base <= 1.
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(Error::Invalid("rope base or epsilon"));
        }
        let k = self.kv_width()?;
        let d = self.width;
        let per = add(
            add(mul(2, d)?, mul(mul(2, d)?, d)?)?,
            add(mul(mul(2, k)?, d)?, mul(mul(3, self.hidden)?, d)?)?,
        )?;
        let weights = add(
            add(mul(mul(2, self.vocab)?, d)?, d)?,
            mul(per, self.layers)?,
        )?;
        let cache = mul(mul(mul(2, k)?, self.max_sequence)?, self.layers)?;
        if weights > self.max_elements || cache > self.max_elements {
            return Err(Error::Limit);
        }
        Ok(())
    }
}
/// Linear matrices are row-major [output,input]. All parameters are bias-free.
#[derive(Debug, Clone)]
pub struct LayerWeights<T: Real> {
    pub attention_norm: Vec<T>,
    pub query: Vec<T>,
    pub key: Vec<T>,
    pub value: Vec<T>,
    pub attention_out: Vec<T>,
    pub ffn_norm: Vec<T>,
    pub gate: Vec<T>,
    pub up: Vec<T>,
    pub down: Vec<T>,
}
#[derive(Debug, Clone)]
pub struct Weights<T: Real> {
    pub embedding: Vec<T>,
    pub layers: Vec<LayerWeights<T>>,
    pub final_norm: Vec<T>,
    pub output: Vec<T>,
}
#[derive(Debug)]
pub struct Model<T: Real> {
    pub(crate) config: Config,
    pub(crate) weights: Weights<T>,
    pub(crate) frequencies: Vec<T>,
}
fn check<T: Real>(x: &[T], n: usize, label: &'static str) -> Result<()> {
    if x.len() != n {
        return Err(Error::Shape(label));
    }
    if !x.iter().all(|v| v.finite()) {
        return Err(Error::Nonfinite);
    }
    Ok(())
}
impl<T: Real> Model<T> {
    pub fn new(config: Config, weights: Weights<T>) -> Result<Self> {
        config.validate()?;
        if !T::from_f64(config.epsilon).finite() || T::from_f64(config.epsilon) <= T::zero() {
            return Err(Error::Invalid("epsilon in dtype"));
        }
        let d = config.width;
        let k = config.kv_width()?;
        let h = config.hidden;
        check(&weights.embedding, mul(config.vocab, d)?, "embedding")?;
        check(&weights.output, mul(config.vocab, d)?, "output")?;
        check(&weights.final_norm, d, "final norm")?;
        if weights.layers.len() != config.layers {
            return Err(Error::Shape("layer count"));
        }
        for l in &weights.layers {
            check(&l.attention_norm, d, "attention norm")?;
            check(&l.ffn_norm, d, "ffn norm")?;
            check(&l.query, mul(d, d)?, "query")?;
            check(&l.key, mul(k, d)?, "key")?;
            check(&l.value, mul(k, d)?, "value")?;
            check(&l.attention_out, mul(d, d)?, "attention output")?;
            check(&l.gate, mul(h, d)?, "gate")?;
            check(&l.up, mul(h, d)?, "up")?;
            check(&l.down, mul(d, h)?, "down")?;
        }
        let hd = config.head_dim()?;
        let mut frequencies = zeros(hd / 2)?;
        for (i, f) in frequencies.iter_mut().enumerate() {
            *f = T::from_f64(config.rope_base.powf(-2. * i as f64 / hd as f64));
        }
        Ok(Self {
            config,
            weights,
            frequencies,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn weights(&self) -> &Weights<T> {
        &self.weights
    }
    pub fn session(&self) -> Result<crate::Session<'_, T>> {
        crate::Session::new(self)
    }
    /// Full causal evaluation, independently layer-major without a KV cache.
    pub fn prefill(&self, tokens: &[usize]) -> Result<Vec<Vec<T>>> {
        let c = &self.config;
        if tokens.len() > c.max_sequence {
            return Err(Error::Limit);
        }
        if tokens.iter().any(|&t| t >= c.vocab) {
            return Err(Error::Token(
                *tokens.iter().find(|&&t| t >= c.vocab).unwrap(),
            ));
        }
        if mul(tokens.len(), c.width.max(c.vocab))? > c.max_elements {
            return Err(Error::Limit);
        }
        let mut rows = tokens
            .iter()
            .map(|&t| self.embed(t))
            .collect::<Result<Vec<_>>>()?;
        let kw = c.kv_width()?;
        for l in &self.weights.layers {
            let mut q = Vec::new();
            q.try_reserve_exact(rows.len())
                .map_err(|_| Error::Allocation)?;
            let n = mul(kw, rows.len())?;
            let mut keys = zeros(n)?;
            let mut vals = zeros(n)?;
            for (pos, x) in rows.iter().enumerate() {
                let (query, key, value) = self.qkv(x, l, pos)?;
                q.push(query);
                keys[pos * kw..(pos + 1) * kw].copy_from_slice(&key);
                vals[pos * kw..(pos + 1) * kw].copy_from_slice(&value);
            }
            for (pos, x) in rows.iter_mut().enumerate() {
                let end = (pos + 1) * kw;
                let att = self.attend(&q[pos], &keys[..end], &vals[..end])?;
                *x = self.finish_layer(x, l, &att)?;
            }
        }
        rows.iter().map(|x| self.logits(x)).collect()
    }
    pub(crate) fn embed(&self, token: usize) -> Result<Vec<T>> {
        if token >= self.config.vocab {
            return Err(Error::Token(token));
        }
        let d = self.config.width;
        let mut row = zeros(d)?;
        row.copy_from_slice(&self.weights.embedding[token * d..(token + 1) * d]);
        Ok(row)
    }
    pub(crate) fn qkv(
        &self,
        x: &[T],
        l: &LayerWeights<T>,
        pos: usize,
    ) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
        let x = norm(x, &l.attention_norm, self.config.epsilon)?;
        let mut q = linear(&x, &l.query)?;
        let mut k = linear(&x, &l.key)?;
        let v = linear(&x, &l.value)?;
        self.rotate(&mut q, pos)?;
        self.rotate(&mut k, pos)?;
        Ok((q, k, v))
    }
    fn rotate(&self, x: &mut [T], pos: usize) -> Result<()> {
        let hd = self.config.head_dim()?;
        // Interleaved pair layout: (0,1), (2,3), etc., unscaled RoPE.
        for head in x.chunks_exact_mut(hd) {
            for (pair, &freq) in head
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&self.frequencies)
            {
                let (s, c) = (T::from_f64(pos as f64) * freq).sin_cos();
                let a = pair[0];
                let b = pair[1];
                pair[0] = a * c - b * s;
                pair[1] = a * s + b * c;
            }
        }
        finite(x)
    }
    pub(crate) fn attend(&self, q: &[T], keys: &[T], values: &[T]) -> Result<Vec<T>> {
        let c = &self.config;
        let hd = c.head_dim()?;
        let kw = c.kv_width()?;
        let count = keys.len() / kw;
        let mut out = zeros(c.width)?;
        let mut scores = zeros(count)?;
        let scale = T::one() / T::from_f64(hd as f64).sqrt();
        for h in 0..c.query_heads {
            let kh = h / (c.query_heads / c.kv_heads);
            let qh = &q[h * hd..(h + 1) * hd];
            for (s, k) in scores.iter_mut().zip(keys.chunks_exact(kw)) {
                *s = dot(qh, &k[kh * hd..(kh + 1) * hd]) * scale;
            }
            finite(&scores)?;
            let max = scores
                .iter()
                .copied()
                .reduce(|a, b| if a > b { a } else { b })
                .ok_or(Error::Invalid("empty attention"))?;
            let mut sum = T::zero();
            for s in &mut scores {
                *s = (*s - max).exp();
                sum = sum + *s;
            }
            if !sum.finite() || sum <= T::zero() {
                return Err(Error::Nonfinite);
            }
            for (s, v) in scores.iter().zip(values.chunks_exact(kw)) {
                let p = *s / sum;
                for (dest, &value) in out[h * hd..(h + 1) * hd]
                    .iter_mut()
                    .zip(&v[kh * hd..(kh + 1) * hd])
                {
                    *dest = *dest + p * value;
                }
            }
        }
        finite(&out)?;
        Ok(out)
    }
    pub(crate) fn finish_layer(&self, x: &[T], l: &LayerWeights<T>, att: &[T]) -> Result<Vec<T>> {
        let mut residual = linear(att, &l.attention_out)?;
        for (a, &b) in residual.iter_mut().zip(x) {
            *a = *a + b;
        }
        let normalized = norm(&residual, &l.ffn_norm, self.config.epsilon)?;
        let mut gate = linear(&normalized, &l.gate)?;
        let up = linear(&normalized, &l.up)?;
        for (g, u) in gate.iter_mut().zip(up) {
            // Stable sigmoid for either sign, then SwiGLU.
            let s = if *g >= T::zero() {
                T::one() / (T::one() + (-*g).exp())
            } else {
                let e = g.exp();
                e / (T::one() + e)
            };
            *g = *g * s * u;
        }
        let down = linear(&gate, &l.down)?;
        for (a, b) in residual.iter_mut().zip(down) {
            *a = *a + b;
        }
        finite(&residual)?;
        Ok(residual)
    }
    pub(crate) fn logits(&self, x: &[T]) -> Result<Vec<T>> {
        linear(
            &norm(x, &self.weights.final_norm, self.config.epsilon)?,
            &self.weights.output,
        )
    }
}
fn finite<T: Real>(x: &[T]) -> Result<()> {
    if x.iter().all(|a| a.finite()) {
        Ok(())
    } else {
        Err(Error::Nonfinite)
    }
}
fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |s, (&x, &y)| s + x * y)
}
fn linear<T: Real>(x: &[T], w: &[T]) -> Result<Vec<T>> {
    let mut out = zeros(w.len() / x.len())?;
    for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
        *y = dot(x, row);
    }
    finite(&out)?;
    Ok(out)
}
fn norm<T: Real>(x: &[T], scale: &[T], eps: f64) -> Result<Vec<T>> {
    let mean = dot(x, x) / T::from_f64(x.len() as f64);
    if !mean.finite() {
        return Err(Error::Nonfinite);
    }
    let adjusted = mean + T::from_f64(eps);
    if !adjusted.finite() {
        return Err(Error::Nonfinite);
    }
    let inv = T::one() / adjusted.sqrt();
    let mut out = zeros(x.len())?;
    for ((y, &x), &w) in out.iter_mut().zip(x).zip(scale) {
        *y = x * inv * w;
    }
    finite(&out)?;
    Ok(out)
}
