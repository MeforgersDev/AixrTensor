//! Native T5 encoder-decoder inference: T5 relative position bias, pre-RMS
//! normalization, unscaled attention, tied embeddings and owned cross KV.
use crate::{add, finite, mul, zeros, Error, Result};
use aixr_gguf_matmul::{Config as MatrixConfig, Matrix};
use aixr_model_loader::safetensors::{parse_file, SafeFile};
use std::{collections::BTreeSet, sync::Arc};

#[derive(Clone, Copy, Debug)]
pub struct T5Config {
    pub vocab: usize,
    pub width: usize,
    pub heads: usize,
    pub head_width: usize,
    pub intermediate: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub buckets: usize,
    pub max_distance: usize,
    pub epsilon: f64,
}
#[derive(Clone, Debug)]
pub struct T5Limits {
    pub loader: aixr_model_loader::Limits,
    pub matrix: MatrixConfig,
    pub max_source: usize,
    pub max_target: usize,
    pub max_cache_elements: usize,
    pub max_step_macs: usize,
    pub max_encode_macs: usize,
}
impl Default for T5Limits {
    fn default() -> Self {
        Self {
            loader: Default::default(),
            matrix: Default::default(),
            max_source: 512,
            max_target: 512,
            max_cache_elements: 32 * 1024 * 1024,
            max_step_macs: 2_000_000_000,
            max_encode_macs: 8_000_000_000usize,
        }
    }
}
/// Relative position is key minus query. Decoder uses only past buckets;
/// encoder splits positive and negative positions into distinct bucket halves.
pub fn relative_bucket(
    query: usize,
    key: usize,
    bidirectional: bool,
    buckets: usize,
    max_distance: usize,
) -> Result<usize> {
    if buckets < 4 || buckets % 4 != 0 || max_distance <= buckets / 2 {
        return Err(Error::Metadata("T5 relative buckets"));
    }
    let count = if bidirectional { buckets / 2 } else { buckets };
    let (offset, distance) = if key > query {
        if bidirectional {
            (count, key - query)
        } else {
            (0, 0)
        }
    } else {
        (0, query - key)
    };
    let exact = count / 2;
    if distance < exact {
        return Ok(offset + distance);
    }
    if distance >= max_distance {
        return Ok(offset + count - 1);
    }
    let log_ratio =
        (distance as f64 / exact as f64).ln() / (max_distance as f64 / exact as f64).ln();
    Ok(offset + (exact + (log_ratio * (count - exact) as f64) as usize).min(count - 1))
}
struct Loader<'a> {
    file: SafeFile<'a>,
    used: BTreeSet<String>,
    config: MatrixConfig,
    total: usize,
    cap: usize,
}
impl<'a> Loader<'a> {
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix<'a>> {
        let t = self
            .file
            .tensors
            .get(name)
            .ok_or_else(|| Error::Tensor(name.to_owned()))?;
        if t.shape != [rows, cols] {
            return Err(Error::Tensor(format!("T5 shape {name}: {:?}", t.shape)));
        }
        self.total = add(self.total, mul(rows, cols)?)?;
        if self.total > self.cap {
            return Err(Error::Limit("T5 model weight elements"));
        }
        self.used.insert(name.to_owned());
        Ok(Matrix::new(
            t.dtype,
            rows,
            cols,
            t.bytes,
            self.config.limits,
        )?)
    }
    fn vector(&mut self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self
            .file
            .tensors
            .get(name)
            .ok_or_else(|| Error::Tensor(name.to_owned()))?;
        if t.shape != [n] {
            return Err(Error::Tensor(format!("T5 vector shape {name}")));
        }
        self.total = add(self.total, n)?;
        if self.total > self.cap {
            return Err(Error::Limit("T5 model weight elements"));
        }
        self.used.insert(name.to_owned());
        Ok(Matrix::new(t.dtype, 1, n, t.bytes, self.config.limits)?.row(0)?)
    }
    fn verify_alias(&mut self, name: &str, shared: &Matrix<'a>) -> Result<()> {
        if let Some(t) = self.file.tensors.get(name) {
            if t.shape != shared.shape() || t.dtype != shared.dtype() || t.bytes != shared.bytes() {
                return Err(Error::Tensor(format!("T5 tied alias differs {name}")));
            }
            self.used.insert(name.to_owned());
        }
        Ok(())
    }
}
struct Attention<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    norm: Vec<f32>,
}
struct FeedForward<'a> {
    wi: Matrix<'a>,
    wo: Matrix<'a>,
    norm: Vec<f32>,
}
struct Layer<'a> {
    self_attn: Attention<'a>,
    cross: Option<Attention<'a>>,
    ff: FeedForward<'a>,
}
fn attention<'a>(l: &mut Loader<'a>, p: &str, name: &str, c: T5Config) -> Result<Attention<'a>> {
    let a = format!("{p}.{name}");
    let h = mul(c.heads, c.head_width)?;
    Ok(Attention {
        q: l.matrix(&format!("{a}.q.weight"), h, c.width)?,
        k: l.matrix(&format!("{a}.k.weight"), h, c.width)?,
        v: l.matrix(&format!("{a}.v.weight"), h, c.width)?,
        o: l.matrix(&format!("{a}.o.weight"), c.width, h)?,
        norm: l.vector(&format!("{p}.layer_norm.weight"), c.width)?,
    })
}
fn layer<'a>(l: &mut Loader<'a>, p: &str, decoder: bool, c: T5Config) -> Result<Layer<'a>> {
    let self_attn = attention(l, &format!("{p}.layer.0"), "SelfAttention", c)?;
    let cross = if decoder {
        Some(attention(l, &format!("{p}.layer.1"), "EncDecAttention", c)?)
    } else {
        None
    };
    let f = format!("{p}.layer.{}", if decoder { 2 } else { 1 });
    let ff = FeedForward {
        wi: l.matrix(
            &format!("{f}.DenseReluDense.wi.weight"),
            c.intermediate,
            c.width,
        )?,
        wo: l.matrix(
            &format!("{f}.DenseReluDense.wo.weight"),
            c.width,
            c.intermediate,
        )?,
        norm: l.vector(&format!("{f}.layer_norm.weight"), c.width)?,
    };
    Ok(Layer {
        self_attn,
        cross,
        ff,
    })
}
pub struct T5Model<'a> {
    c: T5Config,
    l: T5Limits,
    shared: Matrix<'a>,
    encoder: Vec<Layer<'a>>,
    decoder: Vec<Layer<'a>>,
    encoder_norm: Vec<f32>,
    decoder_norm: Vec<f32>,
    encoder_bias: Vec<Vec<f32>>,
    decoder_bias: Vec<Vec<f32>>,
}
fn norm(x: &[f32], weights: &[f32], eps: f64) -> Result<Vec<f32>> {
    let mean = x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = (mean + eps).sqrt().recip();
    let y = x
        .iter()
        .zip(weights)
        .map(|(&x, &w)| (f64::from(x) * inv * f64::from(w)) as f32)
        .collect::<Vec<_>>();
    finite(&y)?;
    Ok(y)
}
fn residual(x: &mut [f32], y: &[f32]) -> Result<()> {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
    finite(x)
}
#[derive(Clone)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}
impl Kv {
    fn size(&self) -> usize {
        self.k.len() + self.v.len()
    }
    fn push(&mut self, k: &[f32], v: &[f32]) -> Result<()> {
        self.k
            .try_reserve_exact(k.len())
            .map_err(|_| Error::Allocation)?;
        self.v
            .try_reserve_exact(v.len())
            .map_err(|_| Error::Allocation)?;
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        Ok(())
    }
}
/// Immutable source data, bound to the lifetime and identity of the model.
struct Source {
    hidden: Vec<f32>,
    mask: Vec<bool>,
    cross: Vec<Kv>,
}
pub struct T5Session<'m, 'a> {
    model: &'m T5Model<'a>,
    source: Arc<Source>,
    cache: Arc<Vec<Kv>>,
    position: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheReport {
    pub source_tokens: usize,
    pub target_tokens: usize,
    pub source_hidden_bytes: usize,
    pub cross_kv_bytes: usize,
    pub self_kv_bytes: usize,
    pub source_shared: bool,
    pub self_shared: bool,
}
impl<'a> T5Model<'a> {
    /// Standard Hugging Face T5 v1 ReLU, shared embedding/tied LM head.
    /// Rejects unknown tensors (including gated variants) rather than guessing.
    pub fn load(bytes: &'a [u8], c: T5Config, l: T5Limits) -> Result<Self> {
        if [
            c.vocab,
            c.width,
            c.heads,
            c.head_width,
            c.intermediate,
            c.encoder_layers,
            c.decoder_layers,
            l.max_source,
            l.max_target,
        ]
        .contains(&0)
            || c.encoder_layers > l.loader.max_layers
            || c.decoder_layers > l.loader.max_layers
            || l.max_source > l.loader.max_sequence
            || l.max_target > l.loader.max_sequence
            || c.epsilon <= 0.
            || !c.epsilon.is_finite()
        {
            return Err(Error::Metadata("T5 config"));
        }
        relative_bucket(0, 0, true, c.buckets, c.max_distance)?;
        let h = mul(c.heads, c.head_width)?;
        let cache = mul(
            mul(mul(2, h)?, c.decoder_layers)?,
            add(l.max_source, l.max_target)?,
        )?;
        if cache > l.max_cache_elements || cache > l.loader.max_cache_elements {
            return Err(Error::Limit("T5 maximum cache"));
        }
        let file = parse_file(bytes, &l.loader)?;
        let mut load = Loader {
            file,
            used: BTreeSet::new(),
            config: l.matrix,
            total: 0,
            cap: l.loader.max_weight_elements,
        };
        let shared = load.matrix("shared.weight", c.vocab, c.width)?;
        for alias in [
            "encoder.embed_tokens.weight",
            "decoder.embed_tokens.weight",
            "lm_head.weight",
        ] {
            load.verify_alias(alias, &shared)?;
        }
        let mut encoder = Vec::new();
        let mut decoder = Vec::new();
        for i in 0..c.encoder_layers {
            encoder.push(layer(&mut load, &format!("encoder.block.{i}"), false, c)?);
        }
        for i in 0..c.decoder_layers {
            decoder.push(layer(&mut load, &format!("decoder.block.{i}"), true, c)?);
        }
        let encoder_norm = load.vector("encoder.final_layer_norm.weight", c.width)?;
        let decoder_norm = load.vector("decoder.final_layer_norm.weight", c.width)?;
        let read_bias = |l: &mut Loader<'a>, s: &str| -> Result<Vec<Vec<f32>>> {
            let m = l.matrix(
                &format!("{s}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
                c.buckets,
                c.heads,
            )?;
            (0..c.buckets).map(|i| Ok(m.row(i)?)).collect()
        };
        // Legacy t5-small checkpoint includes an unused cross bias; current T5 cross attention has no relative position bias. Validate this explicitly known auxiliary tensor.
        let legacy = "decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight";
        if load.file.tensors.contains_key(legacy) {
            let _ = load.matrix(legacy, c.buckets, c.heads)?;
        }
        let encoder_bias = read_bias(&mut load, "encoder")?;
        let decoder_bias = read_bias(&mut load, "decoder")?;
        if load.file.tensors.len() != load.used.len() {
            return Err(Error::Metadata("T5 unexpected tensors"));
        }
        Ok(Self {
            c,
            l,
            shared,
            encoder,
            decoder,
            encoder_norm,
            decoder_norm,
            encoder_bias,
            decoder_bias,
        })
    }
    fn proj(&self, m: &Matrix<'a>, x: &[f32]) -> Result<Vec<f32>> {
        Ok(m.matvec(x, self.l.matrix)?.values)
    }
    fn project_kv(&self, a: &Attention<'a>, x: &[f32]) -> Result<Kv> {
        Ok(Kv {
            k: self.proj(&a.k, x)?,
            v: self.proj(&a.v, x)?,
        })
    }
    fn ff(&self, f: &FeedForward<'a>, x: &mut [f32]) -> Result<()> {
        let z = norm(x, &f.norm, self.c.epsilon)?;
        let mut y = self.proj(&f.wi, &z)?;
        for v in &mut y {
            *v = v.max(0.);
        }
        residual(x, &self.proj(&f.wo, &y)?)
    }
    fn attend(
        &self,
        a: &Attention<'a>,
        z: &[f32],
        kv: &Kv,
        mask: &[bool],
        pos: usize,
        bias: Option<(&[Vec<f32>], bool)>,
    ) -> Result<Vec<f32>> {
        let c = self.c;
        let h = mul(c.heads, c.head_width)?;
        let q = self.proj(&a.q, z)?;
        let mut output = zeros(h)?;
        let mut scores = vec![f64::NEG_INFINITY; mask.len()];
        for head in 0..c.heads {
            let start = head * c.head_width;
            let mut max = f64::NEG_INFINITY;
            for (i, &allowed) in mask.iter().enumerate() {
                if !allowed {
                    scores[i] = f64::NEG_INFINITY;
                    continue;
                }
                let mut s = 0.;
                for j in start..start + c.head_width {
                    s += f64::from(q[j]) * f64::from(kv.k[i * h + j]);
                }
                if let Some((b, bi)) = bias {
                    s +=
                        f64::from(b[relative_bucket(pos, i, bi, c.buckets, c.max_distance)?][head]);
                }
                scores[i] = s;
                max = max.max(s);
            }
            if !max.is_finite() {
                return Err(Error::Nonfinite);
            }
            let denom = scores.iter().map(|s| (*s - max).exp()).sum::<f64>();
            for j in start..start + c.head_width {
                output[j] = (scores
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (*s - max).exp() * f64::from(kv.v[i * h + j]))
                    .sum::<f64>()
                    / denom) as f32;
            }
        }
        self.proj(&a.o, &output)
    }
    fn geometry_macs(&self, n: usize, t: usize) -> Result<(usize, usize)> {
        let c = self.c;
        let h = mul(c.heads, c.head_width)?;
        let att = mul(4, mul(h, c.width)?)?;
        let ff = mul(2, mul(c.width, c.intermediate)?)?;
        let enc_projection = mul(n, add(att, ff)?)?;
        let enc_attention = mul(2, mul(h, mul(n, n)?)?)?;
        let enc = mul(c.encoder_layers, add(enc_projection, enc_attention)?)?;
        let cross = mul(c.decoder_layers, mul(n, mul(2, mul(h, c.width)?)?)?)?;
        let decoder_projection = add(mul(6, mul(h, c.width)?)?, ff)?;
        let decoder_attention = mul(2, mul(h, add(n, t)?)?)?;
        let step = add(
            mul(c.vocab, c.width)?,
            mul(
                c.decoder_layers,
                add(decoder_projection, decoder_attention)?,
            )?,
        )?;
        Ok((add(enc, cross)?, step))
    }
    pub fn session<'m>(&'m self, tokens: &[usize], mask: &[bool]) -> Result<T5Session<'m, 'a>> {
        let n = tokens.len();
        if n == 0 || n > self.l.max_source || mask.len() != n || !mask.iter().any(|&x| x) {
            return Err(Error::Metadata("T5 source geometry"));
        }
        if let Some(&t) = tokens.iter().find(|&&id| id >= self.c.vocab) {
            return Err(Error::InvalidToken(t));
        }
        if self.geometry_macs(n, 1)?.0 > self.l.max_encode_macs {
            return Err(Error::Limit("T5 encoder MACs"));
        }
        let mut hidden = tokens
            .iter()
            .map(|&t| Ok(self.shared.row(t)?))
            .collect::<Result<Vec<_>>>()?;
        for layer in &self.encoder {
            let z = hidden
                .iter()
                .map(|x| norm(x, &layer.self_attn.norm, self.c.epsilon))
                .collect::<Result<Vec<_>>>()?;
            let mut kv = Kv {
                k: Vec::new(),
                v: Vec::new(),
            };
            for row in &z {
                let p = self.project_kv(&layer.self_attn, row)?;
                kv.push(&p.k, &p.v)?;
            }
            for (i, row) in hidden.iter_mut().enumerate() {
                residual(
                    row,
                    &self.attend(
                        &layer.self_attn,
                        &z[i],
                        &kv,
                        mask,
                        i,
                        Some((&self.encoder_bias, true)),
                    )?,
                )?;
                self.ff(&layer.ff, row)?;
            }
        }
        for row in &mut hidden {
            *row = norm(row, &self.encoder_norm, self.c.epsilon)?;
        }
        let mut cross = Vec::new();
        for layer in &self.decoder {
            let a = layer.cross.as_ref().expect("decoder cross");
            let mut kv = Kv {
                k: Vec::new(),
                v: Vec::new(),
            };
            for row in &hidden {
                let p = self.project_kv(a, row)?;
                kv.push(&p.k, &p.v)?;
            }
            cross.push(kv);
        }
        let cache = vec![
            Kv {
                k: Vec::new(),
                v: Vec::new()
            };
            self.c.decoder_layers
        ];
        Ok(T5Session {
            model: self,
            source: Arc::new(Source {
                hidden: hidden.into_iter().flatten().collect(),
                mask: mask.to_vec(),
                cross,
            }),
            cache: Arc::new(cache),
            position: 0,
        })
    }
}
impl T5Session<'_, '_> {
    pub fn fork(&self) -> Self {
        Self {
            model: self.model,
            source: self.source.clone(),
            cache: self.cache.clone(),
            position: self.position,
        }
    }
    pub fn source_hidden(&self) -> &[f32] {
        &self.source.hidden
    }
    pub fn report(&self) -> CacheReport {
        CacheReport {
            source_tokens: self.source.mask.len(),
            target_tokens: self.position,
            source_hidden_bytes: self.source.hidden.len() * 4,
            cross_kv_bytes: self.source.cross.iter().map(Kv::size).sum::<usize>() * 4,
            self_kv_bytes: self.cache.iter().map(Kv::size).sum::<usize>() * 4,
            source_shared: Arc::strong_count(&self.source) > 1,
            self_shared: Arc::strong_count(&self.cache) > 1,
        }
    }
    /// Consume a finite teacher-forced target prefix transactionally and
    /// return its last logits. No state change on invalid later token.
    pub fn prefill(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::Metadata("T5 empty target prefix"));
        }
        if add(self.position, tokens.len())? > self.model.l.max_target {
            return Err(Error::Limit("T5 target length"));
        }
        let mut staged = self.fork();
        let mut logits = Vec::new();
        for &token in tokens {
            logits = staged.step(token)?;
        }
        *self = staged;
        Ok(logits)
    }
    /// Drop target suffix only. Shared source and other forks are unaffected.
    pub fn rewind(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.position {
            return Err(Error::Rewind);
        }
        if new_len == self.position {
            return Ok(());
        }
        let n = mul(new_len, mul(self.model.c.heads, self.model.c.head_width)?)?;
        let mut cache = (*self.cache).clone();
        for layer in &mut cache {
            layer.k.truncate(n);
            layer.v.truncate(n);
        }
        self.cache = Arc::new(cache);
        self.position = new_len;
        Ok(())
    }
    /// Resolve one token atomically: stage new rows, publish only after logits
    /// pass finite/budget checks. Source projections are never recomputed.
    pub fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        let m = self.model;
        let c = m.c;
        if token >= c.vocab {
            return Err(Error::InvalidToken(token));
        }
        if self.position >= m.l.max_target {
            return Err(Error::Limit("T5 target length"));
        }
        if m.geometry_macs(self.source.mask.len(), self.position + 1)?
            .1
            > m.l.max_step_macs
        {
            return Err(Error::Limit("T5 decoder MACs"));
        }
        let mut x = m.shared.row(token)?;
        let mut pending = (*self.cache).clone();
        let mask = vec![true; self.position + 1];
        for (i, layer) in m.decoder.iter().enumerate() {
            let z = norm(&x, &layer.self_attn.norm, c.epsilon)?;
            let p = m.project_kv(&layer.self_attn, &z)?;
            pending[i].push(&p.k, &p.v)?;
            residual(
                &mut x,
                &m.attend(
                    &layer.self_attn,
                    &z,
                    &pending[i],
                    &mask,
                    self.position,
                    Some((&m.decoder_bias, false)),
                )?,
            )?;
            let cross = layer.cross.as_ref().expect("decoder cross");
            let z = norm(&x, &cross.norm, c.epsilon)?;
            residual(
                &mut x,
                &m.attend(
                    cross,
                    &z,
                    &self.source.cross[i],
                    &self.source.mask,
                    self.position,
                    None,
                )?,
            )?;
            m.ff(&layer.ff, &mut x)?;
        }
        let mut x = norm(&x, &m.decoder_norm, c.epsilon)?;
        let scale = (c.width as f64).sqrt().recip() as f32;
        for v in &mut x {
            *v *= scale;
        }
        let logits = m.proj(&m.shared, &x)?;
        self.position += 1;
        self.cache = Arc::new(pending);
        Ok(logits)
    }
}
