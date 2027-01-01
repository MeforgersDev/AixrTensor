//! Native advanced standard decoder. Compact borrowed projection weights,
//! heterogeneous explicit geometry, fused/split QKV and selected expert
//! execution, per-layer typed copy-on-write KV storage and strict rollback.
mod cache;
mod prefix;
pub use prefix::{PrefixLimits, PrefixReport, PrefixResult, PrefixStore};
mod rotary;
use crate::{add, finite, mul, zeros, Error, Result};
use aixr_gguf::{Gguf, TensorData};
use aixr_gguf_matmul::{Config as MatrixConfig, Limits as MatrixLimits, Matrix};
use aixr_model_loader::advanced::{self, Family, LayerGeometry, Layout, Scaling};
use cache::Cache;
pub use cache::{CacheReport, CacheType};
pub use rotary::RotaryPlan;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone)]
pub struct Limits {
    pub loader: aixr_model_loader::Limits,
    pub max_dot_terms: usize,
    pub max_cache_bytes: usize,
    pub max_session_output_elements: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            loader: Default::default(),
            max_dot_terms: 2_000_000_000,
            max_cache_bytes: 128 * 1024 * 1024,
            max_session_output_elements: 16 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    pub context: usize,
    pub page_tokens: usize,
    pub cache_types: Vec<CacheType>,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExecutionStats {
    pub tokens: usize,
    pub projection_calls: usize,
    pub dot_terms: usize,
    pub routed_expert_calls: usize,
    pub shared_expert_calls: usize,
    pub logical_cache_bytes: usize,
    pub backing_cache_bytes: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightReport {
    pub encoded_bytes: usize,
    pub borrowed_matrix_bytes: usize,
    pub owned_vector_bytes: usize,
    pub logical_weights: usize,
    pub tied_output: bool,
}

struct Projection<'a> {
    matrix: Matrix<'a>,
    bias: Option<Vec<f32>>,
}
impl Projection<'_> {
    fn apply(&self, x: &[f32], cfg: MatrixConfig, stats: &mut ExecutionStats) -> Result<Vec<f32>> {
        project(self.matrix, x, cfg, self.bias.as_deref(), stats)
    }
}
enum Qkv<'a> {
    Split(Box<[Projection<'a>; 3]>),
    Combined {
        projection: Projection<'a>,
        biases: [Option<Vec<f32>>; 3],
    },
}
struct FeedForward<'a> {
    gate: Projection<'a>,
    up: Projection<'a>,
    down: Projection<'a>,
}
struct Experts<'a> {
    router: Projection<'a>,
    gate: Vec<Matrix<'a>>,
    up: Vec<Matrix<'a>>,
    down: Vec<Matrix<'a>>,
    shared: Option<(Vec<f32>, FeedForward<'a>)>,
    renormalize: bool,
    scale: f32,
    used: usize,
}
enum Ffn<'a> {
    Dense(FeedForward<'a>),
    Packed {
        up: Projection<'a>,
        down: Projection<'a>,
    },
    Routed(Experts<'a>),
}
struct Layer<'a> {
    attention_norm: Vec<f32>,
    qkv: Qkv<'a>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    output: Projection<'a>,
    post_attention: Option<Vec<f32>>,
    post_ffn: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
}
pub struct Model<'a> {
    layout: Layout,
    fingerprint: [u8; 32],
    limits: Limits,
    cfg: MatrixConfig,
    embedding: Matrix<'a>,
    final_norm: Vec<f32>,
    output: Projection<'a>,
    layers: Vec<Layer<'a>>,
    rope_factors: Option<Vec<f32>>,
    rope_short: Option<Vec<f32>>,
    rope_long: Option<Vec<f32>>,
    report: WeightReport,
    terms_per_token: usize,
    gemma_fp16_gelu: bool,
}

fn vector(t: TensorData<'_, '_>) -> Result<Vec<f32>> {
    if t.descriptor().dimensions.len() != 1 {
        return Err(Error::Metadata("vector rank"));
    }
    let values = t.decode()?;
    finite(&values)?;
    Ok(values)
}
fn experts<'a>(t: TensorData<'a, '_>, limits: MatrixLimits) -> Result<Vec<Matrix<'a>>> {
    let dims = &t.descriptor().dimensions;
    if dims.len() != 3 || dims.contains(&0) {
        return Err(Error::Metadata("expert rank"));
    }
    let (cols, rows, count) = (dims[0], dims[1], dims[2]);
    let dtype = t.descriptor().dtype;
    if !cols.is_multiple_of(dtype.block().0) {
        return Err(Error::Metadata("expert block shape"));
    }
    let bytes_per = mul(mul(cols / dtype.block().0, rows)?, dtype.block().1)?;
    if mul(bytes_per, count)? != t.bytes().len() {
        return Err(Error::Metadata("expert byte span"));
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| Error::Allocation)?;
    for bytes in t.bytes().chunks_exact(bytes_per) {
        result.push(Matrix::new(dtype, rows, cols, bytes, limits)?);
    }
    Ok(result)
}

pub fn load<'a>(bytes: &'a [u8], limits: &Limits) -> Result<Model<'a>> {
    if bytes.len() > limits.loader.max_file_bytes {
        return Err(Error::Limit("file bytes"));
    }
    let g = aixr_gguf::parse(bytes, &limits.loader.container)?;
    load_parsed(g, Sha256::digest(bytes).into(), limits)
}
pub fn load_shards<'a>(
    files: &[&'a [u8]],
    max_shards: usize,
    limits: &Limits,
) -> Result<Model<'a>> {
    let g = aixr_gguf::parse_shards(
        files,
        &limits.loader.container,
        max_shards,
        limits.loader.max_file_bytes,
    )?;
    let mut hash = Sha256::new();
    hash.update(b"AIXR_ADVANCED_SHARDS_V1");
    for bytes in files {
        hash.update(
            u64::try_from(bytes.len())
                .map_err(|_| Error::Overflow)?
                .to_le_bytes(),
        );
        hash.update(bytes);
    }
    load_parsed(g, hash.finalize().into(), limits)
}
fn load_parsed<'a>(g: Gguf<'a>, fingerprint: [u8; 32], limits: &Limits) -> Result<Model<'a>> {
    let layout = advanced::layout(&g, &limits.loader)?;
    let cfg = MatrixConfig {
        activation_tile: 1,
        limits: MatrixLimits {
            max_weight_elements: limits.loader.max_weight_elements,
            max_activation_elements: limits.loader.max_weight_elements,
            max_output_elements: limits.loader.max_weight_elements,
            max_multiply_adds: limits.max_dot_terms,
        },
    };
    let mut report = WeightReport {
        encoded_bytes: 0,
        borrowed_matrix_bytes: 0,
        owned_vector_bytes: 0,
        logical_weights: layout.logical_weights,
        tied_output: layout.tied_output,
    };
    for d in g.descriptors() {
        report.encoded_bytes = add(report.encoded_bytes, d.bytes)?;
        if d.dimensions.len() == 1 {
            report.owned_vector_bytes = add(report.owned_vector_bytes, mul(d.elements, 4)?)?;
        } else {
            report.borrowed_matrix_bytes = add(report.borrowed_matrix_bytes, d.bytes)?;
        }
    }
    let mat = |name: &str| -> Result<Matrix<'a>> {
        Ok(Matrix::from_tensor(&g.tensor(name)?, cfg.limits)?)
    };
    let vec = |name: &str| -> Result<Vec<f32>> { vector(g.tensor(name)?) };
    let opt = |name: &str| -> Result<Option<Vec<f32>>> {
        if layout.shapes.contains_key(name) {
            Ok(Some(vec(name)?))
        } else {
            Ok(None)
        }
    };
    let embedding = mat("token_embd.weight")?;
    let output = Projection {
        matrix: if layout.tied_output {
            embedding
        } else {
            mat("output.weight")?
        },
        bias: opt("output.bias")?,
    };
    let final_norm = vec("output_norm.weight")?;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(layout.layers.len())
        .map_err(|_| Error::Allocation)?;
    let mut terms_per_token = mul(layout.width, layout.vocab)?;
    for (i, l) in layout.layers.iter().enumerate() {
        let name = |s: &str| format!("blk.{i}.{s}");
        let read = |s: &str| vec(&name(s));
        let optional = |s: &str| opt(&name(s));
        let projection = |s: &str| -> Result<Projection<'a>> {
            Ok(Projection {
                matrix: mat(&name(&format!("{s}.weight")))?,
                bias: optional(&format!("{s}.bias"))?,
            })
        };
        let ff = |gate: &str, up: &str, down: &str| -> Result<FeedForward<'a>> {
            Ok(FeedForward {
                gate: projection(gate)?,
                up: projection(up)?,
                down: projection(down)?,
            })
        };
        let qkv = if l.packed_qkv {
            Qkv::Combined {
                projection: projection("attn_qkv")?,
                biases: [
                    optional("attn_q.bias")?,
                    optional("attn_k.bias")?,
                    optional("attn_v.bias")?,
                ],
            }
        } else {
            Qkv::Split(Box::new([
                projection("attn_q")?,
                projection("attn_k")?,
                projection("attn_v")?,
            ]))
        };
        let q_width = l.query_width()?;
        let kv_width = l.kv_width()?;
        terms_per_token = add(
            terms_per_token,
            mul(layout.width, add(mul(2, q_width)?, mul(2, kv_width)?)?)?,
        )?;
        let ffn = if l.experts == 0 {
            terms_per_token = add(terms_per_token, mul(mul(layout.width, l.hidden)?, 3)?)?;
            if layout.family == Family::Phi3 {
                Ffn::Packed {
                    up: projection("ffn_up")?,
                    down: projection("ffn_down")?,
                }
            } else {
                Ffn::Dense(ff("ffn_gate", "ffn_up", "ffn_down")?)
            }
        } else {
            terms_per_token = add(terms_per_token, mul(layout.width, l.experts)?)?;
            terms_per_token = add(
                terms_per_token,
                mul(mul(mul(layout.width, l.hidden)?, 3)?, l.experts_used)?,
            )?;
            let shared = if l.shared_hidden == 0 {
                None
            } else {
                terms_per_token = add(
                    terms_per_token,
                    add(layout.width, mul(mul(layout.width, l.shared_hidden)?, 3)?)?,
                )?;
                Some((
                    read("ffn_gate_inp_shexp.weight")?,
                    ff("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")?,
                ))
            };
            let ex = |s: &str| experts(g.tensor(&name(s))?, cfg.limits);
            Ffn::Routed(Experts {
                router: projection("ffn_gate_inp")?,
                gate: ex("ffn_gate_exps.weight")?,
                up: ex("ffn_up_exps.weight")?,
                down: ex("ffn_down_exps.weight")?,
                shared,
                renormalize: layout.family == Family::Llama,
                scale: l.expert_scale,
                used: l.experts_used,
            })
        };
        layers.push(Layer {
            attention_norm: read("attn_norm.weight")?,
            qkv,
            q_norm: optional("attn_q_norm.weight")?,
            k_norm: optional("attn_k_norm.weight")?,
            output: projection("attn_output")?,
            post_attention: optional("post_attention_norm.weight")?,
            post_ffn: optional("post_ffw_norm.weight")?,
            ffn_norm: read("ffn_norm.weight")?,
            ffn,
        });
    }
    let rope = |s: &Option<String>| -> Result<Option<Vec<f32>>> {
        let result = s.as_deref().map(vec).transpose()?;
        if result.as_ref().is_some_and(|v| v.iter().any(|x| *x <= 0.)) {
            return Err(Error::Metadata("nonpositive rotary frequency factor"));
        }
        Ok(result)
    };
    let rope_factors = rope(&layout.rotary.frequency_tensor)?;
    let rope_short = rope(&layout.rotary.short_tensor)?;
    let rope_long = rope(&layout.rotary.long_tensor)?;
    Ok(Model {
        layout,
        fingerprint,
        limits: limits.clone(),
        cfg,
        embedding,
        final_norm,
        output,
        layers,
        rope_factors,
        rope_short,
        rope_long,
        report,
        terms_per_token,
        gemma_fp16_gelu: false,
    })
}

impl<'data> Model<'data> {
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    /// Explicit opt-in to the pinned GGML half-rounded GELU lookup policy.
    /// Default native Gemma2 retains FP32 activation math.
    pub fn with_gemma_fp16_gelu(mut self) -> Result<Self> {
        if self.layout.family != Family::Gemma2 {
            return Err(Error::Metadata("Gemma2 activation policy"));
        }
        if !self.gemma_fp16_gelu {
            let mut hash = Sha256::new();
            hash.update(b"AIXR_ADVANCED_GEMMA2_F16_GELU_V1");
            hash.update(self.fingerprint);
            self.fingerprint = hash.finalize().into();
            self.gemma_fp16_gelu = true;
        }
        Ok(self)
    }
    pub fn identity(&self) -> [u8; 32] {
        self.fingerprint
    }
    pub fn weight_report(&self) -> WeightReport {
        self.report
    }
    pub fn default_session_config(&self) -> SessionConfig {
        SessionConfig {
            context: self.layout.context,
            page_tokens: 16,
            cache_types: vec![CacheType::F32; self.layers.len()],
        }
    }
    pub fn session(&self) -> Result<Session<'_, 'data>> {
        self.session_with(self.default_session_config())
    }
    pub fn session_with(&self, config: SessionConfig) -> Result<Session<'_, 'data>> {
        if config.context == 0
            || config.context > self.layout.context
            || config.cache_types.len() != self.layers.len()
        {
            return Err(Error::Metadata("session config"));
        }
        let factors = if self.layout.rotary.scaling == Scaling::LongRope {
            if config.context > self.layout.rotary.original_context {
                self.rope_long.as_deref()
            } else {
                self.rope_short.as_deref()
            }
        } else {
            self.rope_factors.as_deref()
        };
        let mut cache = Vec::new();
        let mut rope = Vec::new();
        cache
            .try_reserve_exact(self.layers.len())
            .map_err(|_| Error::Allocation)?;
        rope.try_reserve_exact(self.layers.len())
            .map_err(|_| Error::Allocation)?;
        let mut limit = 0;
        for (l, &dtype) in self.layout.layers.iter().zip(&config.cache_types) {
            let width = l.kv_width()?;
            limit = add(
                limit,
                mul(mul(mul(width, config.context)?, 2)?, dtype.bytes())?,
            )?;
            cache.push(Cache::new(
                dtype,
                width,
                config.page_tokens,
                config.context,
            )?);
            let mut spec = self.layout.rotary.clone();
            if l.attention_window.is_some() {
                spec.base = self.layout.rotary_base_swa.unwrap_or(spec.base);
            }
            rope.push(RotaryPlan::new(
                &spec,
                l.head_dim,
                self.layout.family.split_half(),
                factors,
            )?);
        }
        if limit > self.limits.max_cache_bytes {
            return Err(Error::Limit("cache bytes"));
        }
        Ok(Session {
            model: self,
            config,
            cache,
            rope,
            position: 0,
            history: Vec::new(),
            stats: Default::default(),
        })
    }
}

pub struct Session<'model, 'data> {
    model: &'model Model<'data>,
    config: SessionConfig,
    cache: Vec<Cache>,
    rope: Vec<RotaryPlan>,
    position: usize,
    history: Vec<usize>,
    stats: ExecutionStats,
}
impl<'model, 'data> Session<'model, 'data> {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn history(&self) -> &[usize] {
        &self.history
    }
    pub fn config(&self) -> &SessionConfig {
        &self.config
    }
    pub fn stats(&self) -> ExecutionStats {
        self.stats
    }
    pub fn cache_report(&self) -> Result<Vec<CacheReport>> {
        self.cache.iter().map(Cache::report).collect()
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            model: self.model,
            config: self.config.clone(),
            cache: self.cache.iter().map(Cache::fork).collect::<Result<_>>()?,
            rope: self.rope.clone(),
            position: self.position,
            history: self.history.clone(),
            stats: self.stats,
        })
    }
    pub fn rewind(&mut self, n: usize) -> Result<()> {
        if n > self.position {
            return Err(Error::Rewind);
        }
        for cache in &mut self.cache {
            cache.rewind(n)?;
        }
        self.position = n;
        self.history.truncate(n);
        self.stats = ExecutionStats {
            tokens: 0,
            ..Default::default()
        };
        self.refresh_cache_stats()
    }
    pub fn decode(&mut self, token: usize) -> Result<Vec<f32>> {
        Ok(self.append(&[token])?.pop().expect("one token"))
    }
    pub fn append(&mut self, tokens: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.append_with_cancel(tokens, || false)
    }
    pub fn append_with_cancel<F: FnMut() -> bool>(
        &mut self,
        tokens: &[usize],
        mut cancel: F,
    ) -> Result<Vec<Vec<f32>>> {
        let end = add(self.position, tokens.len())?;
        if end > self.config.context
            || mul(tokens.len(), self.model.layout.vocab)?
                > self.model.limits.max_session_output_elements
        {
            return Err(Error::Limit("sequence/output"));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.model.layout.vocab) {
            return Err(Error::InvalidToken(t));
        }
        let mut terms = mul(tokens.len(), self.model.terms_per_token)?;
        for pos in self.position..end {
            for l in &self.model.layout.layers {
                let count = l.attention_window.map_or(pos + 1, |w| w.min(pos + 1));
                terms = add(terms, mul(mul(2, l.query_width()?)?, count)?)?;
            }
        }
        if terms > self.model.limits.max_dot_terms {
            return Err(Error::Limit("dot terms"));
        }
        if cancel() {
            return Err(Error::Cancelled);
        }
        let mut draft = self.fork()?;
        draft.stats = Default::default();
        draft
            .history
            .try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        let mut out = Vec::new();
        out.try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        for &token in tokens {
            out.push(draft.step(token, &mut cancel)?);
            draft.history.push(token);
        }
        if cancel() {
            return Err(Error::Cancelled);
        }
        draft.refresh_cache_stats()?;
        if draft.stats.dot_terms != terms {
            return Err(Error::Metadata("native work accounting"));
        }
        *self = draft;
        Ok(out)
    }
    fn refresh_cache_stats(&mut self) -> Result<()> {
        self.stats.logical_cache_bytes = 0;
        self.stats.backing_cache_bytes = 0;
        for r in self.cache_report()? {
            self.stats.logical_cache_bytes =
                add(self.stats.logical_cache_bytes, r.logical_payload)?;
            self.stats.backing_cache_bytes = add(self.stats.backing_cache_bytes, r.backing_bytes)?;
        }
        if self.stats.backing_cache_bytes > self.model.limits.max_cache_bytes {
            return Err(Error::Limit("native KV backing bytes"));
        }
        Ok(())
    }
    fn step<F: FnMut() -> bool>(&mut self, token: usize, cancel: &mut F) -> Result<Vec<f32>> {
        let m = self.model;
        let mut x = m.embedding.row(token)?;
        if m.layout.family == Family::Gemma2 {
            for v in &mut x {
                *v *= (m.layout.width as f32).sqrt();
            }
        }
        for (i, (layer, geometry)) in m.layers.iter().zip(&m.layout.layers).enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let n = norm(&x, &layer.attention_norm, m.layout.epsilon)?;
            let qw = geometry.query_width()?;
            let kw = geometry.kv_width()?;
            let (mut q, mut k, v) = match &layer.qkv {
                Qkv::Split(p) => (
                    p[0].apply(&n, m.cfg, &mut self.stats)?,
                    p[1].apply(&n, m.cfg, &mut self.stats)?,
                    p[2].apply(&n, m.cfg, &mut self.stats)?,
                ),
                Qkv::Combined { projection, biases } => {
                    let mut rows = projection.apply(&n, m.cfg, &mut self.stats)?;
                    if rows.len() != add(qw, mul(2, kw)?)? {
                        return Err(Error::Metadata("packed QKV shape"));
                    }
                    let mut v = rows.split_off(qw + kw);
                    let mut k = rows.split_off(qw);
                    apply_bias(&mut rows, biases[0].as_deref())?;
                    apply_bias(&mut k, biases[1].as_deref())?;
                    apply_bias(&mut v, biases[2].as_deref())?;
                    (rows, k, v)
                }
            };
            per_head_norm(
                &mut q,
                layer.q_norm.as_deref(),
                geometry.head_dim,
                m.layout.epsilon,
            )?;
            per_head_norm(
                &mut k,
                layer.k_norm.as_deref(),
                geometry.head_dim,
                m.layout.epsilon,
            )?;
            self.rope[i].apply(&mut q, self.position)?;
            self.rope[i].apply(&mut k, self.position)?;
            self.cache[i].append(&k, &v)?;
            if let Some(scale) = m.layout.attention_scale {
                for x in &mut q {
                    *x *= scale;
                }
            }
            let att = attention(
                geometry,
                &q,
                &self.cache[i],
                &mut self.stats,
                m.layout.attention_scale.is_some(),
                m.layout.attention_softcap,
            )?;
            let mut projected = layer.output.apply(&att, m.cfg, &mut self.stats)?;
            if let Some(w) = &layer.post_attention {
                projected = norm(&projected, w, m.layout.epsilon)?;
            }
            residual(&mut x, &projected)?;
            let n = norm(&x, &layer.ffn_norm, m.layout.epsilon)?;
            let mut f = match &layer.ffn {
                Ffn::Dense(f) => {
                    if m.layout.family == Family::Gemma2 {
                        f.apply_gemma(&n, m.cfg, &mut self.stats, m.gemma_fp16_gelu)?
                    } else {
                        f.apply(&n, m.cfg, &mut self.stats)?
                    }
                }
                Ffn::Packed { up, down } => {
                    let mut gate = up.apply(&n, m.cfg, &mut self.stats)?;
                    let values = gate.split_off(gate.len() / 2);
                    gated(&mut gate, &values)?;
                    down.apply(&gate, m.cfg, &mut self.stats)?
                }
                Ffn::Routed(e) => e.apply(&n, m.cfg, &mut self.stats)?,
            };
            if let Some(w) = &layer.post_ffn {
                f = norm(&f, w, m.layout.epsilon)?;
            }
            residual(&mut x, &f)?;
        }
        let n = norm(&x, &m.final_norm, m.layout.epsilon)?;
        let mut logits = m.output.apply(&n, m.cfg, &mut self.stats)?;
        if let Some(cap) = m.layout.final_softcap {
            for logit in &mut logits {
                *logit = cap * (*logit / cap).tanh();
            }
        }
        finite(&logits)?;
        self.position += 1;
        self.stats.tokens += 1;
        Ok(logits)
    }
}

fn apply_bias(x: &mut [f32], weights: Option<&[f32]>) -> Result<()> {
    if let Some(w) = weights {
        residual(x, w)?;
    }
    finite(x)
}
fn residual(x: &mut [f32], y: &[f32]) -> Result<()> {
    if x.len() != y.len() {
        return Err(Error::Metadata("residual shape"));
    }
    for (x, y) in x.iter_mut().zip(y) {
        *x += *y;
    }
    finite(x)
}
fn sum_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn norm(x: &[f32], w: &[f32], epsilon: f32) -> Result<Vec<f32>> {
    if x.is_empty() || w.len() != x.len() {
        return Err(Error::Metadata("norm shape"));
    }
    let var = sum_product(x, x) / x.len() as f32 + epsilon;
    if !var.is_finite() || var <= 0. {
        return Err(Error::Nonfinite);
    }
    let inv = var.sqrt().recip();
    let mut out = zeros(x.len())?;
    for ((v, &x), &w) in out.iter_mut().zip(x).zip(w) {
        *v = x * inv * w;
    }
    finite(&out)?;
    Ok(out)
}
fn per_head_norm(x: &mut [f32], w: Option<&[f32]>, head: usize, epsilon: f32) -> Result<()> {
    if let Some(w) = w {
        if !x.len().is_multiple_of(head) || w.len() != head {
            return Err(Error::Metadata("head norm shape"));
        }
        for h in x.chunks_exact_mut(head) {
            h.copy_from_slice(&norm(h, w, epsilon)?);
        }
    }
    finite(x)
}
fn project(
    m: Matrix<'_>,
    x: &[f32],
    cfg: MatrixConfig,
    bias: Option<&[f32]>,
    stats: &mut ExecutionStats,
) -> Result<Vec<f32>> {
    let mut out = m.matvec(x, cfg)?.values;
    apply_bias(&mut out, bias)?;
    stats.dot_terms = add(stats.dot_terms, mul(x.len(), out.len())?)?;
    stats.projection_calls = add(stats.projection_calls, 1)?;
    Ok(out)
}
fn sigmoid(x: f32) -> f32 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let a = x.exp();
        a / (1. + a)
    }
}
fn gated(g: &mut [f32], u: &[f32]) -> Result<()> {
    if g.len() != u.len() {
        return Err(Error::Metadata("feed forward shape"));
    }
    for (g, u) in g.iter_mut().zip(u) {
        *g = *g * sigmoid(*g) * u;
    }
    finite(g)
}
fn gemma_gelu(x: f32, half: bool) -> f32 {
    let f = |x: f32| x * 0.5 * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh());
    if half {
        if x <= -10. {
            0.
        } else if x >= 10. {
            x
        } else {
            aixr_precision::F16::from_f32(f(aixr_precision::F16::from_f32(x).to_f32())).to_f32()
        }
    } else {
        f(x)
    }
}
impl FeedForward<'_> {
    fn apply_gemma(
        &self,
        x: &[f32],
        cfg: MatrixConfig,
        stats: &mut ExecutionStats,
        half: bool,
    ) -> Result<Vec<f32>> {
        let mut gate = self.gate.apply(x, cfg, stats)?;
        let up = self.up.apply(x, cfg, stats)?;
        if gate.len() != up.len() {
            return Err(Error::Metadata("Gemma GEGLU shape"));
        }
        for (g, u) in gate.iter_mut().zip(up) {
            *g = gemma_gelu(*g, half) * u;
        }
        finite(&gate)?;
        self.down.apply(&gate, cfg, stats)
    }

    fn apply(&self, x: &[f32], cfg: MatrixConfig, stats: &mut ExecutionStats) -> Result<Vec<f32>> {
        let mut gate = self.gate.apply(x, cfg, stats)?;
        gated(&mut gate, &self.up.apply(x, cfg, stats)?)?;
        self.down.apply(&gate, cfg, stats)
    }
}
/// Stable native top-k policy: rank by descending finite score, lower
/// expert index breaks ties. Softmax of all experts, optionally normalized
/// across selected experts (Llama MoE) or not (Qwen2MoE).
pub fn route(logits: &[f32], k: usize, normalize: bool) -> Result<Vec<(usize, f32)>> {
    if logits.is_empty() || k == 0 || k > logits.len() {
        return Err(Error::Metadata("expert selection"));
    }
    finite(logits)?;
    let max = logits
        .iter()
        .copied()
        .reduce(f32::max)
        .ok_or(Error::Nonfinite)?;
    let mut sorted = Vec::new();
    sorted
        .try_reserve_exact(logits.len())
        .map_err(|_| Error::Allocation)?;
    sorted.extend(
        logits
            .iter()
            .enumerate()
            .map(|(i, &x)| (i, x, (x - max).exp())),
    );
    let total: f32 = sorted.iter().map(|(_, _, w)| w).sum();
    sorted.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .expect("finite score")
            .then(a.0.cmp(&b.0))
    });
    sorted.truncate(k);
    let selected: f32 = if normalize {
        sorted.iter().map(|(_, _, w)| w).sum()
    } else {
        total
    };
    if selected <= 0. || !selected.is_finite() {
        return Err(Error::Nonfinite);
    }
    Ok(sorted
        .into_iter()
        .map(|(i, _, w)| (i, w / selected))
        .collect())
}
impl Experts<'_> {
    fn apply(&self, x: &[f32], cfg: MatrixConfig, stats: &mut ExecutionStats) -> Result<Vec<f32>> {
        let logits = self.router.apply(x, cfg, stats)?;
        let selected = route(&logits, self.used, self.renormalize)?;
        let mut result = zeros(x.len())?;
        for (i, p) in selected {
            let mut gate = project(self.gate[i], x, cfg, None, stats)?;
            gated(&mut gate, &project(self.up[i], x, cfg, None, stats)?)?;
            let row = project(self.down[i], &gate, cfg, None, stats)?;
            if row.len() != result.len() {
                return Err(Error::Metadata("expert output shape"));
            }
            for (v, d) in result.iter_mut().zip(row) {
                *v += p * self.scale * d;
            }
            stats.routed_expert_calls = add(stats.routed_expert_calls, 1)?;
        }
        if let Some((router, shared)) = &self.shared {
            let score = sum_product(x, router);
            let w = sigmoid(score);
            let row = shared.apply(x, cfg, stats)?;
            if row.len() != result.len() {
                return Err(Error::Metadata("shared output shape"));
            }
            for (v, d) in result.iter_mut().zip(row) {
                *v += w * d;
            }
            stats.dot_terms = add(stats.dot_terms, x.len())?;
            stats.projection_calls = add(stats.projection_calls, 1)?;
            stats.shared_expert_calls = add(stats.shared_expert_calls, 1)?;
        }
        finite(&result)?;
        Ok(result)
    }
}
fn attention(
    l: &LayerGeometry,
    q: &[f32],
    cache: &Cache,
    stats: &mut ExecutionStats,
    query_scaled: bool,
    softcap: Option<f32>,
) -> Result<Vec<f32>> {
    let hd = l.head_dim;
    let count = l
        .attention_window
        .map_or(cache.visible(), |w| w.min(cache.visible()));
    let start = cache.visible() - count;
    let mut out = zeros(l.query_width()?)?;
    if q.len() != out.len() || count == 0 {
        return Err(Error::Metadata("attention geometry"));
    }
    let mut score = zeros(count)?;
    let scale = if query_scaled {
        1.
    } else {
        (hd as f32).sqrt().recip()
    };
    for h in 0..l.query_heads {
        let kh = h / (l.query_heads / l.kv_heads);
        let query = &q[h * hd..(h + 1) * hd];
        for (p, s) in score.iter_mut().enumerate() {
            *s = query
                .iter()
                .enumerate()
                .map(|(i, x)| x * cache.scalar(start + p, kh * hd + i, true))
                .sum::<f32>()
                * scale;
            if let Some(cap) = softcap {
                *s = cap * (*s / cap).tanh();
            }
        }
        finite(&score)?;
        let max = score
            .iter()
            .copied()
            .reduce(f32::max)
            .ok_or(Error::Nonfinite)?;
        let mut sum = 0.;
        for s in &mut score {
            *s = (*s - max).exp();
            sum += *s;
        }
        if sum <= 0. || !sum.is_finite() {
            return Err(Error::Nonfinite);
        }
        for (p, &s) in score.iter().enumerate() {
            let w = s / sum;
            for i in 0..hd {
                out[h * hd + i] += w * cache.scalar(start + p, kh * hd + i, false);
            }
        }
    }
    stats.dot_terms = add(stats.dot_terms, mul(mul(2, q.len())?, count)?)?;
    finite(&out)?;
    Ok(out)
}
