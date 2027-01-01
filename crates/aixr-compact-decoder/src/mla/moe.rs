//! Native bias-free DeepSeek-style MLA decoder with dense and routed layers.
//! Weights are strictly loaded from one SafeTensors checkpoint with explicit config.
use super::*;
use aixr_model_loader::safetensors::SafeFile;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug)]
pub enum Activation {
    Silu,
    Gelu,
}
impl Activation {
    fn apply(self, x: f32) -> f32 {
        match self {
            Self::Silu => x / (1. + (-x).exp()),
            Self::Gelu => {
                // Abramowitz-Stegun erf approximation, maximum absolute error 1.5e-7.
                let z = f64::from(x) * std::f64::consts::FRAC_1_SQRT_2;
                let t = 1. / (1. + 0.3275911 * z.abs());
                let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736)
                    * t
                    + 0.254829592)
                    * t;
                (0.5 * f64::from(x) * (1. + z.signum() * (1. - p * (-z * z).exp()))) as f32
            }
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Scoring {
    Softmax,
    Sigmoid,
}
#[derive(Clone, Copy, Debug)]
pub struct Routing {
    pub experts: usize,
    pub top_k: usize,
    pub groups: usize,
    pub selected_groups: usize,
    pub scoring: Scoring,
    pub normalize: bool,
    pub scale: f64,
    /// When true: group rank by sum of two highest corrected scores
    /// (DeepSeek-V3 noaux_tc); corrected scores select, original scores weight.
    pub correction: bool,
}
impl Routing {
    fn validate(self) -> Result<()> {
        if self.experts == 0
            || self.top_k == 0
            || self.groups == 0
            || !self.experts.is_multiple_of(self.groups)
            || self.selected_groups == 0
            || self.selected_groups > self.groups
            || self.top_k > mul(self.experts / self.groups, self.selected_groups)?
            || !self.scale.is_finite()
            || self.scale <= 0.
            || (self.correction && self.experts / self.groups < 2 && self.groups > 1)
        {
            return Err(Error::Metadata("MLA routed expert geometry"));
        }
        Ok(())
    }
    /// Stable descending score/index ordering. Only the selected experts run.
    pub fn select(self, logits: &[f32], correction: Option<&[f32]>) -> Result<Vec<(usize, f64)>> {
        self.validate()?;
        if logits.len() != self.experts
            || correction.is_some() != self.correction
            || correction.is_some_and(|x| x.len() != self.experts)
        {
            return Err(Error::Metadata("MLA router length"));
        }
        finite(logits)?;
        if let Some(c) = correction {
            finite(c)?;
        }
        let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut scores: Vec<f64> = logits
            .iter()
            .map(|&x| match self.scoring {
                Scoring::Softmax => (f64::from(x) - f64::from(peak)).exp(),
                Scoring::Sigmoid => 1. / (1. + (-f64::from(x)).exp()),
            })
            .collect();
        if matches!(self.scoring, Scoring::Softmax) {
            let z = scores.iter().sum::<f64>();
            for s in &mut scores {
                *s /= z;
            }
        }
        let ranked: Vec<_> = scores
            .iter()
            .enumerate()
            .map(|(i, &v)| v + correction.map_or(0., |c| f64::from(c[i])))
            .collect();
        let per = self.experts / self.groups;
        let mut groups: Vec<_> = (0..self.groups)
            .map(|i| {
                let mut v = ranked[i * per..(i + 1) * per].to_vec();
                v.sort_by(|a, b| b.total_cmp(a));
                let s = if self.correction && per >= 2 {
                    v[0] + v[1]
                } else {
                    v[0]
                };
                (i, s)
            })
            .collect();
        groups.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let selected: BTreeSet<_> = groups[..self.selected_groups].iter().map(|g| g.0).collect();
        let mut indices: Vec<_> = (0..self.experts)
            .filter(|i| selected.contains(&(i / per)))
            .collect();
        indices.sort_by(|&a, &b| ranked[b].total_cmp(&ranked[a]).then(a.cmp(&b)));
        indices.truncate(self.top_k);
        let z = if self.normalize {
            indices.iter().map(|&i| scores[i]).sum::<f64>()
        } else {
            1.
        };
        if z <= 0. || !z.is_finite() {
            return Err(Error::Metadata("MLA zero routing mass"));
        }
        Ok(indices
            .into_iter()
            .map(|i| (i, scores[i] / z * self.scale))
            .collect())
    }
}
#[derive(Clone, Copy, Debug)]
pub enum LayerKind {
    Dense,
    Routed,
}
#[derive(Clone, Copy, Debug)]
pub struct Config<'a> {
    pub geometry: Geometry,
    pub vocab: usize,
    pub query_rank: Option<usize>,
    pub kinds: &'a [LayerKind],
    pub dense_intermediate: usize,
    pub expert_intermediate: usize,
    pub shared_experts: usize,
    pub activation: Activation,
    pub routing: Routing,
    pub tied: bool,
}
struct Expert {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    intermediate: usize,
}
impl Expert {
    fn forward(&self, x: &[f32], act: Activation) -> Result<Vec<f32>> {
        let mut g = project(&self.gate, x, self.intermediate)?;
        let u = project(&self.up, x, self.intermediate)?;
        for (a, b) in g.iter_mut().zip(u) {
            *a = act.apply(*a) * b;
        }
        project(&self.down, &g, x.len())
    }
}
enum FeedForward {
    Dense(Expert),
    Routed {
        router: Vec<f32>,
        correction: Option<Vec<f32>>,
        experts: Vec<Expert>,
        shared: Option<Expert>,
        route: Routing,
    },
}
impl FeedForward {
    fn forward(&self, x: &[f32], act: Activation) -> Result<(Vec<f32>, Vec<usize>)> {
        match self {
            Self::Dense(e) => Ok((e.forward(x, act)?, vec![])),
            Self::Routed {
                router,
                correction,
                experts,
                shared,
                route,
            } => {
                let selected =
                    route.select(&project(router, x, route.experts)?, correction.as_deref())?;
                let mut out = vec![0f64; x.len()];
                for &(i, score) in &selected {
                    for (o, v) in out.iter_mut().zip(experts[i].forward(x, act)?) {
                        *o += score * f64::from(v);
                    }
                }
                if let Some(e) = shared {
                    for (o, v) in out.iter_mut().zip(e.forward(x, act)?) {
                        *o += f64::from(v);
                    }
                }
                let out: Vec<_> = out.into_iter().map(|v| v as f32).collect();
                finite(&out)?;
                Ok((out, selected.into_iter().map(|v| v.0).collect()))
            }
        }
    }
}
struct Layer {
    attention: Attention,
    input_norm: Vec<f32>,
    ff_norm: Vec<f32>,
    ff: FeedForward,
}
struct Reader<'a, 'b> {
    file: &'a SafeFile<'b>,
    used: BTreeSet<String>,
    count: usize,
    cap: usize,
}
impl Reader<'_, '_> {
    fn take(&mut self, key: String, dims: &[usize]) -> Result<Vec<f32>> {
        let t = self
            .file
            .tensors
            .get(&key)
            .ok_or_else(|| Error::Tensor(key.clone()))?;
        if t.shape != dims || !self.used.insert(key.clone()) {
            return Err(Error::Tensor(key));
        }
        let n = dims.iter().try_fold(1usize, |a, &b| mul(a, b))?;
        self.count = add(self.count, n)?;
        if self.count > self.cap {
            return Err(Error::Limit("MLA checkpoint weight count"));
        }
        let mut data = zeros(n)?;
        match t.dtype {
            aixr_gguf::Type::F32 if t.bytes.len() == mul(n, 4)? => {
                for (v, b) in data.iter_mut().zip(t.bytes.as_chunks::<4>().0) {
                    *v = f32::from_le_bytes(*b);
                }
            }
            aixr_gguf::Type::F16 | aixr_gguf::Type::Bf16 if t.bytes.len() == mul(n, 2)? => {
                for (v, b) in data.iter_mut().zip(t.bytes.as_chunks::<2>().0) {
                    *v = if t.dtype == aixr_gguf::Type::F16 {
                        aixr_precision::F16::from_bits(u16::from_le_bytes(*b)).to_f32()
                    } else {
                        aixr_precision::Bf16::from_bits(u16::from_le_bytes(*b)).to_f32()
                    };
                }
            }
            _ => return Err(Error::Tensor(key)),
        }
        finite(&data)?;
        Ok(data)
    }
    fn expert(&mut self, p: &str, w: usize, h: usize) -> Result<Expert> {
        if h == 0 {
            return Err(Error::Metadata("MLA expert hidden size"));
        }
        Ok(Expert {
            gate: self.take(format!("{p}.gate_proj.weight"), &[h, w])?,
            up: self.take(format!("{p}.up_proj.weight"), &[h, w])?,
            down: self.take(format!("{p}.down_proj.weight"), &[w, h])?,
            intermediate: h,
        })
    }
}
pub struct Model {
    g: Geometry,
    vocab: usize,
    embedding: Vec<f32>,
    output: Option<Vec<f32>>,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    limits: Limits,
    activation: Activation,
    step_work: usize,
    weights: usize,
}
impl Model {
    pub fn load(file: &SafeFile<'_>, c: Config<'_>, limits: Limits) -> Result<Self> {
        let g = c.geometry;
        if c.vocab == 0 || c.kinds.is_empty() || g.width == 0 || limits.max_tokens == 0 {
            return Err(Error::Metadata("MLA full geometry"));
        }
        c.routing.validate()?;
        let mut r = Reader {
            file,
            used: BTreeSet::new(),
            count: 0,
            cap: limits.max_weights,
        };
        let embedding = r.take("model.embed_tokens.weight".into(), &[c.vocab, g.width])?;
        let output = if c.tied {
            None
        } else {
            Some(r.take("lm_head.weight".into(), &[c.vocab, g.width])?)
        };
        let final_norm = r.take("model.norm.weight".into(), &[g.width])?;
        let mut layers = Vec::new();
        let mut cache = 0usize;
        let mut work = mul(c.vocab, g.width)?;
        for (i, &kind) in c.kinds.iter().enumerate() {
            let prefix = format!("model.layers.{i}");
            let a = load_hf_attention(
                file,
                i,
                g,
                c.query_rank,
                Limits {
                    max_weights: limits.max_weights - r.count,
                    ..limits
                },
            )?;
            let ap = format!("{prefix}.self_attn.");
            for (key, t) in file.tensors.iter().filter(|(k, _)| k.starts_with(&ap)) {
                r.used.insert(key.clone());
                r.count = add(r.count, t.shape.iter().try_fold(1usize, |a, &b| mul(a, b))?)?;
            }
            if r.count > r.cap {
                return Err(Error::Limit("MLA checkpoint weights"));
            }
            cache = add(cache, mul(mul(a.row, limits.max_tokens)?, 4)?)?;
            work = add(work, a.work)?;
            let input_norm = r.take(format!("{prefix}.input_layernorm.weight"), &[g.width])?;
            let ff_norm = r.take(
                format!("{prefix}.post_attention_layernorm.weight"),
                &[g.width],
            )?;
            let p = format!("{prefix}.mlp");
            let ff = match kind {
                LayerKind::Dense => {
                    work = add(work, mul(mul(g.width, c.dense_intermediate)?, 3)?)?;
                    FeedForward::Dense(r.expert(&p, g.width, c.dense_intermediate)?)
                }
                LayerKind::Routed => {
                    let router =
                        r.take(format!("{p}.gate.weight"), &[c.routing.experts, g.width])?;
                    let correction = if c.routing.correction {
                        Some(r.take(
                            format!("{p}.gate.e_score_correction_bias"),
                            &[c.routing.experts],
                        )?)
                    } else {
                        None
                    };
                    let experts = (0..c.routing.experts)
                        .map(|i| {
                            r.expert(&format!("{p}.experts.{i}"), g.width, c.expert_intermediate)
                        })
                        .collect::<Result<_>>()?;
                    let shared = if c.shared_experts == 0 {
                        None
                    } else {
                        Some(r.expert(
                            &format!("{p}.shared_experts"),
                            g.width,
                            mul(c.shared_experts, c.expert_intermediate)?,
                        )?)
                    };
                    work = add(
                        work,
                        add(
                            mul(c.routing.experts, g.width)?,
                            mul(
                                mul(g.width, c.expert_intermediate)?,
                                mul(3, add(c.routing.top_k, c.shared_experts)?)?,
                            )?,
                        )?,
                    )?;
                    FeedForward::Routed {
                        router,
                        correction,
                        experts,
                        shared,
                        route: c.routing,
                    }
                }
            };
            layers.push(Layer {
                attention: a,
                input_norm,
                ff_norm,
                ff,
            });
        }
        if cache > limits.max_cache_bytes || work > limits.max_work {
            return Err(Error::Limit("MLA full model budgets"));
        }
        for k in file.tensors.keys() {
            if !r.used.contains(k) {
                return Err(Error::Tensor(k.clone()));
            }
        }
        Ok(Self {
            g,
            vocab: c.vocab,
            embedding,
            output,
            final_norm,
            layers,
            limits,
            activation: c.activation,
            step_work: work,
            weights: r.count,
        })
    }
    pub fn weight_elements(&self) -> usize {
        self.weights
    }
    pub fn session(&self) -> ModelSession<'_> {
        ModelSession {
            model: self,
            caches: self.layers.iter().map(|l| l.attention.session()).collect(),
            position: 0,
        }
    }
}
pub struct ModelSession<'a> {
    model: &'a Model,
    caches: Vec<Session<'a>>,
    position: usize,
}
pub struct Step {
    pub logits: Vec<f32>,
    pub routes: Vec<Vec<usize>>,
}
impl ModelSession<'_> {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn report(&self) -> Result<Vec<CacheReport>> {
        self.caches.iter().map(Session::report).collect()
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            model: self.model,
            caches: self
                .caches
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
        for s in &mut self.caches {
            s.rewind(pos)?;
        }
        self.position = pos;
        Ok(())
    }
    pub fn step(&mut self, token: usize) -> Result<Step> {
        let m = self.model;
        if token >= m.vocab {
            return Err(Error::InvalidToken(token));
        }
        if self.position >= m.limits.max_tokens {
            return Err(Error::Limit("MLA full tokens"));
        }
        let pos = self.position;
        let result = (|| {
            let mut x = m.embedding[token * m.g.width..(token + 1) * m.g.width].to_vec();
            let mut routes = Vec::new();
            for (l, s) in m.layers.iter().zip(&mut self.caches) {
                let a = s.step(&norm(&x, &l.input_norm, m.g.epsilon)?)?;
                for (v, a) in x.iter_mut().zip(a) {
                    *v += a;
                }
                let (ff, route) =
                    l.ff.forward(&norm(&x, &l.ff_norm, m.g.epsilon)?, m.activation)?;
                for (v, f) in x.iter_mut().zip(ff) {
                    *v += f;
                }
                finite(&x)?;
                routes.push(route);
            }
            let logits = project(
                m.output.as_deref().unwrap_or(&m.embedding),
                &norm(&x, &m.final_norm, m.g.epsilon)?,
                m.vocab,
            )?;
            Ok(Step { logits, routes })
        })();
        match result {
            Ok(s) => {
                self.position += 1;
                Ok(s)
            }
            Err(e) => {
                for s in &mut self.caches {
                    s.rewind(pos)?;
                }
                Err(e)
            }
        }
    }
    pub fn prefill(&mut self, tokens: &[usize]) -> Result<Vec<Step>> {
        if add(self.position, tokens.len())? > self.model.limits.max_tokens
            || mul(tokens.len(), self.model.step_work)? > self.model.limits.max_work
        {
            return Err(Error::Limit("MLA full prefill work"));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.model.vocab) {
            return Err(Error::InvalidToken(t));
        }
        let pos = self.position;
        let mut out = Vec::new();
        out.try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        for &t in tokens {
            match self.step(t) {
                Ok(s) => out.push(s),
                Err(e) => {
                    self.rewind(pos)?;
                    return Err(e);
                }
            }
        }
        Ok(out)
    }
}
