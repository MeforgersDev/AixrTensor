//! Projection-wide native low-rank adaptation. The base model is immutable;
//! adapters are canonical trainable tensors, with analytic VJP through
//! W_eff = W_base + (alpha / rank) B A. This bounded F64 implementation
//! materializes effective weights and dense gradients; it does not claim the
//! peak-memory benefits of a fused factorized GPU backward kernel.
use super::{
    causal_loss_gradient, finite, CausalExample, ClipDecision, EmbeddingMode, NormSummary,
    TrainingLimits,
};
use crate::{add, mul, zeros, Config, Error, LayerWeights, Model, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Projection {
    Query,
    Key,
    Value,
    AttentionOut,
    Gate,
    Up,
    Down,
}
impl Projection {
    pub const ALL: [Self; 7] = [
        Self::Query,
        Self::Key,
        Self::Value,
        Self::AttentionOut,
        Self::Gate,
        Self::Up,
        Self::Down,
    ];
    pub fn dimensions(self, c: &Config) -> Result<(usize, usize)> {
        let d = c.width;
        let k = c.kv_width()?;
        let h = c.hidden;
        Ok(match self {
            Self::Query | Self::AttentionOut => (d, d),
            Self::Key | Self::Value => (k, d),
            Self::Gate | Self::Up => (h, d),
            Self::Down => (d, h),
        })
    }
    fn weights(self, l: &LayerWeights<f64>) -> &[f64] {
        match self {
            Self::Query => &l.query,
            Self::Key => &l.key,
            Self::Value => &l.value,
            Self::AttentionOut => &l.attention_out,
            Self::Gate => &l.gate,
            Self::Up => &l.up,
            Self::Down => &l.down,
        }
    }
    fn weights_mut(self, l: &mut LayerWeights<f64>) -> &mut [f64] {
        match self {
            Self::Query => &mut l.query,
            Self::Key => &mut l.key,
            Self::Value => &mut l.value,
            Self::AttentionOut => &mut l.attention_out,
            Self::Gate => &mut l.gate,
            Self::Up => &mut l.up,
            Self::Down => &mut l.down,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Target {
    pub layer: usize,
    pub projection: Projection,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Adapter {
    pub target: Target,
    pub rank: usize,
    pub alpha: f64,
    /// A: [rank,input]
    pub a: Vec<f64>,
    /// B: [output,rank]
    pub b: Vec<f64>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterSet {
    config: Config,
    adapters: Vec<Adapter>,
    parameter_count: usize,
    materialize_macs: usize,
}
impl AdapterSet {
    /// At most one adapter per layer/projection. Stable canonical ordering.
    pub fn new(config: &Config, mut adapters: Vec<Adapter>) -> Result<Self> {
        config.validate()?;
        if adapters.is_empty() || adapters.len() > mul(config.layers, 7)? {
            return Err(Error::Invalid("adapter count"));
        }
        adapters.sort_unstable_by_key(|a| a.target);
        let mut count = 0;
        let mut macs = 0;
        let mut prev = None;
        for a in &adapters {
            if a.target.layer >= config.layers
                || prev == Some(a.target)
                || a.rank == 0
                || !a.alpha.is_finite()
                || a.alpha <= 0.
            {
                return Err(Error::Invalid("adapter target/rank/alpha"));
            }
            let (out, input) = a.target.projection.dimensions(config)?;
            if a.rank > input.min(out)
                || a.a.len() != mul(a.rank, input)?
                || a.b.len() != mul(out, a.rank)?
            {
                return Err(Error::Shape("adapter factor shape"));
            }
            finite(&a.a)?;
            finite(&a.b)?;
            count = add(count, add(a.a.len(), a.b.len())?)?;
            macs = add(macs, mul(mul(out, input)?, a.rank)?)?;
            if count > config.max_elements {
                return Err(Error::Limit);
            }
            prev = Some(a.target);
        }
        Ok(Self {
            config: config.clone(),
            adapters,
            parameter_count: count,
            materialize_macs: macs,
        })
    }
    pub fn adapters(&self) -> &[Adapter] {
        &self.adapters
    }
    pub fn parameter_count(&self) -> usize {
        self.parameter_count
    }
    pub fn materialize_macs(&self) -> usize {
        self.materialize_macs
    }
    fn compatible(&self, model: &Model<f64>) -> Result<()> {
        if model.config() != &self.config {
            return Err(Error::Shape("adapter base architecture"));
        }
        Ok(())
    }
    /// Native dense logical materialization, caller-given work cap. The base
    /// Model is never mutated; all factor entries were validated on creation.
    pub fn effective_model(&self, base: &Model<f64>, max_macs: usize) -> Result<Model<f64>> {
        self.compatible(base)?;
        if self.materialize_macs > max_macs {
            return Err(Error::Limit);
        }
        let mut weights = base.weights().clone();
        for a in &self.adapters {
            let (out, input) = a.target.projection.dimensions(&self.config)?;
            let scale = a.alpha / a.rank as f64;
            let w = a
                .target
                .projection
                .weights_mut(&mut weights.layers[a.target.layer]);
            for i in 0..out {
                for j in 0..input {
                    let mut delta = 0.;
                    for r in 0..a.rank {
                        delta += a.b[i * a.rank + r] * a.a[r * input + j];
                    }
                    w[i * input + j] += delta * scale;
                }
            }
            finite(w)?;
        }
        Model::new(self.config.clone(), weights)
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterGradient {
    pub target: Target,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
}
#[derive(Debug, Clone)]
pub struct AdapterLossGradient {
    pub loss: f64,
    pub target_count: usize,
    pub gradients: Vec<AdapterGradient>,
    pub materialize_macs: usize,
    pub workspace_bound_elements: usize,
    pub mac_bound: usize,
}
/// Native exact low-rank gradients; base projection matrices, embeddings
/// and norms remain frozen. Exposes the actual work/memory bound, not a
/// misleading inference-only adapter size estimate.
pub fn adapter_loss_gradient(
    base: &Model<f64>,
    adapters: &AdapterSet,
    batch: &[CausalExample],
    mode: EmbeddingMode,
    limits: TrainingLimits,
) -> Result<AdapterLossGradient> {
    adapters.compatible(base)?;
    let extra_work = mul(3, adapters.materialize_macs)?;
    let extra_workspace = mul(8, adapters.parameter_count)?;
    let reduced = TrainingLimits {
        max_step_macs: limits
            .max_step_macs
            .checked_sub(extra_work)
            .ok_or(Error::Limit)?,
        max_workspace_elements: limits
            .max_workspace_elements
            .checked_sub(extra_workspace)
            .ok_or(Error::Limit)?,
        ..limits
    };
    // Validate entire batch and combined dense/sparse work before copying any
    // base weights. The effective model shares exactly the same geometry.
    super::preflight(base, batch, reduced, mode)?;
    let effective = adapters.effective_model(base, limits.max_step_macs)?;
    let full = causal_loss_gradient(&effective, batch, mode, reduced)?;
    let mut gradients = Vec::new();
    gradients
        .try_reserve_exact(adapters.adapters.len())
        .map_err(|_| Error::Allocation)?;
    for a in &adapters.adapters {
        let (out, input) = a.target.projection.dimensions(&adapters.config)?;
        let d_w = a
            .target
            .projection
            .weights(&full.parameters.layers[a.target.layer]);
        let scale = a.alpha / a.rank as f64;
        let mut d_a = zeros(a.a.len())?;
        let mut d_b = zeros(a.b.len())?;
        // dA = scale * B^T dW; dB = scale * dW A^T.
        for i in 0..out {
            for j in 0..input {
                let g = d_w[i * input + j] * scale;
                for r in 0..a.rank {
                    d_a[r * input + j] += a.b[i * a.rank + r] * g;
                    d_b[i * a.rank + r] += a.a[r * input + j] * g;
                }
            }
        }
        finite(&d_a)?;
        finite(&d_b)?;
        gradients.push(AdapterGradient {
            target: a.target,
            a: d_a,
            b: d_b,
        });
    }
    Ok(AdapterLossGradient {
        loss: full.loss,
        target_count: full.target_count,
        gradients,
        materialize_macs: adapters.materialize_macs,
        workspace_bound_elements: add(extra_workspace, full.workspace_bound_elements)?,
        mac_bound: add(extra_work, full.mac_bound)?,
    })
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdapterStep {
    pub loss: f64,
    pub target_count: usize,
    pub clip: ClipDecision,
    pub parameters: usize,
    pub step: u64,
}
/// Native low-rank AdamW state; exactly two moment slots per factor element.
/// Effective matrices and gradients are scratch, never persistent optimizer
/// parameters. State is committed only after all candidates pass validation.
#[derive(Debug)]
pub struct AdapterTrainer<'a> {
    base: &'a Model<f64>,
    mode: EmbeddingMode,
    adapters: AdapterSet,
    optimizer: super::Optimizer,
    clip: Option<f64>,
    limits: TrainingLimits,
    step: u64,
    first: Vec<f64>,
    second: Vec<f64>,
}
impl<'a> AdapterTrainer<'a> {
    pub fn new(
        base: &'a Model<f64>,
        mode: EmbeddingMode,
        adapters: AdapterSet,
        optimizer: super::Optimizer,
        clip: Option<f64>,
        limits: TrainingLimits,
    ) -> Result<Self> {
        adapters.compatible(base)?;
        super::validate_mode(base, mode)?;
        optimizer.validate()?;
        NormSummary::default().clip(clip)?;
        let n = adapters.parameter_count;
        if mul(n, 8)? > limits.max_workspace_elements {
            return Err(Error::Limit);
        }
        let (first, second) = match optimizer {
            super::Optimizer::Sgd { .. } => (Vec::new(), Vec::new()),
            super::Optimizer::AdamW { .. } => (zeros(n)?, zeros(n)?),
        };
        Ok(Self {
            base,
            mode,
            adapters,
            optimizer,
            clip,
            limits,
            step: 0,
            first,
            second,
        })
    }
    pub fn adapters(&self) -> &AdapterSet {
        &self.adapters
    }
    pub fn moments(&self) -> (&[f64], &[f64]) {
        (&self.first, &self.second)
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    pub fn train_step(&mut self, batch: &[CausalExample]) -> Result<AdapterStep> {
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        if step > self.limits.max_steps {
            return Err(Error::Limit);
        }
        let reduced = TrainingLimits {
            max_step_macs: self
                .limits
                .max_step_macs
                .checked_sub(self.adapters.materialize_macs)
                .ok_or(Error::Limit)?,
            ..self.limits
        };
        let g = adapter_loss_gradient(self.base, &self.adapters, batch, self.mode, reduced)?;
        let mut summary = NormSummary::default();
        for g in &g.gradients {
            summary = summary
                .merge(NormSummary::from_slice(&g.a)?)?
                .merge(NormSummary::from_slice(&g.b)?)?;
        }
        let clip = summary.clip(self.clip)?;
        let mut candidate = self.adapters.adapters.clone();
        let mut first = self.first.clone();
        let mut second = self.second.clone();
        let mut at = 0;
        for (a, g) in candidate.iter_mut().zip(&g.gradients) {
            for (param, grad) in [(&mut a.a, &g.a), (&mut a.b, &g.b)] {
                for (w, &g) in param.iter_mut().zip(grad) {
                    let g = g * clip.scale;
                    match self.optimizer {
                        super::Optimizer::Sgd {
                            learning_rate,
                            weight_decay,
                        } => *w = *w * (1. - learning_rate * weight_decay) - learning_rate * g,
                        super::Optimizer::AdamW {
                            learning_rate,
                            beta1,
                            beta2,
                            epsilon,
                            weight_decay,
                        } => {
                            first[at] = beta1 * first[at] + (1. - beta1) * g;
                            second[at] = beta2 * second[at] + (1. - beta2) * (g * g);
                            let m = first[at] / (1. - beta1.powf(step as f64));
                            let v = second[at] / (1. - beta2.powf(step as f64));
                            if !v.is_finite() || v < 0. {
                                return Err(Error::Nonfinite);
                            }
                            *w = *w * (1. - learning_rate * weight_decay)
                                - learning_rate * m / (v.sqrt() + epsilon);
                        }
                    }
                    at = add(at, 1)?;
                }
            }
        }
        finite(&first)?;
        finite(&second)?;
        let candidate = AdapterSet::new(&self.adapters.config, candidate)?;
        // Ensure every new effective weight is still finite before commit.
        candidate.effective_model(self.base, self.adapters.materialize_macs)?;
        self.adapters = candidate;
        self.first = first;
        self.second = second;
        self.step = step;
        Ok(AdapterStep {
            loss: g.loss,
            target_count: g.target_count,
            clip,
            parameters: at,
            step,
        })
    }
}
