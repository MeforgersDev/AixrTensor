use super::{
    causal_loss_gradient, count, finite, slices, slices_mut, validate_mode, zero_weights,
    CausalExample, EmbeddingMode, TrainingLimits,
};
use crate::{add, mul, zeros, Config, Error, Model, Result, Weights};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Optimizer {
    Sgd {
        learning_rate: f64,
        weight_decay: f64,
    },
    AdamW {
        learning_rate: f64,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
        weight_decay: f64,
    },
}
impl Optimizer {
    pub(super) fn validate(self) -> Result<()> {
        let (lr, decay) = match self {
            Self::Sgd {
                learning_rate,
                weight_decay,
            } => (learning_rate, weight_decay),
            Self::AdamW {
                learning_rate,
                beta1,
                beta2,
                epsilon,
                weight_decay,
            } => {
                if !(0.0..1.0).contains(&beta1)
                    || !(0.0..1.0).contains(&beta2)
                    || !epsilon.is_finite()
                    || epsilon <= 0.
                {
                    return Err(Error::Invalid("AdamW hyperparameters"));
                }
                (learning_rate, weight_decay)
            }
        };
        if !lr.is_finite() || lr <= 0. || !decay.is_finite() || decay < 0. || lr * decay > 1. {
            return Err(Error::Invalid("optimizer learning rate/weight decay"));
        }
        Ok(())
    }
}
/// Rank-local L2 summary. The scale/sum-of-squares representation avoids
/// overflowing intermediate squared values, and can be merged without
/// gathering gradients. A distributed transport must independently guarantee
/// every rank participates and applies the same result before updating.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormSummary {
    scale: f64,
    sum_squares: f64,
    nonfinite: bool,
    elements: usize,
}
impl Default for NormSummary {
    fn default() -> Self {
        Self {
            scale: 0.,
            sum_squares: 0.,
            nonfinite: false,
            elements: 0,
        }
    }
}
impl NormSummary {
    pub fn from_slice(x: &[f64]) -> Result<Self> {
        let mut s = Self::default();
        for &v in x {
            s.elements = add(s.elements, 1)?;
            let a = v.abs();
            if !a.is_finite() {
                s.nonfinite = true;
                continue;
            }
            if a == 0. {
                continue;
            }
            if a > s.scale {
                s.sum_squares = 1. + s.sum_squares * (s.scale / a).powi(2);
                s.scale = a;
            } else {
                s.sum_squares += (a / s.scale).powi(2);
            }
        }
        Ok(s)
    }
    pub fn merge(self, other: Self) -> Result<Self> {
        let scale = self.scale.max(other.scale);
        let sum_squares = if scale == 0. {
            0.
        } else {
            self.sum_squares * (self.scale / scale).powi(2)
                + other.sum_squares * (other.scale / scale).powi(2)
        };
        if !sum_squares.is_finite() {
            return Err(Error::Nonfinite);
        }
        Ok(Self {
            scale,
            sum_squares,
            nonfinite: self.nonfinite || other.nonfinite,
            elements: add(self.elements, other.elements)?,
        })
    }
    pub fn elements(self) -> usize {
        self.elements
    }
    pub fn nonfinite(self) -> bool {
        self.nonfinite
    }
    /// If any rank is nonfinite the caller cannot obtain an update scale.
    /// Clipping stays stable even if the unscaled norm exceeds F64::MAX.
    pub fn clip(self, maximum: Option<f64>) -> Result<ClipDecision> {
        if self.nonfinite {
            return Err(Error::Nonfinite);
        }
        if maximum.is_some_and(|v| !v.is_finite() || v <= 0.) {
            return Err(Error::Invalid("clip maximum"));
        }
        let root = self.sum_squares.sqrt();
        let norm = self.scale * root;
        let scale = match maximum {
            Some(m) if norm > m => (m / self.scale) / root,
            _ if norm.is_finite() => 1.,
            _ => return Err(Error::Nonfinite),
        };
        // A nonzero mathematical clipping factor can underflow below F64;
        // reject rather than silently discard all gradient information.
        if !scale.is_finite() || scale <= 0. {
            return Err(Error::Nonfinite);
        }
        Ok(ClipDecision {
            unclipped_norm: norm,
            scale,
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipDecision {
    /// May be +infinity for a representable clipped update with an
    /// unrepresentable unscaled norm; never silently treated as finite.
    pub unclipped_norm: f64,
    pub scale: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepMetrics {
    pub step: u64,
    pub loss: f64,
    pub scored_tokens: usize,
    pub clip: ClipDecision,
    pub canonical_parameters: usize,
    pub workspace_bound_elements: usize,
    pub mac_bound: usize,
}
#[derive(Debug)]
pub struct CausalTrainer {
    model: Model<f64>,
    mode: EmbeddingMode,
    optimizer: Optimizer,
    clip: Option<f64>,
    limits: TrainingLimits,
    first: Vec<f64>,
    second: Vec<f64>,
    step: u64,
}
impl CausalTrainer {
    pub fn new(
        model: Model<f64>,
        mode: EmbeddingMode,
        optimizer: Optimizer,
        clip: Option<f64>,
        limits: TrainingLimits,
    ) -> Result<Self> {
        validate_mode(&model, mode)?;
        optimizer.validate()?;
        NormSummary::default().clip(clip)?;
        let n = count(model.weights(), mode)?;
        // State plus canonical parameter storage. Full per-step workspace
        // preflight additionally accounts for candidate and tape.
        if mul(8, count(model.weights(), EmbeddingMode::Untied)?)? > limits.max_workspace_elements {
            return Err(Error::Limit);
        }
        let (first, second) = match optimizer {
            Optimizer::Sgd { .. } => (Vec::new(), Vec::new()),
            Optimizer::AdamW { .. } => (zeros(n)?, zeros(n)?),
        };
        Ok(Self {
            model,
            mode,
            optimizer,
            clip,
            limits,
            first,
            second,
            step: 0,
        })
    }
    pub fn model(&self) -> &Model<f64> {
        &self.model
    }
    pub fn mode(&self) -> EmbeddingMode {
        self.mode
    }
    pub fn optimizer(&self) -> Optimizer {
        self.optimizer
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    pub fn moments(&self) -> (&[f64], &[f64]) {
        (&self.first, &self.second)
    }
    pub fn loss_gradient(&self, batch: &[CausalExample]) -> Result<super::LossGradient> {
        causal_loss_gradient(&self.model, batch, self.mode, self.limits)
    }
    /// Atomic update: no field changes until all candidate parameters and
    /// optimizer state pass finite checks and model validation.
    pub fn train_step(&mut self, batch: &[CausalExample]) -> Result<StepMetrics> {
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        if step > self.limits.max_steps {
            return Err(Error::Limit);
        }
        let g = self.loss_gradient(batch)?;
        let grads = slices(&g.parameters, self.mode);
        let summary = grads.iter().try_fold(NormSummary::default(), |a, g| {
            a.merge(NormSummary::from_slice(g)?)
        })?;
        let clip = summary.clip(self.clip)?;
        let mut weights = self.model.weights().clone();
        let mut first = self.first.clone();
        let mut second = self.second.clone();
        let mut at = 0;
        let corrections = match self.optimizer {
            Optimizer::Sgd { .. } => (1., 1.),
            Optimizer::AdamW { beta1, beta2, .. } => {
                (1. - beta1.powf(step as f64), 1. - beta2.powf(step as f64))
            }
        };
        for (ws, gs) in slices_mut(&mut weights, self.mode).into_iter().zip(grads) {
            for (w, &g) in ws.iter_mut().zip(gs) {
                let g = g * clip.scale;
                match self.optimizer {
                    Optimizer::Sgd {
                        learning_rate,
                        weight_decay,
                    } => {
                        *w = *w * (1. - learning_rate * weight_decay) - learning_rate * g;
                    }
                    Optimizer::AdamW {
                        learning_rate,
                        beta1,
                        beta2,
                        epsilon,
                        weight_decay,
                    } => {
                        first[at] = beta1 * first[at] + (1. - beta1) * g;
                        second[at] = beta2 * second[at] + (1. - beta2) * (g * g);
                        let m = first[at] / corrections.0;
                        let v = second[at] / corrections.1;
                        if !v.is_finite() || v < 0. {
                            return Err(Error::Nonfinite);
                        }
                        *w = *w * (1. - learning_rate * weight_decay)
                            - learning_rate * m / (v.sqrt() + epsilon);
                    }
                }
                at = add(at, 1)?;
            }
            finite(ws)?;
        }
        finite(&first)?;
        finite(&second)?;
        if self.mode == EmbeddingMode::Tied {
            weights.output.clone_from(&weights.embedding);
        }
        let candidate = Model::new(self.model.config().clone(), weights)?;
        self.model = candidate;
        self.step = step;
        self.first = first;
        self.second = second;
        Ok(StepMetrics {
            step,
            loss: g.loss,
            scored_tokens: g.target_count,
            clip,
            canonical_parameters: at,
            workspace_bound_elements: g.workspace_bound_elements,
            mac_bound: g.mac_bound,
        })
    }
    /// Bounded data-only checkpoint bytes; FNV checksum detects accidental
    /// corruption, not authenticity. No executable metadata is interpreted.
    pub fn checkpoint(&self) -> Result<Vec<u8>> {
        let mut w = Writer {
            data: Vec::new(),
            limit: self.limits.max_checkpoint_bytes,
        };
        w.bytes(MAGIC)?;
        let c = self.model.config();
        for extent in [
            c.vocab,
            c.width,
            c.layers,
            c.query_heads,
            c.kv_heads,
            c.hidden,
            c.max_sequence,
            c.max_elements,
        ] {
            w.usize(extent)?;
        }
        w.scalar(c.rope_base)?;
        w.scalar(c.epsilon)?;
        w.u64(match self.mode {
            EmbeddingMode::Untied => 0,
            EmbeddingMode::Tied => 1,
        })?;
        match self.optimizer {
            Optimizer::Sgd {
                learning_rate,
                weight_decay,
            } => {
                w.u64(0)?;
                w.scalar(learning_rate)?;
                w.scalar(weight_decay)?;
            }
            Optimizer::AdamW {
                learning_rate,
                beta1,
                beta2,
                epsilon,
                weight_decay,
            } => {
                w.u64(1)?;
                for x in [learning_rate, beta1, beta2, epsilon, weight_decay] {
                    w.scalar(x)?;
                }
            }
        }
        match self.clip {
            None => w.u64(0)?,
            Some(x) => {
                w.u64(1)?;
                w.scalar(x)?;
            }
        }
        w.u64(self.step)?;
        w.usize(count(self.model.weights(), self.mode)?)?;
        for s in slices(self.model.weights(), self.mode) {
            for &v in s {
                w.scalar(v)?;
            }
        }
        for s in [&self.first, &self.second] {
            for &v in s {
                w.scalar(v)?;
            }
        }
        let hash = checksum(&w.data);
        w.u64(hash)?;
        Ok(w.data)
    }
    /// The caller supplies the expected architecture/weight budget and new
    /// process limits. No allocation from untrusted checkpoint extents.
    pub fn restore(expected: &Config, data: &[u8], limits: TrainingLimits) -> Result<Self> {
        expected.validate()?;
        if data.len() > limits.max_checkpoint_bytes {
            return Err(Error::Limit);
        }
        let end = data
            .len()
            .checked_sub(8)
            .ok_or(Error::Invalid("short checkpoint"))?;
        let (payload, tail) = data.split_at(end);
        let claimed = u64::from_le_bytes(tail.try_into().map_err(|_| Error::Invalid("checksum"))?);
        if claimed != checksum(payload) {
            return Err(Error::Invalid("checkpoint checksum"));
        }
        let mut r = Reader {
            data: payload,
            at: 0,
        };
        if r.bytes(8)? != MAGIC {
            return Err(Error::Invalid("checkpoint format"));
        }
        for extent in [
            expected.vocab,
            expected.width,
            expected.layers,
            expected.query_heads,
            expected.kv_heads,
            expected.hidden,
            expected.max_sequence,
            expected.max_elements,
        ] {
            if r.usize()? != extent {
                return Err(Error::Shape("checkpoint architecture"));
            }
        }
        if r.scalar()?.to_bits() != expected.rope_base.to_bits()
            || r.scalar()?.to_bits() != expected.epsilon.to_bits()
        {
            return Err(Error::Shape("checkpoint numeric architecture"));
        }
        let mode = match r.u64()? {
            0 => EmbeddingMode::Untied,
            1 => EmbeddingMode::Tied,
            _ => return Err(Error::Invalid("embedding mode")),
        };
        let optimizer = match r.u64()? {
            0 => Optimizer::Sgd {
                learning_rate: r.scalar()?,
                weight_decay: r.scalar()?,
            },
            1 => Optimizer::AdamW {
                learning_rate: r.scalar()?,
                beta1: r.scalar()?,
                beta2: r.scalar()?,
                epsilon: r.scalar()?,
                weight_decay: r.scalar()?,
            },
            _ => return Err(Error::Invalid("optimizer kind")),
        };
        optimizer.validate()?;
        let clip = match r.u64()? {
            0 => None,
            1 => Some(r.scalar()?),
            _ => return Err(Error::Invalid("clip flag")),
        };
        NormSummary::default().clip(clip)?;
        let step = r.u64()?;
        if step > limits.max_steps {
            return Err(Error::Limit);
        }
        let d = expected.width;
        let k = expected.kv_width()?;
        let h = expected.hidden;
        let per = add(
            add(mul(2, d)?, mul(2, mul(d, d)?)?)?,
            add(mul(2, mul(k, d)?)?, mul(3, mul(h, d)?)?)?,
        )?;
        let physical = add(
            add(mul(2, mul(expected.vocab, d)?)?, d)?,
            mul(per, expected.layers)?,
        )?;
        let n = if mode == EmbeddingMode::Tied {
            physical - mul(expected.vocab, d)?
        } else {
            physical
        };
        if mul(8, physical)? > limits.max_workspace_elements {
            return Err(Error::Limit);
        }
        if r.usize()? != n {
            return Err(Error::Shape("checkpoint parameter count"));
        }
        let slots = match optimizer {
            Optimizer::Sgd { .. } => 1,
            Optimizer::AdamW { .. } => 3,
        };
        if payload.len() - r.at != mul(8, mul(n, slots)?)? {
            return Err(Error::Shape("checkpoint payload length"));
        }
        let mut weights: Weights<f64> = zero_weights(expected)?;
        for s in slices_mut(&mut weights, mode) {
            for v in s {
                *v = r.scalar()?;
            }
        }
        if mode == EmbeddingMode::Tied {
            weights.output.clone_from(&weights.embedding);
        }
        let (mut first, mut second) = if slots == 3 {
            (zeros(n)?, zeros(n)?)
        } else {
            (Vec::new(), Vec::new())
        };
        for s in [&mut first, &mut second] {
            for v in s {
                *v = r.scalar()?;
            }
        }
        if second.iter().any(|v| *v < 0.) {
            return Err(Error::Invalid("negative second moment"));
        }
        if r.at != payload.len() {
            return Err(Error::Invalid("trailing checkpoint bytes"));
        }
        Ok(Self {
            model: Model::new(expected.clone(), weights)?,
            mode,
            optimizer,
            clip,
            limits,
            first,
            second,
            step,
        })
    }
}
const MAGIC: &[u8; 8] = b"AXCLM001";
fn checksum(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}
struct Writer {
    data: Vec<u8>,
    limit: usize,
}
impl Writer {
    fn bytes(&mut self, b: &[u8]) -> Result<()> {
        if add(self.data.len(), b.len())? > self.limit {
            return Err(Error::Limit);
        }
        self.data
            .try_reserve(b.len())
            .map_err(|_| Error::Allocation)?;
        self.data.extend_from_slice(b);
        Ok(())
    }
    fn u64(&mut self, v: u64) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }
    fn usize(&mut self, v: usize) -> Result<()> {
        self.u64(u64::try_from(v).map_err(|_| Error::Overflow)?)
    }
    fn scalar(&mut self, v: f64) -> Result<()> {
        if !v.is_finite() {
            return Err(Error::Nonfinite);
        }
        self.u64(v.to_bits())
    }
}
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}
impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = add(self.at, n)?;
        let b = self
            .data
            .get(self.at..end)
            .ok_or(Error::Invalid("truncated checkpoint"))?;
        self.at = end;
        Ok(b)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.bytes(8)?
                .try_into()
                .map_err(|_| Error::Invalid("checkpoint scalar"))?,
        ))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::Overflow)
    }
    fn scalar(&mut self) -> Result<f64> {
        let v = f64::from_bits(self.u64()?);
        if !v.is_finite() {
            return Err(Error::Nonfinite);
        }
        Ok(v)
    }
}
