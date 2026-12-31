//! Transactional training policy for the native graph tape. Loss scaling
//! is real reverse-mode seed scaling, not multiplication of already
//! computed gradients. Compact parameters retain exact F16/BF16 words;
//! the current CPU graph materializes their rounded F32 values. This is
//! master-weight/compact-storage training with F32 operators, NOT native
//! half-precision graph kernel execution or GPU mixed precision.
use super::*;
use aixr_precision::FloatFormat;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LearningRateSchedule {
    Constant,
    /// Linear warmup from base/warmup_updates to base, then cosine
    /// reaches min_lr_ratio*base at decay_updates after warmup.
    WarmupCosine {
        warmup_updates: u64,
        decay_updates: u64,
        min_lr_ratio: f64,
    },
    StepDecay {
        every_updates: u64,
        factor: f64,
    },
}
impl LearningRateSchedule {
    fn validate(self) -> Result<()> {
        match self {
            Self::Constant => Ok(()),
            Self::WarmupCosine {
                warmup_updates,
                decay_updates,
                min_lr_ratio,
            } if decay_updates > 0
                && warmup_updates.checked_add(decay_updates).is_some()
                && min_lr_ratio.is_finite()
                && (0. ..=1.).contains(&min_lr_ratio) =>
            {
                Ok(())
            }
            Self::StepDecay {
                every_updates,
                factor,
            } if every_updates > 0 && factor.is_finite() && factor > 0. && factor <= 1. => Ok(()),
            _ => Err(invalid("invalid learning-rate schedule")),
        }
    }
    /// Rate for the next logical update given already committed updates.
    /// A cancelled or overflow-skipped batch does not advance this index.
    pub fn rate(self, base: f64, committed: u64) -> Result<f64> {
        self.validate()?;
        if !base.is_finite() || base < 0. {
            return Err(invalid("invalid base learning rate"));
        }
        let ratio = match self {
            Self::Constant => 1.,
            Self::WarmupCosine {
                warmup_updates,
                decay_updates,
                min_lr_ratio,
            } => {
                if committed < warmup_updates {
                    (committed + 1) as f64 / warmup_updates as f64
                } else {
                    let elapsed = (committed - warmup_updates).min(decay_updates);
                    let phase = elapsed as f64 / decay_updates as f64;
                    min_lr_ratio
                        + (1. - min_lr_ratio) * 0.5 * (1. + (std::f64::consts::PI * phase).cos())
                }
            }
            Self::StepDecay {
                every_updates,
                factor,
            } => factor.powf((committed / every_updates) as f64),
        };
        finite_scalar(ratio * base, "scheduled learning rate")
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterStorage {
    Native,
    F16,
    Bf16,
}
impl ParameterStorage {
    fn format(self) -> Option<FloatFormat> {
        match self {
            Self::Native => None,
            Self::F16 => Some(FloatFormat::F16),
            Self::Bf16 => Some(FloatFormat::Bf16),
        }
    }
}
/// Scales are exact powers of two, restricted to finite positive normal
/// F32 values. This prevents rounding of the gradient seed itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LossScaleConfig {
    pub initial_exponent: i16,
    pub min_exponent: i16,
    pub max_exponent: i16,
    pub growth_interval: u64,
    pub growth_exponents: u16,
    pub backoff_exponents: u16,
}
impl LossScaleConfig {
    pub(super) fn validate(self) -> Result<()> {
        if self.min_exponent < -126
            || self.max_exponent > 127
            || self.min_exponent > self.initial_exponent
            || self.initial_exponent > self.max_exponent
            || self.growth_interval == 0
            || self.growth_exponents == 0
            || self.backoff_exponents == 0
        {
            return Err(invalid("invalid dynamic loss scale"));
        }
        Ok(())
    }
}
impl Default for LossScaleConfig {
    fn default() -> Self {
        Self {
            initial_exponent: 16,
            min_exponent: 0,
            max_exponent: 24,
            growth_interval: 2000,
            growth_exponents: 1,
            backoff_exponents: 1,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LossScaleState {
    pub exponent: i16,
    pub consecutive_successes: u64,
    pub skipped_updates: u64,
}
impl LossScaleState {
    pub fn scale(self) -> f64 {
        2_f64.powi(i32::from(self.exponent))
    }
    pub(super) fn success(self, c: LossScaleConfig) -> Result<Self> {
        let streak = self
            .consecutive_successes
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        Ok(if streak == c.growth_interval {
            Self {
                exponent: (i32::from(self.exponent) + i32::from(c.growth_exponents))
                    .min(i32::from(c.max_exponent)) as i16,
                consecutive_successes: 0,
                ..self
            }
        } else {
            Self {
                consecutive_successes: streak,
                ..self
            }
        })
    }
    pub(super) fn overflow(self, c: LossScaleConfig) -> Result<Self> {
        Ok(Self {
            exponent: (i32::from(self.exponent) - i32::from(c.backoff_exponents))
                .max(i32::from(c.min_exponent)) as i16,
            consecutive_successes: 0,
            skipped_updates: self.skipped_updates.checked_add(1).ok_or(Error::Overflow)?,
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainingPolicy {
    pub schedule: LearningRateSchedule,
    pub parameter_storage: ParameterStorage,
    pub loss_scale: Option<LossScaleConfig>,
}
impl Default for TrainingPolicy {
    fn default() -> Self {
        Self {
            schedule: LearningRateSchedule::Constant,
            parameter_storage: ParameterStorage::Native,
            loss_scale: None,
        }
    }
}
impl TrainingPolicy {
    fn validate(self, plan: &GraphGrad) -> Result<()> {
        self.schedule.validate()?;
        if let Some(c) = self.loss_scale {
            c.validate()?;
        }
        if self.parameter_storage != ParameterStorage::Native
            && plan
                .trainable_ids()
                .any(|id| plan.validated.values[id].dtype != FloatType::F32)
        {
            return Err(invalid(
                "compact training parameters require F32 graph/master weights",
            ));
        }
        Ok(())
    }
}

type CompactParameters = BTreeMap<String, Vec<u16>>;
fn compact_parameters(
    parameters: &TensorSet,
    storage: ParameterStorage,
    budget: usize,
) -> Result<CompactParameters> {
    let mut result = BTreeMap::new();
    let Some(format) = storage.format() else {
        return Ok(result);
    };
    let elements = parameters
        .values()
        .try_fold(0usize, |total, p| checked_add(total, p.data.len()))?;
    if checked_mul(elements, 2)? > budget {
        return Err(Error::Limit("compact parameter bytes"));
    }
    for (id, p) in parameters {
        let mut bits = reserve(p.data.len())?;
        for value in &p.data {
            let word = format.encode_f32(value.value() as f32);
            if !format.decode_f32(word).is_finite() {
                return Err(Error::NonFinite(format!("compact parameter {id}")));
            }
            bits.push(word);
        }
        result.insert(id.clone(), bits);
    }
    Ok(result)
}
fn materialize_projection(
    parameters: &TensorSet,
    packed: &CompactParameters,
    storage: ParameterStorage,
) -> Result<Option<TensorSet>> {
    let Some(format) = storage.format() else {
        return Ok(None);
    };
    let mut result = BTreeMap::new();
    for (id, p) in parameters {
        let words = packed
            .get(id)
            .ok_or_else(|| invalid("missing compact parameter"))?;
        if words.len() != p.data.len() {
            return Err(invalid("compact parameter size mismatch"));
        }
        let mut data = reserve(words.len())?;
        data.extend(
            words
                .iter()
                .map(|&w| Scalar::from_value(f64::from(format.decode_f32(w)))),
        );
        result.insert(
            id.clone(),
            TensorData {
                shape: p.shape.clone(),
                dtype: FloatType::F32,
                data,
            },
        );
    }
    Ok(Some(result))
}
fn rate_of(o: GraphOptimizer) -> f64 {
    match o {
        GraphOptimizer::Sgd(c) => c.learning_rate,
        GraphOptimizer::AdamW(c) => c.learning_rate,
    }
}
fn with_rate(o: GraphOptimizer, rate: f64) -> GraphOptimizer {
    match o {
        GraphOptimizer::Sgd(mut c) => {
            c.learning_rate = rate;
            GraphOptimizer::Sgd(c)
        }
        GraphOptimizer::AdamW(mut c) => {
            c.learning_rate = rate;
            GraphOptimizer::AdamW(c)
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecisionStatistics {
    /// Logical storage of native master tensors, not Rust container RSS.
    pub master_payload_bytes: usize,
    pub compact_word_bytes: usize,
    /// F32 materialization for one forward snapshot, if compact is used.
    pub projected_tensor_payload_bytes: usize,
}
#[derive(Debug)]
pub enum ManagedStep {
    Committed {
        report: AccumulatedStep,
        learning_rate: f64,
        scale_before: Option<LossScaleState>,
        scale_after: Option<LossScaleState>,
    },
    /// A nonfinite scaled loss or native gradient skipped the entire logical
    /// step. This does not imply the unscaled mathematical gradient is finite.
    SkippedNonfinite {
        scale_before: LossScaleState,
        scale_after: LossScaleState,
    },
}
#[derive(Debug)]
pub struct ManagedTrainer {
    inner: AccumulatingTrainer,
    policy: TrainingPolicy,
    scale: Option<LossScaleState>,
    packed: CompactParameters,
    compact_budget: usize,
}
impl ManagedTrainer {
    pub fn new(
        plan: GraphGrad,
        parameters: TensorSet,
        config: AccumulationConfig,
        limits: AccumulationLimits,
        policy: TrainingPolicy,
        max_compact_bytes: usize,
    ) -> Result<Self> {
        policy.validate(&plan)?;
        let inner = AccumulatingTrainer::new(plan, parameters, config, limits)?;
        let packed = compact_parameters(
            &inner.parameters,
            policy.parameter_storage,
            max_compact_bytes,
        )?;
        let scale = policy.loss_scale.map(|c| LossScaleState {
            exponent: c.initial_exponent,
            consecutive_successes: 0,
            skipped_updates: 0,
        });
        Ok(Self {
            inner,
            policy,
            scale,
            packed,
            compact_budget: max_compact_bytes,
        })
    }
    pub fn parameters(&self) -> &TensorSet {
        self.inner.parameters()
    }
    pub fn graph(&self) -> &GraphGrad {
        self.inner.graph()
    }
    pub fn steps(&self) -> u64 {
        self.inner.steps()
    }
    pub fn policy(&self) -> TrainingPolicy {
        self.policy
    }
    pub fn scale_state(&self) -> Option<LossScaleState> {
        self.scale
    }
    pub fn adamw_states(&self) -> Option<&BTreeMap<String, AdamWState>> {
        self.inner.adamw_states()
    }
    pub fn compact_words(&self, id: &str) -> Option<&[u16]> {
        self.packed.get(id).map(Vec::as_slice)
    }
    pub fn next_learning_rate(&self) -> Result<f64> {
        self.policy
            .schedule
            .rate(rate_of(self.inner.config.optimizer), self.steps())
    }
    pub fn precision_statistics(&self) -> Result<PrecisionStatistics> {
        let master = self
            .inner
            .parameters
            .values()
            .try_fold(0usize, |total, p| {
                checked_add(total, checked_mul(p.data.len(), p.dtype.byte_size())?)
            })?;
        let compact = self.packed.values().try_fold(0usize, |total, p| {
            checked_add(total, checked_mul(p.len(), 2)?)
        })?;
        Ok(PrecisionStatistics {
            master_payload_bytes: master,
            compact_word_bytes: compact,
            projected_tensor_payload_bytes: checked_mul(compact, 2)?,
        })
    }
    pub fn forward(&self, feed: &TensorSet) -> Result<Forward<'_>> {
        let projection = materialize_projection(
            &self.inner.parameters,
            &self.packed,
            self.policy.parameter_storage,
        )?;
        self.inner
            .forward_with(feed, projection.as_ref().unwrap_or(&self.inner.parameters))
    }
    pub fn step(
        &mut self,
        batches: &[Microbatch<'_>],
        loss: &str,
        cancellation: &TrainingCancellation,
    ) -> Result<ManagedStep> {
        cancellation.check()?;
        let learning_rate = self.next_learning_rate()?;
        let before = self.scale;
        // Compute scalar policy successor before any candidate commit.
        let success = match (before, self.policy.loss_scale) {
            (Some(s), Some(c)) => Some(s.success(c)?),
            (None, None) => None,
            _ => return Err(invalid("loss scale state/config mismatch")),
        };
        let storage = self.policy.parameter_storage;
        let budget = self.compact_budget;
        // Charge compact materialization/packing in addition to the existing
        // logical graph work budget. No claim that this estimates physical RSS.
        let work = self.inner.estimate_step_work(batches.len())?;
        let elements =
            u64::try_from(param_elements(&self.inner.plan)?).map_err(|_| Error::Overflow)?;
        let count = u64::try_from(batches.len()).map_err(|_| Error::Overflow)?;
        let compact_extra = if storage == ParameterStorage::Native {
            0
        } else {
            elements.checked_mul(4).ok_or(Error::Overflow)?
        };
        let scale_extra = if before.is_some() {
            elements
                .checked_mul(3)
                .and_then(|v| v.checked_add(4))
                .and_then(|v| v.checked_mul(count))
                .ok_or(Error::Overflow)?
        } else {
            0
        };
        let total_work = work
            .checked_add(compact_extra)
            .and_then(|v| v.checked_add(scale_extra))
            .ok_or(Error::Overflow)?;
        if total_work > self.inner.limits.max_step_work {
            return Err(Error::Limit("managed training step work"));
        }
        let projection = materialize_projection(&self.inner.parameters, &self.packed, storage)?;
        let mut next_packed = None;
        let result = self.inner.step_internal(
            batches,
            loss,
            cancellation,
            StepPolicy {
                optimizer: with_rate(self.inner.config.optimizer, learning_rate),
                projected: projection.as_ref(),
                loss_scale: before.map(LossScaleState::scale),
            },
            |candidate| {
                next_packed = Some(compact_parameters(candidate, storage, budget)?);
                Ok(())
            },
        );
        match result {
            Ok(mut report) => {
                report.statistics.estimated_step_work = total_work;
                self.packed = next_packed.expect("candidate validated before commit");
                self.scale = success;
                Ok(ManagedStep::Committed {
                    report,
                    learning_rate,
                    scale_before: before,
                    scale_after: success,
                })
            }
            Err(Error::ScaledGradientOverflow) => {
                cancellation.check()?;
                let before = before.ok_or_else(|| invalid("unexpected unscaled overflow"))?;
                let after = before.overflow(
                    self.policy
                        .loss_scale
                        .ok_or_else(|| invalid("missing scale config"))?,
                )?;
                self.scale = Some(after);
                Ok(ManagedStep::SkippedNonfinite {
                    scale_before: before,
                    scale_after: after,
                })
            }
            Err(e) => Err(e),
        }
    }
}
mod checkpoint;
pub(super) mod dataset;
pub use dataset::{
    BatchSample, BatchSource, DatasetConfig, DatasetLimits, DatasetMetrics, DatasetStep,
    DatasetTrainer, InMemorySource, JsonLinesLimits, JsonLinesSource, TailPolicy,
};
