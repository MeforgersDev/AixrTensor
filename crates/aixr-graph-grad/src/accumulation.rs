//! Native CPU graph training across a bounded logical batch. A new Tape is
//! recorded and dropped for every microbatch; parameter and optimizer state
//! are changed exactly once, after the complete weighted mean objective has
//! been differentiated, clipped and validated. No external runtime is used.
use super::*;
use aixr_autograd::{AdamW, AdamWConfig, AdamWState};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

mod policy;
mod state;
mod window;
pub use policy::{
    BatchSample, BatchSource, DatasetConfig, DatasetLimits, DatasetMetrics, DatasetStep,
    DatasetTrainer, InMemorySource, JsonLinesLimits, JsonLinesSource, LearningRateSchedule,
    LossScaleConfig, LossScaleState, ManagedStep, ManagedTrainer, ParameterStorage,
    PrecisionStatistics, TailPolicy, TrainingPolicy,
};
pub use window::{
    CheckpointEntry, CheckpointPolicy, CheckpointRanking, CheckpointVault, DistributedConfig,
    DistributedStatistics, DistributedStep, GroupAlgorithm, GroupSlot, HalfAppend,
    HalfExecutionLimits, HalfStatistics, HalfWindowTrainer, ParameterGroup, WindowConfig,
    WindowDatasetProgress, WindowDatasetTrainer, WindowDatasetUpdate, WindowProgress,
    WindowTrainer,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GraphOptimizer {
    Sgd(SgdConfig),
    AdamW(AdamWConfig),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccumulationConfig {
    pub optimizer: GraphOptimizer,
    /// One L2 norm across all connected parameter gradients, before decay.
    pub clip_global_norm: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccumulationLimits {
    pub max_microbatches: usize,
    /// Conservative logical work units, not hardware operations.
    pub max_step_work: u64,
    /// Persistent first- and second-moment elements; not process RSS.
    pub max_optimizer_state_elements: usize,
}
impl Default for AccumulationLimits {
    fn default() -> Self {
        Self {
            max_microbatches: 64,
            max_step_work: 32_000_000_000,
            max_optimizer_state_elements: 8_388_608,
        }
    }
}

/// Each graph loss must be a scalar. A strictly positive relative weight
/// determines its contribution to the logical batch average. For example,
/// use sample counts for averaging unequal effective batch sizes. The
/// static graph's declared shapes still apply to every feed.
#[derive(Debug, Clone, Copy)]
pub struct Microbatch<'a> {
    pub feed: &'a TensorSet,
    pub weight: f64,
}

/// Cancellation is cooperative at microbatch / optimizer-parameter
/// boundaries. A request before the final commit check prevents the entire
/// logical step from committing. It cannot interrupt an individual kernel.
#[derive(Debug, Clone, Default)]
pub struct TrainingCancellation(Arc<AtomicBool>);
impl TrainingCancellation {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccumulationStatistics {
    pub microbatches: usize,
    pub reverse_passes: usize,
    /// Largest Tape node count during one microbatch, not peak bytes.
    pub peak_tape_nodes: usize,
    pub parameter_elements: usize,
    pub optimizer_state_elements: usize,
    pub estimated_step_work: u64,
}

#[derive(Debug)]
pub struct AccumulatedStep {
    pub step: u64,
    pub loss: f64,
    /// Positive infinity denotes a finite-entry norm exceeding the F64
    /// range. A requested clip is still computed in scaled space.
    pub unclipped_gradient_norm: f64,
    /// Rounded reporting coefficient. When it is subnormal or zero, actual
    /// clipping uses normalized tensor arithmetic instead of this rounded
    /// scalar, so a representable clipped component is not lost.
    pub gradient_scale: f64,
    /// Weighted native gradients accumulated in F64 before clipping and
    /// optimizer dtype conversion. Disconnected parameters stay None.
    pub gradients: BTreeMap<String, Option<Tensor>>,
    pub statistics: AccumulationStatistics,
}

#[derive(Debug, Clone)]
enum OptimizerState {
    Sgd,
    AdamW(BTreeMap<String, AdamWState>),
}

/// Independent optimizer slots follow parameter identity, not shape.
/// A missing gradient does not apply weight decay or advance its AdamW
/// counter. Connected zero gradients follow normal optimizer semantics.
#[derive(Debug)]
pub struct AccumulatingTrainer {
    plan: GraphGrad,
    parameters: TensorSet,
    config: AccumulationConfig,
    limits: AccumulationLimits,
    optimizer: OptimizerState,
    steps: u64,
}

fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn param_elements(plan: &GraphGrad) -> Result<usize> {
    plan.trainable_ids().try_fold(0, |total, id| {
        checked_add(total, plan.validated.values[id].elements)
    })
}
fn state_elements(plan: &GraphGrad, optimizer: GraphOptimizer) -> Result<usize> {
    match optimizer {
        GraphOptimizer::Sgd(_) => Ok(0),
        GraphOptimizer::AdamW(_) => checked_mul(param_elements(plan)?, 2),
    }
}
fn validate_config(
    plan: &GraphGrad,
    config: AccumulationConfig,
    limits: AccumulationLimits,
) -> Result<()> {
    if limits.max_microbatches == 0 || limits.max_step_work == 0 {
        return Err(invalid("positive accumulation limits required"));
    }
    if config
        .clip_global_norm
        .is_some_and(|n| !n.is_finite() || n <= 0.0)
    {
        return Err(invalid("positive finite gradient norm threshold required"));
    }
    if state_elements(plan, config.optimizer)? > limits.max_optimizer_state_elements {
        return Err(Error::Limit("optimizer state elements"));
    }
    if let GraphOptimizer::Sgd(config) = config.optimizer {
        config.optimizer()?;
    }
    Ok(())
}

fn finite_scalar(v: f64, id: &'static str) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::NonFinite(id.into()))
    }
}

/// The relative weights are normalized in scaled space, so e.g. two
/// f64::MAX weights yield equal contributions instead of an overflowing sum.
/// Reject underflow to zero: a positive microbatch must contribute.
fn normalized_weights(batches: &[Microbatch<'_>]) -> Result<Vec<f64>> {
    let mut max: f64 = 0.;
    for batch in batches {
        let w = batch.weight;
        if !w.is_finite() || w <= 0. {
            return Err(invalid("microbatch weight must be finite and positive"));
        }
        max = max.max(w);
    }
    let mut weights = reserve(batches.len())?;
    let mut sum = 0.;
    for batch in batches {
        let scaled = batch.weight / max;
        if scaled == 0. {
            return Err(invalid("microbatch weight ratio underflow"));
        }
        weights.push(scaled);
        sum += scaled;
    }
    finite_scalar(sum, "weight sum")?;
    for weight in &mut weights {
        *weight /= sum;
        if *weight == 0. {
            return Err(invalid("normalized microbatch weight underflow"));
        }
    }
    Ok(weights)
}

/// Stable sum of squares in a common scale. Avoids overflow and
/// underflow from squaring raw finite gradient values. Unlike an ordinary
/// unscaled norm, it also permits clipping when the true norm is larger
/// than f64::MAX.
#[derive(Debug, Clone, Copy)]
struct Norm {
    peak: f64,
    relative_squares: f64,
}
impl Norm {
    fn new() -> Self {
        Self {
            peak: 0.,
            relative_squares: 0.,
        }
    }
    fn add(&mut self, value: f64) -> Result<()> {
        let value = finite_scalar(value, "global gradient norm input")?.abs();
        if value == 0. {
            return Ok(());
        }
        if self.peak < value {
            let relative = self.peak / value;
            self.relative_squares = self.relative_squares * relative * relative + 1.;
            self.peak = value;
        } else {
            let relative = value / self.peak;
            self.relative_squares += relative * relative;
        }
        finite_scalar(self.relative_squares, "scaled gradient squared sum")?;
        Ok(())
    }
    fn norm(self) -> f64 {
        self.peak * self.relative_squares.sqrt()
    }
    fn coefficient(self, limit: Option<f64>) -> Result<f64> {
        match limit {
            None => {
                finite_scalar(self.norm(), "global gradient norm")?;
                Ok(1.)
            }
            Some(_) if self.peak == 0. => Ok(1.),
            Some(limit) => Ok((limit / self.peak / self.relative_squares.sqrt()).min(1.)),
        }
    }
    fn apply(self, gradient: &Tensor, scale: f64, limit: Option<f64>) -> Result<Tensor> {
        if scale >= 1. {
            return Ok(gradient.clone());
        }
        if scale >= f64::MIN_POSITIVE {
            return Ok(ops::mul(gradient, &Tensor::full(&[], DType::F64, scale)?)?);
        }
        // A positive clip coefficient can round to a subnormal (or zero)
        // even when its product with a large gradient is representable.
        // Divide by peak then sqrt(sum) before multiplying by the limit.
        let limit = limit.ok_or_else(|| invalid("missing norm clipping threshold"))?;
        let normalized = ops::div(gradient, &Tensor::full(&[], DType::F64, self.peak)?)?;
        let direction = ops::div(
            &normalized,
            &Tensor::full(&[], DType::F64, self.relative_squares.sqrt())?,
        )?;
        Ok(ops::mul(
            &direction,
            &Tensor::full(&[], DType::F64, limit)?,
        )?)
    }
}

struct StepPolicy<'a> {
    optimizer: GraphOptimizer,
    projected: Option<&'a TensorSet>,
    loss_scale: Option<f64>,
}

impl AccumulatingTrainer {
    pub fn new(
        plan: GraphGrad,
        parameters: TensorSet,
        config: AccumulationConfig,
        limits: AccumulationLimits,
    ) -> Result<Self> {
        validate_config(&plan, config, limits)?;
        plan.validate_parameters(&parameters)?;
        let parameters = parameters
            .into_iter()
            .map(|(id, data)| Ok((id, to_data(&from_data(&data)?)?)))
            .collect::<Result<TensorSet>>()?;
        let optimizer = match config.optimizer {
            GraphOptimizer::Sgd(_) => OptimizerState::Sgd,
            GraphOptimizer::AdamW(config) => {
                let mut states = BTreeMap::new();
                for (id, parameter) in &parameters {
                    let optimizer = AdamW::new(&from_data(parameter)?, config)?;
                    states.insert(id.clone(), optimizer.state().clone());
                }
                OptimizerState::AdamW(states)
            }
        };
        Ok(Self {
            plan,
            parameters,
            config,
            limits,
            optimizer,
            steps: 0,
        })
    }
    pub fn parameters(&self) -> &TensorSet {
        &self.parameters
    }
    pub fn graph(&self) -> &GraphGrad {
        &self.plan
    }
    pub fn config(&self) -> AccumulationConfig {
        self.config
    }
    pub fn steps(&self) -> u64 {
        self.steps
    }
    pub fn adamw_states(&self) -> Option<&BTreeMap<String, AdamWState>> {
        match &self.optimizer {
            OptimizerState::AdamW(states) => Some(states),
            OptimizerState::Sgd => None,
        }
    }

    pub fn forward(&self, feed: &TensorSet) -> Result<Forward<'_>> {
        self.forward_with(feed, &self.parameters)
    }

    fn forward_with(&self, feed: &TensorSet, parameters: &TensorSet) -> Result<Forward<'_>> {
        self.plan.validate_feed(feed)?;
        let mut external = parameters.clone();
        for (id, value) in feed {
            if external.insert(id.clone(), value.clone()).is_some() {
                return Err(invalid(format!("feed overrides trainable {id}")));
            }
        }
        self.plan.forward(&external)
    }

    /// Aggregate preflight charges each actual forward/reverse sweep even
    /// when no trainable dependency exists. Parameter overhead includes
    /// gradient widening, weighting and accumulation per microbatch plus
    /// clipping, canonicalization and optimizer passes at commit.
    pub fn estimate_step_work(&self, microbatches: usize) -> Result<u64> {
        if microbatches == 0 {
            return Err(invalid("empty logical batch"));
        }
        if microbatches > self.limits.max_microbatches {
            return Err(Error::Limit("microbatch count"));
        }
        self.plan.check_work(1)?;
        let total = u64::try_from(self.plan.validated.total_logical_elements)
            .map_err(|_| Error::Overflow)?;
        let expanded =
            u64::try_from(self.plan.expansion.logical_elements).map_err(|_| Error::Overflow)?;
        let n = u64::try_from(param_elements(&self.plan)?).map_err(|_| Error::Overflow)?;
        let batches = u64::try_from(microbatches).map_err(|_| Error::Overflow)?;
        let update_passes = match self.config.optimizer {
            GraphOptimizer::Sgd(_) => 24,
            GraphOptimizer::AdamW(_) => 64,
        };
        let estimate = self
            .plan
            .validated
            .estimated_scalar_work
            .checked_add(total)
            .and_then(|x| x.checked_add(expanded))
            .and_then(|x| x.checked_mul(4))
            .and_then(|x| x.checked_add(n.checked_mul(8)?))
            .and_then(|x| x.checked_mul(batches))
            .and_then(|x| x.checked_add(n.checked_mul(update_passes)?))
            .ok_or(Error::Overflow)?;
        if estimate > self.limits.max_step_work {
            return Err(Error::Limit("logical batch training work"));
        }
        Ok(estimate)
    }

    fn validate_batch(&self, batches: &[Microbatch<'_>], loss: &str) -> Result<Vec<f64>> {
        if !self.plan.graph.outputs.iter().any(|out| out == loss)
            || !self.plan.validated.values[loss].shape.is_empty()
        {
            return Err(invalid(
                "logical batch loss must be a declared scalar output",
            ));
        }
        let required = self
            .plan
            .graph
            .inputs
            .iter()
            .filter(|i| i.data.is_none() && !self.plan.trainable.contains(&i.id))
            .count();
        for b in batches {
            self.plan.validate_feed(b.feed)?;
            if b.feed.len() != required || b.feed.keys().any(|id| self.plan.trainable.contains(id))
            {
                return Err(invalid(
                    "microbatch feed must contain exactly the nontrainable external inputs",
                ));
            }
        }
        normalized_weights(batches)
    }

    /// Transactional logical batch update. Gradients are not applied after
    /// individual microbatches. All forward/backward calls read the same
    /// parameter snapshot; each Tape is dropped before the next is created.
    /// Errors and cooperative cancellation leave parameters, optimizer
    /// state, and global/per-parameter step counters unchanged.
    pub fn step(
        &mut self,
        batches: &[Microbatch<'_>],
        loss_output: &str,
        cancellation: &TrainingCancellation,
    ) -> Result<AccumulatedStep> {
        self.step_internal(
            batches,
            loss_output,
            cancellation,
            StepPolicy {
                optimizer: self.config.optimizer,
                projected: None,
                loss_scale: None,
            },
            |_| Ok(()),
        )
    }

    fn step_internal(
        &mut self,
        batches: &[Microbatch<'_>],
        loss_output: &str,
        cancellation: &TrainingCancellation,
        policy: StepPolicy<'_>,
        validate_candidate: impl FnOnce(&TensorSet) -> Result<()>,
    ) -> Result<AccumulatedStep> {
        cancellation.check()?;
        let next_step = self.steps.checked_add(1).ok_or(Error::Overflow)?;
        if next_step > self.plan.limits.max_steps {
            return Err(Error::Limit("training steps"));
        }
        let mut statistics = AccumulationStatistics {
            microbatches: batches.len(),
            reverse_passes: 0,
            peak_tape_nodes: 0,
            parameter_elements: param_elements(&self.plan)?,
            optimizer_state_elements: state_elements(&self.plan, self.config.optimizer)?,
            estimated_step_work: self.estimate_step_work(batches.len())?,
        };
        let weights = self.validate_batch(batches, loss_output)?;
        let mut gradients: BTreeMap<String, Option<Tensor>> = self
            .plan
            .trainable
            .iter()
            .map(|id| (id.clone(), None))
            .collect();
        let mut mean_loss = 0.;
        for (batch, weight) in batches.iter().zip(weights) {
            cancellation.check()?;
            let run =
                self.forward_with(batch.feed, policy.projected.unwrap_or(&self.parameters))?;
            cancellation.check()?;
            let loss = run.output(loss_output)?.to_vec_f64()?[0];
            mean_loss = finite_scalar(mean_loss + weight * loss, "weighted loss")?;
            let report = if let Some(scale) = policy.loss_scale {
                let dtype = run.output(loss_output)?.dtype();
                let seed = Tensor::full(&[], dtype, scale)?;
                let scaled_loss = ops::mul(run.output(loss_output)?, &seed)?;
                match finite(&scaled_loss, "scaled loss") {
                    Err(Error::NonFinite(_)) => return Err(Error::ScaledGradientOverflow),
                    other => other?,
                }
                match run.backward(&[OutputSeed {
                    id: loss_output,
                    seed: Some(&seed),
                }]) {
                    Err(Error::NonFinite(_)) => return Err(Error::ScaledGradientOverflow),
                    other => other?,
                }
            } else {
                run.backward_scalar(loss_output)?
            };
            statistics.reverse_passes =
                checked_add(statistics.reverse_passes, report.reverse_passes)?;
            statistics.peak_tape_nodes = statistics.peak_tape_nodes.max(report.tape_nodes);
            drop(run);
            let weight = Tensor::full(&[], DType::F64, weight)?;
            for (id, contribution) in report.trainable {
                cancellation.check()?;
                if let Some(contribution) = contribution {
                    let widened = contribution.cast(DType::F64)?;
                    let unscaled = if let Some(scale) = policy.loss_scale {
                        ops::div(&widened, &Tensor::full(&[], DType::F64, scale)?)?
                    } else {
                        widened
                    };
                    if policy.loss_scale.is_some() {
                        match finite(&unscaled, &id) {
                            Err(Error::NonFinite(_)) => return Err(Error::ScaledGradientOverflow),
                            other => other?,
                        }
                    }
                    let scaled = ops::mul(&unscaled, &weight)?;
                    let slot = gradients
                        .get_mut(&id)
                        .ok_or_else(|| invalid("unexpected trainable gradient"))?;
                    let next = match slot {
                        Some(prev) => ops::add(prev, &scaled)?,
                        None => scaled,
                    };
                    finite(&next, &id)?;
                    *slot = Some(next);
                }
            }
        }
        if gradients.values().all(Option::is_none) {
            return Err(invalid("logical batch loss has no trainable dependency"));
        }
        let mut norm = Norm::new();
        for grad in gradients.values().flatten() {
            cancellation.check()?;
            for x in grad.to_vec_f64()? {
                norm.add(x)?;
            }
        }
        let scale = norm.coefficient(self.config.clip_global_norm)?;
        let mut parameters = self.parameters.clone();
        let mut optimizer = self.optimizer.clone();
        for (id, gradient) in &gradients {
            cancellation.check()?;
            let Some(gradient) = gradient else { continue };
            let parameter = from_data(&self.parameters[id])?;
            let clipped = norm.apply(gradient, scale, self.config.clip_global_norm)?;
            let grad = clipped.cast(parameter.dtype())?;
            finite(&grad, id)?;
            let updated = match (&mut optimizer, policy.optimizer) {
                (OptimizerState::Sgd, GraphOptimizer::Sgd(config)) => {
                    config.optimizer()?.step(&parameter, &grad)?
                }
                (OptimizerState::AdamW(states), GraphOptimizer::AdamW(config)) => {
                    let state = states
                        .get_mut(id)
                        .ok_or_else(|| invalid("missing optimizer slot"))?;
                    let mut opt = AdamW::from_state(config, state.clone())?;
                    let updated = opt.step(&parameter, &grad)?;
                    finite(opt.state().first_moment(), id)?;
                    finite(opt.state().second_moment(), id)?;
                    *state = opt.state().clone();
                    updated
                }
                _ => return Err(invalid("optimizer state/config mismatch")),
            };
            finite(&updated, id)?;
            parameters.insert(id.clone(), to_data(&updated)?);
        }
        cancellation.check()?;
        validate_candidate(&parameters)?;
        cancellation.check()?;
        self.parameters = parameters;
        self.optimizer = optimizer;
        self.steps = next_step;
        Ok(AccumulatedStep {
            step: next_step,
            loss: mean_loss,
            unclipped_gradient_norm: norm.norm(),
            gradient_scale: scale,
            gradients,
            statistics,
        })
    }
}
