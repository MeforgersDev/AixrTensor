//! Incremental weighted training, parameter groups and lazy per-ID optimizer state.
//! The open window retains only a normalized F64 loss/gradient mean, not feeds or
//! tapes. Each append computes an actual native graph VJP against the same
//! committed parameter snapshot. Commit validates all candidate state before
//! publishing any parameter update. The previous batch API remains unchanged.
use super::*;

mod checkpoint;
mod dataset;
mod distributed;
mod durable;
pub use dataset::{WindowDatasetProgress, WindowDatasetTrainer, WindowDatasetUpdate};
mod half;
pub use distributed::{DistributedConfig, DistributedStatistics, DistributedStep};
pub use durable::{CheckpointEntry, CheckpointPolicy, CheckpointRanking, CheckpointVault};
pub use half::{HalfAppend, HalfExecutionLimits, HalfStatistics, HalfWindowTrainer};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GroupAlgorithm {
    /// Coupled L2 regularization. Momentum buffer is initialized by the first
    /// defined gradient; dampening is not applied on that first update.
    MomentumSgd {
        momentum: f64,
        dampening: f64,
        nesterov: bool,
    },
    /// Decoupled decay. AMSGrad stores the maximum *uncorrected* second
    /// moment and applies bias correction at the current parameter step.
    AdamW {
        beta1: f64,
        beta2: f64,
        epsilon: f64,
        amsgrad: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParameterGroup {
    pub id: String,
    pub parameters: Vec<String>,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub schedule: LearningRateSchedule,
    pub algorithm: GroupAlgorithm,
    /// Moment storage precision, independent of parameter dtype.
    /// Scalar recurrence computes in F64 and each newly stored moment is
    /// rounded here before being used to update the parameter.
    pub moment_dtype: DType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WindowConfig {
    pub groups: Vec<ParameterGroup>,
    pub clip_global_norm: Option<f64>,
    pub limits: AccumulationLimits,
}

#[derive(Debug, Clone)]
pub struct GroupSlot {
    step: u64,
    first: Option<Tensor>,
    second: Option<Tensor>,
    maximum: Option<Tensor>,
}
impl GroupSlot {
    pub fn step(&self) -> u64 {
        self.step
    }
    pub fn first(&self) -> Option<&Tensor> {
        self.first.as_ref()
    }
    pub fn second(&self) -> Option<&Tensor> {
        self.second.as_ref()
    }
    pub fn maximum(&self) -> Option<&Tensor> {
        self.maximum.as_ref()
    }
}

#[derive(Debug, Clone)]
pub(super) struct Window {
    loss: String,
    count: usize,
    max_weight: f64,
    scaled_weight_sum: f64,
    mean_loss: f64,
    reverse_passes: usize,
    peak_tape_nodes: usize,
    extra_work: u64,
    gradients: BTreeMap<String, Option<Tensor>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowProgress {
    pub microbatches: usize,
    pub maximum_weight: f64,
    pub scaled_weight_sum: f64,
    pub mean_loss: f64,
    pub reverse_passes: usize,
    pub peak_tape_nodes: usize,
}

#[derive(Debug)]
pub struct WindowTrainer {
    plan: GraphGrad,
    config: WindowConfig,
    ownership: BTreeMap<String, usize>,
    parameters: TensorSet,
    frozen: BTreeSet<String>,
    slots: BTreeMap<String, GroupSlot>,
    step: u64,
    window: Option<Window>,
}

fn valid_unit(x: f64) -> bool {
    x.is_finite() && (0. ..1.).contains(&x)
}

fn slots_per_parameter(algorithm: GroupAlgorithm) -> usize {
    match algorithm {
        GroupAlgorithm::MomentumSgd { momentum, .. } => usize::from(momentum != 0.),
        GroupAlgorithm::AdamW { amsgrad, .. } => {
            if amsgrad {
                3
            } else {
                2
            }
        }
    }
}

fn config_validate(plan: &GraphGrad, config: &WindowConfig) -> Result<BTreeMap<String, usize>> {
    if config.groups.is_empty()
        || config.groups.len() > plan.trainable.len()
        || config.limits.max_microbatches == 0
        || config.limits.max_step_work == 0
    {
        return Err(invalid("invalid group/window count or work limit"));
    }
    if config
        .clip_global_norm
        .is_some_and(|v| !v.is_finite() || v <= 0.)
    {
        return Err(invalid("positive finite clipping threshold required"));
    }
    let mut ownership = BTreeMap::new();
    let mut group_ids = BTreeSet::new();
    let mut state_elements = 0;
    for (index, g) in config.groups.iter().enumerate() {
        if g.id.is_empty()
            || g.id.len() > 256
            || !group_ids.insert(g.id.as_str())
            || g.parameters.is_empty()
            || !g.weight_decay.is_finite()
            || g.weight_decay < 0.
        {
            return Err(invalid("invalid optimizer group identity or decay"));
        }
        g.schedule.rate(g.learning_rate, 0)?;
        match g.algorithm {
            GroupAlgorithm::MomentumSgd {
                momentum,
                dampening,
                nesterov,
            } if valid_unit(momentum)
                && dampening.is_finite()
                && (0. ..=1.).contains(&dampening)
                && (!nesterov || (momentum > 0. && dampening == 0.)) => {}
            GroupAlgorithm::AdamW {
                beta1,
                beta2,
                epsilon,
                ..
            } if valid_unit(beta1) && valid_unit(beta2) && epsilon.is_finite() && epsilon > 0. => {}
            _ => return Err(invalid("invalid optimizer hyperparameters")),
        }
        for id in &g.parameters {
            if !plan.trainable.contains(id) || ownership.insert(id.clone(), index).is_some() {
                return Err(invalid("optimizer group unknown or duplicate parameter"));
            }
            state_elements = checked_add(
                state_elements,
                checked_mul(
                    plan.validated.values[id].elements,
                    slots_per_parameter(g.algorithm),
                )?,
            )?;
        }
    }
    if ownership.len() != plan.trainable.len() {
        return Err(invalid(
            "every trainable parameter requires exactly one group",
        ));
    }
    if state_elements > config.limits.max_optimizer_state_elements {
        return Err(Error::Limit("group optimizer state elements"));
    }
    Ok(ownership)
}

fn round_finite(value: f64, dtype: DType, id: &str) -> Result<f64> {
    let value = match dtype {
        DType::F32 => f64::from(value as f32),
        DType::F64 => value,
    };
    if !value.is_finite() {
        return Err(Error::NonFinite(id.to_owned()));
    }
    Ok(value)
}

fn tensor(dtype: DType, shape: &[usize], values: Vec<f64>) -> Result<Tensor> {
    Ok(match dtype {
        DType::F32 => Tensor::from_f32(values.into_iter().map(|v| v as f32).collect(), shape)?,
        DType::F64 => Tensor::from_f64(values, shape)?,
    })
}

fn element_vector(slot: &Option<Tensor>, n: usize) -> Result<Vec<f64>> {
    match slot {
        Some(t) => Ok(t.to_vec_f64()?),
        None => {
            let mut v = reserve(n)?;
            v.resize(n, 0.);
            Ok(v)
        }
    }
}

fn update_slot(
    id: &str,
    group: &ParameterGroup,
    previous: Option<&GroupSlot>,
    parameter: &Tensor,
    gradient: &Tensor,
    committed: u64,
) -> Result<(Tensor, GroupSlot)> {
    let mut slot = previous.cloned().unwrap_or(GroupSlot {
        step: 0,
        first: None,
        second: None,
        maximum: None,
    });
    let step = slot.step.checked_add(1).ok_or(Error::Overflow)?;
    let lr = group.schedule.rate(group.learning_rate, committed)?;
    let decay = group.weight_decay;
    let n = parameter.numel();
    let pvalues = parameter.to_vec_f64()?;
    let gvalues = gradient.to_vec_f64()?;
    let mut result = reserve(n)?;
    let mut m = (slots_per_parameter(group.algorithm) > 0)
        .then(|| element_vector(&slot.first, n))
        .transpose()?;
    let mut v = matches!(group.algorithm, GroupAlgorithm::AdamW { .. })
        .then(|| element_vector(&slot.second, n))
        .transpose()?;
    let mut maxv = matches!(group.algorithm, GroupAlgorithm::AdamW { amsgrad: true, .. })
        .then(|| element_vector(&slot.maximum, n))
        .transpose()?;
    for i in 0..n {
        let p = pvalues[i];
        let grad = gvalues[i];
        let value = match group.algorithm {
            GroupAlgorithm::MomentumSgd {
                momentum,
                dampening,
                nesterov,
            } => {
                let effective = finite_scalar(grad + decay * p, "SGD coupled gradient")?;
                let direction = if let Some(buffer) = m.as_mut() {
                    let updated = if slot.step == 0 {
                        effective
                    } else {
                        momentum * buffer[i] + (1. - dampening) * effective
                    };
                    buffer[i] = round_finite(updated, group.moment_dtype, id)?;
                    if nesterov {
                        effective + momentum * buffer[i]
                    } else {
                        buffer[i]
                    }
                } else {
                    effective
                };
                p - lr * finite_scalar(direction, "momentum direction")?
            }
            GroupAlgorithm::AdamW {
                beta1,
                beta2,
                epsilon,
                amsgrad,
            } => {
                let m = m.as_mut().expect("Adam first");
                let v = v.as_mut().expect("Adam second");
                m[i] = round_finite(beta1 * m[i] + (1. - beta1) * grad, group.moment_dtype, id)?;
                // Avoid squaring a huge grad first when (1-beta2) is small.
                let scaled = (1. - beta2).sqrt() * grad;
                v[i] = round_finite(beta2 * v[i] + scaled * scaled, group.moment_dtype, id)?;
                let denom_moment = if amsgrad {
                    let maximum = maxv.as_mut().expect("AMSGrad maximum");
                    maximum[i] = maximum[i].max(v[i]);
                    maximum[i]
                } else {
                    v[i]
                };
                let c1 = 1. - beta1.powf(step as f64);
                let c2 = 1. - beta2.powf(step as f64);
                let denom = (denom_moment / c2).sqrt() + epsilon;
                let direction = finite_scalar(
                    (m[i] / c1) / finite_scalar(denom, "Adam denominator")?,
                    "Adam direction",
                )?;
                p * finite_scalar(1. - lr * decay, "decoupled decay")? - lr * direction
            }
        };
        result.push(round_finite(value, parameter.dtype(), id)?);
    }
    slot.step = step;
    slot.first = m
        .map(|x| tensor(group.moment_dtype, parameter.shape(), x))
        .transpose()?;
    slot.second = v
        .map(|x| tensor(group.moment_dtype, parameter.shape(), x))
        .transpose()?;
    slot.maximum = maxv
        .map(|x| tensor(group.moment_dtype, parameter.shape(), x))
        .transpose()?;
    Ok((tensor(parameter.dtype(), parameter.shape(), result)?, slot))
}

impl WindowTrainer {
    pub fn new(plan: GraphGrad, parameters: TensorSet, config: WindowConfig) -> Result<Self> {
        let ownership = config_validate(&plan, &config)?;
        plan.validate_parameters(&parameters)?;
        let parameters = parameters
            .into_iter()
            .map(|(id, data)| Ok((id, to_data(&from_data(&data)?)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            plan,
            parameters,
            config,
            ownership,
            frozen: BTreeSet::new(),
            slots: BTreeMap::new(),
            step: 0,
            window: None,
        })
    }
    pub fn parameters(&self) -> &TensorSet {
        &self.parameters
    }
    pub fn config(&self) -> &WindowConfig {
        &self.config
    }
    pub fn steps(&self) -> u64 {
        self.step
    }
    pub fn graph(&self) -> &GraphGrad {
        &self.plan
    }
    pub fn slot(&self, id: &str) -> Option<&GroupSlot> {
        self.slots.get(id)
    }
    pub fn is_frozen(&self, id: &str) -> Result<bool> {
        if !self.ownership.contains_key(id) {
            return Err(invalid("unknown parameter ID"));
        }
        Ok(self.frozen.contains(id))
    }
    /// Explicit freeze policy preserves existing momentum and counters;
    /// unfreeze resumes that parameter's previous optimizer state.
    pub fn set_frozen(&mut self, id: &str, frozen: bool) -> Result<()> {
        if self.window.is_some() || !self.ownership.contains_key(id) {
            return Err(invalid(
                "freeze requires idle trainer and known parameter ID",
            ));
        }
        if frozen {
            self.frozen.insert(id.to_owned());
        } else {
            self.frozen.remove(id);
        }
        Ok(())
    }
    fn check_loss(&self, id: &str) -> Result<()> {
        if !self.plan.graph.outputs.iter().any(|out| out == id)
            || !self.plan.validated.values[id].shape.is_empty()
        {
            return Err(invalid("window loss must be declared scalar output"));
        }
        Ok(())
    }
    pub fn begin(&mut self, loss: &str) -> Result<()> {
        self.check_loss(loss)?;
        if self.window.is_some() {
            return Err(invalid("window already active"));
        }
        if self.step >= self.plan.limits.max_steps {
            return Err(Error::Limit("training steps"));
        }
        self.window = Some(Window {
            loss: loss.to_owned(),
            count: 0,
            max_weight: 0.,
            scaled_weight_sum: 0.,
            mean_loss: 0.,
            reverse_passes: 0,
            peak_tape_nodes: 0,
            extra_work: 0,
            gradients: self.ownership.keys().map(|id| (id.clone(), None)).collect(),
        });
        Ok(())
    }
    pub fn progress(&self) -> Option<WindowProgress> {
        self.window.as_ref().map(|w| WindowProgress {
            microbatches: w.count,
            maximum_weight: w.max_weight,
            scaled_weight_sum: w.scaled_weight_sum,
            mean_loss: w.mean_loss,
            reverse_passes: w.reverse_passes,
            peak_tape_nodes: w.peak_tape_nodes,
        })
    }
    pub fn abort(&mut self) -> bool {
        self.window.take().is_some()
    }
    pub fn pending_gradients(&self) -> Option<&BTreeMap<String, Option<Tensor>>> {
        self.window.as_ref().map(|w| &w.gradients)
    }
    fn estimate_work(&self, count: usize) -> Result<u64> {
        if count == 0 || count > self.config.limits.max_microbatches {
            return Err(Error::Limit("window count"));
        }
        self.plan.check_work(1)?;
        let graph = self
            .plan
            .validated
            .estimated_scalar_work
            .checked_add(
                u64::try_from(self.plan.validated.total_logical_elements)
                    .map_err(|_| Error::Overflow)?,
            )
            .and_then(|x| x.checked_add(u64::try_from(self.plan.expansion.logical_elements).ok()?))
            .ok_or(Error::Overflow)?;
        let n = u64::try_from(param_elements(&self.plan)?).map_err(|_| Error::Overflow)?;
        let estimate = graph
            .checked_mul(4)
            .and_then(|x| x.checked_add(n.checked_mul(12)?))
            .and_then(|x| x.checked_mul(u64::try_from(count).ok()?))
            .and_then(|x| x.checked_add(n.checked_mul(80)?))
            .ok_or(Error::Overflow)?;
        if estimate > self.config.limits.max_step_work {
            return Err(Error::Limit("window training work"));
        }
        Ok(estimate)
    }
    fn external(&self, feed: &TensorSet) -> Result<TensorSet> {
        self.plan.validate_feed(feed)?;
        let expected = self
            .plan
            .graph
            .inputs
            .iter()
            .filter(|i| i.data.is_none() && !self.plan.trainable.contains(&i.id))
            .count();
        if feed.len() != expected || feed.keys().any(|id| self.ownership.contains_key(id)) {
            return Err(invalid(
                "window feed must provide exactly nontrainable external inputs",
            ));
        }
        let mut external = self.parameters.clone();
        external.extend(feed.clone());
        Ok(external)
    }
    /// Transactional append; returns updated progress without retaining the feed.
    /// Extreme positive weight ratios which underflow contribution are rejected.
    pub fn append(
        &mut self,
        feed: &TensorSet,
        weight: f64,
        cancellation: &TrainingCancellation,
    ) -> Result<WindowProgress> {
        Ok(self.append_impl(feed, weight, cancellation, None, None)?.0)
    }

    /// Append using explicit DAG activation checkpoints and native rematerialized
    /// VJP. The window stores only weighted gradients and the measured extra
    /// work charge, not tapes, live checkpoints or original feed data.
    pub fn append_recomputed(
        &mut self,
        feed: &TensorSet,
        weight: f64,
        cancellation: &TrainingCancellation,
        config: &RecomputeConfig,
    ) -> Result<(WindowProgress, RecomputeStatistics)> {
        let (progress, stats, _) =
            self.append_impl(feed, weight, cancellation, Some(config), None)?;
        Ok((progress, stats.expect("recomputed append")))
    }

    fn append_impl(
        &mut self,
        feed: &TensorSet,
        weight: f64,
        cancellation: &TrainingCancellation,
        recompute: Option<&RecomputeConfig>,
        half: Option<half::HalfExecution>,
    ) -> Result<(
        WindowProgress,
        Option<RecomputeStatistics>,
        Option<HalfStatistics>,
    )> {
        cancellation.check()?;
        if !weight.is_finite() || weight <= 0. {
            return Err(invalid("window weight must be finite and positive"));
        }
        let mut candidate = self
            .window
            .clone()
            .ok_or_else(|| invalid("no active window"))?;
        let count = checked_add(candidate.count, 1)?;
        let baseline = self.estimate_work(count)?;
        if baseline
            .checked_add(candidate.extra_work)
            .ok_or(Error::Overflow)?
            > self.config.limits.max_step_work
        {
            return Err(Error::Limit(
                "window training work including rematerialization",
            ));
        }
        let max = candidate.max_weight.max(weight);
        let old_scaled = candidate.scaled_weight_sum * (candidate.max_weight / max);
        let new_scaled = weight / max;
        let sum = finite_scalar(old_scaled + new_scaled, "window scaled weight total")?;
        let (old, new) = (old_scaled / sum, new_scaled / sum);
        if (candidate.count != 0 && old == 0.) || new == 0. {
            return Err(invalid("microbatch normalized weight ratio underflow"));
        }
        let external = self.external(feed)?;
        let (loss, report, statistics, half_statistics) = if let Some(config) = recompute {
            let mut bounded = config.clone();
            bounded.max_work = bounded
                .max_work
                .min(self.config.limits.max_step_work - baseline - candidate.extra_work);
            let result = self.plan.backward_recomputed(
                &external,
                &[OutputSeed {
                    id: &candidate.loss,
                    seed: None,
                }],
                &bounded,
                cancellation,
            )?;
            candidate.extra_work = candidate
                .extra_work
                .checked_add(result.statistics.conservative_work)
                .ok_or(Error::Overflow)?;
            if baseline
                .checked_add(candidate.extra_work)
                .ok_or(Error::Overflow)?
                > self.config.limits.max_step_work
            {
                return Err(Error::Limit(
                    "window training work including rematerialization",
                ));
            }
            (
                result.outputs[&candidate.loss].data[0].value(),
                result.gradients,
                Some(result.statistics),
                None,
            )
        } else if let Some(half) = half {
            let (loss, report, stats) =
                half.execute(&self.plan, &external, &candidate.loss, cancellation)?;
            (loss, report, None, Some(stats))
        } else {
            let run = self.plan.forward(&external)?;
            cancellation.check()?;
            (
                run.output(&candidate.loss)?.to_vec_f64()?[0],
                run.backward_scalar(&candidate.loss)?,
                None,
                None,
            )
        };
        candidate.mean_loss = finite_scalar(
            old * candidate.mean_loss + new * loss,
            "window weighted loss",
        )?;
        let old_tensor = Tensor::full(&[], DType::F64, old)?;
        let new_tensor = Tensor::full(&[], DType::F64, new)?;
        for (id, slot) in &mut candidate.gradients {
            cancellation.check()?;
            if self.frozen.contains(id) {
                continue;
            }
            let prior = slot
                .as_ref()
                .map(|x| ops::mul(x, &old_tensor))
                .transpose()?;
            let next = report.trainable[id]
                .as_ref()
                .map(|x| ops::mul(&x.cast(DType::F64)?, &new_tensor))
                .transpose()?;
            *slot = match (prior, next) {
                (Some(a), Some(b)) => Some(ops::add(&a, &b)?),
                (a, None) | (None, a) => a,
            };
            if let Some(t) = slot {
                finite(t, id)?;
            }
        }
        candidate.count = count;
        candidate.max_weight = max;
        candidate.scaled_weight_sum = sum;
        candidate.reverse_passes = checked_add(candidate.reverse_passes, report.reverse_passes)?;
        candidate.peak_tape_nodes = candidate.peak_tape_nodes.max(report.tape_nodes);
        cancellation.check()?;
        self.window = Some(candidate);
        Ok((
            self.progress().expect("published window"),
            statistics,
            half_statistics,
        ))
    }
    fn candidate_commit(
        &self,
        window: &Window,
        cancellation: &TrainingCancellation,
    ) -> Result<(TensorSet, BTreeMap<String, GroupSlot>, AccumulatedStep)> {
        cancellation.check()?;
        if window.count == 0 || window.gradients.values().all(Option::is_none) {
            return Err(invalid("empty window or no unfrozen trainable dependency"));
        }
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        if step > self.plan.limits.max_steps {
            return Err(Error::Limit("training steps"));
        }
        let mut norm = Norm::new();
        for t in window.gradients.values().flatten() {
            for v in t.to_vec_f64()? {
                norm.add(v)?;
            }
        }
        let scale = norm.coefficient(self.config.clip_global_norm)?;
        let mut parameters = self.parameters.clone();
        let mut slots = self.slots.clone();
        for (id, grad) in &window.gradients {
            cancellation.check()?;
            let Some(grad) = grad else {
                continue;
            };
            let clipped = norm.apply(grad, scale, self.config.clip_global_norm)?;
            let p = from_data(&parameters[id])?;
            let group = &self.config.groups[self.ownership[id]];
            let (updated, slot) = update_slot(id, group, slots.get(id), &p, &clipped, self.step)?;
            parameters.insert(id.clone(), to_data(&updated)?);
            slots.insert(id.clone(), slot);
        }
        let elements = slots.values().try_fold(0usize, |n, s| {
            [s.first.as_ref(), s.second.as_ref(), s.maximum.as_ref()]
                .into_iter()
                .flatten()
                .try_fold(n, |n, t| checked_add(n, t.numel()))
        })?;
        if elements > self.config.limits.max_optimizer_state_elements {
            return Err(Error::Limit("group optimizer state elements"));
        }
        let estimate = self
            .estimate_work(window.count)?
            .checked_add(window.extra_work)
            .ok_or(Error::Overflow)?;
        if estimate > self.config.limits.max_step_work {
            return Err(Error::Limit(
                "window training work including rematerialization",
            ));
        }
        let report = AccumulatedStep {
            step,
            loss: window.mean_loss,
            unclipped_gradient_norm: norm.norm(),
            gradient_scale: scale,
            gradients: window.gradients.clone(),
            statistics: AccumulationStatistics {
                microbatches: window.count,
                reverse_passes: window.reverse_passes,
                peak_tape_nodes: window.peak_tape_nodes,
                parameter_elements: param_elements(&self.plan)?,
                optimizer_state_elements: elements,
                estimated_step_work: estimate,
            },
        };
        Ok((parameters, slots, report))
    }
    /// Publish all updates together. Any error leaves both the committed
    /// snapshot and the resumable open window untouched.
    pub fn commit(&mut self, cancellation: &TrainingCancellation) -> Result<AccumulatedStep> {
        let window = self
            .window
            .as_ref()
            .ok_or_else(|| invalid("no active window"))?;
        let (parameters, slots, report) = self.candidate_commit(window, cancellation)?;
        cancellation.check()?;
        self.parameters = parameters;
        self.slots = slots;
        self.step = report.step;
        self.window = None;
        Ok(report)
    }
}
