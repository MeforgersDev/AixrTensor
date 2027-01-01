//! Deterministic native F64 sequential regression training. Logical batches
//! can be split into microbatches with activation rematerialization; updates
//! use native SGD / AdamW, with optional global parameter-gradient clipping.
//! Checkpoints contain only bounded data and require the original dataset.
use aixr_autograd::{AdamW, AdamWConfig, AdamWState, Sgd};
use aixr_checkpoint_grad::{CheckpointPolicy, DenseLayer, LayerGradient, Sequential};
use aixr_core::{DType, Tensor};
use aixr_nn::SeededRng;
use std::fmt;

mod checkpoint;
mod data;
mod gradient;
#[cfg(feature = "vulkan-training")]
pub mod vulkan_training;

pub use data::Dataset;
pub use gradient::{BatchGradient, GradientStatistics};

#[derive(Debug)]
pub enum Error {
    Core(aixr_core::Error),
    Replay(aixr_checkpoint_grad::Error),
    Io(std::io::Error),
    Invalid(&'static str),
    Limit(&'static str),
    Corrupt(&'static str),
    NonFinite(&'static str),
    Overflow,
    Allocation,
}
impl From<aixr_core::Error> for Error {
    fn from(e: aixr_core::Error) -> Self {
        Self::Core(e)
    }
}
impl From<aixr_checkpoint_grad::Error> for Error {
    fn from(e: aixr_checkpoint_grad::Error) -> Self {
        Self::Replay(e)
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(e) => e.fmt(f),
            Self::Replay(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
            Self::Invalid(s) => write!(f, "training invalid: {s}"),
            Self::Limit(s) => write!(f, "training limit: {s}"),
            Self::Corrupt(s) => write!(f, "training checkpoint corrupt: {s}"),
            Self::NonFinite(s) => write!(f, "training nonfinite: {s}"),
            Self::Overflow => f.write_str("training size/counter overflow"),
            Self::Allocation => f.write_str("training allocation failed"),
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
pub(crate) fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
pub(crate) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
pub(crate) fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    Ok(v)
}
pub(crate) fn finite(t: &Tensor, what: &'static str) -> Result<()> {
    let valid = if let Some(v) = t.as_f64_slice()? {
        v.iter().all(|x| x.is_finite())
    } else {
        t.to_vec_f64()?.iter().all(|x| x.is_finite())
    };
    if !valid {
        return Err(Error::NonFinite(what));
    }
    Ok(())
}
pub(crate) fn scalar(v: f64) -> Result<Tensor> {
    Ok(Tensor::full(&[], DType::F64, v)?)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OptimizerConfig {
    Sgd {
        learning_rate: f64,
        weight_decay: f64,
    },
    AdamW(AdamWConfig),
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub batch_size: usize,
    pub micro_batch_size: usize,
    pub shuffle: bool,
    pub checkpoint_policy: CheckpointPolicy,
    pub optimizer: OptimizerConfig,
    pub clip_global_norm: Option<f64>,
}
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_dataset_elements: usize,
    pub max_rows: usize,
    pub max_checkpoint_bytes: usize,
    pub max_batch_rows: usize,
    pub max_micro_batches: usize,
    pub max_step_macs: usize,
    pub max_steps: u64,
    pub replay: aixr_checkpoint_grad::Limits,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_dataset_elements: 10_000_000,
            max_rows: 1_000_000,
            max_checkpoint_bytes: 256 * 1024 * 1024,
            max_batch_rows: 4096,
            max_micro_batches: 4096,
            max_step_macs: 4_000_000_000,
            max_steps: u64::MAX,
            replay: aixr_checkpoint_grad::Limits::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum OptimizerState {
    Sgd,
    AdamW(Vec<[AdamWState; 2]>),
}
impl OptimizerState {
    fn new(model: &Sequential, c: OptimizerConfig) -> Result<Self> {
        match c {
            OptimizerConfig::Sgd {
                learning_rate,
                weight_decay,
            } => {
                Sgd::new(learning_rate)?.with_weight_decay(weight_decay)?;
                Ok(Self::Sgd)
            }
            OptimizerConfig::AdamW(config) => {
                let mut states = reserve(model.layers().len())?;
                for l in model.layers() {
                    states.push([
                        AdamW::new(l.weight(), config)?.state().clone(),
                        AdamW::new(l.bias(), config)?.state().clone(),
                    ]);
                }
                Ok(Self::AdamW(states))
            }
        }
    }
    fn update(
        &self,
        model: &Sequential,
        grads: &[LayerGradient],
        config: OptimizerConfig,
    ) -> Result<(Sequential, Self)> {
        if grads.len() != model.layers().len() {
            return Err(Error::Invalid("gradient layer count"));
        }
        let mut next = reserve(grads.len())?;
        match (self, config) {
            (
                Self::Sgd,
                OptimizerConfig::Sgd {
                    learning_rate,
                    weight_decay,
                },
            ) => {
                let sgd = Sgd::new(learning_rate)?.with_weight_decay(weight_decay)?;
                for (l, g) in model.layers().iter().zip(grads) {
                    let w = sgd.step(l.weight(), &g.weight)?;
                    let b = sgd.step(l.bias(), &g.bias)?;
                    finite(&w, "updated weight")?;
                    finite(&b, "updated bias")?;
                    next.push(DenseLayer::new(w, b, l.activation())?);
                }
                Ok((Sequential::new(next)?, Self::Sgd))
            }
            (Self::AdamW(states), OptimizerConfig::AdamW(config)) => {
                let mut moments = reserve(states.len())?;
                if states.len() != grads.len() {
                    return Err(Error::Invalid("optimizer state layer count"));
                }
                for ((l, g), state) in model.layers().iter().zip(grads).zip(states) {
                    let mut wopt = AdamW::from_state(config, state[0].clone())?;
                    let mut bopt = AdamW::from_state(config, state[1].clone())?;
                    let w = wopt.step(l.weight(), &g.weight)?;
                    let b = bopt.step(l.bias(), &g.bias)?;
                    for tensor in [
                        &w,
                        &b,
                        wopt.state().first_moment(),
                        wopt.state().second_moment(),
                        bopt.state().first_moment(),
                        bopt.state().second_moment(),
                    ] {
                        finite(tensor, "AdamW parameter or moment")?;
                    }
                    next.push(DenseLayer::new(w, b, l.activation())?);
                    moments.push([wopt.state().clone(), bopt.state().clone()]);
                }
                Ok((Sequential::new(next)?, Self::AdamW(moments)))
            }
            _ => Err(Error::Invalid("optimizer configuration/state mismatch")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Metrics {
    pub step: u64,
    /// Epoch and offset of the batch just processed, before advancing.
    pub epoch: u64,
    pub row_offset: usize,
    pub indices: Vec<usize>,
    pub mean_squared_error: f64,
    pub unclipped_gradient_norm: f64,
    pub gradient_scale: f64,
    pub statistics: GradientStatistics,
}
#[derive(Debug)]
pub struct Session {
    model: Sequential,
    dataset: Dataset,
    config: Config,
    limits: Limits,
    optimizer: OptimizerState,
    rng: SeededRng,
    order: Vec<usize>,
    cursor: usize,
    epoch: u64,
    steps: u64,
}
impl Session {
    pub fn new(
        model: Sequential,
        dataset: Dataset,
        config: Config,
        seed: u64,
        limits: Limits,
    ) -> Result<Self> {
        validate(&model, &dataset, config, limits)?;
        let optimizer = OptimizerState::new(&model, config.optimizer)?;
        let mut rng = SeededRng::new(seed);
        let order = data::order(dataset.rows(), config.shuffle, &mut rng)?;
        Ok(Self {
            model,
            dataset,
            config,
            limits,
            optimizer,
            rng,
            order,
            cursor: 0,
            epoch: 0,
            steps: 0,
        })
    }
    pub fn model(&self) -> &Sequential {
        &self.model
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn steps(&self) -> u64 {
        self.steps
    }
    pub fn row_offset(&self) -> usize {
        self.cursor
    }
    pub fn next_indices(&self) -> &[usize] {
        let remaining = self.dataset.rows() - self.cursor;
        &self.order[self.cursor..self.cursor + remaining.min(self.config.batch_size)]
    }
    /// Exposes immutable moment state in weight/bias order for verification.
    pub fn adamw_states(&self) -> Option<&[[AdamWState; 2]]> {
        if let OptimizerState::AdamW(s) = &self.optimizer {
            Some(s)
        } else {
            None
        }
    }
    /// Pure batch VJP; no optimizer, sampler or parameter state changes.
    /// Repeated indices contribute repeated samples; count may not exceed rows.
    pub fn batch_gradient(&self, indices: &[usize]) -> Result<BatchGradient> {
        gradient::compute(
            &self.model,
            &self.dataset,
            self.config,
            self.limits,
            indices,
        )
    }
    /// One logical training batch. No state is committed until all microbatches,
    /// gradients, native optimizer updates and sampler advancement succeed.
    pub fn step(&mut self) -> Result<Metrics> {
        let next_step = self.steps.checked_add(1).ok_or(Error::Overflow)?;
        if next_step > self.limits.max_steps {
            return Err(Error::Limit("training steps"));
        }
        let indices = self.next_indices();
        let mut grads = self.batch_gradient(indices)?;
        let (norm, scale) = gradient::clip(&mut grads.layers, self.config.clip_global_norm)?;
        let (model, optimizer) =
            self.optimizer
                .update(&self.model, &grads.layers, self.config.optimizer)?;
        let mut rng = self.rng;
        let cursor = add(self.cursor, indices.len())?;
        let finished = cursor == self.dataset.rows();
        let next_epoch = if finished {
            self.epoch.checked_add(1).ok_or(Error::Overflow)?
        } else {
            self.epoch
        };
        let new_order = if finished {
            Some(data::order(
                self.dataset.rows(),
                self.config.shuffle,
                &mut rng,
            )?)
        } else {
            None
        };
        let mut owned_indices = reserve(indices.len())?;
        owned_indices.extend_from_slice(indices);
        let metrics = Metrics {
            step: next_step,
            epoch: self.epoch,
            row_offset: self.cursor,
            indices: owned_indices,
            mean_squared_error: grads.mean_squared_error,
            unclipped_gradient_norm: norm,
            gradient_scale: scale,
            statistics: grads.statistics,
        };
        self.model = model;
        self.optimizer = optimizer;
        self.rng = rng;
        self.epoch = next_epoch;
        self.steps = next_step;
        self.cursor = if finished { 0 } else { cursor };
        if let Some(order) = new_order {
            self.order = order;
        }
        Ok(metrics)
    }
}

fn validate(model: &Sequential, data: &Dataset, config: Config, limits: Limits) -> Result<()> {
    data.validate(limits)?;
    if config.batch_size == 0
        || config.micro_batch_size == 0
        || config.micro_batch_size > config.batch_size
    {
        return Err(Error::Invalid(
            "positive batch and microbatch sizes; microbatch <= batch",
        ));
    }
    if config.batch_size > limits.max_batch_rows
        || config.batch_size.div_ceil(config.micro_batch_size) > limits.max_micro_batches
    {
        return Err(Error::Limit("batch or microbatch count"));
    }
    if matches!(config.checkpoint_policy, CheckpointPolicy::Every(0)) {
        return Err(Error::Invalid("zero checkpoint interval"));
    }
    if config
        .clip_global_norm
        .is_some_and(|x| !x.is_finite() || x <= 0.)
    {
        return Err(Error::Invalid("clip threshold"));
    }
    let layers = model.layers();
    if layers.len() > limits.replay.max_layers {
        return Err(Error::Limit("layers"));
    }
    if layers[0].input_width() != data.input_width()
        || layers.last().unwrap().output_width() != data.output_width()
    {
        return Err(Error::Invalid("dataset and model widths differ"));
    }
    let mut count = 0;
    for l in layers {
        for param in [l.weight(), l.bias()] {
            if param.numel() > limits.replay.max_tensor_elements
                || param.storage_len() > limits.replay.max_tensor_elements
            {
                return Err(Error::Limit("parameter tensor elements or storage"));
            }
            count = add(count, param.numel())?;
            if count > limits.replay.max_parameter_elements {
                return Err(Error::Limit("parameters"));
            }
            finite(param, "parameter")?;
        }
    }
    // Exercise actual replay planner on the largest possible microbatch;
    // a single dataset view shares storage, so materialize the same shape
    // that the real index selection will produce, after checked bounds.
    let rows = config.micro_batch_size.min(data.rows());
    let elems = mul(rows, data.input_width())?;
    if elems > limits.replay.max_tensor_elements {
        return Err(Error::Limit("microbatch input"));
    }
    let probe = Tensor::zeros(&[rows, data.input_width()], DType::F64)?;
    let plan = model.plan(&probe, config.checkpoint_policy, limits.replay)?;
    let micro_count = config.batch_size.min(data.rows()).div_ceil(rows);
    if mul(plan.estimated_macs, micro_count)? > limits.max_step_macs {
        return Err(Error::Limit("logical batch estimated MACs"));
    }
    Ok(())
}
