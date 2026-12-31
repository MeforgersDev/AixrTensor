//! Native activation rematerialization for sequential deterministic dense
//! networks. Parameters are immutable throughout a forward/backward session.
//! Checkpoints are boundary tensors, not serialized model state.
use aixr_core::{DType, Tensor, ops};
use std::fmt;

mod layer;
mod plan;

pub use layer::{Activation, DenseLayer, LayerGradient};
pub use plan::{CheckpointPolicy, Limits, MemoryPlan};

#[derive(Debug)]
pub enum Error {
    Core(aixr_core::Error),
    Invalid(&'static str),
    Limit(&'static str),
    NonFinite(&'static str),
    Overflow,
    Allocation,
    ReplayMismatch { layer: usize },
}
impl From<aixr_core::Error> for Error {
    fn from(value: aixr_core::Error) -> Self {
        Self::Core(value)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(e) => e.fmt(f),
            Self::Invalid(s) => write!(f, "checkpoint invalid: {s}"),
            Self::Limit(s) => write!(f, "checkpoint resource limit: {s}"),
            Self::NonFinite(s) => write!(f, "checkpoint nonfinite: {s}"),
            Self::Overflow => f.write_str("checkpoint size overflow"),
            Self::Allocation => f.write_str("checkpoint metadata allocation failed"),
            Self::ReplayMismatch { layer } => {
                write!(f, "replay output differs at boundary {layer}")
            }
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    Ok(values)
}
fn finite(t: &Tensor, label: &'static str) -> Result<()> {
    if let Some(values) = t.as_f64_slice()? {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite(label));
        }
    } else if t.to_vec_f64()?.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite(label));
    }
    Ok(())
}

/// Actual logical data storage of held activation tensors, deduplicated by
/// the known sharing relationships of the dense pipeline. Includes shared
/// input storage, preactivations, and outputs while held. Excludes parameters,
/// gradients, operator-internal scratch, metadata, and allocator overhead.
/// Not process RSS or a promise about general framework memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Statistics {
    pub forward_layers: usize,
    pub replayed_layers: usize,
    pub backward_layers: usize,
    pub checkpoints: usize,
    pub retained_activation_bytes: usize,
    pub peak_forward_activation_bytes: usize,
    pub peak_backward_activation_bytes: usize,
}
impl Statistics {
    pub fn peak_activation_bytes(self) -> usize {
        self.peak_forward_activation_bytes
            .max(self.peak_backward_activation_bytes)
    }
}

#[derive(Debug, Clone)]
pub struct Sequential {
    layers: Vec<DenseLayer>,
}
impl Sequential {
    pub fn new(layers: Vec<DenseLayer>) -> Result<Self> {
        if layers.is_empty() {
            return Err(Error::Invalid("at least one dense layer required"));
        }
        if layers
            .windows(2)
            .any(|w| w[0].output_width() != w[1].input_width())
        {
            return Err(Error::Invalid("adjacent dense widths differ"));
        }
        Ok(Self { layers })
    }
    pub fn layers(&self) -> &[DenseLayer] {
        &self.layers
    }
    /// Estimate and validate resource limits without allocating activations.
    pub fn plan(
        &self,
        input: &Tensor,
        policy: CheckpointPolicy,
        limits: Limits,
    ) -> Result<MemoryPlan> {
        plan::make(self, input, policy, limits)
    }

    /// Save only the selected boundary tensors, or all per-layer frames.
    /// The returned session cannot outlive or mutate its parameter owner.
    pub fn forward(
        &self,
        input: &Tensor,
        policy: CheckpointPolicy,
        limits: Limits,
    ) -> Result<Forward<'_>> {
        let plan = self.plan(input, policy, limits)?;
        finite(input, "input")?;
        for l in &self.layers {
            finite(l.weight(), "weight")?;
            finite(l.bias(), "bias")?;
        }
        let mut stat = Statistics {
            peak_forward_activation_bytes: input.storage_bytes(),
            ..Default::default()
        };
        let mut current = input.clone();
        let saved = match policy {
            CheckpointPolicy::SaveAll => {
                let mut frames = reserve(self.layers.len())?;
                let mut retained = input.storage_bytes();
                for l in &self.layers {
                    let frame = l.forward(&current)?;
                    stat.forward_layers += 1;
                    retained = add(retained, frame.new_bytes()?)?;
                    current = frame.output.clone();
                    frames.push(frame);
                    stat.peak_forward_activation_bytes = retained;
                }
                stat.retained_activation_bytes = retained;
                Saved::All(frames)
            }
            CheckpointPolicy::Every(_) => {
                let mut boundaries = reserve(plan.boundaries.len())?;
                boundaries.push(Boundary {
                    index: 0,
                    value: input.clone(),
                });
                let mut retained = input.storage_bytes();
                let mut carry_is_boundary = true;
                let mut next = 1;
                for (i, l) in self.layers.iter().enumerate() {
                    let frame = l.forward(&current)?;
                    stat.forward_layers += 1;
                    let carry = if carry_is_boundary {
                        0
                    } else {
                        current.storage_bytes()
                    };
                    let live = add(add(retained, carry)?, frame.new_bytes()?)?;
                    stat.peak_forward_activation_bytes =
                        stat.peak_forward_activation_bytes.max(live);
                    current = frame.output;
                    if next < plan.boundaries.len() && plan.boundaries[next] == i + 1 {
                        retained = add(retained, current.storage_bytes())?;
                        boundaries.push(Boundary {
                            index: i + 1,
                            value: current.clone(),
                        });
                        next += 1;
                        carry_is_boundary = true;
                    } else {
                        carry_is_boundary = false;
                    }
                }
                stat.retained_activation_bytes = retained;
                stat.checkpoints = boundaries.len();
                Saved::Boundaries(boundaries)
            }
        };
        if stat.retained_activation_bytes != plan.retained_activation_bytes
            || stat.peak_forward_activation_bytes > plan.peak_activation_bytes
        {
            return Err(Error::Invalid("activation accounting invariant"));
        }
        Ok(Forward {
            model: self,
            output: current,
            saved,
            stat,
            plan,
        })
    }

    /// Functional SGD. A failure does not mutate the original parameters.
    /// Tensor aliases in separate layer parameter slots are independent
    /// parameters, not weight tying.
    pub fn sgd(&self, gradients: &Gradients, learning_rate: f64) -> Result<Self> {
        if !learning_rate.is_finite() || learning_rate < 0. {
            return Err(Error::Invalid(
                "learning rate must be finite and nonnegative",
            ));
        }
        if gradients.layers.len() != self.layers.len() {
            return Err(Error::Invalid("gradient layer count"));
        }
        let lr = Tensor::full(&[], DType::F64, learning_rate)?;
        let mut layers = reserve(self.layers.len())?;
        for (l, g) in self.layers.iter().zip(&gradients.layers) {
            if g.weight.shape() != l.weight().shape()
                || g.bias.shape() != l.bias().shape()
                || g.weight.dtype() != DType::F64
                || g.bias.dtype() != DType::F64
            {
                return Err(Error::Invalid("parameter gradient shape or dtype"));
            }
            finite(&g.weight, "weight gradient")?;
            finite(&g.bias, "bias gradient")?;
            let w = ops::sub(l.weight(), &ops::mul(&g.weight, &lr)?)?;
            let b = ops::sub(l.bias(), &ops::mul(&g.bias, &lr)?)?;
            finite(&w, "updated weight")?;
            finite(&b, "updated bias")?;
            layers.push(DenseLayer::new(w, b, l.activation())?);
        }
        Self::new(layers)
    }
}

#[derive(Debug)]
struct Boundary {
    index: usize,
    value: Tensor,
}
#[derive(Debug)]
enum Saved {
    All(Vec<layer::Frame>),
    Boundaries(Vec<Boundary>),
}
#[derive(Debug)]
pub struct Forward<'a> {
    model: &'a Sequential,
    output: Tensor,
    saved: Saved,
    stat: Statistics,
    plan: MemoryPlan,
}
impl Forward<'_> {
    pub fn output(&self) -> &Tensor {
        &self.output
    }
    pub fn statistics(&self) -> Statistics {
        self.stat
    }
    /// Consume this session and compute VJP for an explicit output cotangent.
    pub fn backward(self, seed: &Tensor) -> Result<Gradients> {
        if seed.dtype() != DType::F64 || seed.shape() != self.output.shape() {
            return Err(Error::Invalid("output gradient shape/dtype"));
        }
        finite(seed, "output gradient")?;
        let mut stat = self.stat;
        stat.peak_backward_activation_bytes = stat.retained_activation_bytes;
        let mut upstream = seed.clone();
        let mut grads = reserve(self.model.layers.len())?;
        match self.saved {
            Saved::All(frames) => {
                for (l, frame) in self.model.layers.iter().rev().zip(frames.into_iter().rev()) {
                    let (next, g) = l.backward(&frame, &upstream)?;
                    grads.push(g);
                    upstream = next;
                    stat.backward_layers += 1;
                }
            }
            Saved::Boundaries(boundaries) => {
                // Boundaries stay held; only one reconstructed segment is
                // materialized at once. Its start shares the checkpoint.
                for pair in boundaries.windows(2).rev() {
                    let (start, end) = (pair[0].index, pair[1].index);
                    let mut current = pair[0].value.clone();
                    let mut frames = reserve(end - start)?;
                    let mut live = stat.retained_activation_bytes;
                    for l in &self.model.layers[start..end] {
                        let frame = l.forward(&current)?;
                        stat.replayed_layers += 1;
                        live = add(live, frame.new_bytes()?)?;
                        current = frame.output.clone();
                        frames.push(frame);
                        stat.peak_backward_activation_bytes =
                            stat.peak_backward_activation_bytes.max(live);
                    }
                    // Check exact deterministic F64 results, including signed zero.
                    let replay = current
                        .as_f64_slice()?
                        .ok_or(Error::Invalid("replay not contiguous"))?;
                    let original = pair[1]
                        .value
                        .as_f64_slice()?
                        .ok_or(Error::Invalid("checkpoint not contiguous"))?;
                    if replay
                        .iter()
                        .zip(original)
                        .any(|(&a, &b)| a.to_bits() != b.to_bits())
                    {
                        return Err(Error::ReplayMismatch { layer: end });
                    }
                    for (l, frame) in self.model.layers[start..end]
                        .iter()
                        .rev()
                        .zip(frames.into_iter().rev())
                    {
                        let (next, g) = l.backward(&frame, &upstream)?;
                        grads.push(g);
                        upstream = next;
                        stat.backward_layers += 1;
                    }
                }
            }
        }
        grads.reverse();
        if stat.peak_activation_bytes() > self.plan.peak_activation_bytes
            || stat.replayed_layers != self.plan.replayed_layers
        {
            return Err(Error::Invalid("replay accounting invariant"));
        }
        Ok(Gradients {
            input: upstream,
            layers: grads,
            statistics: stat,
        })
    }
}
#[derive(Debug, Clone)]
pub struct Gradients {
    pub input: Tensor,
    pub layers: Vec<LayerGradient>,
    pub statistics: Statistics,
}
