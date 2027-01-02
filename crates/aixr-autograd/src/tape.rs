use crate::gradient::{
    add_contribution, allocate_slots, prepare_contribution, sum_to_shape, Gradients,
};
use crate::{norm, vjp};
use aixr_core::{ops, DType, Error, Result, Tensor};
use std::sync::Arc;
#[path = "higher_order.rs"]
pub(crate) mod higher_order;
use higher_order::RecordingBudget;

#[derive(Debug)]
pub(crate) struct TapeKey;

/// Opaque handle to one value on a tape. Its identity includes the originating
/// tape, so an otherwise equal index on another tape cannot be used by this
/// tape. Cloning a handle does not duplicate a node.
#[derive(Debug, Clone)]
pub struct Var {
    pub(crate) tape: Arc<TapeKey>,
    pub(crate) index: usize,
}

impl PartialEq for Var {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && Arc::ptr_eq(&self.tape, &other.tape)
    }
}

impl Eq for Var {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
    Matmul,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Relu,
    Tanh,
    Sigmoid,
    Silu,
    Clamp { lo: f64, hi: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReductionOp {
    Sum,
    Mean,
    LogSumExp,
    Max,
    Min,
}

/// Saved immutable mask and scalar configuration. The row probabilities
/// themselves are never saved on the tape.
#[derive(Debug, Clone)]
struct SavedMask {
    values: Arc<Vec<bool>>,
    shape: Arc<Vec<usize>>,
}
#[derive(Debug, Clone)]
struct SavedAttention {
    options: ops::StreamingAttentionOptions<'static>,
    mask: Option<SavedMask>,
}
impl SavedAttention {
    fn capture(options: ops::StreamingAttentionOptions<'_>) -> Result<Self> {
        let mask = options
            .mask
            .map(|m| {
                if m.values.len() > options.limits.max_payload_bytes {
                    return Err(Error::InvalidArgument(
                        "attention saved mask exceeds payload limit".into(),
                    ));
                }
                let mut values = Vec::new();
                values
                    .try_reserve_exact(m.values.len())
                    .map_err(|_| Error::Allocation("attention saved mask".into()))?;
                values.extend_from_slice(m.values);
                Ok(SavedMask {
                    values: Arc::new(values),
                    shape: Arc::new(m.shape.to_vec()),
                })
            })
            .transpose()?;
        Ok(Self {
            options: ops::StreamingAttentionOptions {
                causal: options.causal,
                causal_offset: options.causal_offset,
                mask: None,
                scale: options.scale,
                grouped_query_heads: options.grouped_query_heads,
                dropout: options.dropout,
                limits: options.limits,
            },
            mask,
        })
    }
    fn borrow(&self) -> ops::StreamingAttentionOptions<'_> {
        let mask = self.mask.as_ref().map(|m| ops::AttentionMask {
            values: &m.values,
            shape: &m.shape,
        });
        ops::StreamingAttentionOptions {
            mask,
            ..self.options
        }
    }
}

#[derive(Debug, Clone)]
enum Op {
    Leaf,
    StreamingAttention {
        query: usize,
        key: usize,
        value: usize,
        saved: SavedAttention,
    },
    StreamingAttentionVjp {
        inputs: [usize; 3],
        seed: usize,
        component: usize,
        saved: SavedAttention,
    },
    StreamingAttentionJvp {
        inputs: [usize; 3],
        directions: [usize; 3],
        saved: SavedAttention,
    },
    StreamingAttentionVjpJvp {
        inputs: [usize; 3],
        seed: usize,
        directions: [usize; 3],
        seed_direction: Option<usize>,
        component: usize,
        saved: SavedAttention,
    },
    CustomPointwise {
        rules: Vec<(usize, usize)>,
    },
    Unary {
        kind: UnaryOp,
        input: usize,
    },
    Binary {
        kind: BinaryOp,
        left: usize,
        right: usize,
    },
    Reduction {
        kind: ReductionOp,
        input: usize,
        axes: Vec<usize>,
        keepdim: bool,
        mean_count: Option<usize>,
    },
    Norm {
        input: usize,
        scale: Option<usize>,
        bias: Option<usize>,
        trailing_axes: usize,
        epsilon: f64,
        centered: bool,
    },
    Softmax {
        input: usize,
        axis: usize,
        logarithmic: bool,
    },
    Reshape {
        input: usize,
    },
    Permute {
        input: usize,
        inverse: Vec<usize>,
    },
    Broadcast {
        input: usize,
    },
    Slice {
        input: usize,
        axis: usize,
        start: usize,
        step: usize,
    },
    Identity {
        input: usize,
    },
    Concat {
        inputs: Vec<usize>,
        axis: usize,
        stack: bool,
    },
    IndexSelect {
        input: usize,
        axis: usize,
        indices: Vec<usize>,
    },
    Gather {
        input: usize,
        axis: usize,
        indices: Vec<usize>,
    },
    ScatterAdd {
        base: usize,
        updates: usize,
        axis: usize,
        indices: Vec<usize>,
    },
}

#[derive(Debug)]
struct Node {
    value: Tensor,
    requires_grad: bool,
    op: Op,
}

/// Append-only eager graph tape. The only way to add a dependency is to
/// consume handles that already exist on this tape. In-place Tensor mutation
/// is not exposed, so saved values remain valid throughout backward.
///
/// Backward passes are read-only over the tape and produce independent
/// [Gradients] sets. Callers can run a fresh forward pass on a new tape when
/// replacing model parameters.
#[derive(Debug)]
pub struct Tape {
    key: Arc<TapeKey>,
    nodes: Vec<Node>,
    recording_budget: Option<RecordingBudget>,
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}

impl Tape {
    pub fn new() -> Self {
        Self {
            key: Arc::new(TapeKey),
            nodes: Vec::new(),
            recording_budget: None,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Exact represented backing bytes for live tape values plus any
    /// separately retained activations. Immutable aliases are deduplicated.
    /// This samples live tensor storage, not transient kernel scratch/RSS.
    pub fn retained_backing_bytes<'a>(
        &'a self,
        extra_values: impl IntoIterator<Item = &'a Tensor>,
    ) -> Result<usize> {
        Tensor::unique_storage_bytes(self.nodes.iter().map(|n| &n.value).chain(extra_values))
    }

    /// Release the recorded graph, creating a fresh tape identity. Old Var
    /// handles cannot address newly created nodes, even if their index is
    /// reused. Previously returned Gradients still refer to old handles.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.key = Arc::new(TapeKey);
    }

    fn checked_index(&self, variable: &Var) -> Result<usize> {
        if !Arc::ptr_eq(&self.key, &variable.tape) {
            return Err(Error::InvalidArgument(
                "variable belongs to another tape".into(),
            ));
        }
        if variable.index >= self.nodes.len() {
            return Err(Error::Bounds("variable index outside tape".into()));
        }
        Ok(variable.index)
    }

    fn push(&mut self, value: Tensor, requires_grad: bool, op: Op) -> Result<Var> {
        let index = self.nodes.len();
        if let Some(budget) = &mut self.recording_budget {
            budget.admit(value.numel())?;
        }
        self.nodes
            .try_reserve(1)
            .map_err(|_| Error::Allocation("autograd tape node allocation".into()))?;
        // A constant-only computation has no backward dependencies. Keep its
        // computed value but avoid retaining redundant tape edges.
        self.nodes.push(Node {
            value,
            requires_grad,
            op: if requires_grad { op } else { Op::Leaf },
        });
        Ok(Var {
            tape: Arc::clone(&self.key),
            index,
        })
    }

    /// Register an explicit pointwise derivative rule for an already executed
    /// primal. The primal value is retained, but its old graph is not traversed
    /// through this node. Each (input, partial) is a same-shape, same-dtype
    /// recorded local Jacobian diagonal. The recorded partial retains its own
    /// graph for higher-order AD. All rules are caller-trusted mathematical
    /// declarations; this API does not claim their integrability or equality
    /// with the primal. No callbacks, hidden external runtime, or detached
    /// numerical finite differences are used.
    pub fn custom_pointwise(&mut self, primal: &Var, partials: &[(Var, Var)]) -> Result<Var> {
        let output = self.checked_index(primal)?;
        if partials.is_empty() || partials.len() > 256 {
            return Err(Error::InvalidArgument(
                "custom pointwise arity outside 1..=256".into(),
            ));
        }
        let value = self.nodes[output].value.clone();
        let mut seen = std::collections::BTreeSet::new();
        let mut rules = Vec::with_capacity(partials.len());
        let mut required = false;
        for (input, partial) in partials {
            let i = self.checked_index(input)?;
            let d = self.checked_index(partial)?;
            if !seen.insert(i) {
                return Err(Error::InvalidArgument(
                    "duplicate custom pointwise input".into(),
                ));
            }
            for id in [i, d] {
                let x = &self.nodes[id].value;
                if x.shape() != value.shape() || x.dtype() != value.dtype() {
                    return Err(Error::Shape(
                        "custom pointwise rule metadata mismatch".into(),
                    ));
                }
            }
            required |= self.nodes[i].requires_grad;
            rules.push((i, d));
        }
        self.push(value, required, Op::CustomPointwise { rules })
    }

    /// Add a leaf value. If `requires_grad` is false, backward never stores
    /// a gradient for this leaf.
    pub fn leaf(&mut self, value: Tensor, requires_grad: bool) -> Result<Var> {
        self.push(value, requires_grad, Op::Leaf)
    }

    pub fn variable(&mut self, value: Tensor) -> Result<Var> {
        self.leaf(value, true)
    }

    pub fn constant(&mut self, value: Tensor) -> Result<Var> {
        self.leaf(value, false)
    }

    /// Create an independent non-differentiated leaf sharing the immutable
    /// value snapshot, without retaining its backward edge.
    pub fn detach(&mut self, variable: &Var) -> Result<Var> {
        let value = self.value(variable)?.clone();
        self.constant(value)
    }

    pub fn value(&self, variable: &Var) -> Result<&Tensor> {
        Ok(&self.nodes[self.checked_index(variable)?].value)
    }

    pub fn requires_grad(&self, variable: &Var) -> Result<bool> {
        Ok(self.nodes[self.checked_index(variable)?].requires_grad)
    }

    pub fn is_leaf(&self, variable: &Var) -> Result<bool> {
        Ok(matches!(
            self.nodes[self.checked_index(variable)?].op,
            Op::Leaf
        ))
    }

    fn binary(&mut self, a: &Var, b: &Var, kind: BinaryOp) -> Result<Var> {
        let left = self.checked_index(a)?;
        let right = self.checked_index(b)?;
        let lhs = &self.nodes[left];
        let rhs = &self.nodes[right];
        let value = match kind {
            BinaryOp::Add => ops::add(&lhs.value, &rhs.value)?,
            BinaryOp::Sub => ops::sub(&lhs.value, &rhs.value)?,
            BinaryOp::Mul => ops::mul(&lhs.value, &rhs.value)?,
            BinaryOp::Div => ops::div(&lhs.value, &rhs.value)?,
            BinaryOp::Maximum => ops::maximum(&lhs.value, &rhs.value)?,
            BinaryOp::Minimum => ops::minimum(&lhs.value, &rhs.value)?,
            BinaryOp::Matmul => ops::matmul(&lhs.value, &rhs.value)?,
        };
        self.push(
            value,
            lhs.requires_grad || rhs.requires_grad,
            Op::Binary { kind, left, right },
        )
    }

    pub fn add(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.binary(a, b, BinaryOp::Add)
    }

    pub fn sub(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.binary(a, b, BinaryOp::Sub)
    }

    pub fn mul(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.binary(a, b, BinaryOp::Mul)
    }

    pub fn div(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.binary(a, b, BinaryOp::Div)
    }

    /// Elementwise maximum with broadcast operands. At equal values
    /// (including signed-zero ties), split the derivative equally.
    pub fn maximum(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.binary(a, b, BinaryOp::Maximum)
    }

    /// Elementwise minimum with the same equal-share tie convention.
    pub fn minimum(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.binary(a, b, BinaryOp::Minimum)
    }

    /// Native matrix multiplication over positive ranks, including vector
    /// promotion, broadcast batches and strided inputs. The VJP reduces
    /// expanded batch axes back to each operand's original shape.
    pub fn matmul(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.binary(a, b, BinaryOp::Matmul)
    }

    fn unary(&mut self, variable: &Var, kind: UnaryOp) -> Result<Var> {
        let input = self.checked_index(variable)?;
        let node = &self.nodes[input];
        let value = match kind {
            UnaryOp::Neg => ops::neg(&node.value)?,
            UnaryOp::Abs => ops::abs(&node.value)?,
            UnaryOp::Exp => ops::exp(&node.value)?,
            UnaryOp::Log => ops::log(&node.value)?,
            UnaryOp::Sqrt => ops::sqrt(&node.value)?,
            UnaryOp::Relu => ops::relu(&node.value)?,
            UnaryOp::Tanh => ops::tanh(&node.value)?,
            UnaryOp::Sigmoid => ops::sigmoid(&node.value)?,
            UnaryOp::Silu => ops::silu(&node.value)?,
            UnaryOp::Clamp { lo, hi } => ops::clamp(&node.value, lo, hi)?,
        };
        self.push(value, node.requires_grad, Op::Unary { kind, input })
    }

    pub fn neg(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Neg)
    }

    pub fn abs(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Abs)
    }

    pub fn exp(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Exp)
    }

    pub fn log(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Log)
    }

    pub fn sqrt(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Sqrt)
    }

    pub fn relu(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Relu)
    }

    pub fn tanh(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Tanh)
    }

    pub fn sigmoid(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Sigmoid)
    }

    pub fn silu(&mut self, x: &Var) -> Result<Var> {
        self.unary(x, UnaryOp::Silu)
    }

    /// A square uses the normal binary multiplication VJP.
    /// Both contributions
    /// are accumulated even though the two operand handles are identical.
    pub fn square(&mut self, x: &Var) -> Result<Var> {
        self.mul(x, x)
    }

    /// Clamp with constant bounds, choosing the inclusive unit subgradient
    /// at each non-degenerate boundary. If the bounds coincide after dtype
    /// conversion the operation is constant and its VJP is zero.
    pub fn clamp(&mut self, x: &Var, lo: f64, hi: f64) -> Result<Var> {
        self.unary(x, UnaryOp::Clamp { lo, hi })
    }

    fn normalize(
        &mut self,
        x: &Var,
        trailing_axes: usize,
        epsilon: f64,
        scale: Option<&Var>,
        bias: Option<&Var>,
        centered: bool,
    ) -> Result<Var> {
        let input = self.checked_index(x)?;
        let scale = scale.map(|v| self.checked_index(v)).transpose()?;
        let bias = bias.map(|v| self.checked_index(v)).transpose()?;
        let value = &self.nodes[input].value;
        let scale_value = scale.map(|i| &self.nodes[i].value);
        let bias_value = bias.map(|i| &self.nodes[i].value);
        let output = if centered {
            ops::layer_norm(value, trailing_axes, epsilon, scale_value, bias_value)?
        } else {
            ops::rms_norm(value, trailing_axes, epsilon, scale_value)?
        };
        let tracked = [Some(input), scale, bias]
            .into_iter()
            .flatten()
            .any(|i| self.nodes[i].requires_grad);
        self.push(
            output,
            tracked,
            Op::Norm {
                input,
                scale,
                bias,
                trailing_axes,
                epsilon,
                centered,
            },
        )
    }

    /// Native population-variance layer normalization. Gain and bias are
    /// optional, exact trailing-shape tensors; all three may be trainable.
    pub fn layer_norm(
        &mut self,
        x: &Var,
        trailing_axes: usize,
        epsilon: f64,
        scale: Option<&Var>,
        bias: Option<&Var>,
    ) -> Result<Var> {
        self.normalize(x, trailing_axes, epsilon, scale, bias, true)
    }

    /// Native RMS normalization with optional exact trailing-shape gain.
    pub fn rms_norm(
        &mut self,
        x: &Var,
        trailing_axes: usize,
        epsilon: f64,
        scale: Option<&Var>,
    ) -> Result<Var> {
        self.normalize(x, trailing_axes, epsilon, scale, None, false)
    }

    fn reduction(
        &mut self,
        x: &Var,
        axes: &[usize],
        keepdim: bool,
        kind: ReductionOp,
    ) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let mut seen = vec![false; node.value.shape().len()];
        let mut count = 1usize;
        for &axis in axes {
            let flag = seen
                .get_mut(axis)
                .ok_or_else(|| Error::Bounds("reduction axis outside rank".into()))?;
            if *flag {
                return Err(Error::InvalidArgument("duplicate reduction axis".into()));
            }
            *flag = true;
            if kind == ReductionOp::Mean {
                count = count
                    .checked_mul(node.value.shape()[axis])
                    .ok_or(Error::Overflow)?;
            }
        }
        let value = match kind {
            ReductionOp::Mean => {
                if count == 0 {
                    return Err(Error::InvalidArgument(
                        "autograd mean over empty reduction domain".into(),
                    ));
                }
                ops::mean(&node.value, axes, keepdim)?
            }
            ReductionOp::Sum => ops::sum(&node.value, axes, keepdim)?,
            ReductionOp::LogSumExp => ops::logsumexp(&node.value, axes, keepdim)?,
            ReductionOp::Max => ops::max(&node.value, axes, keepdim)?,
            ReductionOp::Min => ops::min(&node.value, axes, keepdim)?,
        };
        self.push(
            value,
            node.requires_grad,
            Op::Reduction {
                kind,
                input,
                axes: axes.to_vec(),
                keepdim,
                mean_count: (kind == ReductionOp::Mean).then_some(count),
            },
        )
    }

    pub fn sum(&mut self, x: &Var, axes: &[usize], keepdim: bool) -> Result<Var> {
        self.reduction(x, axes, keepdim, ReductionOp::Sum)
    }

    pub fn mean(&mut self, x: &Var, axes: &[usize], keepdim: bool) -> Result<Var> {
        self.reduction(x, axes, keepdim, ReductionOp::Mean)
    }

    /// Stable log(sum(exp(x))) reduction. Its VJP is the normalized
    /// exponential times the lifted upstream gradient for finite inputs.
    /// At undefined nonfinite points, IEEE NaNs are propagated.
    pub fn logsumexp(&mut self, x: &Var, axes: &[usize], keepdim: bool) -> Result<Var> {
        self.reduction(x, axes, keepdim, ReductionOp::LogSumExp)
    }

    /// Maximum reduction. At a tie, split the upstream derivative equally
    /// across all maximal entries. A NaN reduction lane has NaN gradients.
    pub fn max(&mut self, x: &Var, axes: &[usize], keepdim: bool) -> Result<Var> {
        self.reduction(x, axes, keepdim, ReductionOp::Max)
    }

    /// Minimum reduction, using the same equal-share tie convention as max.
    pub fn min(&mut self, x: &Var, axes: &[usize], keepdim: bool) -> Result<Var> {
        self.reduction(x, axes, keepdim, ReductionOp::Min)
    }

    pub fn sum_all(&mut self, x: &Var) -> Result<Var> {
        let axes: Vec<usize> = (0..self.value(x)?.shape().len()).collect();
        self.sum(x, &axes, false)
    }

    pub fn mean_all(&mut self, x: &Var) -> Result<Var> {
        let axes: Vec<usize> = (0..self.value(x)?.shape().len()).collect();
        self.mean(x, &axes, false)
    }

    /// Mean squared error over equally shaped nonempty prediction and target
    /// tensors. The loss is rank-zero and differentiable in both operands
    /// when they have gradient tracking enabled.
    pub fn mse_loss(&mut self, prediction: &Var, target: &Var) -> Result<Var> {
        let p = self.value(prediction)?;
        let t = self.value(target)?;
        if p.shape() != t.shape() || p.numel() == 0 {
            return Err(Error::Shape("MSE requires equal nonempty shapes".into()));
        }
        let difference = self.sub(prediction, target)?;
        let squared = self.square(&difference)?;
        self.mean_all(&squared)
    }

    /// Mean cross-entropy from a rank-two [batch, classes] logits tensor and
    /// one exact class index per batch. Uses stable native log-softmax and
    /// gather, with no one-hot materialization or target gradients.
    pub fn cross_entropy_logits(&mut self, logits: &Var, labels: &[usize]) -> Result<Var> {
        let shape = self.value(logits)?.shape();
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || labels.len() != shape[0] {
            return Err(Error::Shape(
                "cross-entropy requires nonempty [batch, classes] and one label per row".into(),
            ));
        }
        if labels.iter().any(|&label| label >= shape[1]) {
            return Err(Error::Bounds(
                "cross-entropy label outside class extent".into(),
            ));
        }
        let rows = shape[0];
        let log_probs = self.log_softmax(logits, 1)?;
        let selected = self.gather(&log_probs, 1, labels, &[rows, 1])?;
        let mean = self.mean_all(&selected)?;
        self.neg(&mean)
    }

    fn softmax_impl(&mut self, x: &Var, axis: usize, logarithmic: bool) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = if logarithmic {
            ops::log_softmax(&node.value, axis)?
        } else {
            ops::softmax(&node.value, axis)?
        };
        self.push(
            value,
            node.requires_grad,
            Op::Softmax {
                input,
                axis,
                logarithmic,
            },
        )
    }

    pub fn softmax(&mut self, x: &Var, axis: usize) -> Result<Var> {
        self.softmax_impl(x, axis, false)
    }

    pub fn log_softmax(&mut self, x: &Var, axis: usize) -> Result<Var> {
        self.softmax_impl(x, axis, true)
    }

    pub fn reshape(&mut self, x: &Var, shape: &[usize]) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = node.value.reshape(shape)?;
        self.push(value, node.requires_grad, Op::Reshape { input })
    }

    pub fn permute(&mut self, x: &Var, axes: &[usize]) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = node.value.permute(axes)?;
        let inverse = vjp::inverse_permutation(axes)?;
        self.push(value, node.requires_grad, Op::Permute { input, inverse })
    }

    pub fn transpose(&mut self, x: &Var, a: usize, b: usize) -> Result<Var> {
        let rank = self.value(x)?.shape().len();
        if a >= rank || b >= rank {
            return Err(Error::Bounds("transpose axis outside rank".into()));
        }
        let mut axes: Vec<usize> = (0..rank).collect();
        axes.swap(a, b);
        self.permute(x, &axes)
    }

    pub fn broadcast_to(&mut self, x: &Var, shape: &[usize]) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = node.value.broadcast_to(shape)?;
        self.push(value, node.requires_grad, Op::Broadcast { input })
    }

    pub fn slice(
        &mut self,
        x: &Var,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = node.value.slice(axis, start, end, step)?;
        self.push(
            value,
            node.requires_grad,
            Op::Slice {
                input,
                axis,
                start,
                step,
            },
        )
    }

    fn concat_impl(&mut self, x: &[Var], axis: usize, stack: bool) -> Result<Var> {
        let mut inputs = Vec::new();
        inputs
            .try_reserve_exact(x.len())
            .map_err(|_| Error::Allocation("concat tape edge allocation".into()))?;
        for value in x {
            inputs.push(self.checked_index(value)?);
        }
        let mut refs = Vec::new();
        refs.try_reserve_exact(inputs.len())
            .map_err(|_| Error::Allocation("concat reference allocation".into()))?;
        refs.extend(inputs.iter().map(|&i| &self.nodes[i].value));
        let value = if stack {
            ops::stack(&refs, axis)?
        } else {
            ops::concat(&refs, axis)?
        };
        let needs_grad = inputs.iter().any(|&i| self.nodes[i].requires_grad);
        self.push(
            value,
            needs_grad,
            Op::Concat {
                inputs,
                axis,
                stack,
            },
        )
    }

    /// Concatenate variables along an existing axis. Repeated handles are
    /// legal and their separate backward contributions accumulate.
    pub fn concat(&mut self, x: &[Var], axis: usize) -> Result<Var> {
        self.concat_impl(x, axis, false)
    }

    /// Stack equal-shaped variables along a new axis.
    pub fn stack(&mut self, x: &[Var], axis: usize) -> Result<Var> {
        self.concat_impl(x, axis, true)
    }

    /// Select logical slices by exact host integer indices. Duplicate
    /// selections accumulate into the same source gradient position.
    pub fn index_select(&mut self, x: &Var, axis: usize, indices: &[usize]) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = ops::index_select(&node.value, axis, indices)?;
        let saved = checked_indices_copy(indices)?;
        self.push(
            value,
            node.requires_grad,
            Op::IndexSelect {
                input,
                axis,
                indices: saved,
            },
        )
    }

    /// Gather individual elements by an exact row-major host index array.
    pub fn gather(
        &mut self,
        x: &Var,
        axis: usize,
        indices: &[usize],
        index_shape: &[usize],
    ) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = ops::gather(&node.value, axis, indices, index_shape)?;
        let saved = checked_indices_copy(indices)?;
        self.push(
            value,
            node.requires_grad,
            Op::Gather {
                input,
                axis,
                indices: saved,
            },
        )
    }

    /// Nonmutating scatter-add. Its VJPs are identity for the base and
    /// gather for updates, including duplicate destination indices.
    pub fn scatter_add(
        &mut self,
        base: &Var,
        updates: &Var,
        axis: usize,
        indices: &[usize],
    ) -> Result<Var> {
        let base = self.checked_index(base)?;
        let updates = self.checked_index(updates)?;
        let a = &self.nodes[base];
        let b = &self.nodes[updates];
        let value = ops::scatter_add(&a.value, axis, indices, &b.value)?;
        let saved = checked_indices_copy(indices)?;
        self.push(
            value,
            a.requires_grad || b.requires_grad,
            Op::ScatterAdd {
                base,
                updates,
                axis,
                indices: saved,
            },
        )
    }

    pub fn contiguous(&mut self, x: &Var) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = node.value.contiguous()?;
        self.push(value, node.requires_grad, Op::Identity { input })
    }

    /// Precision conversion uses the identity VJP converted back to the
    /// original dtype (straight-through for floating-point rounding).
    pub fn cast(&mut self, x: &Var, dtype: DType) -> Result<Var> {
        let input = self.checked_index(x)?;
        let node = &self.nodes[input];
        let value = node.value.cast(dtype)?;
        self.push(value, node.requires_grad, Op::Identity { input })
    }

    fn attention_values(&self, ids: [usize; 3]) -> [&Tensor; 3] {
        ids.map(|i| &self.nodes[i].value)
    }
    fn attention_dtype(&self, ids: [usize; 3]) -> DType {
        let [q, k, v] = self.attention_values(ids);
        if [q, k, v].iter().any(|t| t.dtype() == DType::F64) {
            DType::F64
        } else {
            DType::F32
        }
    }
    fn attention_component_directions(
        &self,
        inputs: [usize; 3],
        component: usize,
        grad: &Tensor,
    ) -> Result<[Tensor; 3]> {
        let dtype = self.attention_dtype(inputs);
        let dir = |i: usize| {
            if i == component {
                grad.cast(dtype)
            } else {
                Tensor::zeros(self.nodes[inputs[i]].value.shape(), dtype)
            }
        };
        Ok([dir(0)?, dir(1)?, dir(2)?])
    }
    fn attention_jvp_values(
        &self,
        inputs: [usize; 3],
        directions: [&Tensor; 3],
        saved: &SavedAttention,
    ) -> Result<Tensor> {
        let [q, k, v] = self.attention_values(inputs);
        ops::streaming_attention_jvp(
            q,
            k,
            v,
            ops::StreamingAttentionTangents {
                query: directions[0],
                key: directions[1],
                value: directions[2],
            },
            saved.borrow(),
        )
    }
    fn attention_vjp_values(
        &self,
        inputs: [usize; 3],
        seed: &Tensor,
        saved: &SavedAttention,
    ) -> Result<[Tensor; 3]> {
        let [q, k, v] = self.attention_values(inputs);
        let g = ops::streaming_attention_backward(q, k, v, seed, saved.borrow())?;
        Ok([g.query, g.key, g.value])
    }
    fn attention_vjp_jvp_values(
        &self,
        inputs: [usize; 3],
        seed: &Tensor,
        directions: [&Tensor; 3],
        seed_direction: Option<&Tensor>,
        saved: &SavedAttention,
    ) -> Result<[Tensor; 3]> {
        let [q, k, v] = self.attention_values(inputs);
        let g = ops::streaming_attention_vjp_jvp(
            q,
            k,
            v,
            seed,
            ops::StreamingAttentionTangents {
                query: directions[0],
                key: directions[1],
                value: directions[2],
            },
            seed_direction,
            saved.borrow(),
        )?;
        Ok([g.query, g.key, g.value])
    }
    /// Record a native streaming attention operation with a recomputed
    /// first-order reverse VJP. No Q×K score/probability tensor is retained.
    /// Finite-profile arithmetic, explicit mask/dropout and GQA semantics
    /// follow the underlying core API. Recorded first-order derivatives
    /// retain their operands and support analytic second-order pathways.
    pub fn streaming_attention(
        &mut self,
        q: &Var,
        k: &Var,
        v: &Var,
        options: ops::StreamingAttentionOptions<'_>,
    ) -> Result<Var> {
        let query = self.checked_index(q)?;
        let key = self.checked_index(k)?;
        let value = self.checked_index(v)?;
        let result = ops::streaming_attention_forward(
            &self.nodes[query].value,
            &self.nodes[key].value,
            &self.nodes[value].value,
            options,
        )?;
        let required = [query, key, value]
            .iter()
            .any(|&i| self.nodes[i].requires_grad);
        if !required {
            return self.push(result, false, Op::Leaf);
        }
        let saved = SavedAttention::capture(options)?;
        self.push(
            result,
            true,
            Op::StreamingAttention {
                query,
                key,
                value,
                saved,
            },
        )
    }

    /// Compute gradients from a rank-zero scalar loss with an implicit seed
    /// equal to one. Non-scalars require an explicit backward seed.
    pub fn backward(&self, output: &Var) -> Result<Gradients> {
        let value = self.value(output)?;
        if !value.shape().is_empty() {
            return Err(Error::Shape(
                "implicit backward requires rank-zero scalar output".into(),
            ));
        }
        self.backward_with_seed(output, &Tensor::ones(&[], value.dtype())?)
    }

    /// Reverse VJP from an explicit seed of exactly the output's shape and
    /// dtype. Each edge contributes once; multiple edges and multiple
    /// consumers add into the same parent slot before it is processed.
    pub fn backward_with_seed(&self, output: &Var, seed: &Tensor) -> Result<Gradients> {
        let root = self.checked_index(output)?;
        let output_node = &self.nodes[root];
        if !output_node.requires_grad {
            return Err(Error::InvalidArgument(
                "backward output does not require gradients".into(),
            ));
        }
        if seed.shape() != output_node.value.shape() {
            return Err(Error::Shape(
                "backward seed must match output shape exactly".into(),
            ));
        }
        if seed.dtype() != output_node.value.dtype() {
            return Err(Error::DType(
                "backward seed must match output dtype exactly".into(),
            ));
        }
        let mut slots = allocate_slots(self.nodes.len())?;
        slots[root] = Some(seed.clone());

        // All parent IDs are strictly smaller than their consumer ID by
        // construction. Processing IDs backwards is topological, without
        // recursion or a second graph with potential reference cycles.
        for index in (0..=root).rev() {
            let Some(grad) = slots[index].clone() else {
                continue;
            };
            let node = &self.nodes[index];
            let mut emit = |parent: usize, value: Tensor| -> Result<()> {
                if parent >= index {
                    return Err(Error::InvalidArgument(
                        "non-topological dependency in gradient tape".into(),
                    ));
                }
                let parent_node = &self.nodes[parent];
                if parent_node.requires_grad {
                    let contribution = prepare_contribution(
                        value,
                        parent_node.value.shape(),
                        parent_node.value.dtype(),
                    )?;
                    add_contribution(&mut slots, parent, contribution)?;
                }
                Ok(())
            };
            match &node.op {
                Op::Leaf => {}
                Op::StreamingAttention {
                    query,
                    key,
                    value,
                    saved,
                } => {
                    let grads = ops::streaming_attention_backward(
                        &self.nodes[*query].value,
                        &self.nodes[*key].value,
                        &self.nodes[*value].value,
                        &grad,
                        saved.borrow(),
                    )?;
                    emit(*query, grads.query)?;
                    emit(*key, grads.key)?;
                    emit(*value, grads.value)?;
                }
                Op::StreamingAttentionVjp {
                    inputs,
                    seed,
                    component,
                    saved,
                } => {
                    let dirs = self.attention_component_directions(*inputs, *component, &grad)?;
                    let directions = dirs.each_ref();
                    let g = self.attention_vjp_jvp_values(
                        *inputs,
                        &self.nodes[*seed].value,
                        directions,
                        None,
                        saved,
                    )?;
                    for (&parent, x) in inputs.iter().zip(g) {
                        emit(parent, x)?;
                    }
                    if self.nodes[*seed].requires_grad {
                        emit(
                            *seed,
                            self.attention_jvp_values(*inputs, directions, saved)?,
                        )?;
                    }
                }
                Op::StreamingAttentionJvp {
                    inputs,
                    directions,
                    saved,
                } => {
                    let g = self.attention_vjp_jvp_values(
                        *inputs,
                        &grad,
                        self.attention_values(*directions),
                        None,
                        saved,
                    )?;
                    for (&parent, x) in inputs.iter().zip(g) {
                        emit(parent, x)?;
                    }
                    let g = self.attention_vjp_values(*inputs, &grad, saved)?;
                    for (&parent, x) in directions.iter().zip(g) {
                        emit(parent, x)?;
                    }
                }
                Op::StreamingAttentionVjpJvp {
                    component, saved, ..
                } => {
                    return Err(Error::InvalidArgument(format!(
                        "third-order streaming attention is unsupported (component {component}, grouped={})",
                        saved.borrow().grouped_query_heads
                    )));
                }
                Op::CustomPointwise { rules } => {
                    for &(input, partial) in rules {
                        if self.nodes[input].requires_grad {
                            emit(input, ops::mul(&grad, &self.nodes[partial].value)?)?;
                        }
                    }
                }
                Op::Unary { kind, input } => {
                    emit(
                        *input,
                        vjp::unary(*kind, &self.nodes[*input].value, &node.value, &grad)?,
                    )?;
                }
                Op::Binary { kind, left, right } => {
                    let a = &self.nodes[*left];
                    let b = &self.nodes[*right];
                    if a.requires_grad {
                        emit(
                            *left,
                            vjp::binary(*kind, &a.value, &b.value, &node.value, &grad, true)?,
                        )?;
                    }
                    if b.requires_grad {
                        emit(
                            *right,
                            vjp::binary(*kind, &a.value, &b.value, &node.value, &grad, false)?,
                        )?;
                    }
                }
                Op::Reduction {
                    kind,
                    input,
                    axes,
                    keepdim,
                    mean_count,
                } => {
                    emit(
                        *input,
                        vjp::reduce(
                            *kind,
                            &self.nodes[*input].value,
                            &node.value,
                            &grad,
                            axes,
                            *keepdim,
                            *mean_count,
                        )?,
                    )?;
                }
                Op::Norm {
                    input,
                    scale,
                    bias,
                    trailing_axes,
                    epsilon,
                    centered,
                } => {
                    let grads = norm::backward(
                        &self.nodes[*input].value,
                        &grad,
                        norm::Config {
                            scale: scale.map(|i| &self.nodes[i].value),
                            trailing_axes: *trailing_axes,
                            epsilon: *epsilon,
                            centered: *centered,
                            input_grad: self.nodes[*input].requires_grad,
                            scale_grad: scale.is_some_and(|i| self.nodes[i].requires_grad),
                            bias_grad: bias.is_some_and(|i| self.nodes[i].requires_grad),
                        },
                    )?;
                    if let Some(value) = grads.input {
                        emit(*input, value)?;
                    }
                    if let (Some(parent), Some(value)) = (scale, grads.scale) {
                        emit(*parent, value)?;
                    }
                    if let (Some(parent), Some(value)) = (bias, grads.bias) {
                        emit(*parent, value)?;
                    }
                }
                Op::Softmax {
                    input,
                    axis,
                    logarithmic,
                } => {
                    let value = if *logarithmic {
                        vjp::log_softmax(&node.value, &grad, *axis)?
                    } else {
                        vjp::softmax(&node.value, &grad, *axis)?
                    };
                    emit(*input, value)?;
                }
                Op::Reshape { input } => {
                    emit(
                        *input,
                        grad.contiguous()?
                            .reshape(self.nodes[*input].value.shape())?,
                    )?;
                }
                Op::Permute { input, inverse } => {
                    emit(*input, grad.permute(inverse)?)?;
                }
                Op::Broadcast { input } => {
                    emit(
                        *input,
                        sum_to_shape(&grad, self.nodes[*input].value.shape())?,
                    )?;
                }
                Op::Slice {
                    input,
                    axis,
                    start,
                    step,
                } => {
                    emit(
                        *input,
                        vjp::slice(&self.nodes[*input].value, &grad, *axis, *start, *step)?,
                    )?;
                }
                Op::Identity { input } => {
                    emit(*input, grad.clone())?;
                }
                Op::Concat {
                    inputs,
                    axis,
                    stack,
                } => {
                    let mut start = 0usize;
                    for &input in inputs {
                        let parent = &self.nodes[input];
                        let width = if *stack {
                            1
                        } else {
                            parent.value.shape()[*axis]
                        };
                        let end = start.checked_add(width).ok_or(Error::Overflow)?;
                        if parent.requires_grad {
                            let slice = grad.slice(*axis, start, end, 1)?;
                            let piece = if *stack {
                                slice.contiguous()?.reshape(parent.value.shape())?
                            } else {
                                slice
                            };
                            emit(input, piece)?;
                        }
                        start = end;
                    }
                }
                Op::IndexSelect {
                    input,
                    axis,
                    indices,
                } => {
                    emit(
                        *input,
                        vjp::index_select(&self.nodes[*input].value, &grad, *axis, indices)?,
                    )?;
                }
                Op::Gather {
                    input,
                    axis,
                    indices,
                } => {
                    emit(
                        *input,
                        vjp::gather(&self.nodes[*input].value, &grad, *axis, indices)?,
                    )?;
                }
                Op::ScatterAdd {
                    base,
                    updates,
                    axis,
                    indices,
                } => {
                    if self.nodes[*base].requires_grad {
                        emit(*base, grad.clone())?;
                    }
                    if self.nodes[*updates].requires_grad {
                        emit(
                            *updates,
                            ops::gather(&grad, *axis, indices, self.nodes[*updates].value.shape())?,
                        )?;
                    }
                }
            }
        }

        Ok(Gradients {
            tape: Arc::clone(&self.key),
            slots,
        })
    }
}

fn checked_indices_copy(indices: &[usize]) -> Result<Vec<usize>> {
    let mut saved = Vec::new();
    saved
        .try_reserve_exact(indices.len())
        .map_err(|_| Error::Allocation("autograd saved indices allocation".into()))?;
    saved.extend_from_slice(indices);
    Ok(saved)
}
