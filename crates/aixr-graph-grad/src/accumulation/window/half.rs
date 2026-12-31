//! Actual compact FP16/BF16 forward and reverse graph execution. Each
//! supported node reads u16 storage directly, computes scalar math/reductions
//! in F32, and writes compact output words. Scaled adjoints are likewise
//! stored as half words between nodes, with explicit F32 edge accumulation.
//! This is native CPU mixed-precision storage/compute, not a claim of
//! hardware FP16 instructions, tensor cores, or general GPU training.
use super::*;
use aixr_graph::schema::Node;
use aixr_precision::{CompactTensor, FloatFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfExecutionLimits {
    pub max_compact_backing_bytes: usize,
    pub max_f32_workspace_bytes: usize,
    pub max_final_gradient_bytes: usize,
}
impl Default for HalfExecutionLimits {
    fn default() -> Self {
        Self {
            max_compact_backing_bytes: 128 * 1024 * 1024,
            max_f32_workspace_bytes: 32 * 1024 * 1024,
            max_final_gradient_bytes: 32 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfStatistics {
    pub format: FloatFormat,
    pub forward_nodes: usize,
    pub reverse_nodes: usize,
    pub forward_matmul_nodes: usize,
    pub reverse_matmul_nodes: usize,
    /// Actual compact payload bytes retained at node boundaries; no dense
    /// materialized operand copies are used by these kernels.
    pub peak_activation_backing_bytes: usize,
    pub peak_adjoint_backing_bytes: usize,
    pub peak_f32_workspace_bytes: usize,
    pub final_unscaled_gradient_bytes: usize,
    pub scaled_seed: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HalfAppend {
    Accumulated {
        progress: WindowProgress,
        statistics: HalfStatistics,
    },
    /// All contributions in the active window were discarded. The caller
    /// must begin again and replay its data using the reduced loss scale.
    SkippedOverflow { scale: LossScaleState },
}
#[derive(Debug)]
pub struct HalfWindowTrainer {
    inner: WindowTrainer,
    format: FloatFormat,
    limits: HalfExecutionLimits,
    scaler: LossScaleConfig,
    scale: LossScaleState,
}
#[derive(Clone, Copy)]
pub(super) struct HalfExecution {
    format: FloatFormat,
    limits: HalfExecutionLimits,
    scale: f64,
}

fn compact_error(e: aixr_precision::PrecisionError) -> Error {
    invalid(e.to_string())
}
fn compact(format: FloatFormat, shape: &[usize], bits: Vec<u16>) -> Result<CompactTensor> {
    CompactTensor::from_bits(format, shape, bits).map_err(compact_error)
}
fn read(t: &CompactTensor, index: usize) -> f32 {
    t.format().decode_f32(t.bits()[index])
}
fn checked_word(format: FloatFormat, value: f32, gradient: bool, id: &str) -> Result<u16> {
    let bits = format.encode_f32(value);
    if !value.is_finite() || !format.decode_f32(bits).is_finite() {
        return Err(if gradient {
            Error::ScaledGradientOverflow
        } else {
            Error::NonFinite(format!("compact forward {id}"))
        });
    }
    Ok(bits)
}
fn numel(shape: &[usize]) -> Result<usize> {
    Ok(aixr_core::Layout::checked_numel(shape)?)
}
fn row_strides(shape: &[usize]) -> Result<Vec<usize>> {
    let mut strides = vec![0; shape.len()];
    let mut size = 1;
    for (i, dim) in shape.iter().enumerate().rev() {
        strides[i] = size;
        size = checked_mul(size, *dim)?;
    }
    Ok(strides)
}
struct Broadcast {
    shape: Vec<usize>,
    strides: Vec<usize>,
}
impl Broadcast {
    fn new(input: &[usize], output: &[usize]) -> Result<Self> {
        if input.len() > output.len() {
            return Err(invalid("compact broadcast rank mismatch"));
        }
        let raw = row_strides(input)?;
        let leading = output.len() - input.len();
        let mut strides = vec![0; output.len()];
        for i in 0..input.len() {
            let dim = input[i];
            if dim != output[leading + i] && dim != 1 {
                return Err(invalid("compact broadcast shape mismatch"));
            }
            if dim != 1 {
                strides[leading + i] = raw[i];
            }
        }
        Ok(Self {
            shape: output.to_vec(),
            strides,
        })
    }
    fn offset(&self, mut flat: usize) -> usize {
        let mut out = 0;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides).rev() {
            out += (flat % dim) * stride;
            flat /= dim;
        }
        out
    }
}
struct ReduceIndex {
    shape: Vec<usize>,
    strides: Vec<usize>,
    count: usize,
}
impl ReduceIndex {
    fn new(input: &[usize], output: &[usize], axes: &[usize], keep: bool) -> Result<Self> {
        let mut strides = vec![0; input.len()];
        let out = row_strides(output)?;
        let mut index = 0;
        let mut count = 1;
        for (axis, dim) in input.iter().enumerate() {
            if axes.contains(&axis) {
                count = checked_mul(count, *dim)?;
                if keep {
                    index += 1;
                }
            } else {
                strides[axis] = out[index];
                index += 1;
            }
        }
        if index != output.len() {
            return Err(invalid("compact reduction metadata"));
        }
        Ok(Self {
            shape: input.to_vec(),
            strides,
            count,
        })
    }
    fn offset(&self, mut flat: usize) -> usize {
        let mut out = 0;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides).rev() {
            out += (flat % dim) * stride;
            flat /= dim;
        }
        out
    }
}
fn admit(
    plan: &GraphGrad,
    format: FloatFormat,
    limits: HalfExecutionLimits,
    scaler: LossScaleConfig,
) -> Result<()> {
    scaler.validate()?;
    if format == FloatFormat::F16 && scaler.min_exponent < -24 {
        return Err(invalid("F16 scale minimum would round to zero"));
    }
    if limits.max_compact_backing_bytes == 0
        || limits.max_f32_workspace_bytes == 0
        || limits.max_final_gradient_bytes == 0
    {
        return Err(invalid("positive half execution memory limits required"));
    }
    if plan
        .validated
        .values
        .values()
        .any(|v| v.dtype != FloatType::F32)
    {
        return Err(invalid(
            "native half graph requires F32 declarations and master weights",
        ));
    }
    // Explicitly restrict the actual lowering; unsupported dead nodes also
    // reject before input conversion or native computation.
    for node in &plan.graph.nodes {
        let supported = match node.op {
            Operation::Add
            | Operation::Sub
            | Operation::Mul
            | Operation::Div
            | Operation::Neg
            | Operation::Relu
            | Operation::Tanh
            | Operation::Sigmoid
            | Operation::Exp
            | Operation::Log
            | Operation::Sqrt
            | Operation::Sum
            | Operation::Mean => true,
            Operation::Matmul => node
                .inputs
                .iter()
                .all(|id| plan.validated.values[id].shape.len() == 2),
            _ => false,
        };
        if !supported {
            return Err(Error::Unsupported {
                node: node.id.clone(),
                operation: node.op.name(),
                reason: "native compact training kernel not implemented",
            });
        }
    }
    // All forward values are retained for this half tape. Shape admission
    // proves the declared payload cap before actual packing.
    let bytes = checked_mul(plan.validated.total_logical_elements, 2)?;
    if bytes > limits.max_compact_backing_bytes {
        return Err(Error::Limit("compact forward graph backing"));
    }
    Ok(())
}
fn pack_input(format: FloatFormat, id: &str, data: &TensorData) -> Result<CompactTensor> {
    let mut bits = reserve(data.data.len())?;
    for v in &data.data {
        bits.push(checked_word(format, v.value() as f32, false, id)?);
    }
    compact(format, &data.shape, bits)
}
fn pack_values(
    format: FloatFormat,
    shape: &[usize],
    values: impl Iterator<Item = f32>,
    gradient: bool,
    id: &str,
) -> Result<CompactTensor> {
    let mut bits = reserve(numel(shape)?)?;
    for v in values {
        bits.push(checked_word(format, v, gradient, id)?);
    }
    compact(format, shape, bits)
}
fn zeros(n: usize) -> Result<Vec<f32>> {
    let mut v = reserve(n)?;
    v.resize(n, 0.);
    Ok(v)
}
impl HalfExecution {
    fn workspace(&self, elements: usize, stats: &mut HalfStatistics) -> Result<()> {
        let bytes = checked_mul(elements, 4)?;
        if bytes > self.limits.max_f32_workspace_bytes {
            return Err(Error::Limit("compact F32 workspace"));
        }
        stats.peak_f32_workspace_bytes = stats.peak_f32_workspace_bytes.max(bytes);
        Ok(())
    }
    fn forward_node(
        &self,
        node: &Node,
        inputs: &[&CompactTensor],
        shape: &[usize],
        stats: &mut HalfStatistics,
    ) -> Result<CompactTensor> {
        use Operation::*;
        let n = numel(shape)?;
        let a = inputs[0];
        match node.op {
            Add | Sub | Mul | Div => {
                let b = inputs[1];
                let ia = Broadcast::new(a.shape(), shape)?;
                let ib = Broadcast::new(b.shape(), shape)?;
                pack_values(
                    self.format,
                    shape,
                    (0..n).map(|i| {
                        let x = read(a, ia.offset(i));
                        let y = read(b, ib.offset(i));
                        match node.op {
                            Add => x + y,
                            Sub => x - y,
                            Mul => x * y,
                            Div => x / y,
                            _ => unreachable!(),
                        }
                    }),
                    false,
                    &node.id,
                )
            }
            Neg | Relu | Tanh | Sigmoid | Exp | Log | Sqrt => pack_values(
                self.format,
                shape,
                (0..n).map(|i| {
                    let x = read(a, i);
                    match node.op {
                        Neg => -x,
                        Relu => x.max(0.),
                        Tanh => x.tanh(),
                        Sigmoid => {
                            if x >= 0. {
                                1. / (1. + (-x).exp())
                            } else {
                                let e = x.exp();
                                e / (1. + e)
                            }
                        }
                        Exp => x.exp(),
                        Log => x.ln(),
                        Sqrt => x.sqrt(),
                        _ => unreachable!(),
                    }
                }),
                false,
                &node.id,
            ),
            Matmul => {
                let b = inputs[1];
                let (m, k, cols) = (a.shape()[0], a.shape()[1], b.shape()[1]);
                stats.forward_matmul_nodes += 1;
                let mut bits = reserve(n)?;
                for i in 0..m {
                    for j in 0..cols {
                        let mut sum = 0_f32;
                        for d in 0..k {
                            sum += read(a, i * k + d) * read(b, d * cols + j);
                        }
                        bits.push(checked_word(self.format, sum, false, &node.id)?);
                    }
                }
                compact(self.format, shape, bits)
            }
            Sum | Mean => {
                let idx = ReduceIndex::new(
                    a.shape(),
                    shape,
                    node.attrs.axes.as_deref().expect("validated axes"),
                    node.attrs.keepdim.unwrap_or(false),
                )?;
                if node.op == Mean && idx.count == 0 && n != 0 {
                    return Err(invalid("compact empty mean domain"));
                }
                self.workspace(n, stats)?;
                let mut output = zeros(n)?;
                for i in 0..a.numel() {
                    output[idx.offset(i)] += read(a, i);
                }
                pack_values(
                    self.format,
                    shape,
                    output.into_iter().map(|x| {
                        if node.op == Mean {
                            x / (idx.count as f32)
                        } else {
                            x
                        }
                    }),
                    false,
                    &node.id,
                )
            }
            _ => Err(Error::Unsupported {
                node: node.id.clone(),
                operation: node.op.name(),
                reason: "unsupported compact forward",
            }),
        }
    }
    fn reverse_node(
        &self,
        node: &Node,
        inputs: &[&CompactTensor],
        out: &CompactTensor,
        seed: &CompactTensor,
        stats: &mut HalfStatistics,
    ) -> Result<Vec<Vec<f32>>> {
        use Operation::*;
        let a = inputs[0];
        let total = inputs
            .iter()
            .try_fold(0usize, |n, t| checked_add(n, t.numel()))?;
        self.workspace(total, stats)?;
        let mut gradients = inputs
            .iter()
            .map(|t| zeros(t.numel()))
            .collect::<Result<Vec<_>>>()?;
        match node.op {
            Add | Sub | Mul | Div => {
                let b = inputs[1];
                let ia = Broadcast::new(a.shape(), out.shape())?;
                let ib = Broadcast::new(b.shape(), out.shape())?;
                for i in 0..out.numel() {
                    let ai = ia.offset(i);
                    let bi = ib.offset(i);
                    let x = read(a, ai);
                    let y = read(b, bi);
                    let g = read(seed, i);
                    let (dx, dy) = match node.op {
                        Add => (g, g),
                        Sub => (g, -g),
                        Mul => (g * y, g * x),
                        Div => (g / y, -(g / y) * (x / y)),
                        _ => unreachable!(),
                    };
                    gradients[0][ai] += dx;
                    gradients[1][bi] += dy;
                }
            }
            Neg | Relu | Tanh | Sigmoid | Exp | Log | Sqrt => {
                for (i, dst) in gradients[0].iter_mut().enumerate() {
                    let x = read(a, i);
                    let y = read(out, i);
                    let g = read(seed, i);
                    // Derivative uses actual rounded saved activation where
                    // the standard adjoint consumes an output.
                    let derivative = match node.op {
                        Neg => -1.,
                        Relu => {
                            if x > 0. {
                                1.
                            } else {
                                0.
                            }
                        }
                        Tanh => 1. - y * y,
                        Sigmoid => y * (1. - y),
                        Exp => y,
                        Log => 1. / x,
                        Sqrt => 0.5 / y,
                        _ => unreachable!(),
                    };
                    *dst = g * derivative;
                }
            }
            Matmul => {
                let b = inputs[1];
                let (m, k, cols) = (a.shape()[0], a.shape()[1], b.shape()[1]);
                stats.reverse_matmul_nodes += 1;
                for i in 0..m {
                    for j in 0..cols {
                        let g = read(seed, i * cols + j);
                        for d in 0..k {
                            gradients[0][i * k + d] += g * read(b, d * cols + j);
                            gradients[1][d * cols + j] += g * read(a, i * k + d);
                        }
                    }
                }
            }
            Sum | Mean => {
                let idx = ReduceIndex::new(
                    a.shape(),
                    out.shape(),
                    node.attrs.axes.as_deref().expect("validated axes"),
                    node.attrs.keepdim.unwrap_or(false),
                )?;
                for (i, dst) in gradients[0].iter_mut().enumerate() {
                    let g = read(seed, idx.offset(i));
                    *dst = if node.op == Mean {
                        g / (idx.count as f32)
                    } else {
                        g
                    };
                }
            }
            _ => {
                return Err(Error::Unsupported {
                    node: node.id.clone(),
                    operation: node.op.name(),
                    reason: "unsupported compact reverse",
                });
            }
        }
        Ok(gradients)
    }
    pub(super) fn execute(
        self,
        plan: &GraphGrad,
        external: &TensorSet,
        loss: &str,
        cancellation: &TrainingCancellation,
    ) -> Result<(f64, GradientReport, HalfStatistics)> {
        cancellation.check()?;
        let mut stats = HalfStatistics {
            format: self.format,
            forward_nodes: 0,
            reverse_nodes: 0,
            forward_matmul_nodes: 0,
            reverse_matmul_nodes: 0,
            peak_activation_backing_bytes: 0,
            peak_adjoint_backing_bytes: 0,
            peak_f32_workspace_bytes: 0,
            final_unscaled_gradient_bytes: 0,
            scaled_seed: self.scale,
        };
        let mut values = BTreeMap::new();
        let mut connected = plan.trainable.clone();
        let mut activation_bytes = 0usize;
        for (id, value) in resolve_inputs(&plan.graph, external, &plan.limits.graph)? {
            let value = pack_input(self.format, &id, &value)?;
            activation_bytes = checked_add(activation_bytes, value.payload_bytes())?;
            values.insert(id, value);
        }
        for &index in &plan.validated.node_order {
            cancellation.check()?;
            let node = &plan.graph.nodes[index];
            let inputs = node.inputs.iter().map(|id| &values[id]).collect::<Vec<_>>();
            let shape = &plan.validated.values[&node.id].shape;
            let value = self.forward_node(node, &inputs, shape, &mut stats)?;
            activation_bytes = checked_add(activation_bytes, value.payload_bytes())?;
            if activation_bytes > self.limits.max_compact_backing_bytes {
                return Err(Error::Limit("compact activation backing"));
            }
            values.insert(node.id.clone(), value);
            stats.forward_nodes += 1;
            if node.inputs.iter().any(|id| connected.contains(id)) {
                connected.insert(node.id.clone());
            }
        }
        stats.peak_activation_backing_bytes = activation_bytes;
        let loss_value = f64::from(read(&values[loss], 0));
        let mut adjoints = BTreeMap::<String, CompactTensor>::new();
        let reverse_passes = usize::from(connected.contains(loss));
        if reverse_passes != 0 {
            let seed = checked_word(self.format, self.scale as f32, true, loss)?;
            if self.format.decode_f32(seed) == 0. {
                return Err(Error::ScaledGradientOverflow);
            }
            stats.peak_adjoint_backing_bytes = 2;
            if checked_add(activation_bytes, 2)? > self.limits.max_compact_backing_bytes {
                return Err(Error::Limit("compact adjoint memory"));
            }
            adjoints.insert(loss.to_owned(), compact(self.format, &[], vec![seed])?);
        }
        for &index in plan.validated.node_order.iter().rev() {
            cancellation.check()?;
            let node = &plan.graph.nodes[index];
            let Some(seed) = adjoints.remove(&node.id) else {
                continue;
            };
            let inputs = node.inputs.iter().map(|id| &values[id]).collect::<Vec<_>>();
            let out = &values[&node.id];
            let contributions = self.reverse_node(node, &inputs, out, &seed, &mut stats)?;
            stats.reverse_nodes += 1;
            for (id, contribution) in node.inputs.iter().zip(contributions) {
                if !connected.contains(id) {
                    continue;
                }
                let old = adjoints.remove(id);
                let shape = &plan.validated.values[id].shape;
                let bytes = checked_mul(numel(shape)?, 2)?;
                let live = adjoints.values().try_fold(seed.payload_bytes(), |n, t| {
                    checked_add(n, t.payload_bytes())
                })?;
                let live = checked_add(
                    live,
                    checked_add(bytes, old.as_ref().map_or(0, CompactTensor::payload_bytes))?,
                )?;
                stats.peak_adjoint_backing_bytes = stats.peak_adjoint_backing_bytes.max(live);
                if checked_add(activation_bytes, live)? > self.limits.max_compact_backing_bytes {
                    return Err(Error::Limit("compact adjoint memory"));
                }
                let value = pack_values(
                    self.format,
                    shape,
                    contribution
                        .into_iter()
                        .enumerate()
                        .map(|(i, x)| x + old.as_ref().map_or(0., |v| read(v, i))),
                    true,
                    id,
                )?;
                // Old and new immutable compact adjoints coexist until the
                // edge update returns. Count seed and replaced backing too.
                adjoints.insert(id.clone(), value);
            }
        }
        let mut trainable = BTreeMap::new();
        for id in plan.trainable_ids() {
            let gradient = if let Some(t) = adjoints.remove(id) {
                stats.final_unscaled_gradient_bytes = checked_add(
                    stats.final_unscaled_gradient_bytes,
                    checked_mul(t.numel(), 4)?,
                )?;
                if stats.final_unscaled_gradient_bytes > self.limits.max_final_gradient_bytes {
                    return Err(Error::Limit("unscaled gradient storage"));
                }
                let mut unscaled = reserve(t.numel())?;
                for i in 0..t.numel() {
                    let value = f64::from(read(&t, i)) / self.scale;
                    let value = value as f32;
                    if !value.is_finite() {
                        return Err(Error::ScaledGradientOverflow);
                    }
                    unscaled.push(value);
                }
                Some(Tensor::from_f32(unscaled, t.shape())?)
            } else {
                None
            };
            trainable.insert(id.to_owned(), gradient);
        }
        cancellation.check()?;
        Ok((
            loss_value,
            GradientReport {
                trainable,
                reverse_passes,
                tape_nodes: 0,
            },
            stats,
        ))
    }
}
impl HalfWindowTrainer {
    pub fn new(
        plan: GraphGrad,
        parameters: TensorSet,
        config: WindowConfig,
        format: FloatFormat,
        limits: HalfExecutionLimits,
        scaler: LossScaleConfig,
    ) -> Result<Self> {
        admit(&plan, format, limits, scaler)?;
        let inner = WindowTrainer::new(plan, parameters, config)?;
        validate_master(inner.parameters(), format)?;
        let scale = LossScaleState {
            exponent: scaler.initial_exponent,
            consecutive_successes: 0,
            skipped_updates: 0,
        };
        Ok(Self {
            inner,
            format,
            limits,
            scaler,
            scale,
        })
    }
    pub fn parameters(&self) -> &TensorSet {
        self.inner.parameters()
    }
    pub fn steps(&self) -> u64 {
        self.inner.steps()
    }
    pub fn scale(&self) -> LossScaleState {
        self.scale
    }
    pub fn progress(&self) -> Option<WindowProgress> {
        self.inner.progress()
    }
    pub fn slot(&self, id: &str) -> Option<&GroupSlot> {
        self.inner.slot(id)
    }
    pub fn set_frozen(&mut self, id: &str, frozen: bool) -> Result<()> {
        self.inner.set_frozen(id, frozen)
    }
    pub fn begin(&mut self, loss: &str) -> Result<()> {
        self.inner.begin(loss)
    }
    pub fn abort(&mut self) -> bool {
        self.inner.abort()
    }
    pub fn append(
        &mut self,
        feed: &TensorSet,
        weight: f64,
        cancellation: &TrainingCancellation,
    ) -> Result<HalfAppend> {
        let execution = HalfExecution {
            format: self.format,
            limits: self.limits,
            scale: self.scale.scale(),
        };
        match self
            .inner
            .append_impl(feed, weight, cancellation, None, Some(execution))
        {
            Ok((progress, _, Some(statistics))) => Ok(HalfAppend::Accumulated {
                progress,
                statistics,
            }),
            Err(Error::ScaledGradientOverflow) => {
                let scale = self.scale.overflow(self.scaler)?;
                cancellation.check()?;
                self.inner.abort();
                self.scale = scale;
                Ok(HalfAppend::SkippedOverflow { scale })
            }
            Err(e) => Err(e),
            _ => Err(invalid("missing compact execution statistics")),
        }
    }
    pub fn commit(&mut self, cancellation: &TrainingCancellation) -> Result<AccumulatedStep> {
        let window = self
            .inner
            .window
            .as_ref()
            .ok_or_else(|| invalid("no active compact window"))?;
        let (parameters, slots, report) = self.inner.candidate_commit(window, cancellation)?;
        validate_master(&parameters, self.format)?;
        let scale = self.scale.success(self.scaler)?;
        cancellation.check()?;
        self.inner.parameters = parameters;
        self.inner.slots = slots;
        self.inner.step = report.step;
        self.inner.window = None;
        self.scale = scale;
        Ok(report)
    }
}
fn validate_master(parameters: &TensorSet, format: FloatFormat) -> Result<()> {
    for (id, p) in parameters {
        for v in &p.data {
            checked_word(format, v.value() as f32, false, id)?;
        }
    }
    Ok(())
}
mod checkpoint_half;
