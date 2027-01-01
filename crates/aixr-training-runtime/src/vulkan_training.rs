//! Bounded native Vulkan F32 reverse-mode graph and persistent AdamW.
//! All tensor arithmetic, gradients and optimizer state updates are native
//! device operations. Host code only schedules topology, validates scalar
//! observations, and computes scalar optimizer coefficients from step metadata.
//! No autograd or CPU tensor fallback. Immutable device leases permit atomic
//! parameter generation replacement after all synchronous native fences.
use aixr_vulkan::{BinaryOp, GpuBuffer, RowReduction, UnaryOp, VulkanBackend};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
pub enum Error {
    Native(aixr_vulkan::Error),
    Invalid(&'static str),
    Limit(&'static str),
    NonFinite(&'static str),
    Overflow,
    Allocation,
    Checkpoint(&'static str),
}
impl From<aixr_vulkan::Error> for Error {
    fn from(v: aixr_vulkan::Error) -> Self {
        Self::Native(v)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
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
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    Ok(v)
}
fn filled(n: usize, x: f32) -> Result<Vec<f32>> {
    let mut v = reserve(n)?;
    v.resize(n, x);
    Ok(v)
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
}
impl Shape {
    pub const SCALAR: Self = Self { rows: 1, cols: 1 };
    pub fn elements(self) -> Result<usize> {
        if self.rows == 0 || self.cols == 0 {
            Err(Error::Invalid("zero training extent"))
        } else {
            mul(self.rows, self.cols)
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Unary {
    Neg,
    Relu,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sigmoid,
    Silu,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}
pub type NodeId = usize;
#[derive(Debug, Clone)]
pub enum Node {
    Input {
        shape: Shape,
    },
    Parameter {
        name: String,
        shape: Shape,
        trainable: bool,
    },
    Constant {
        shape: Shape,
        values: Vec<f32>,
    },
    Unary {
        op: Unary,
        input: NodeId,
    },
    Binary {
        op: Binary,
        left: NodeId,
        right: NodeId,
    },
    Matmul {
        left: NodeId,
        right: NodeId,
    },
    Transpose {
        input: NodeId,
    },
    /// Add rank-one bias [1,width] to every row.
    Bias {
        input: NodeId,
        bias: NodeId,
    },
    /// Reduce entire input to a scalar.
    Sum {
        input: NodeId,
    },
    Mean {
        input: NodeId,
    },
}
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_nodes: usize,
    pub max_elements_per_tensor: usize,
    /// Conservative logical tape + adjoint/optimizer candidate admission;
    /// real allocator/parameter uploads additionally use backend ceilings.
    pub max_logical_bytes: usize,
    /// Forward+backward matmul scalar terms, separately from elementwise work.
    pub max_dot_terms: usize,
    pub max_checkpoint_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_nodes: 1024,
            max_elements_per_tensor: 16_000_000,
            max_logical_bytes: 1 << 29,
            max_dot_terms: 2_000_000_000,
            max_checkpoint_bytes: 1 << 29,
        }
    }
}
#[derive(Debug, Clone)]
pub struct Plan {
    nodes: Vec<Node>,
    shapes: Vec<Shape>,
    loss: NodeId,
    inputs: Vec<NodeId>,
    parameter_nodes: BTreeMap<String, NodeId>,
    signature: [u8; 32],
    limits: Limits,
    logical_bytes: usize,
    dot_terms: usize,
}
fn digest_usize(h: &mut Sha256, x: usize) {
    h.update((x as u64).to_le_bytes());
}
fn digest_shape(h: &mut Sha256, s: Shape) {
    digest_usize(h, s.rows);
    digest_usize(h, s.cols);
}
impl Plan {
    pub fn compile(nodes: Vec<Node>, loss: NodeId, limits: Limits) -> Result<Self> {
        if nodes.is_empty() || nodes.len() > limits.max_nodes || loss >= nodes.len() {
            return Err(Error::Limit("graph nodes/loss"));
        }
        let mut shapes: Vec<Shape> = reserve(nodes.len())?;
        let mut inputs = reserve(nodes.len())?;
        let mut parameter_nodes = BTreeMap::new();
        let mut hash = Sha256::new();
        hash.update(b"AIXR_GPU_TRAIN_PLAN_V1");
        digest_usize(&mut hash, nodes.len());
        digest_usize(&mut hash, loss);
        let mut bytes = 0usize;
        let mut terms = 0usize;
        let mut trainable = 0usize;
        for (id, node) in nodes.iter().enumerate() {
            let shape_of = |i: NodeId| -> Result<Shape> {
                shapes
                    .get(i)
                    .copied()
                    .ok_or(Error::Invalid("non-topological input"))
            };
            let s = match node {
                Node::Input { shape } => {
                    hash.update([0]);
                    inputs.push(id);
                    *shape
                }
                Node::Parameter {
                    name,
                    shape,
                    trainable: t,
                } => {
                    if name.is_empty()
                        || name.len() > 128
                        || !name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                        || parameter_nodes.insert(name.clone(), id).is_some()
                    {
                        return Err(Error::Invalid("parameter name"));
                    }
                    hash.update([1, u8::from(*t)]);
                    digest_usize(&mut hash, name.len());
                    hash.update(name.as_bytes());
                    if *t {
                        trainable += 1;
                        bytes = add(bytes, mul(shape.elements()?, 4 * 12)?)?;
                    }
                    *shape
                }
                Node::Constant { shape, values } => {
                    if values.len() != shape.elements()? || values.iter().any(|x| !x.is_finite()) {
                        return Err(Error::Invalid("constant payload"));
                    }
                    hash.update([2]);
                    for v in values {
                        hash.update(v.to_bits().to_le_bytes());
                    }
                    *shape
                }
                Node::Unary { op, input } => {
                    hash.update([3, *op as u8]);
                    digest_usize(&mut hash, *input);
                    shape_of(*input)?
                }
                Node::Binary { op, left, right } => {
                    hash.update([4, *op as u8]);
                    digest_usize(&mut hash, *left);
                    digest_usize(&mut hash, *right);
                    let a = shape_of(*left)?;
                    if a != shape_of(*right)? {
                        return Err(Error::Invalid("binary shape"));
                    }
                    a
                }
                Node::Matmul { left, right } => {
                    hash.update([5]);
                    digest_usize(&mut hash, *left);
                    digest_usize(&mut hash, *right);
                    let a = shape_of(*left)?;
                    let b = shape_of(*right)?;
                    if a.cols != b.rows {
                        return Err(Error::Invalid("matmul contraction"));
                    }
                    terms = add(terms, mul(mul(mul(a.rows, a.cols)?, b.cols)?, 3)?)?;
                    Shape {
                        rows: a.rows,
                        cols: b.cols,
                    }
                }
                Node::Transpose { input } => {
                    hash.update([6]);
                    digest_usize(&mut hash, *input);
                    let s = shape_of(*input)?;
                    Shape {
                        rows: s.cols,
                        cols: s.rows,
                    }
                }
                Node::Bias { input, bias } => {
                    hash.update([7]);
                    digest_usize(&mut hash, *input);
                    digest_usize(&mut hash, *bias);
                    let s = shape_of(*input)?;
                    if shape_of(*bias)?
                        != (Shape {
                            rows: 1,
                            cols: s.cols,
                        })
                    {
                        return Err(Error::Invalid("bias shape"));
                    }
                    s
                }
                Node::Sum { input } | Node::Mean { input } => {
                    hash.update([if matches!(node, Node::Sum { .. }) {
                        8
                    } else {
                        9
                    }]);
                    digest_usize(&mut hash, *input);
                    shape_of(*input)?;
                    Shape::SCALAR
                }
            };
            let elements = s.elements()?;
            if elements > limits.max_elements_per_tensor || elements > u32::MAX as usize {
                return Err(Error::Limit("node elements"));
            }
            digest_shape(&mut hash, s);
            // Tape, adjoint, and several live elementwise candidates.
            bytes = add(bytes, mul(elements, 4 * 8)?)?;
            shapes.push(s);
        }
        if shapes[loss] != Shape::SCALAR || trainable == 0 || inputs.is_empty() {
            return Err(Error::Invalid("loss/inputs/trainable parameters"));
        }
        // Require every trainable parameter to have a path to the scalar
        // objective. Disconnected parameters must be explicitly frozen.
        let mut reachable = BTreeSet::new();
        let mut stack = vec![loss];
        while let Some(id) = stack.pop() {
            if !reachable.insert(id) {
                continue;
            }
            match &nodes[id] {
                Node::Unary { input, .. }
                | Node::Transpose { input }
                | Node::Sum { input }
                | Node::Mean { input } => stack.push(*input),
                Node::Binary { left, right, .. } | Node::Matmul { left, right } => {
                    stack.extend([*left, *right])
                }
                Node::Bias { input, bias } => stack.extend([*input, *bias]),
                _ => {}
            }
        }
        if parameter_nodes.values().any(|&id| {
            matches!(
                nodes[id],
                Node::Parameter {
                    trainable: true,
                    ..
                }
            ) && !reachable.contains(&id)
        }) {
            return Err(Error::Invalid("disconnected trainable parameter"));
        }
        if bytes > limits.max_logical_bytes || terms > limits.max_dot_terms {
            return Err(Error::Limit("logical graph work"));
        }
        Ok(Self {
            nodes,
            shapes,
            loss,
            inputs,
            parameter_nodes,
            signature: hash.finalize().into(),
            limits,
            logical_bytes: bytes,
            dot_terms: terms,
        })
    }
    pub fn signature(&self) -> [u8; 32] {
        self.signature
    }
    pub fn shapes(&self) -> &[Shape] {
        &self.shapes
    }
    pub fn input_shapes(&self) -> Vec<Shape> {
        self.inputs.iter().map(|&i| self.shapes[i]).collect()
    }
    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }
    pub fn dot_terms(&self) -> usize {
        self.dot_terms
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamW {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
}
impl Default for AdamW {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
        }
    }
}
impl AdamW {
    fn validate(self) -> Result<()> {
        if !self.learning_rate.is_normal()
            || self.learning_rate <= 0.
            || !(0.0..1.0).contains(&self.beta1)
            || !(0.0..1.0).contains(&self.beta2)
            || !self.epsilon.is_normal()
            || self.epsilon <= 0.
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.
        {
            return Err(Error::Invalid("AdamW config"));
        }
        Ok(())
    }
    fn fingerprint(self, plan: [u8; 32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"AIXR_GPU_ADAMW_V1");
        h.update(plan);
        for x in [
            self.learning_rate,
            self.beta1,
            self.beta2,
            self.epsilon,
            self.weight_decay,
        ] {
            h.update(x.to_bits().to_le_bytes());
        }
        h.finalize().into()
    }
}
#[derive(Clone)]
struct Param {
    value: GpuBuffer,
    moments: Option<Moments>,
}
#[derive(Clone)]
enum Moments {
    F32(GpuBuffer, GpuBuffer),
    Compact(aixr_vulkan::GpuCompactTensor, aixr_vulkan::GpuCompactTensor),
}
impl Moments {
    fn dense(&self, gpu: &VulkanBackend) -> Result<(GpuBuffer, GpuBuffer)> {
        Ok(match self {
            Self::F32(m, v) => (m.clone(), v.clone()),
            Self::Compact(m, v) => (gpu.f32_from_compact(m)?, gpu.f32_from_compact(v)?),
        })
    }
    fn store(
        gpu: &VulkanBackend,
        m: GpuBuffer,
        v: GpuBuffer,
        shape: Shape,
        policy: Option<MixedPolicy>,
    ) -> Result<Self> {
        Ok(match policy {
            Some(p) if p.compact_moments => Self::Compact(
                gpu.compact_from_f32(&m, &[shape.rows, shape.cols], p.format)?,
                gpu.compact_from_f32(&v, &[shape.rows, shape.cols], p.format)?,
            ),
            _ => Self::F32(m, v),
        })
    }
    fn bytes(&self) -> u64 {
        match self {
            Self::F32(m, v) => m.logical_bytes() + v.logical_bytes(),
            Self::Compact(m, v) => m.packed_word_bytes() + v.packed_word_bytes(),
        }
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Report {
    pub step: u64,
    pub loss: f32,
    pub trainable_parameters: usize,
    pub frozen_parameters: usize,
    pub native_dispatches: u64,
    pub native_submissions: u64,
    pub explicit_scalar_readback_bytes: u64,
    pub tensor_upload_bytes: u64,
    pub backend_parameter_upload_bytes: u64,
    pub persistent_value_bytes: usize,
    pub persistent_moment_bytes: usize,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedPolicy {
    pub format: aixr_precision::FloatFormat,
    pub loss_scale: f32,
    pub round_activations: bool,
    pub compact_moments: bool,
}
impl MixedPolicy {
    fn validate(self) -> Result<()> {
        if !self.loss_scale.is_finite() || self.loss_scale < 1. || self.loss_scale > 65536. {
            return Err(Error::Invalid("mixed loss scale"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MigrationReport {
    pub parameter_bytes: usize,
    pub moment_bytes: usize,
    pub constant_bytes: usize,
    pub native_copy_bytes: u64,
    pub host_staged_bytes: u64,
}
#[derive(Clone)]
pub struct Trainer {
    gpu: VulkanBackend,
    plan: Plan,
    optimizer: AdamW,
    frozen_identity: [u8; 32],
    constant: Vec<Option<GpuBuffer>>,
    parameters: BTreeMap<NodeId, Param>,
    mixed: Option<MixedPolicy>,
    gradient_only: bool,
    compact: BTreeMap<NodeId, aixr_vulkan::GpuCompactTensor>,
    step: u64,
    report: Report,
}
/// Resident gradient outputs; caller can explicitly read them through the
/// selected backend. Gradients never cross to CPU inside the optimizer.
pub struct Gradients {
    pub loss: GpuBuffer,
    pub trainable: BTreeMap<String, GpuBuffer>,
    pub output_tape: Vec<GpuBuffer>,
    pub validation_readback_bytes: u64,
}
/// Explicit vector-Jacobian product for a compiled native graph. Outputs
/// remain resident and input adjoints follow the plan's external input order.
pub struct DeviceVjp {
    pub output: GpuBuffer,
    pub input_gradients: Vec<GpuBuffer>,
    pub trainable: BTreeMap<String, GpuBuffer>,
    pub validation_readback_bytes: u64,
}
struct DeviceMath<'a> {
    gpu: &'a VulkanBackend,
    validation: u64,
}
impl DeviceMath<'_> {
    fn constant(&self, n: usize, v: f32) -> Result<GpuBuffer> {
        if !v.is_finite() {
            return Err(Error::NonFinite("coefficient"));
        }
        Ok(self.gpu.upload(&filled(n, v)?)?)
    }
    fn unary(&self, op: UnaryOp, x: &GpuBuffer) -> Result<GpuBuffer> {
        Ok(self.gpu.unary_buffer(op, x)?)
    }
    fn binary(&self, op: BinaryOp, x: &GpuBuffer, y: &GpuBuffer) -> Result<GpuBuffer> {
        Ok(self.gpu.binary_buffers(op, x, y)?)
    }
    fn scale(&self, x: &GpuBuffer, v: f32) -> Result<GpuBuffer> {
        let scalar = self.constant(x.len(), v)?;
        self.binary(BinaryOp::Mul, x, &scalar)
    }
    fn shift(&self, x: &GpuBuffer, v: f32) -> Result<GpuBuffer> {
        let scalar = self.constant(x.len(), v)?;
        self.binary(BinaryOp::Add, x, &scalar)
    }
    fn finite(&mut self, x: &GpuBuffer, what: &'static str) -> Result<()> {
        let abs = self.unary(UnaryOp::Abs, x)?;
        let max = self
            .gpu
            .reduce_rows_buffer(&abs, 1, x.len(), RowReduction::Max)?;
        let value = self.gpu.download(&max)?;
        self.validation = self.validation.checked_add(4).ok_or(Error::Overflow)?;
        if value.len() != 1 || !value[0].is_finite() {
            return Err(Error::NonFinite(what));
        }
        Ok(())
    }
    fn positive(&mut self, x: &GpuBuffer, what: &'static str) -> Result<()> {
        let min = self
            .gpu
            .reduce_rows_buffer(x, 1, x.len(), RowReduction::Min)?;
        let value = self.gpu.download(&min)?;
        self.validation = self.validation.checked_add(4).ok_or(Error::Overflow)?;
        if value.len() != 1 || !value[0].is_finite() || value[0] <= 0. {
            return Err(Error::NonFinite(what));
        }
        Ok(())
    }
    fn transpose(&self, x: &GpuBuffer, s: Shape) -> Result<GpuBuffer> {
        Ok(self.gpu.transpose_matrix_buffer(x, s.rows, s.cols)?)
    }
    fn matmul(&self, x: &GpuBuffer, y: &GpuBuffer, a: Shape, b: Shape) -> Result<GpuBuffer> {
        Ok(self.gpu.matmul_buffers(x, y, a.rows, a.cols, b.cols)?)
    }
    fn accumulate(
        &mut self,
        grads: &mut [Option<GpuBuffer>],
        index: usize,
        value: GpuBuffer,
    ) -> Result<()> {
        let next = if let Some(old) = grads[index].take() {
            self.binary(BinaryOp::Add, &old, &value)?
        } else {
            value
        };
        self.finite(&next, "adjoint accumulation")?;
        grads[index] = Some(next);
        Ok(())
    }
    fn broadcast_scalar(&self, scalar: &GpuBuffer, n: usize, scale: f32) -> Result<GpuBuffer> {
        let full = self.constant(n, scale)?;
        Ok(self.gpu.matmul_buffers(&full, scalar, n, 1, 1)?)
    }
}
impl Trainer {
    pub fn new(
        gpu: VulkanBackend,
        plan: Plan,
        initial: &BTreeMap<String, Vec<f32>>,
        optimizer: AdamW,
    ) -> Result<Self> {
        Self::new_internal(gpu, plan, initial, optimizer, false)
    }

    fn new_internal(
        gpu: VulkanBackend,
        plan: Plan,
        initial: &BTreeMap<String, Vec<f32>>,
        optimizer: AdamW,
        gradient_only: bool,
    ) -> Result<Self> {
        optimizer.validate()?;
        gpu.check_health()?;
        if initial.len() != plan.parameter_nodes.len() {
            return Err(Error::Invalid("initial parameter set"));
        }
        for (name, &id) in &plan.parameter_nodes {
            let values = initial
                .get(name)
                .ok_or(Error::Invalid("missing initial parameter"))?;
            if values.len() != plan.shapes[id].elements()? || values.iter().any(|v| !v.is_finite())
            {
                return Err(Error::Invalid("initial parameter values"));
            }
        }
        let mut frozen_hash = Sha256::new();
        frozen_hash.update(b"AIXR_GPU_FROZEN_V1");
        for (name, &id) in &plan.parameter_nodes {
            if matches!(
                plan.nodes[id],
                Node::Parameter {
                    trainable: false,
                    ..
                }
            ) {
                digest_usize(&mut frozen_hash, name.len());
                frozen_hash.update(name.as_bytes());
                for v in &initial[name] {
                    frozen_hash.update(v.to_bits().to_le_bytes());
                }
            }
        }
        let frozen_identity = frozen_hash.finalize().into();
        let mut constant = reserve(plan.nodes.len())?;
        constant.resize_with(plan.nodes.len(), || None);
        let mut parameters = BTreeMap::new();
        for (id, node) in plan.nodes.iter().enumerate() {
            match node {
                Node::Constant { values, .. } => constant[id] = Some(gpu.upload(values)?),
                Node::Parameter {
                    name,
                    shape,
                    trainable,
                } => {
                    let value = gpu.upload(&initial[name])?;
                    let moments = if *trainable && !gradient_only {
                        let zeros = filled(shape.elements()?, 0.)?;
                        Some(Moments::F32(gpu.upload(&zeros)?, gpu.upload(&zeros)?))
                    } else {
                        None
                    };
                    parameters.insert(id, Param { value, moments });
                }
                _ => {}
            }
        }
        Ok(Self {
            gpu,
            plan,
            optimizer,
            frozen_identity,
            constant,
            parameters,
            mixed: None,
            gradient_only,
            compact: BTreeMap::new(),
            step: 0,
            report: Report::default(),
        })
    }
    /// The master values remain F32; moments have explicit storage policy. Native compact
    /// storage is constructed atomically from all trainable masters.
    pub fn set_mixed_policy(&mut self, policy: Option<MixedPolicy>) -> Result<()> {
        let mut packed = BTreeMap::new();
        if let Some(p) = policy {
            p.validate()?;
            let extra = self
                .parameters
                .values()
                .filter(|x| x.moments.is_some())
                .try_fold(0usize, |sum, x| {
                    add(sum, mul(x.value.len().div_ceil(2), 4)?)
                })?;
            if add(self.plan.logical_bytes, extra)? > self.plan.limits.max_logical_bytes {
                return Err(Error::Limit("mixed storage bytes"));
            }
            for (&id, state) in &self.parameters {
                if state.moments.is_some() {
                    let shape = self.plan.shapes[id];
                    packed.insert(
                        id,
                        self.gpu.compact_from_f32(
                            &state.value,
                            &[shape.rows, shape.cols],
                            p.format,
                        )?,
                    );
                }
            }
        }
        let mut new_moments = BTreeMap::new();
        for (&id, state) in &self.parameters {
            if let Some(mom) = &state.moments {
                let (m, v) = mom.dense(&self.gpu)?;
                new_moments.insert(
                    id,
                    Moments::store(&self.gpu, m, v, self.plan.shapes[id], policy)?,
                );
            }
        }
        for (id, mom) in new_moments {
            self.parameters
                .get_mut(&id)
                .ok_or(Error::Invalid("parameter generation"))?
                .moments = Some(mom);
        }
        self.compact = packed;
        self.mixed = policy;
        Ok(())
    }
    pub fn mixed_policy(&self) -> Option<MixedPolicy> {
        self.mixed
    }
    pub fn compact_bytes(&self) -> u64 {
        self.compact.values().map(|x| x.packed_word_bytes()).sum()
    }
    pub fn compact_parameter_device(
        &self,
        name: &str,
    ) -> Result<Option<aixr_vulkan::GpuCompactTensor>> {
        let id = self
            .plan
            .parameter_nodes
            .get(name)
            .ok_or(Error::Invalid("unknown parameter"))?;
        Ok(self.compact.get(id).cloned())
    }
    /// Entire candidate generation is built on destination before swapping
    /// context, including constants, frozen weight, master, moments and
    /// compact mirrors. Distinct contexts explicitly use host staging.
    pub fn migrate(&mut self, dest: VulkanBackend, max_bytes: usize) -> Result<MigrationReport> {
        let mut report = MigrationReport::default();
        for p in self.parameters.values() {
            report.parameter_bytes = add(report.parameter_bytes, mul(p.value.len(), 4)?)?;
            if p.moments.is_some() {
                report.moment_bytes = add(report.moment_bytes, mul(p.value.len(), 8)?)?;
            }
        }
        for c in self.constant.iter().flatten() {
            report.constant_bytes = add(report.constant_bytes, mul(c.len(), 4)?)?;
        }
        let total = add(
            add(report.parameter_bytes, report.moment_bytes)?,
            report.constant_bytes,
        )?;
        if total > max_bytes {
            return Err(Error::Limit("migration bytes"));
        }
        let mut move_one = |buf: &GpuBuffer| -> Result<GpuBuffer> {
            let cap = aixr_vulkan::TransferBudget {
                max_payload_bytes: buf.logical_bytes(),
            };
            let (out, r) = if dest.session_id() == self.gpu.session_id() {
                dest.copy_device_buffer(buf, 0..buf.len(), cap)?
            } else {
                dest.copy_host_staged_from(&self.gpu, buf, 0..buf.len(), cap)?
            };
            report.native_copy_bytes = report
                .native_copy_bytes
                .checked_add(r.native_device_copy_bytes)
                .ok_or(Error::Overflow)?;
            report.host_staged_bytes = report
                .host_staged_bytes
                .checked_add(r.host_download_bytes)
                .and_then(|x| x.checked_add(r.host_upload_bytes))
                .ok_or(Error::Overflow)?;
            Ok(out)
        };
        let mut constants = reserve(self.constant.len())?;
        for c in &self.constant {
            constants.push(c.as_ref().map(&mut move_one).transpose()?);
        }
        let mut parameters = BTreeMap::new();
        let mut packed = BTreeMap::new();
        for (&id, p) in &self.parameters {
            let value = move_one(&p.value)?;
            let moments = p
                .moments
                .as_ref()
                .map(|mom| {
                    let (m, v) = mom.dense(&self.gpu)?;
                    Moments::store(
                        &dest,
                        move_one(&m)?,
                        move_one(&v)?,
                        self.plan.shapes[id],
                        self.mixed,
                    )
                })
                .transpose()?;
            if moments.is_some()
                && let Some(policy) = self.mixed
            {
                let sh = self.plan.shapes[id];
                packed.insert(
                    id,
                    dest.compact_from_f32(&value, &[sh.rows, sh.cols], policy.format)?,
                );
            }
            parameters.insert(id, Param { value, moments });
        }
        self.gpu = dest;
        self.constant = constants;
        self.parameters = parameters;
        self.compact = packed;
        self.report = Report::default();
        Ok(report)
    }
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    pub fn backend(&self) -> &VulkanBackend {
        &self.gpu
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    pub fn report(&self) -> Report {
        self.report
    }
    pub fn parameter_device(&self, name: &str) -> Result<GpuBuffer> {
        let id = self
            .plan
            .parameter_nodes
            .get(name)
            .ok_or(Error::Invalid("unknown parameter"))?;
        Ok(self.parameters[id].value.clone())
    }
    pub fn parameter(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.gpu.download(&self.parameter_device(name)?)?)
    }
    pub fn moments_device(&self, name: &str) -> Result<Option<(GpuBuffer, GpuBuffer)>> {
        let id = self
            .plan
            .parameter_nodes
            .get(name)
            .ok_or(Error::Invalid("unknown parameter"))?;
        self.parameters[id]
            .moments
            .as_ref()
            .map(|m| m.dense(&self.gpu))
            .transpose()
    }
    fn preflight_inputs(&self, inputs: &[GpuBuffer]) -> Result<()> {
        if inputs.len() != self.plan.inputs.len() {
            return Err(Error::Invalid("input count"));
        }
        for (&id, x) in self.plan.inputs.iter().zip(inputs) {
            if x.len() != self.plan.shapes[id].elements()? {
                return Err(Error::Invalid("input length"));
            }
        }
        Ok(())
    }
    fn forward(&self, inputs: &[GpuBuffer], math: &mut DeviceMath<'_>) -> Result<Vec<GpuBuffer>> {
        self.preflight_inputs(inputs)?;
        let mut tensor: Vec<GpuBuffer> = reserve(self.plan.nodes.len())?;
        let mut feed = inputs.iter();
        for (id, node) in self.plan.nodes.iter().enumerate() {
            let x = match node {
                Node::Input { .. } => feed.next().ok_or(Error::Invalid("input count"))?.clone(),
                Node::Constant { .. } => self.constant[id]
                    .as_ref()
                    .ok_or(Error::Invalid("missing constant"))?
                    .clone(),
                Node::Parameter { .. } => match self.compact.get(&id) {
                    Some(v) => self.gpu.f32_from_compact(v)?,
                    None => self.parameters[&id].value.clone(),
                },
                Node::Unary { op, input } => {
                    let v = &tensor[*input];
                    if matches!(op, Unary::Log | Unary::Sqrt) {
                        math.positive(v, "log/sqrt requires strictly positive inputs")?;
                    }
                    math.unary(
                        match op {
                            Unary::Neg => UnaryOp::Neg,
                            Unary::Relu => UnaryOp::Relu,
                            Unary::Exp => UnaryOp::Exp,
                            Unary::Log => UnaryOp::Log,
                            Unary::Sqrt => UnaryOp::Sqrt,
                            Unary::Tanh => UnaryOp::Tanh,
                            Unary::Sigmoid => UnaryOp::Sigmoid,
                            Unary::Silu => UnaryOp::Silu,
                        },
                        v,
                    )?
                }
                Node::Binary { op, left, right } => math.binary(
                    match op {
                        Binary::Add => BinaryOp::Add,
                        Binary::Sub => BinaryOp::Sub,
                        Binary::Mul => BinaryOp::Mul,
                        Binary::Div => BinaryOp::Div,
                    },
                    &tensor[*left],
                    &tensor[*right],
                )?,
                Node::Matmul { left, right } => math.matmul(
                    &tensor[*left],
                    &tensor[*right],
                    self.plan.shapes[*left],
                    self.plan.shapes[*right],
                )?,
                Node::Transpose { input } => {
                    math.transpose(&tensor[*input], self.plan.shapes[*input])?
                }
                Node::Bias { input, bias } => {
                    let s = self.plan.shapes[*input];
                    self.gpu
                        .add_bias_buffers(&tensor[*input], &tensor[*bias], s.rows, s.cols)?
                }
                Node::Sum { input } | Node::Mean { input } => self.gpu.reduce_rows_buffer(
                    &tensor[*input],
                    1,
                    tensor[*input].len(),
                    if matches!(node, Node::Sum { .. }) {
                        RowReduction::Sum
                    } else {
                        RowReduction::Mean
                    },
                )?,
            };
            math.finite(&x, "forward tensor")?;
            let x = if let Some(policy) = self.mixed {
                if policy.round_activations
                    && id != self.plan.loss
                    && !matches!(
                        node,
                        Node::Input { .. } | Node::Constant { .. } | Node::Parameter { .. }
                    )
                {
                    let shape = self.plan.shapes[id];
                    let packed =
                        self.gpu
                            .compact_from_f32(&x, &[shape.rows, shape.cols], policy.format)?;
                    self.gpu.f32_from_compact(&packed)?
                } else {
                    x
                }
            } else {
                x
            };
            tensor.push(x);
        }
        Ok(tensor)
    }
    pub fn evaluate_device(&self, inputs: &[GpuBuffer], output: NodeId) -> Result<GpuBuffer> {
        if output >= self.plan.nodes.len() {
            return Err(Error::Invalid("output node"));
        }
        let mut math = DeviceMath {
            gpu: &self.gpu,
            validation: 0,
        };
        self.forward(inputs, &mut math).map(|x| x[output].clone())
    }
    pub fn gradients_device(&self, inputs: &[GpuBuffer]) -> Result<Gradients> {
        let mut math = DeviceMath {
            gpu: &self.gpu,
            validation: 0,
        };
        let tape = self.forward(inputs, &mut math)?;
        let seed = math.constant(1, self.mixed.map_or(1., |p| p.loss_scale))?;
        let mut grads = self.backward_seeded(&tape, self.plan.loss, seed, &mut math)?;
        let mut out = BTreeMap::new();
        for (name, &id) in &self.plan.parameter_nodes {
            if matches!(
                self.plan.nodes[id],
                Node::Parameter {
                    trainable: true,
                    ..
                }
            ) {
                let scaled = match grads[id].take() {
                    Some(v) => v,
                    None if self.gradient_only => {
                        math.constant(self.plan.shapes[id].elements()?, 0.)?
                    }
                    None => return Err(Error::Invalid("missing parameter gradient")),
                };
                math.finite(&scaled, "scaled gradient")?;
                let gradient = match self.mixed {
                    Some(p) => math.scale(&scaled, 1. / p.loss_scale)?,
                    None => scaled,
                };
                math.finite(&gradient, "unscaled gradient")?;
                out.insert(name.clone(), gradient);
            }
        }
        Ok(Gradients {
            loss: tape[self.plan.loss].clone(),
            trainable: out,
            output_tape: tape,
            validation_readback_bytes: math.validation,
        })
    }
    pub fn vjp_device(
        &self,
        inputs: &[GpuBuffer],
        output: NodeId,
        seed: &GpuBuffer,
    ) -> Result<DeviceVjp> {
        if output >= self.plan.nodes.len()
            || seed.len() != self.plan.shapes[output].elements()?
            || self.mixed.is_some()
        {
            return Err(Error::Invalid("seeded VJP output/precision contract"));
        }
        let mut math = DeviceMath {
            gpu: &self.gpu,
            validation: 0,
        };
        math.finite(seed, "VJP seed")?;
        let tape = self.forward(inputs, &mut math)?;
        let mut grads = self.backward_seeded(&tape, output, seed.clone(), &mut math)?;
        let mut extract = |id: NodeId| -> Result<GpuBuffer> {
            let v = match grads[id].take() {
                Some(v) => v,
                None => math.constant(self.plan.shapes[id].elements()?, 0.)?,
            };
            math.finite(&v, "VJP gradient")?;
            Ok(v)
        };
        let input_gradients = self
            .plan
            .inputs
            .iter()
            .map(|&id| extract(id))
            .collect::<Result<Vec<_>>>()?;
        let trainable = self
            .plan
            .parameter_nodes
            .iter()
            .filter(|(_, id)| {
                matches!(
                    self.plan.nodes[**id],
                    Node::Parameter {
                        trainable: true,
                        ..
                    }
                )
            })
            .map(|(name, &id)| Ok((name.clone(), extract(id)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok(DeviceVjp {
            output: tape[output].clone(),
            input_gradients,
            trainable,
            validation_readback_bytes: math.validation,
        })
    }
    fn backward_seeded(
        &self,
        tape: &[GpuBuffer],
        output: NodeId,
        seed: GpuBuffer,
        math: &mut DeviceMath<'_>,
    ) -> Result<Vec<Option<GpuBuffer>>> {
        let mut grads = reserve(tape.len())?;
        grads.resize_with(tape.len(), || None);
        grads[output] = Some(seed);
        for id in (0..tape.len()).rev() {
            if matches!(
                self.plan.nodes[id],
                Node::Input { .. } | Node::Constant { .. } | Node::Parameter { .. }
            ) {
                continue;
            }
            let Some(d) = grads[id].take() else {
                continue;
            };
            match &self.plan.nodes[id] {
                Node::Input { .. } | Node::Parameter { .. } | Node::Constant { .. } => {
                    unreachable!()
                }
                Node::Unary { op, input } => {
                    let x = &tape[*input];
                    let y = &tape[id];
                    let g = match op {
                        Unary::Neg => math.unary(UnaryOp::Neg, &d)?,
                        Unary::Relu => {
                            let zero = math.constant(x.len(), 0.)?;
                            let pos = math.binary(BinaryOp::Greater, x, &zero)?;
                            math.binary(BinaryOp::Mul, &d, &pos)?
                        }
                        Unary::Exp => math.binary(BinaryOp::Mul, &d, y)?,
                        Unary::Log => math.binary(BinaryOp::Div, &d, x)?,
                        Unary::Sqrt => {
                            let den = math.scale(y, 2.)?;
                            math.binary(BinaryOp::Div, &d, &den)?
                        }
                        Unary::Tanh => {
                            let sq = math.binary(BinaryOp::Mul, y, y)?;
                            let negative = math.unary(UnaryOp::Neg, &sq)?;
                            let v = math.shift(&negative, 1.)?;
                            math.binary(BinaryOp::Mul, &d, &v)?
                        }
                        Unary::Sigmoid => {
                            let ny = math.unary(UnaryOp::Neg, y)?;
                            let om = math.shift(&ny, 1.)?;
                            let factor = math.binary(BinaryOp::Mul, y, &om)?;
                            math.binary(BinaryOp::Mul, &d, &factor)?
                        }
                        Unary::Silu => {
                            let sigmoid = math.unary(UnaryOp::Sigmoid, x)?;
                            let ns = math.unary(UnaryOp::Neg, &sigmoid)?;
                            let om = math.shift(&ns, 1.)?;
                            let local = math.binary(BinaryOp::Mul, y, &om)?;
                            let factor = math.binary(BinaryOp::Add, &sigmoid, &local)?;
                            math.binary(BinaryOp::Mul, &d, &factor)?
                        }
                    };
                    math.accumulate(&mut grads, *input, g)?;
                }
                Node::Binary { op, left, right } => {
                    let a = &tape[*left];
                    let b = &tape[*right];
                    let (da, db) = match op {
                        Binary::Add => (d.clone(), d),
                        Binary::Sub => (d.clone(), math.unary(UnaryOp::Neg, &d)?),
                        Binary::Mul => (
                            math.binary(BinaryOp::Mul, &d, b)?,
                            math.binary(BinaryOp::Mul, &d, a)?,
                        ),
                        Binary::Div => {
                            let da = math.binary(BinaryOp::Div, &d, b)?;
                            let y = &tape[id];
                            let dy = math.binary(BinaryOp::Mul, &da, y)?;
                            (da, math.unary(UnaryOp::Neg, &dy)?)
                        }
                    };
                    math.accumulate(&mut grads, *left, da)?;
                    math.accumulate(&mut grads, *right, db)?;
                }
                Node::Matmul { left, right } => {
                    let a = &tape[*left];
                    let b = &tape[*right];
                    let sa = self.plan.shapes[*left];
                    let sb = self.plan.shapes[*right];
                    let sd = self.plan.shapes[id];
                    let bt = math.transpose(b, sb)?;
                    let at = math.transpose(a, sa)?;
                    let da = math.matmul(
                        &d,
                        &bt,
                        sd,
                        Shape {
                            rows: sb.cols,
                            cols: sb.rows,
                        },
                    )?;
                    let db = math.matmul(
                        &at,
                        &d,
                        Shape {
                            rows: sa.cols,
                            cols: sa.rows,
                        },
                        sd,
                    )?;
                    math.accumulate(&mut grads, *left, da)?;
                    math.accumulate(&mut grads, *right, db)?;
                }
                Node::Transpose { input } => {
                    let x = math.transpose(&d, self.plan.shapes[id])?;
                    math.accumulate(&mut grads, *input, x)?;
                }
                Node::Bias { input, bias } => {
                    let s = self.plan.shapes[*input];
                    let trans = math.transpose(&d, s)?;
                    let db =
                        self.gpu
                            .reduce_rows_buffer(&trans, s.cols, s.rows, RowReduction::Sum)?;
                    math.accumulate(&mut grads, *input, d)?;
                    math.accumulate(&mut grads, *bias, db)?;
                }
                Node::Sum { input } | Node::Mean { input } => {
                    let n = tape[*input].len();
                    let scale = if matches!(self.plan.nodes[id], Node::Mean { .. }) {
                        1. / n as f32
                    } else {
                        1.
                    };
                    let g = math.broadcast_scalar(&d, n, scale)?;
                    math.accumulate(&mut grads, *input, g)?;
                }
            }
        }
        Ok(grads)
    }
    pub fn step_device(&mut self, inputs: &[GpuBuffer]) -> Result<Report> {
        if self.gradient_only {
            return Err(Error::Invalid(
                "gradient-only graph has no replicated optimizer",
            ));
        }
        self.preflight_inputs(inputs)?;
        let next_step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        if next_step > 1_000_000_000 {
            return Err(Error::Limit("optimizer step"));
        }
        let before = self.gpu.stats();
        let g = self.gradients_device(inputs)?;
        let mut math = DeviceMath {
            gpu: &self.gpu,
            validation: g.validation_readback_bytes,
        };
        let loss = self.gpu.download(&g.loss)?;
        math.validation = math.validation.checked_add(4).ok_or(Error::Overflow)?;
        if loss.len() != 1 || !loss[0].is_finite() {
            return Err(Error::NonFinite("loss metric"));
        }
        let opt = self.optimizer;
        let correction1 = 1. - f64::from(opt.beta1).powf(next_step as f64);
        let correction2 = 1. - f64::from(opt.beta2).powf(next_step as f64);
        let mut next = BTreeMap::new();
        for (name, &id) in &self.plan.parameter_nodes {
            let old = &self.parameters[&id];
            let Some(state) = old.moments.as_ref() else {
                continue;
            };
            let (mom, variance) = state.dense(&self.gpu)?;
            let grad = g
                .trainable
                .get(name)
                .ok_or(Error::Invalid("missing gradient"))?;
            let m1 = math.scale(&mom, opt.beta1)?;
            let m2 = math.scale(grad, 1. - opt.beta1)?;
            let new_m = math.binary(BinaryOp::Add, &m1, &m2)?;
            let square = math.binary(BinaryOp::Mul, grad, grad)?;
            let v1 = math.scale(&variance, opt.beta2)?;
            let v2 = math.scale(&square, 1. - opt.beta2)?;
            let new_v = math.binary(BinaryOp::Add, &v1, &v2)?;
            math.finite(&new_m, "AdamW first moment")?;
            math.finite(&new_v, "AdamW second moment")?;
            let mhat = math.scale(&new_m, (1. / correction1) as f32)?;
            let vhat = math.scale(&new_v, (1. / correction2) as f32)?;
            let root = math.unary(UnaryOp::Sqrt, &vhat)?;
            let denom = math.shift(&root, opt.epsilon)?;
            let adaptive = math.binary(BinaryOp::Div, &mhat, &denom)?;
            let decay = math.scale(&old.value, opt.weight_decay)?;
            let combined = math.binary(BinaryOp::Add, &adaptive, &decay)?;
            let delta = math.scale(&combined, opt.learning_rate)?;
            let new_weight = math.binary(BinaryOp::Sub, &old.value, &delta)?;
            math.finite(&new_weight, "AdamW candidate weight")?;
            next.insert(
                id,
                Param {
                    value: new_weight,
                    moments: Some(Moments::store(
                        &self.gpu,
                        new_m,
                        new_v,
                        self.plan.shapes[id],
                        self.mixed,
                    )?),
                },
            );
        }
        let mut packed = BTreeMap::new();
        if let Some(policy) = self.mixed {
            for (&id, state) in &next {
                let shape = self.plan.shapes[id];
                packed.insert(
                    id,
                    self.gpu.compact_from_f32(
                        &state.value,
                        &[shape.rows, shape.cols],
                        policy.format,
                    )?,
                );
            }
        }
        // All native commands above have completed and candidate tensors
        // passed scalar finite checks. Only now replace persistent state.
        let after = self.gpu.stats();
        let mut value_bytes = 0usize;
        let mut moment_bytes = 0usize;
        for p in self.parameters.values() {
            value_bytes = add(value_bytes, mul(p.value.len(), 4)?)?;
            if let Some(mom) = &p.moments {
                moment_bytes = add(
                    moment_bytes,
                    usize::try_from(mom.bytes()).map_err(|_| Error::Overflow)?,
                )?;
            }
        }
        let report = Report {
            step: next_step,
            loss: loss[0],
            trainable_parameters: next.len(),
            frozen_parameters: self.parameters.len() - next.len(),
            native_dispatches: after.dispatches.saturating_sub(before.dispatches),
            native_submissions: after.submissions.saturating_sub(before.submissions),
            explicit_scalar_readback_bytes: math.validation,
            tensor_upload_bytes: after
                .tensor_upload_bytes
                .saturating_sub(before.tensor_upload_bytes),
            backend_parameter_upload_bytes: after
                .parameter_upload_bytes
                .saturating_sub(before.parameter_upload_bytes),
            persistent_value_bytes: value_bytes,
            persistent_moment_bytes: moment_bytes,
        };
        for (id, state) in next {
            self.parameters.insert(id, state);
        }
        self.compact = packed;
        self.step = next_step;
        self.report = report;
        Ok(report)
    }
    /// Retry a genuinely overflowed scaled reverse pass with a smaller
    /// loss scale. Failed candidates never publish parameter/moment/step
    /// state or loss-scale metadata. Non-numerical failures are not retried.
    pub fn step_mixed_with_backoff(
        &mut self,
        inputs: &[GpuBuffer],
        max_retries: usize,
    ) -> Result<(Report, usize)> {
        let old = self
            .mixed
            .ok_or(Error::Invalid("mixed training not enabled"))?;
        if max_retries > 16 {
            return Err(Error::Limit("mixed retry budget"));
        }
        let mut retries = 0;
        loop {
            match self.step_device(inputs) {
                Ok(r) => return Ok((r, retries)),
                Err(e) => {
                    let numerical = matches!(
                        &e,
                        Error::NonFinite(_) | Error::Native(aixr_vulkan::Error::NonFinite { .. })
                    );
                    let scale = self.mixed.expect("set policy").loss_scale;
                    if !numerical || retries == max_retries || scale <= 1. {
                        self.mixed = Some(old);
                        return Err(e);
                    }
                    self.mixed = Some(MixedPolicy {
                        loss_scale: (scale * 0.5).max(1.),
                        ..old
                    });
                    retries += 1;
                }
            }
        }
    }
    pub fn upload_inputs(&self, inputs: &[Vec<f32>]) -> Result<Vec<GpuBuffer>> {
        if inputs.len() != self.plan.inputs.len() {
            return Err(Error::Invalid("input count"));
        }
        for (&id, v) in self.plan.inputs.iter().zip(inputs) {
            if v.len() != self.plan.shapes[id].elements()? || v.iter().any(|x| !x.is_finite()) {
                return Err(Error::Invalid("input shape/value"));
            }
        }
        inputs
            .iter()
            .map(|v| self.gpu.upload(v).map_err(Error::from))
            .collect()
    }
    pub fn step(&mut self, inputs: &[Vec<f32>]) -> Result<Report> {
        let native = self.upload_inputs(inputs)?;
        self.step_device(&native)
    }
}

const CHECKPOINT_MAGIC: &[u8; 8] = b"AXVTRN01";
struct ReadCursor<'a> {
    bytes: &'a [u8],
    at: usize,
}
impl<'a> ReadCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = add(self.at, n)?;
        let data = self
            .bytes
            .get(self.at..end)
            .ok_or(Error::Checkpoint("truncated"))?;
        self.at = end;
        Ok(data)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| Error::Checkpoint("integer"))?,
        ))
    }
    fn values(&mut self, n: usize, nonnegative: bool) -> Result<Vec<f32>> {
        let raw = self.take(mul(n, 4)?)?;
        let mut data = reserve(n)?;
        for b in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*b);
            if !v.is_finite() || (nonnegative && v < 0.) {
                return Err(Error::Checkpoint("invalid tensor value"));
            }
            data.push(v);
        }
        Ok(data)
    }
}
fn bytes_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn bytes_f32(v: &mut Vec<u8>, x: &[f32]) {
    for a in x {
        v.extend_from_slice(&a.to_bits().to_le_bytes());
    }
}
impl Trainer {
    fn checkpoint_size(&self) -> Result<usize> {
        let mut bytes = 8 + 32 + 32 + 8 + 8 + 32;
        for p in self.parameters.values().filter(|p| p.moments.is_some()) {
            bytes = add(bytes, add(16, mul(p.value.len(), 12)?)?)?;
        }
        if bytes > self.plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("checkpoint bytes"));
        }
        Ok(bytes)
    }
    /// Explicit full parameter/moment readback. The immutable frozen base
    /// isn't copied into the checkpoint; its exact initial bits bind the file.
    /// Wire fields are local AixrTensor version 1, not a vendor optimizer format.
    pub fn checkpoint(&self) -> Result<Vec<u8>> {
        let bytes = self.checkpoint_size()?;
        let mut out = reserve(bytes)?;
        out.extend_from_slice(CHECKPOINT_MAGIC);
        out.extend_from_slice(&self.optimizer.fingerprint(self.plan.signature));
        out.extend_from_slice(&self.frozen_identity);
        bytes_u64(&mut out, self.step);
        bytes_u64(
            &mut out,
            self.parameters
                .values()
                .filter(|p| p.moments.is_some())
                .count() as u64,
        );
        for (&id, p) in &self.parameters {
            if let Some(mom) = &p.moments {
                let (m, v) = mom.dense(&self.gpu)?;
                bytes_u64(&mut out, id as u64);
                bytes_u64(&mut out, p.value.len() as u64);
                for buffer in [&p.value, &m, &v] {
                    let value = self.gpu.download(buffer)?;
                    bytes_f32(&mut out, &value);
                }
            }
        }
        let digest = Sha256::digest(&out);
        out.extend_from_slice(&digest);
        if out.len() != bytes {
            return Err(Error::Checkpoint("internal length"));
        }
        Ok(out)
    }
    /// Versioned mixed artifact preserves loss scale and storage policy.
    /// The embedded portable F32 master/moment checkpoint keeps its own
    /// identity/digest, and the outer hash binds the policy.
    pub fn mixed_checkpoint(&self) -> Result<Vec<u8>> {
        let inner = self.checkpoint()?;
        let size = add(8 + 1 + 1 + 1 + 4 + 32, inner.len())?;
        if size > self.plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("mixed checkpoint bytes"));
        }
        let mut out = reserve(size)?;
        out.extend_from_slice(b"AXMIX001");
        match self.mixed {
            None => out.extend([0, 0, 0]),
            Some(p) => out.extend([
                match p.format {
                    aixr_precision::FloatFormat::F16 => 1,
                    aixr_precision::FloatFormat::Bf16 => 2,
                },
                u8::from(p.round_activations),
                u8::from(p.compact_moments),
            ]),
        }
        out.extend_from_slice(&self.mixed.map_or(1., |p| p.loss_scale).to_le_bytes());
        out.extend_from_slice(&inner);
        let hash = Sha256::digest(&out);
        out.extend_from_slice(&hash);
        Ok(out)
    }
    pub fn restore_mixed_checkpoint(&mut self, wire: &[u8]) -> Result<()> {
        if wire.len() < 47 || wire.len() > self.plan.limits.max_checkpoint_bytes {
            return Err(Error::Checkpoint("mixed length"));
        }
        let (payload, hash) = wire.split_at(wire.len() - 32);
        if Sha256::digest(payload).as_slice() != hash || &payload[..8] != b"AXMIX001" {
            return Err(Error::Checkpoint("mixed hash/magic"));
        }
        let scale = f32::from_le_bytes(
            payload[11..15]
                .try_into()
                .map_err(|_| Error::Checkpoint("mixed scale"))?,
        );
        let policy = match payload[8] {
            0 if payload[9] == 0 && payload[10] == 0 && scale == 1. => None,
            tag @ (1 | 2) if payload[9] <= 1 && payload[10] <= 1 => Some(MixedPolicy {
                format: if tag == 1 {
                    aixr_precision::FloatFormat::F16
                } else {
                    aixr_precision::FloatFormat::Bf16
                },
                loss_scale: scale,
                round_activations: payload[9] != 0,
                compact_moments: payload[10] != 0,
            }),
            _ => return Err(Error::Checkpoint("mixed policy")),
        };
        // Restore dense checkpoint first in a fresh isolated generation so
        // current weights that cannot be represented in the target policy
        // cannot prevent restoring valid checkpoint weights.
        let mut candidate = self.clone();
        candidate.set_mixed_policy(None)?;
        candidate.restore_checkpoint(&payload[15..])?;
        candidate.set_mixed_policy(policy)?;
        *self = candidate;
        Ok(())
    }
    /// Fully validate checksum, plan/optimizer/frozen-base identity and
    /// every exact tensor element before uploading any candidate state.
    /// Old state survives malformed input or native allocation failure.
    pub fn restore_checkpoint(&mut self, wire: &[u8]) -> Result<()> {
        if wire.len() != self.checkpoint_size()? || wire.len() < 32 {
            return Err(Error::Checkpoint("length"));
        }
        let (payload, checksum) = wire.split_at(wire.len() - 32);
        if Sha256::digest(payload).as_slice() != checksum {
            return Err(Error::Checkpoint("SHA256"));
        }
        let mut r = ReadCursor {
            bytes: payload,
            at: 0,
        };
        if r.take(8)? != CHECKPOINT_MAGIC
            || r.take(32)? != self.optimizer.fingerprint(self.plan.signature)
            || r.take(32)? != self.frozen_identity
        {
            return Err(Error::Checkpoint("identity"));
        }
        let step = r.u64()?;
        if step > 1_000_000_000 {
            return Err(Error::Checkpoint("step"));
        }
        let trainable = self
            .parameters
            .iter()
            .filter(|(_, p)| p.moments.is_some())
            .collect::<Vec<_>>();
        if r.u64()? != trainable.len() as u64 {
            return Err(Error::Checkpoint("parameter count"));
        }
        let mut candidate = reserve(trainable.len())?;
        for (&id, p) in trainable {
            let count = p.value.len();
            if r.u64()? != id as u64 || r.u64()? != count as u64 {
                return Err(Error::Checkpoint("parameter layout"));
            }
            candidate.push((
                id,
                r.values(count, false)?,
                r.values(count, false)?,
                r.values(count, true)?,
            ));
        }
        if r.at != payload.len() {
            return Err(Error::Checkpoint("trailing bytes"));
        }
        let mut ready = BTreeMap::new();
        for (id, w, m, v) in candidate {
            ready.insert(
                id,
                Param {
                    value: self.gpu.upload(&w)?,
                    moments: Some(Moments::store(
                        &self.gpu,
                        self.gpu.upload(&m)?,
                        self.gpu.upload(&v)?,
                        self.plan.shapes[id],
                        self.mixed,
                    )?),
                },
            );
        }
        let mut packed = BTreeMap::new();
        if let Some(policy) = self.mixed {
            for (&id, state) in &ready {
                let shape = self.plan.shapes[id];
                packed.insert(
                    id,
                    self.gpu.compact_from_f32(
                        &state.value,
                        &[shape.rows, shape.cols],
                        policy.format,
                    )?,
                );
            }
        }
        for (id, state) in ready {
            self.parameters.insert(id, state);
        }
        self.compact = packed;
        self.step = step;
        self.report = Report::default();
        Ok(())
    }
}

/// Actual native low-rank adapter graph for a frozen linear projection.
/// Base weight is [input,output], each adapter A=[input,rank],
/// B=[rank,output]. Multiple named active adapters compose by explicit
/// ordered addition. Each pair is independently trainable or frozen.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub name: String,
    pub rank: usize,
    pub alpha: f32,
    pub trainable: bool,
}
#[derive(Debug, Clone)]
pub struct LoraPlan {
    pub plan: Plan,
    pub prediction: NodeId,
    pub batch: usize,
    pub input: usize,
    pub output: usize,
    pub adapters: Vec<LoraAdapter>,
}
impl LoraPlan {
    pub fn compile(
        batch: usize,
        input: usize,
        output: usize,
        adapters: Vec<LoraAdapter>,
        limits: Limits,
    ) -> Result<Self> {
        if adapters.is_empty() || adapters.len() > limits.max_nodes / 6 {
            return Err(Error::Limit("adapter count"));
        }
        let src = Shape {
            rows: batch,
            cols: input,
        };
        let dst = Shape {
            rows: batch,
            cols: output,
        };
        if src.elements()? > limits.max_elements_per_tensor
            || dst.elements()? > limits.max_elements_per_tensor
        {
            return Err(Error::Limit("adapter shape"));
        }
        let mut graph = vec![
            Node::Input { shape: src },
            Node::Input { shape: dst },
            Node::Parameter {
                name: "base.weight".into(),
                shape: Shape {
                    rows: input,
                    cols: output,
                },
                trainable: false,
            },
            Node::Matmul { left: 0, right: 2 },
        ];
        let mut prediction = 3;
        let mut names = BTreeSet::new();
        for adapter in &adapters {
            if adapter.rank == 0
                || adapter.rank > input.min(output)
                || !adapter.alpha.is_finite()
                || adapter.alpha <= 0.
                || adapter.name.is_empty()
                || adapter.name == "base"
                || !names.insert(&adapter.name)
            {
                return Err(Error::Invalid("adapter name/rank/alpha"));
            }
            let scale = adapter.alpha / adapter.rank as f32;
            let a = graph.len();
            graph.push(Node::Parameter {
                name: format!("{}.a", adapter.name),
                shape: Shape {
                    rows: input,
                    cols: adapter.rank,
                },
                trainable: adapter.trainable,
            });
            let b = graph.len();
            graph.push(Node::Parameter {
                name: format!("{}.b", adapter.name),
                shape: Shape {
                    rows: adapter.rank,
                    cols: output,
                },
                trainable: adapter.trainable,
            });
            let z = graph.len();
            graph.push(Node::Matmul { left: 0, right: a });
            let delta = graph.len();
            graph.push(Node::Matmul { left: z, right: b });
            let constant = graph.len();
            graph.push(Node::Constant {
                shape: dst,
                values: filled(dst.elements()?, scale)?,
            });
            let weighted = graph.len();
            graph.push(Node::Binary {
                op: Binary::Mul,
                left: delta,
                right: constant,
            });
            let next = graph.len();
            graph.push(Node::Binary {
                op: Binary::Add,
                left: prediction,
                right: weighted,
            });
            prediction = next;
        }
        let diff = graph.len();
        graph.push(Node::Binary {
            op: Binary::Sub,
            left: prediction,
            right: 1,
        });
        let square = graph.len();
        graph.push(Node::Binary {
            op: Binary::Mul,
            left: diff,
            right: diff,
        });
        let loss = graph.len();
        graph.push(Node::Mean { input: square });
        let plan = Plan::compile(graph, loss, limits)?;
        Ok(Self {
            plan,
            prediction,
            batch,
            input,
            output,
            adapters,
        })
    }
    /// Native merge, no host activation or parameter download. Does not
    /// modify frozen base or any adapter/optimizer state.
    pub fn merged_weight_device(&self, trainer: &Trainer) -> Result<GpuBuffer> {
        if trainer.plan.signature() != self.plan.signature() {
            return Err(Error::Invalid("adapter plan identity"));
        }
        let mut out = trainer.parameter_device("base.weight")?;
        let math = DeviceMath {
            gpu: &trainer.gpu,
            validation: 0,
        };
        for adapter in &self.adapters {
            let a = trainer.parameter_device(&format!("{}.a", adapter.name))?;
            let b = trainer.parameter_device(&format!("{}.b", adapter.name))?;
            let delta =
                trainer
                    .gpu
                    .matmul_buffers(&a, &b, self.input, adapter.rank, self.output)?;
            let scaled = math.scale(&delta, adapter.alpha / adapter.rank as f32)?;
            out = math.binary(BinaryOp::Add, &out, &scaled)?;
        }
        let mut check = DeviceMath {
            gpu: &trainer.gpu,
            validation: 0,
        };
        check.finite(&out, "merged LoRA weight")?;
        Ok(out)
    }
}

mod distributed;
pub use distributed::{
    DeviceLayerProgram, DeviceShardLimits, DeviceShardStep, LayeredDeviceLimits,
    LayeredDeviceReport, LayeredDeviceStep, LayeredShardedDeviceTrainer, ShardedDeviceTrainer,
};
