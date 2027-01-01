//! Explicit native Rust eager tracing with guarded, bounded segment replay.
//! Traced operations run eagerly on the first invocation; the cache stores
//! immutable SSA command sequences, not captured tensor data. Effects are
//! explicit boundaries outside those pure segments.
use crate::{ops, DType, Error, Layout, Result, Tensor};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_CAPTURE: AtomicU64 = AtomicU64::new(1);

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(reason.into())
}
fn limit(reason: &str) -> Error {
    Error::Allocation(reason.into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

/// The caller must advance revision when closure behavior, captured static
/// data or branch decisions change. Exact input-value guards can specialize
/// a segment on designated runtime tensor values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SegmentKey {
    pub program: u64,
    pub revision: u64,
    pub segment: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct CaptureLimits {
    pub max_entries: usize,
    pub max_values: usize,
    pub max_guard_bytes: usize,
    pub max_tensor_elements: usize,
    /// Cumulative logical bytes of retained value handles, not physical RSS.
    pub max_retained_bytes: usize,
    pub max_input_backing_bytes: usize,
    pub max_scalar_work: usize,
}
impl Default for CaptureLimits {
    fn default() -> Self {
        Self {
            max_entries: 64,
            max_values: 4096,
            max_guard_bytes: 65536,
            max_tensor_elements: 4_194_304,
            max_retained_bytes: 128 * 1024 * 1024,
            max_input_backing_bytes: 128 * 1024 * 1024,
            max_scalar_work: 128 * 1024 * 1024,
        }
    }
}
impl CaptureLimits {
    fn validate(self) -> Result<Self> {
        if self.max_entries == 0
            || self.max_entries > 1024
            || self.max_values == 0
            || self.max_values > 65536
        {
            return Err(invalid(
                "capture entry/value cap out of implementation range",
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Metadata {
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
    dtype: DType,
    storage_len: usize,
}
impl Metadata {
    fn of(t: &Tensor) -> Self {
        Self {
            shape: t.shape().to_vec(),
            strides: t.strides().to_vec(),
            offset: t.layout().offset(),
            dtype: t.dtype(),
            storage_len: t.storage_len(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Guard {
    metadata: Vec<Metadata>,
    /// Cache exact IEEE bits, including signed zero and NaN payload. Values
    /// are extracted only for explicitly designated guard inputs.
    bits: Vec<(usize, Vec<u64>)>,
}
impl Guard {
    fn make(inputs: &[Tensor], guarded: &[usize], limits: CaptureLimits) -> Result<Self> {
        if inputs.len() > limits.max_values {
            return Err(limit("capture input count"));
        }
        let mut backing = 0usize;
        let mut bytes = 0usize;
        let mut metadata = Vec::with_capacity(inputs.len());
        for t in inputs {
            if t.numel() > limits.max_tensor_elements {
                return Err(limit("capture input elements"));
            }
            backing = add(backing, t.storage_bytes())?;
            bytes = add(bytes, add(32, mul(t.rank(), 16)?)?)?;
            if backing > limits.max_input_backing_bytes || bytes > limits.max_guard_bytes {
                return Err(limit("capture input backing or guard bytes"));
            }
            metadata.push(Metadata::of(t));
        }
        let mut bits = Vec::new();
        let mut prior = None;
        for &index in guarded {
            if prior.is_some_and(|p| index <= p) {
                return Err(invalid("guard inputs must be unique and increasing"));
            }
            let t = inputs
                .get(index)
                .ok_or_else(|| invalid("guard input index"))?;
            // Representation uses one u64 per value even for F32.
            bytes = add(bytes, add(8, mul(t.numel(), 8)?)?)?;
            if bytes > limits.max_guard_bytes {
                return Err(limit("capture guard value bytes"));
            }
            let data = match t.dtype() {
                DType::F32 => t
                    .to_vec_f32()?
                    .into_iter()
                    .map(|v| v.to_bits() as u64)
                    .collect(),
                DType::F64 => t.to_vec_f64()?.into_iter().map(f64::to_bits).collect(),
            };
            prior = Some(index);
            bits.push((index, data));
        }
        Ok(Self { metadata, bits })
    }
}

/// Native operation vocabulary whose geometry and scalar-work charges are
/// checked before dispatch. Unsupported native operations must remain in an
/// explicit effect or separate eager path rather than silently disappearing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapturedOp {
    Add,
    Sub,
    Mul,
    Div,
    Matmul,
    Neg,
    Relu,
    Exp,
    Log,
    Sqrt,
    Sigmoid,
    Tanh,
    Sum { axes: Vec<usize>, keepdim: bool },
    Mean { axes: Vec<usize>, keepdim: bool },
    Reshape(Vec<usize>),
    Permute(Vec<usize>),
    BroadcastTo(Vec<usize>),
    Contiguous,
    Cast(DType),
}
impl CapturedOp {
    fn arity(&self) -> usize {
        match self {
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Matmul => 2,
            _ => 1,
        }
    }
    fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
        let rank = a.len().max(b.len());
        let mut shape = vec![1; rank];
        for i in 0..rank {
            let x = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
            let y = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
            shape[rank - 1 - i] = if x == y {
                x
            } else if x == 1 {
                y
            } else if y == 1 {
                x
            } else {
                return Err(Error::Shape("capture broadcast".into()));
            };
        }
        Ok(shape)
    }
    fn plan(&self, inputs: &[&Tensor]) -> Result<(Vec<usize>, DType, usize)> {
        if inputs.len() != self.arity() {
            return Err(invalid("capture arity"));
        }
        let x = inputs[0];
        let shape = x.shape();
        let dtype = x.dtype();
        use CapturedOp::*;
        match self {
            Add | Sub | Mul | Div => {
                let y = inputs[1];
                let out = Self::broadcast(shape, y.shape())?;
                let work = Layout::checked_numel(&out)?;
                Ok((out, dtype.promote(y.dtype()), work))
            }
            Matmul => {
                let y = inputs[1];
                if x.rank() != 2 || y.rank() != 2 || shape[1] != y.shape()[0] {
                    return Err(Error::Shape("capture rank-2 matmul mismatch".into()));
                }
                let out = vec![shape[0], y.shape()[1]];
                let work = mul(Layout::checked_numel(&out)?, shape[1].max(1))?;
                Ok((out, dtype.promote(y.dtype()), work))
            }
            Sum { axes, keepdim } | Mean { axes, keepdim } => {
                if axes.len() > shape.len() {
                    return Err(invalid("capture reduction axes"));
                }
                let mut seen = vec![false; shape.len()];
                for &axis in axes {
                    let slot = seen
                        .get_mut(axis)
                        .ok_or_else(|| invalid("capture reduction axis"))?;
                    if *slot {
                        return Err(invalid("capture duplicate axis"));
                    }
                    *slot = true;
                }
                let out = shape
                    .iter()
                    .zip(seen)
                    .filter_map(|(&d, reduce)| {
                        if reduce {
                            keepdim.then_some(1)
                        } else {
                            Some(d)
                        }
                    })
                    .collect::<Vec<_>>();
                let work = add(x.numel(), Layout::checked_numel(&out)?)?;
                Ok((out, dtype, work))
            }
            Reshape(out) => {
                if Layout::checked_numel(out)? != x.numel() {
                    return Err(Error::Shape("capture reshape changes count".into()));
                }
                Ok((out.clone(), dtype, x.numel()))
            }
            Permute(axes) => {
                if axes.len() != shape.len() {
                    return Err(invalid("capture permute rank"));
                }
                let mut seen = vec![false; shape.len()];
                let mut out = Vec::with_capacity(shape.len());
                for &axis in axes {
                    let slot = seen
                        .get_mut(axis)
                        .ok_or_else(|| invalid("capture permute axis"))?;
                    if *slot {
                        return Err(invalid("capture duplicate permutation axis"));
                    }
                    *slot = true;
                    out.push(shape[axis]);
                }
                Ok((out, dtype, x.numel()))
            }
            BroadcastTo(out) => {
                if Self::broadcast(shape, out)? != *out {
                    return Err(Error::Shape("capture broadcast target".into()));
                }
                Ok((out.clone(), dtype, Layout::checked_numel(out)?))
            }
            Cast(out) => Ok((shape.to_vec(), *out, x.numel())),
            _ => Ok((shape.to_vec(), dtype, x.numel())),
        }
    }
    fn execute(&self, inputs: &[&Tensor]) -> Result<Tensor> {
        let x = inputs[0];
        use CapturedOp::*;
        match self {
            Add => ops::add(x, inputs[1]),
            Sub => ops::sub(x, inputs[1]),
            Mul => ops::mul(x, inputs[1]),
            Div => ops::div(x, inputs[1]),
            Matmul => ops::matmul(x, inputs[1]),
            Neg => ops::neg(x),
            Relu => ops::relu(x),
            Exp => ops::exp(x),
            Log => ops::log(x),
            Sqrt => ops::sqrt(x),
            Sigmoid => ops::sigmoid(x),
            Tanh => ops::tanh(x),
            Sum { axes, keepdim } => ops::sum(x, axes, *keepdim),
            Mean { axes, keepdim } => ops::mean(x, axes, *keepdim),
            Reshape(shape) => x.reshape(shape),
            Permute(axes) => x.permute(axes),
            BroadcastTo(shape) => x.broadcast_to(shape),
            Contiguous => x.contiguous(),
            Cast(dtype) => x.cast(*dtype),
        }
    }
}

/// A handle is only valid within its own capture invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturedValue {
    index: usize,
    owner: u64,
}

#[derive(Clone, Debug)]
struct Recorded {
    op: CapturedOp,
    inputs: Vec<usize>,
    output: Metadata,
}

#[derive(Debug, Clone)]
struct Plan {
    instructions: Vec<Recorded>,
    outputs: Vec<usize>,
}

#[derive(Debug)]
pub struct Capture {
    owner: u64,
    values: Vec<Tensor>,
    instructions: Vec<Recorded>,
    input_count: usize,
    logical_bytes: usize,
    cost: usize,
    limits: CaptureLimits,
}
impl Capture {
    fn new(inputs: &[Tensor], limits: CaptureLimits) -> Result<Self> {
        let logical_bytes = inputs
            .iter()
            .try_fold(0usize, |n, t| add(n, t.logical_bytes()?))?;
        if logical_bytes > limits.max_retained_bytes {
            return Err(limit("capture retained input logical bytes"));
        }
        let owner = NEXT_CAPTURE
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| Error::Overflow)?;
        Ok(Self {
            owner,
            values: inputs.to_vec(),
            instructions: vec![],
            input_count: inputs.len(),
            logical_bytes,
            cost: 0,
            limits,
        })
    }
    pub fn input(&self, index: usize) -> Result<CapturedValue> {
        if index >= self.input_count {
            return Err(invalid("capture input index"));
        }
        Ok(CapturedValue {
            index,
            owner: self.owner,
        })
    }
    fn index(&self, v: CapturedValue) -> Result<usize> {
        if v.owner != self.owner || v.index >= self.values.len() {
            return Err(invalid("foreign or missing capture value"));
        }
        Ok(v.index)
    }
    /// Immutable native values are not exposed to closures. Value-dependent
    /// external control must use explicit input guards or a new segment key.
    pub fn metadata(&self, v: CapturedValue) -> Result<(&[usize], DType)> {
        let t = &self.values[self.index(v)?];
        Ok((t.shape(), t.dtype()))
    }
    pub fn apply(&mut self, op: CapturedOp, inputs: &[CapturedValue]) -> Result<CapturedValue> {
        if inputs.len() != op.arity() {
            return Err(invalid("capture arity"));
        }
        let indexes = inputs
            .iter()
            .map(|&v| self.index(v))
            .collect::<Result<Vec<_>>>()?;
        let index = self.dispatch(&op, &indexes)?;
        self.instructions.push(Recorded {
            op,
            inputs: indexes,
            output: Metadata::of(&self.values[index]),
        });
        Ok(CapturedValue {
            owner: self.owner,
            index,
        })
    }

    fn dispatch(&mut self, op: &CapturedOp, indexes: &[usize]) -> Result<usize> {
        let refs = indexes
            .iter()
            .map(|&i| {
                self.values
                    .get(i)
                    .ok_or_else(|| invalid("capture instruction input"))
            })
            .collect::<Result<Vec<_>>>()?;
        let (shape, dtype, work) = op.plan(&refs)?;
        let n = Layout::checked_numel(&shape)?;
        let bytes = add(self.logical_bytes, mul(n, dtype.size_bytes())?)?;
        let cost = add(self.cost, work)?;
        if self.values.len() >= self.limits.max_values
            || n > self.limits.max_tensor_elements
            || bytes > self.limits.max_retained_bytes
            || cost > self.limits.max_scalar_work
        {
            return Err(limit("capture segment resource budget"));
        }
        let value = op.execute(&refs)?;
        if value.shape() != shape || value.dtype() != dtype {
            return Err(invalid("capture native plan/output mismatch"));
        }
        let index = self.values.len();
        self.values.push(value);
        self.logical_bytes = bytes;
        self.cost = cost;
        Ok(index)
    }
    fn finish(self, outputs: Vec<CapturedValue>) -> Result<(Plan, Vec<Tensor>)> {
        if outputs.is_empty() || outputs.len() > self.limits.max_values {
            return Err(invalid("capture output count"));
        }
        let indexes = outputs
            .iter()
            .map(|&v| self.index(v))
            .collect::<Result<Vec<_>>>()?;
        let result = indexes.iter().map(|&i| self.values[i].clone()).collect();
        Ok((
            Plan {
                instructions: self.instructions,
                outputs: indexes,
            },
            result,
        ))
    }
}
impl Plan {
    fn replay(&self, inputs: &[Tensor], limits: CaptureLimits) -> Result<Vec<Tensor>> {
        let mut capture = Capture::new(inputs, limits)?;
        // Execute the same native ops, re-checking preflight budget on each
        // dispatch. No user capture closure or external effect is invoked.
        for i in &self.instructions {
            let out = capture.dispatch(&i.op, &i.inputs)?;
            if Metadata::of(&capture.values[out]) != i.output {
                return Err(invalid("guarded replay produced different layout"));
            }
        }
        self.outputs
            .iter()
            .map(|&i| {
                capture
                    .values
                    .get(i)
                    .cloned()
                    .ok_or_else(|| invalid("corrupt capture output"))
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaptureStats {
    pub hits: u64,
    pub misses: u64,
    pub successful_captures: u64,
    pub successful_replays: u64,
    pub evictions: u64,
    pub effect_attempts: u64,
    pub successful_effects: u64,
}
#[derive(Debug)]
struct Entry {
    key: SegmentKey,
    guard: Guard,
    plan: Plan,
}
#[derive(Debug)]
pub struct EagerCache {
    limits: CaptureLimits,
    entries: Vec<Entry>,
    stats: CaptureStats,
}

impl EagerCache {
    pub fn new(limits: CaptureLimits) -> Result<Self> {
        Ok(Self {
            limits: limits.validate()?,
            entries: vec![],
            stats: CaptureStats::default(),
        })
    }
    pub fn stats(&self) -> CaptureStats {
        self.stats
    }
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }
    pub fn clear(&mut self) {
        self.entries.clear();
    }
    /// Shape/dtype/layout, optional value and caller-supplied program guards
    /// are checked before replay. Guard mismatch traces a separate variant.
    /// On native replay error no capture closure is rerun.
    pub fn run_segment(
        &mut self,
        key: SegmentKey,
        inputs: &[Tensor],
        guarded_inputs: &[usize],
        build: impl FnOnce(&mut Capture) -> Result<Vec<CapturedValue>>,
    ) -> Result<Vec<Tensor>> {
        let guard = Guard::make(inputs, guarded_inputs, self.limits)?;
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.guard == guard)
        {
            self.stats.hits = self.stats.hits.saturating_add(1);
            let e = self.entries.remove(pos);
            let result = e.plan.replay(inputs, self.limits);
            self.entries.push(e);
            if result.is_ok() {
                self.stats.successful_replays = self.stats.successful_replays.saturating_add(1);
            }
            return result;
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        let mut capture = Capture::new(inputs, self.limits)?;
        let outputs = build(&mut capture)?;
        let (plan, result) = capture.finish(outputs)?;
        if self.entries.len() == self.limits.max_entries {
            self.entries.remove(0);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        self.entries.push(Entry { key, guard, plan });
        self.stats.successful_captures = self.stats.successful_captures.saturating_add(1);
        Ok(result)
    }
    /// Explicit graph break: execute one caller effect, never cache its
    /// result. The returned value can feed a later run_segment (resume).
    /// A downstream guard miss never re-invokes this effect automatically.
    pub fn effect<T>(&mut self, callback: impl FnOnce() -> Result<T>) -> Result<T> {
        self.stats.effect_attempts = self.stats.effect_attempts.saturating_add(1);
        let result = callback();
        if result.is_ok() {
            self.stats.successful_effects = self.stats.successful_effects.saturating_add(1);
        }
        result
    }
}
