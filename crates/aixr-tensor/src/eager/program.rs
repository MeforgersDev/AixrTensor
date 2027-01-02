//! Bounded typed eager DAG. Every node executes an existing native eager
//! operation, not a placeholder. No implicit transfer or CPU fallback.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ValueId(pub usize);

/// Complete logical result contract, including the actual device context.
#[derive(Debug, Clone)]
pub struct EagerValueSpec {
    pub shape: Vec<usize>,
    pub dtype: ElementType,
    pub device: EagerDevice,
}
impl EagerValueSpec {
    pub fn of(t: &EagerTensor) -> Self {
        Self {
            shape: t.shape().to_vec(),
            dtype: t.dtype(),
            device: t.device(),
        }
    }
    pub fn same_contract(&self, b: &Self) -> bool {
        self.shape == b.shape && self.dtype == b.dtype && self.device.same_context(&b.device)
    }
    fn guard(&self, t: &EagerTensor) -> Result<()> {
        if self.same_contract(&Self::of(t)) {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "program value violates contract: expected {:?}, got {:?}",
                self,
                Self::of(t)
            )))
        }
    }
    fn with(&self, shape: Vec<usize>, dtype: ElementType) -> Self {
        Self {
            shape,
            dtype,
            device: self.device.clone(),
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct EagerProgramLimits {
    pub max_nodes: usize,
    pub max_values: usize,
    pub max_elements_per_value: usize,
    /// Conservative total logical elements of all retained values.
    pub max_total_elements: usize,
    /// Conservative total logical payload bytes (not physical peak memory).
    pub max_total_bytes: usize,
    /// Total mask metadata elements across attention nodes.
    pub max_metadata_elements: usize,
}
impl Default for EagerProgramLimits {
    fn default() -> Self {
        Self {
            max_nodes: 1024,
            max_values: 2048,
            max_elements_per_value: 16 * 1024 * 1024,
            max_total_elements: 64 * 1024 * 1024,
            max_total_bytes: 512 * 1024 * 1024,
            max_metadata_elements: 16 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone)]
pub struct ProgramAttentionOptions {
    pub causal: bool,
    pub mask: Option<Vec<bool>>,
    pub scale: Option<f32>,
    pub partitions: u32,
    pub max_scratch_bytes: u64,
    pub max_pairs: usize,
}
impl Default for ProgramAttentionOptions {
    fn default() -> Self {
        let x = EagerAttentionOptions::default();
        Self {
            causal: x.causal,
            mask: None,
            scale: x.scale,
            partitions: x.partitions,
            max_scratch_bytes: x.max_scratch_bytes,
            max_pairs: x.max_pairs,
        }
    }
}
impl ProgramAttentionOptions {
    fn borrowed(&self) -> EagerAttentionOptions<'_> {
        EagerAttentionOptions {
            causal: self.causal,
            mask: self.mask.as_deref(),
            scale: self.scale,
            partitions: self.partitions,
            max_scratch_bytes: self.max_scratch_bytes,
            max_pairs: self.max_pairs,
        }
    }
}
#[derive(Debug, Clone)]
pub enum EagerProgramOp {
    Binary {
        left: ValueId,
        right: ValueId,
        op: Binary,
        overflow: OverflowPolicy,
    },
    Matmul {
        left: ValueId,
        right: ValueId,
        overflow: OverflowPolicy,
    },
    Sum {
        input: ValueId,
        axes: Vec<usize>,
        keepdim: bool,
        overflow: OverflowPolicy,
    },
    Reshape {
        input: ValueId,
        shape: Vec<usize>,
    },
    Cast {
        input: ValueId,
        to: ElementType,
        overflow: OverflowPolicy,
    },
    Transfer {
        input: ValueId,
        to: EagerDevice,
    },
    Attention {
        query: ValueId,
        key: ValueId,
        value: ValueId,
        options: ProgramAttentionOptions,
    },
}
#[derive(Debug, Clone)]
pub struct EagerProgramNode {
    pub op: EagerProgramOp,
    /// Must equal the inferred contract before execution; verified again
    /// against the concrete tensor returned by each native operation.
    pub expect: EagerValueSpec,
}
/// Validated immutable topological DAG. Input IDs are 0..inputs.len();
/// node i produces ID inputs.len()+i. Only backward references are valid.
#[derive(Debug, Clone)]
pub struct EagerProgram {
    inputs: Vec<EagerValueSpec>,
    nodes: Vec<EagerProgramNode>,
    outputs: Vec<ValueId>,
}
fn bad(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}
fn is_cpu(d: &EagerDevice) -> bool {
    matches!(d, EagerDevice::Cpu)
}
fn is_cuda(d: &EagerDevice) -> bool {
    #[cfg(feature = "cuda")]
    {
        matches!(d, EagerDevice::Cuda(_))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = d;
        false
    }
}
fn is_integral(d: ElementType) -> bool {
    d.dense().is_none() && d.compact().is_none() && d != ElementType::Bool
}
fn common(a: &EagerValueSpec, b: &EagerValueSpec) -> Result<()> {
    if a.device.same_context(&b.device) {
        Ok(())
    } else {
        Err(unsupported(
            "program operation crosses device contexts; add explicit transfers",
        ))
    }
}
fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    Layout::checked_numel(a)?;
    Layout::checked_numel(b)?;
    let rank = a.len().max(b.len());
    let mut shape = vec![1; rank];
    for (i, d) in shape.iter_mut().enumerate() {
        let x = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let y = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        *d = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(Error::Shape("program broadcast mismatch".into()));
        };
    }
    Layout::checked_numel(&shape)?;
    Ok(shape)
}
fn promoted(a: ElementType, b: ElementType) -> ElementType {
    if a == ElementType::F64 || b == ElementType::F64 {
        ElementType::F64
    } else {
        ElementType::F32
    }
}
fn binary_spec(a: &EagerValueSpec, b: &EagerValueSpec, op: Binary) -> Result<EagerValueSpec> {
    common(a, b)?;
    if is_cuda(&a.device) {
        if a.dtype != ElementType::F32
            || b.dtype != ElementType::F32
            || a.shape != b.shape
            || !matches!(op, Binary::Add | Binary::Sub | Binary::Mul)
        {
            return Err(unsupported(
                "CUDA program binary requires equal-shape F32 add/sub/mul",
            ));
        }
        return Ok(a.clone());
    }
    if a.dtype.dense().is_some() && b.dtype.dense().is_some() {
        if !is_cpu(&a.device) && a.dtype != b.dtype {
            return Err(unsupported("resident mixed dtype requires explicit cast"));
        }
        return Ok(a.with(broadcast(&a.shape, &b.shape)?, promoted(a.dtype, b.dtype)));
    }
    if a.dtype == b.dtype && (a.dtype.compact().is_some() || is_integral(a.dtype)) {
        if a.dtype.compact().is_some() && !is_cpu(&a.device) && a.shape != b.shape {
            return Err(unsupported("resident compact binary requires equal shapes"));
        }
        return Ok(a.with(broadcast(&a.shape, &b.shape)?, a.dtype));
    }
    Err(unsupported("program binary dtype combination unsupported"))
}
fn matrix_spec(a: &EagerValueSpec, b: &EagerValueSpec) -> Result<EagerValueSpec> {
    common(a, b)?;
    let half = a.dtype.compact().is_some() || b.dtype.compact().is_some();
    if is_cuda(&a.device) || half {
        let [m, k] = a.shape.as_slice() else {
            return Err(Error::Shape("compact/CUDA matmul requires rank two".into()));
        };
        let [kb, n] = b.shape.as_slice() else {
            return Err(Error::Shape("compact/CUDA matmul requires rank two".into()));
        };
        if k != kb {
            return Err(Error::Shape("matmul contraction mismatch".into()));
        }
        if [a.dtype, b.dtype]
            .iter()
            .any(|&d| d != ElementType::F32 && d.compact().is_none())
            || is_cuda(&a.device) && half
        {
            return Err(unsupported("compact/CUDA matmul dtype unsupported"));
        }
        return Ok(a.with(vec![*m, *n], ElementType::F32));
    }
    let dtype = if a.dtype.dense().is_some() && b.dtype.dense().is_some() {
        if !is_cpu(&a.device) && a.dtype != b.dtype {
            return Err(unsupported(
                "resident matrix promotion requires explicit cast",
            ));
        }
        promoted(a.dtype, b.dtype)
    } else if a.dtype == b.dtype && is_integral(a.dtype) {
        a.dtype
    } else {
        return Err(unsupported("program matmul dtype combination unsupported"));
    };
    Ok(a.with(aixr_integer::matmul_shape(&a.shape, &b.shape)?, dtype))
}
fn sum_spec(a: &EagerValueSpec, axes: &[usize], keepdim: bool) -> Result<EagerValueSpec> {
    if is_cuda(&a.device) || a.dtype == ElementType::Bool {
        return Err(unsupported("program sum unsupported for storage"));
    }
    let shape = aixr_integer::reduce_shape(&a.shape, axes, keepdim)?;
    if a.dtype.compact().is_some() && !is_cpu(&a.device) {
        let split = a.shape.len() - axes.len();
        if !(split..a.shape.len()).all(|i| axes.contains(&i)) {
            return Err(unsupported("resident compact sums require trailing axes"));
        }
    }
    Ok(a.with(
        shape,
        if a.dtype.compact().is_some() {
            ElementType::F32
        } else {
            a.dtype
        },
    ))
}
fn cast_spec(a: &EagerValueSpec, to: ElementType) -> Result<EagerValueSpec> {
    if a.dtype == to {
        return Ok(a.clone());
    }
    let from = a.dtype;
    let allowed = if is_cuda(&a.device) {
        false
    } else if is_cpu(&a.device) {
        if from.compact().is_some() {
            to.compact().is_some() || to.dense().is_some()
        } else if from.dense().is_some() {
            to.compact().is_some() || to.dense().is_some() || is_integral(to)
        } else if is_integral(from) {
            is_integral(to) || to.dense().is_some() || to == ElementType::Bool
        } else {
            is_integral(to)
        }
    } else if from.compact().is_some() {
        to == ElementType::F32
    } else if to.compact().is_some() {
        from == ElementType::F32
    } else if from == ElementType::Bool {
        is_integral(to)
    } else if to == ElementType::Bool {
        is_integral(from)
    } else {
        true
    };
    if !allowed {
        return Err(unsupported(
            "program cast unsupported; convert explicitly through a supported dtype/device",
        ));
    }
    Ok(a.with(a.shape.clone(), to))
}
fn transfer_spec(a: &EagerValueSpec, to: &EagerDevice) -> Result<EagerValueSpec> {
    if a.device.same_context(to) {
        return Ok(a.clone());
    }
    if !is_cpu(&a.device) && !is_cpu(to) {
        return Err(unsupported(
            "direct cross-context transfer requires explicit CPU hop",
        ));
    }
    if is_cuda(to) && a.dtype != ElementType::F32 {
        return Err(unsupported("CUDA upload requires F32"));
    }
    Ok(EagerValueSpec {
        shape: a.shape.clone(),
        dtype: a.dtype,
        device: to.clone(),
    })
}
fn attention_spec(
    q: &EagerValueSpec,
    k: &EagerValueSpec,
    v: &EagerValueSpec,
    o: &ProgramAttentionOptions,
) -> Result<EagerValueSpec> {
    common(q, k)?;
    common(q, v)?;
    if is_cuda(&q.device)
        && (o.mask.is_some()
            || o.partitions != 1
            || [q.dtype, k.dtype, v.dtype]
                .iter()
                .any(|d| *d != ElementType::F32))
    {
        return Err(unsupported(
            "CUDA program attention requires F32 and unmasked/causal one-pass execution",
        ));
    }
    let [b, hq, qn, d] = q.shape.as_slice() else {
        return Err(Error::Shape("program attention needs rank four".into()));
    };
    let [kb, hk, kn, kd] = k.shape.as_slice() else {
        return Err(Error::Shape("program attention needs rank four".into()));
    };
    let [vb, vh, vn, w] = v.shape.as_slice() else {
        return Err(Error::Shape("program attention needs rank four".into()));
    };
    if b != kb
        || b != vb
        || hk != vh
        || kn != vn
        || d != kd
        || *d == 0
        || *hq == 0
        || *hk == 0
        || !hq.is_multiple_of(*hk)
    {
        return Err(Error::Shape("program GQA geometry mismatch".into()));
    }
    let per = qn.checked_mul(*kn).ok_or(Error::Overflow)?;
    let groups = b.checked_mul(*hq).ok_or(Error::Overflow)?;
    let pairs = per.checked_mul(groups).ok_or(Error::Overflow)?;
    if pairs > o.max_pairs
        || o.partitions == 0
        || o.scale.is_some_and(|s| !s.is_finite() || s < 0.0)
    {
        return Err(bad("program attention limit/parameter violation"));
    }
    if o.mask
        .as_ref()
        .is_some_and(|m| m.len() != per && m.len() != pairs)
    {
        return Err(Error::Shape(
            "program attention mask length mismatch".into(),
        ));
    }
    let dtypes = [q.dtype, k.dtype, v.dtype];
    let output = if is_cpu(&q.device) && dtypes.iter().all(|d| d.dense().is_some()) {
        promoted(promoted(q.dtype, k.dtype), v.dtype)
    } else if dtypes
        .iter()
        .all(|d| *d == ElementType::F32 || d.compact().is_some())
    {
        if !is_cpu(&q.device) && dtypes.iter().any(|d| d.compact().is_some()) && o.partitions != 1 {
            return Err(unsupported("compact GPU attention requires one partition"));
        }
        ElementType::F32
    } else {
        return Err(unsupported(
            "program attention dtype combination unavailable",
        ));
    };
    let shape = vec![*b, *hq, *qn, *w];
    Layout::checked_numel(&shape)?;
    Ok(q.with(shape, output))
}
fn spec(values: &[EagerValueSpec], id: ValueId) -> Result<&EagerValueSpec> {
    values.get(id.0).ok_or_else(|| {
        bad("program references an unavailable value; graph must be topologically ordered")
    })
}
impl EagerProgramOp {
    /// Infer shape/dtype/device from previously available value contracts.
    pub fn infer(&self, values: &[EagerValueSpec]) -> Result<EagerValueSpec> {
        match self {
            Self::Binary {
                left, right, op, ..
            } => binary_spec(spec(values, *left)?, spec(values, *right)?, *op),
            Self::Matmul { left, right, .. } => {
                matrix_spec(spec(values, *left)?, spec(values, *right)?)
            }
            Self::Sum {
                input,
                axes,
                keepdim,
                ..
            } => sum_spec(spec(values, *input)?, axes, *keepdim),
            Self::Reshape { input, shape } => {
                let a = spec(values, *input)?;
                if Layout::checked_numel(&a.shape)? != Layout::checked_numel(shape)? {
                    return Err(Error::Shape("program reshape changes element count".into()));
                }
                Ok(a.with(shape.clone(), a.dtype))
            }
            Self::Cast { input, to, .. } => cast_spec(spec(values, *input)?, *to),
            Self::Transfer { input, to } => transfer_spec(spec(values, *input)?, to),
            Self::Attention {
                query,
                key,
                value,
                options,
            } => attention_spec(
                spec(values, *query)?,
                spec(values, *key)?,
                spec(values, *value)?,
                options,
            ),
        }
    }
    fn execute(&self, values: &[EagerTensor]) -> Result<EagerTensor> {
        let get = |id: ValueId| {
            values
                .get(id.0)
                .ok_or_else(|| bad("program value unavailable"))
        };
        match self {
            Self::Binary {
                left,
                right,
                op,
                overflow,
            } => get(*left)?.binary(get(*right)?, *op, *overflow),
            Self::Matmul {
                left,
                right,
                overflow,
            } => get(*left)?.matmul(get(*right)?, *overflow),
            Self::Sum {
                input,
                axes,
                keepdim,
                overflow,
            } => get(*input)?.sum(axes, *keepdim, *overflow),
            Self::Reshape { input, shape } => get(*input)?.reshape(shape),
            Self::Cast {
                input,
                to,
                overflow,
            } => get(*input)?.to_dtype(*to, *overflow),
            Self::Transfer { input, to } => get(*input)?.to_device(to),
            Self::Attention {
                query,
                key,
                value,
                options,
            } => get(*query)?.attention(get(*key)?, get(*value)?, options.borrowed()),
        }
    }
}
fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    Ok(v)
}
impl EagerProgram {
    pub fn new(
        inputs: Vec<EagerValueSpec>,
        nodes: Vec<EagerProgramNode>,
        outputs: Vec<ValueId>,
        limits: EagerProgramLimits,
    ) -> Result<Self> {
        let count = inputs
            .len()
            .checked_add(nodes.len())
            .ok_or(Error::Overflow)?;
        if nodes.len() > limits.max_nodes
            || count > limits.max_values
            || outputs.len() > limits.max_values
        {
            return Err(bad("program node/value limit exceeded"));
        }
        let mut specs = reserve(count)?;
        let mut total = 0usize;
        let mut bytes = 0usize;
        let mut metadata = 0usize;
        let mut admit = |s: &EagerValueSpec| -> Result<()> {
            let n = Layout::checked_numel(&s.shape)?;
            total = total.checked_add(n).ok_or(Error::Overflow)?;
            bytes = bytes
                .checked_add(n.checked_mul(s.dtype.byte_width()).ok_or(Error::Overflow)?)
                .ok_or(Error::Overflow)?;
            if n > limits.max_elements_per_value
                || total > limits.max_total_elements
                || bytes > limits.max_total_bytes
            {
                return Err(bad("program logical payload admission exceeded"));
            }
            // Device/dtype availability on input specs as well.
            if is_cuda(&s.device) && s.dtype != ElementType::F32 {
                return Err(unsupported("CUDA spec must be F32"));
            }
            Ok(())
        };
        for input in &inputs {
            admit(input)?;
            specs.push(input.clone());
        }
        for node in &nodes {
            if let EagerProgramOp::Attention { options, .. } = &node.op {
                metadata = metadata
                    .checked_add(options.mask.as_ref().map_or(0, Vec::len))
                    .ok_or(Error::Overflow)?;
                if metadata > limits.max_metadata_elements {
                    return Err(bad("program attention metadata limit exceeded"));
                }
            }
            let inferred = node.op.infer(&specs)?;
            if !inferred.same_contract(&node.expect) {
                return Err(bad(
                    "program declared node result differs from inferred shape/dtype/device",
                ));
            }
            admit(&node.expect)?;
            specs.push(node.expect.clone());
        }
        for &id in &outputs {
            spec(&specs, id)?;
        }
        Ok(Self {
            inputs,
            nodes,
            outputs,
        })
    }
    pub fn input_count(&self) -> usize {
        self.inputs.len()
    }
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    /// Results are returned only after every node succeeds and all contracts
    /// have been checked. A failed run does not publish partial values. Native
    /// allocations/dispatch counters are not rolled back by this API.
    pub fn execute(&self, inputs: &[EagerTensor]) -> Result<Vec<EagerTensor>> {
        if inputs.len() != self.inputs.len() {
            return Err(bad("program input count mismatch"));
        }
        let mut values = reserve(
            self.inputs
                .len()
                .checked_add(self.nodes.len())
                .ok_or(Error::Overflow)?,
        )?;
        for (spec, input) in self.inputs.iter().zip(inputs) {
            spec.guard(input)?;
            values.push(input.clone());
        }
        for node in &self.nodes {
            let out = node.op.execute(&values)?;
            node.expect.guard(&out)?;
            values.push(out);
        }
        let mut result = reserve(self.outputs.len())?;
        for id in &self.outputs {
            result.push(values[id.0].clone())
        }
        Ok(result)
    }
}
