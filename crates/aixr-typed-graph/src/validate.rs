use crate::{bad, CastMode, DType, Data, Graph, Limits, Op, Result};
use aixr_core::Layout;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValueInfo {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub elements: usize,
    pub logical_bytes: usize,
}
/// Private validated snapshot: cannot be mutated independently of its metadata.
#[derive(Debug)]
pub struct ValidatedGraph {
    pub(crate) graph: Graph,
    pub(crate) values: BTreeMap<String, ValueInfo>,
    pub(crate) order: Vec<usize>,
    logical_bytes: usize,
    scalar_work: u64,
    node_scalar_work: BTreeMap<String, u64>,
}
impl ValidatedGraph {
    pub fn values(&self) -> &BTreeMap<String, ValueInfo> {
        &self.values
    }
    pub fn order(&self) -> &[usize] {
        &self.order
    }
    pub fn total_logical_bytes(&self) -> usize {
        self.logical_bytes
    }
    /// Total shape-derived admission work, including input and output visits.
    pub fn estimated_scalar_work(&self) -> u64 {
        self.scalar_work
    }
    /// Per-node work, keyed by immutable graph value identifiers.
    pub fn node_scalar_work(&self) -> &BTreeMap<String, u64> {
        &self.node_scalar_work
    }
}
fn info(shape: Vec<usize>, dtype: DType, l: &Limits) -> Result<ValueInfo> {
    if shape.len() > l.max_rank {
        return Err(bad("rank limit exceeded"));
    }
    let elements = Layout::checked_numel(&shape)?;
    if elements > l.max_elements {
        return Err(bad("element limit exceeded"));
    }
    let logical_bytes = elements
        .checked_mul(dtype.bytes())
        .ok_or_else(|| bad("logical byte overflow"))?;
    Ok(ValueInfo {
        shape,
        dtype,
        elements,
        logical_bytes,
    })
}
fn add_budget(total: &mut usize, v: &ValueInfo, l: &Limits) -> Result<()> {
    *total = total
        .checked_add(v.logical_bytes)
        .ok_or_else(|| bad("graph logical byte overflow"))?;
    if *total > l.max_logical_bytes {
        return Err(bad("graph logical byte limit exceeded"));
    }
    Ok(())
}
fn add_work(total: &mut u64, amount: u64, l: &Limits) -> Result<()> {
    *total = crate::work::add(*total, amount)?;
    if *total > l.max_scalar_work {
        return Err(bad("typed graph estimated scalar work limit exceeded"));
    }
    Ok(())
}
pub(crate) fn data_valid(d: &Data, v: &ValueInfo) -> Result<()> {
    if d.dtype() != v.dtype || d.len() != v.elements {
        return Err(bad("literal dtype/count does not match declaration"));
    }
    if let Data::F32(x) | Data::F64(x) = d {
        for s in x {
            if let crate::FloatScalar::Number(y) = s {
                if !y.is_finite() || (v.dtype == DType::F32 && !(*y as f32).is_finite()) {
                    return Err(bad(
                        "nonfinite numeric literal or F32 overflow; use explicit special token",
                    ));
                }
            }
        }
    }
    Ok(())
}
fn id_valid(s: &str, l: &Limits) -> Result<()> {
    if s.is_empty() || s.len() > l.max_id_bytes {
        Err(bad("invalid value id length"))
    } else {
        Ok(())
    }
}
fn arity(op: &Op) -> usize {
    use Op::*;
    match op {
        FloatBinary { .. }
        | IntegerBinary { .. }
        | FloatMatmul
        | IntegerMatmul { .. }
        | Compare { .. }
        | Logical { .. }
        | Gather { .. }
        | IndexSelect { .. }
        | GatherAxis { .. }
        | GatherNd { .. }
        | CumulativeSum { .. }
        | Triangular { .. }
        | OneHot { .. } => 2,
        Select
        | IntegerRange { .. }
        | FloatRange { .. }
        | QuantizeLinearU8 { .. }
        | DequantizeLinearU8 { .. }
        | IntegerScatterAdd { .. }
        | FloatScatterAdd { .. }
        | ScatterSet { .. }
        | IntegerScatterNdAdd { .. }
        | FloatScatterNdAdd { .. }
        | ScatterNdSet { .. } => 3,
        _ => 1,
    }
}
pub(crate) fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for (j, d) in out.iter_mut().rev().enumerate() {
        let x = a.iter().rev().nth(j).copied().unwrap_or(1);
        let y = b.iter().rev().nth(j).copied().unwrap_or(1);
        *d = if x == y {
            x
        } else if x == 1 {
            y
        } else if y == 1 {
            x
        } else {
            return Err(bad("incompatible broadcast dimensions"));
        };
    }
    Ok(out)
}
fn reduce(shape: &[usize], axis: Option<usize>) -> Result<Vec<usize>> {
    if let Some(a) = axis {
        if a >= shape.len() {
            return Err(bad("reduction axis outside rank"));
        }
        let mut s = shape.to_vec();
        s.remove(a);
        Ok(s)
    } else {
        Ok(vec![])
    }
}
fn index_check(a: &ValueInfo, b: &ValueInfo, axis: usize) -> Result<()> {
    if b.dtype != DType::I64 || axis >= a.shape.len() || a.shape.len() != b.shape.len() {
        return Err(bad("index must be I64 with matching rank/valid axis"));
    }
    for i in 0..a.shape.len() {
        if i != axis && a.shape[i] != b.shape[i] {
            return Err(bad("index non-axis dimension mismatch"));
        }
    }
    Ok(())
}
fn cast_allowed(from: DType, to: DType, mode: CastMode) -> bool {
    match mode {
        CastMode::Exact => {
            from == to
                || (from.is_integer() && to.is_float())
                || (from.is_float() && to.is_integer())
                || (from == DType::Bool && to.is_integer())
        }
        CastMode::RoundFloat => from.is_float() && to.is_float(),
        CastMode::Truthy => from.is_integer() && to == DType::Bool,
        CastMode::Checked | CastMode::Saturating | CastMode::Wrapping => {
            from.is_integer() && to.is_integer()
        }
    }
}
fn infer(op: &Op, args: &[&ValueInfo], l: &Limits) -> Result<ValueInfo> {
    use Op::*;
    let a = args[0];
    let dt = a.dtype;
    let (shape, dtype) = match op {
        CumulativeSum { leading_axes, .. } => {
            let axis = args[1];
            if a.shape.len() <= *leading_axes
                || !(dt.is_float() || dt.is_integer())
                || !matches!(axis.dtype, DType::I32 | DType::I64)
                || !(axis.shape.is_empty() || axis.shape == [1])
            {
                return Err(bad("cumulative sum data or scalar axis contract"));
            }
            (a.shape.clone(), dt)
        }
        FloatRange { len, bits } => {
            if args.iter().any(|v| v.dtype != dt || !v.shape.is_empty()) {
                return Err(bad("float range requires matching scalar inputs"));
            }
            let actual = match dt {
                DType::F32 if bits.iter().all(|&v| u32::try_from(v).is_ok()) => {
                    let [a, b, d] = bits.map(|v| f32::from_bits(v as u32));
                    crate::f32_range_len(a, b, d, l.max_elements)?
                }
                DType::F64 => {
                    let [a, b, d] = bits.map(f64::from_bits);
                    crate::f64_range_len(a, b, d, l.max_elements)?
                }
                _ => return Err(bad("invalid float range dtype or bit guard")),
            };
            if actual != *len {
                return Err(bad("float range specialized length mismatch"));
            }
            (vec![*len], dt)
        }
        IntegerRange { len } => {
            if !matches!(dt, DType::I32 | DType::I64)
                || *len > l.max_elements
                || args.iter().any(|v| v.dtype != dt || !v.shape.is_empty())
            {
                return Err(bad(
                    "integer range requires matching scalar I32/I64 values and admitted length",
                ));
            }
            (vec![*len], dt)
        }
        OneHot { depth, axis } => {
            let payload = args[1];
            if !matches!(dt, DType::I32 | DType::I64 | DType::U8)
                || payload.shape != [2]
                || *depth > l.max_elements
            {
                return Err(bad("one-hot index dtype, values shape or depth limit"));
            }
            (
                aixr_core::ops::one_hot_shape(&a.shape, *depth, *axis)?,
                payload.dtype,
            )
        }
        Triangular { .. } => {
            let k = args[1];
            if a.shape.len() < 2 || k.dtype != DType::I64 || !k.shape.is_empty() {
                return Err(bad(
                    "triangular mask requires rank>=2 and scalar I64 diagonal",
                ));
            }
            (a.shape.clone(), dt)
        }
        FloatBinary { .. } | IntegerBinary { .. } | Compare { .. } | Logical { .. } => {
            let b = args[1];
            if dt != b.dtype {
                return Err(bad("implicit mixed dtype operation forbidden"));
            }
            let valid = match op {
                FloatBinary { .. } => dt.is_float(),
                IntegerBinary { .. } => dt.is_integer(),
                Compare { op } => {
                    dt.is_float()
                        || dt.is_integer()
                        || (dt == DType::Bool
                            && matches!(op, crate::Compare::Eq | crate::Compare::Ne))
                }
                Logical { .. } => dt == DType::Bool,
                _ => false,
            };
            if !valid {
                return Err(bad("operator dtype mismatch"));
            }
            (
                broadcast(&a.shape, &b.shape)?,
                if matches!(op, Compare { .. }) {
                    DType::Bool
                } else {
                    dt
                },
            )
        }
        Select => {
            let (b, c) = (args[1], args[2]);
            if dt != DType::Bool || b.dtype != c.dtype {
                return Err(bad(
                    "select requires a Bool condition and identical branch dtypes",
                ));
            }
            (
                broadcast(&broadcast(&a.shape, &b.shape)?, &c.shape)?,
                b.dtype,
            )
        }
        QuantizeLinearU8 { axis } | DequantizeLinearU8 { axis } => {
            let scale = args[1];
            let zero = args[2];
            if !scale.dtype.is_float() || zero.dtype != DType::U8 || scale.shape != zero.shape {
                return Err(bad(
                    "linear quantization scale/zero-point dtype or shape mismatch",
                ));
            }
            let quant = matches!(op, QuantizeLinearU8 { .. });
            if (quant && dt != scale.dtype) || (!quant && dt != DType::U8) {
                return Err(bad("linear quantization input dtype mismatch"));
            }
            if let Some(axis) = axis {
                if *axis >= a.shape.len() || scale.shape != [a.shape[*axis]] {
                    return Err(bad("linear quantization channel geometry mismatch"));
                }
            } else if !scale.shape.is_empty() {
                return Err(bad(
                    "per-tensor linear quantization requires scalar parameters",
                ));
            }
            (a.shape.clone(), if quant { DType::U8 } else { scale.dtype })
        }
        FloatUnaryChain { steps } => {
            if !dt.is_float() || !(2..=aixr_core::ops::MAX_UNARY_CHAIN_STEPS).contains(&steps.len())
                || steps.iter().any(|s| matches!(s, crate::FloatUnaryStep::PowI {exponent} if !(-1025..=1024).contains(exponent)))
            {
                return Err(bad("invalid native floating unary chain shape/dtype/steps"));
            }
            (a.shape.clone(), dt)
        }
        FloatPowI { exponent } => {
            if !dt.is_float() || !(-1025..=1024).contains(exponent) {
                return Err(bad(
                    "float_pow_i requires a float input and exponent in [-1025,1024]",
                ));
            }
            (a.shape.clone(), dt)
        }
        FloatUnary { .. } | FloatAssertFinite | IntegerUnary { .. } | Not => {
            if !(match op {
                FloatUnary { .. } | FloatAssertFinite => dt.is_float(),
                IntegerUnary { .. } => dt.is_integer(),
                Not => dt == DType::Bool,
                _ => false,
            }) {
                return Err(bad("unary dtype mismatch"));
            }
            (a.shape.clone(), dt)
        }
        FloatReduce { axis, .. } | IntegerReduce { axis, .. } | BoolReduce { axis, .. } => {
            if !(match op {
                FloatReduce { .. } => dt.is_float(),
                IntegerReduce { .. } => dt.is_integer(),
                BoolReduce { .. } => dt == DType::Bool,
                _ => false,
            }) {
                return Err(bad("reduction dtype mismatch"));
            }
            let s = reduce(&a.shape, *axis)?;
            let width = axis.map(|i| a.shape[i]).unwrap_or(a.elements);
            let extreme = matches!(
                op,
                FloatReduce {
                    op: crate::FloatReduce::Min | crate::FloatReduce::Max,
                    ..
                } | IntegerReduce {
                    op: crate::IntegerReduce::Min | crate::IntegerReduce::Max,
                    ..
                }
            );
            if extreme && width == 0 && Layout::checked_numel(&s)? > 0 {
                return Err(bad("empty extrema have no identity"));
            }
            (s, dt)
        }
        FloatMatmul | IntegerMatmul { .. } => {
            let b = args[1];
            let valid = if matches!(op, FloatMatmul) {
                dt.is_float()
            } else {
                dt.is_integer()
            };
            if !valid || dt != b.dtype {
                return Err(bad("matmul requires same compatible dtype"));
            }
            (aixr_integer::matmul_shape(&a.shape, &b.shape)?, dt)
        }
        FloatReduceAxes { axes, keepdim, .. }
        | IntegerReduceAxes { axes, keepdim, .. }
        | BoolReduceAxes { axes, keepdim, .. } => {
            let valid = match op {
                FloatReduceAxes { .. } => dt.is_float(),
                IntegerReduceAxes { .. } => dt.is_integer(),
                BoolReduceAxes { .. } => dt == DType::Bool,
                _ => false,
            };
            if !valid {
                return Err(bad("reduction dtype mismatch"));
            }
            let s = aixr_integer::reduce_shape(&a.shape, axes, *keepdim)?;
            if dt.is_float() {
                let selected: Vec<_> = axes.iter().map(|&axis| a.shape[axis]).collect();
                Layout::checked_numel(&selected)?;
            }
            let extreme = matches!(
                op,
                FloatReduceAxes {
                    op: crate::FloatReduce::Min | crate::FloatReduce::Max,
                    ..
                } | IntegerReduceAxes {
                    op: crate::IntegerReduce::Min | crate::IntegerReduce::Max,
                    ..
                }
            );
            if extreme
                && axes.iter().any(|&axis| a.shape[axis] == 0)
                && Layout::checked_numel(&s)? > 0
            {
                return Err(bad("empty extrema have no identity"));
            }
            (s, dt)
        }
        Concat { axis } | Stack { axis } => {
            if args.iter().any(|v| v.dtype != dt) {
                return Err(bad("join requires same dtype"));
            }
            let shapes: Vec<_> = args.iter().map(|v| v.shape.as_slice()).collect();
            let s = if matches!(op, Concat { .. }) {
                aixr_integer::concat_shape(&shapes, *axis)?
            } else {
                aixr_integer::stack_shape(&shapes, *axis)?
            };
            (s, dt)
        }
        Slice {
            axis,
            start,
            end,
            step,
        } => {
            if *axis >= a.shape.len() || *step == 0 || start > end || *end > a.shape[*axis] {
                return Err(bad("invalid slice"));
            }
            let mut s = a.shape.clone();
            s[*axis] = (end - start).div_ceil(*step);
            (s, dt)
        }
        Cast { to, mode } => {
            if !cast_allowed(dt, *to, *mode) {
                return Err(bad("unsupported explicit cast mode/dtype pair"));
            }
            (a.shape.clone(), *to)
        }
        IndexSelect { axis } | GatherAxis { axis } => {
            let b = args[1];
            if b.dtype != DType::I64 {
                return Err(bad("indices must be I64"));
            }
            if matches!(op, IndexSelect { .. }) && b.shape.len() != 1 {
                return Err(bad("index_select requires rank-one indices"));
            }
            (
                aixr_integer::axis_gather_shape(&a.shape, *axis, &b.shape)?,
                dt,
            )
        }
        GatherNd { batch_dims } => {
            let b = args[1];
            if b.dtype != DType::I64 {
                return Err(bad("indices must be I64"));
            }
            (
                aixr_integer::nd_gather_shape(&a.shape, &b.shape, *batch_dims)?,
                dt,
            )
        }
        IntegerScatterNdAdd { batch_dims, .. }
        | FloatScatterNdAdd { batch_dims }
        | ScatterNdSet { batch_dims } => {
            let b = args[1];
            let c = args[2];
            if b.dtype != DType::I64 || c.dtype != dt {
                return Err(bad("coordinate scatter dtype mismatch"));
            }
            if !(match op {
                IntegerScatterNdAdd { .. } => dt.is_integer(),
                FloatScatterNdAdd { .. } => dt.is_float(),
                ScatterNdSet { .. } => true,
                _ => false,
            }) {
                return Err(bad("coordinate scatter operator dtype mismatch"));
            }
            if c.shape != aixr_integer::nd_gather_shape(&a.shape, &b.shape, *batch_dims)? {
                return Err(bad("coordinate scatter update shape mismatch"));
            }
            (a.shape.clone(), dt)
        }
        Gather { axis } => {
            let b = args[1];
            index_check(a, b, *axis)?;
            (b.shape.clone(), dt)
        }
        IntegerScatterAdd { axis, .. } | FloatScatterAdd { axis } | ScatterSet { axis } => {
            let b = args[1];
            let c = args[2];
            index_check(a, b, *axis)?;
            if c.dtype != dt || b.shape != c.shape {
                return Err(bad("scatter source dtype/shape mismatch"));
            }
            if !(match op {
                IntegerScatterAdd { .. } => dt.is_integer(),
                FloatScatterAdd { .. } => dt.is_float(),
                ScatterSet { .. } => dt.is_integer() || dt == DType::Bool,
                _ => false,
            }) {
                return Err(bad("scatter dtype mismatch"));
            }
            (a.shape.clone(), dt)
        }
        Reshape { shape } => {
            if Layout::checked_numel(shape)? != a.elements {
                return Err(bad("reshape changes element count"));
            }
            (shape.clone(), dt)
        }
        Permute { axes } => {
            if axes.len() != a.shape.len() {
                return Err(bad("permutation rank mismatch"));
            }
            let mut seen = vec![false; axes.len()];
            let mut s = Vec::with_capacity(axes.len());
            for &i in axes {
                if i >= axes.len() || seen[i] {
                    return Err(bad("invalid permutation"));
                }
                seen[i] = true;
                s.push(a.shape[i]);
            }
            (s, dt)
        }
        Broadcast { shape } => {
            if shape.len() > l.max_rank
                || shape.len() < a.shape.len()
                || broadcast(&a.shape, shape)? != *shape
            {
                return Err(bad("invalid broadcast target"));
            }
            (shape.clone(), dt)
        }
    };
    info(shape, dtype, l)
}
pub fn validate(g: &Graph, l: &Limits) -> Result<ValidatedGraph> {
    if g.version != 1 {
        return Err(bad("unsupported typed graph version"));
    }
    if g.inputs.len() > l.max_inputs
        || g.nodes.len() > l.max_nodes
        || g.outputs.len() > l.max_outputs
        || g.outputs.is_empty()
    {
        return Err(bad("graph count limit or empty outputs"));
    }
    let mut ids = BTreeSet::new();
    let mut values = BTreeMap::new();
    let mut total = 0;
    let mut scalar_work = 0;
    let mut node_scalar_work = BTreeMap::new();
    for i in &g.inputs {
        id_valid(&i.id, l)?;
        if !ids.insert(i.id.clone()) {
            return Err(bad("duplicate id"));
        }
        let v = info(i.shape.clone(), i.dtype, l)?;
        add_work(&mut scalar_work, crate::work::io_work(v.elements)?, l)?;
        if let Some(d) = &i.constant {
            data_valid(d, &v)?;
        }
        add_budget(&mut total, &v, l)?;
        values.insert(i.id.clone(), v);
    }
    let mut node_ids = BTreeMap::new();
    for (i, n) in g.nodes.iter().enumerate() {
        id_valid(&n.id, l)?;
        if !ids.insert(n.id.clone()) {
            return Err(bad("duplicate id"));
        }
        node_ids.insert(n.id.clone(), i);
    }
    let mut degree = vec![0usize; g.nodes.len()];
    let mut children = vec![Vec::new(); g.nodes.len()];
    let mut edges = 0usize;
    for (i, n) in g.nodes.iter().enumerate() {
        if (matches!(n.op, Op::Concat { .. } | Op::Stack { .. }) && n.inputs.is_empty())
            || (!matches!(n.op, Op::Concat { .. } | Op::Stack { .. })
                && n.inputs.len() != arity(&n.op))
        {
            return Err(bad(format!("node {} arity mismatch", n.id)));
        }
        edges = edges
            .checked_add(n.inputs.len())
            .ok_or_else(|| bad("edge count overflow"))?;
        if edges > l.max_edges {
            return Err(bad("edge limit exceeded"));
        }
        for id in &n.inputs {
            if let Some(&j) = node_ids.get(id) {
                degree[i] += 1;
                children[j].push(i);
            } else if !values.contains_key(id) {
                return Err(bad(format!("missing input {id}")));
            }
        }
    }
    let mut outputs = BTreeSet::new();
    for id in &g.outputs {
        if !ids.contains(id) || !outputs.insert(id) {
            return Err(bad("missing or duplicate output"));
        }
    }
    let mut ready: BTreeSet<_> = degree
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
        .collect();
    let mut order = Vec::with_capacity(g.nodes.len());
    while let Some(i) = ready.pop_first() {
        let n = &g.nodes[i];
        let args: Vec<_> = n.inputs.iter().map(|id| &values[id]).collect();
        let v = infer(&n.op, &args, l).map_err(|e| bad(format!("node {}: {e}", n.id)))?;
        let node_work = crate::work::node_work(&n.op, &args, &v)
            .map_err(|e| bad(format!("node {}: {e}", n.id)))?;
        add_work(&mut scalar_work, node_work, l).map_err(|e| bad(format!("node {}: {e}", n.id)))?;
        node_scalar_work.insert(n.id.clone(), node_work);
        add_budget(&mut total, &v, l)?;
        values.insert(n.id.clone(), v);
        order.push(i);
        for &j in &children[i] {
            degree[j] -= 1;
            if degree[j] == 0 {
                ready.insert(j);
            }
        }
    }
    if order.len() != g.nodes.len() {
        return Err(bad("graph cycle"));
    }
    for id in &g.outputs {
        add_work(
            &mut scalar_work,
            crate::work::io_work(values[id].elements)?,
            l,
        )?;
    }
    Ok(ValidatedGraph {
        graph: g.clone(),
        values,
        order,
        logical_bytes: total,
        scalar_work,
        node_scalar_work,
    })
}

/// Shape-only inference for checked importers. The returned descriptor is
/// validated against the same native per-op contract used by whole graph
/// validation. Callers must still validate the completed graph, including all
/// aggregate work/byte/edge limits, before execution.
pub fn infer_native_value(op: &Op, args: &[&ValueInfo], limits: &Limits) -> Result<ValueInfo> {
    let variadic = matches!(op, Op::Concat { .. } | Op::Stack { .. });
    if (variadic && args.is_empty()) || (!variadic && args.len() != arity(op)) {
        return Err(bad("shape inference operator arity mismatch"));
    }
    // Public descriptors may be caller-created or stale. Never trust their
    // cached element and byte counts, including zero-element views.
    for value in args {
        let checked = info(value.shape.clone(), value.dtype, limits)?;
        if **value != checked {
            return Err(bad("inconsistent shape inference descriptor"));
        }
    }
    infer(op, args, limits)
}
pub fn native_value_info(shape: Vec<usize>, dtype: DType, limits: &Limits) -> Result<ValueInfo> {
    info(shape, dtype, limits)
}
