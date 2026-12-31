#![forbid(unsafe_code)]
//! Direct host-byte-arena graph execution. This deliberately narrow executor
//! does not allocate ordinary Tensor objects for intermediate graph values.
use aixr_graph::{
    schema::{FloatType, Graph, Limits, Operation, Scalar, TensorData, TensorSet},
    validate::ValueInfo,
};
use aixr_memory::{Buffer, BufferPool, PoolConfig, Request};
use serde::Serialize;
mod fused;
mod indexed;
mod parallel;
pub use aixr_cpu_executor::{CancellationToken, PoolConfig as WorkerConfig};
pub use aixr_cpu_opt::KernelPolicy;
pub use aixr_cpu_opt::{ResidentAlgorithm, ResidentTuneConfig};
pub use fused::fusion_constant_ids;
pub use parallel::{
    PackedExecutionOptions, ParallelConfig, ParallelEvidence, ParallelNodeTrace, ParallelReport,
    PreparedExecution, PreparedPackedConfig, WorkerEvidence,
};
use std::{collections::BTreeMap, error::Error, fmt, time::Instant};

#[derive(Debug)]
pub struct PlanError(String);
impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl Error for PlanError {}
pub type Result<T> = std::result::Result<T, PlanError>;
fn bad(s: impl Into<String>) -> PlanError {
    PlanError(s.into())
}
fn ext(e: impl fmt::Display) -> PlanError {
    bad(e.to_string())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| bad("byte count overflow"))
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| bad("byte count overflow"))
}

#[derive(Debug, Clone, Serialize)]
pub struct Interval {
    pub root: String,
    pub first: usize,
    pub last: usize,
    pub bytes: usize,
    pub slot: usize,
}
#[derive(Debug, Clone, Serialize)]
pub struct Slot {
    pub capacity: usize,
    pub last: usize,
    pub assignments: Vec<String>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Value {
    pub root: String,
    pub slot: usize,
    pub meta: ValueInfo,
}
#[derive(Debug, Serialize)]
pub struct Plan {
    pub reuse_enabled: bool,
    pub order: Vec<usize>,
    pub values: BTreeMap<String, Value>,
    pub intervals: Vec<Interval>,
    pub slots: Vec<Slot>,
    pub arena_requested_bytes: usize,
    pub no_reuse_bytes: usize,
    pub logical_live_peak_bytes: usize,
}

fn alias(op: Operation) -> bool {
    matches!(op, Operation::Reshape | Operation::Contiguous)
}
fn supported(op: Operation) -> bool {
    matches!(
        op,
        Operation::Add
            | Operation::Sub
            | Operation::Mul
            | Operation::Div
            | Operation::Matmul
            | Operation::Sum
            | Operation::Mean
            | Operation::Max
            | Operation::Min
            | Operation::LogSumExp
            | Operation::Relu
            | Operation::Neg
            | Operation::Abs
            | Operation::Reshape
            | Operation::Contiguous
            | Operation::Cast
    )
}
fn bytes(v: &ValueInfo) -> Result<usize> {
    mul(v.elements, v.dtype.byte_size())
}

/// Native validation establishes topological ordering, resource limits and
/// legal layouts. A view shares its root's interval; every consumer of any
/// alias extends that interval, including independently retained outputs.
pub fn plan(g: &Graph, l: &Limits) -> Result<Plan> {
    plan_impl(g, l, true)
}
pub fn plan_distinct(g: &Graph, l: &Limits) -> Result<Plan> {
    plan_impl(g, l, false)
}
fn plan_impl(g: &Graph, l: &Limits, reuse_enabled: bool) -> Result<Plan> {
    let p = aixr_graph::validate(g, l).map_err(ext)?;
    let mut roots = BTreeMap::<String, String>::new();
    let mut intervals = BTreeMap::<String, Interval>::new();
    for i in &g.inputs {
        roots.insert(i.id.clone(), i.id.clone());
        intervals.insert(
            i.id.clone(),
            Interval {
                root: i.id.clone(),
                first: 0,
                last: 0,
                bytes: bytes(&p.values[&i.id])?,
                slot: usize::MAX,
            },
        );
    }
    for (pos, &index) in p.node_order.iter().enumerate() {
        let step = pos + 1;
        let n = &g.nodes[index];
        let meta = &p.values[&n.id];
        if !supported(n.op)
            || !meta.contiguous
            || n.inputs.iter().any(|id| !p.values[id].contiguous)
        {
            return Err(bad(format!(
                "unsupported host arena operation/layout {}",
                n.id
            )));
        }
        indexed::prepare(
            n,
            &p.values[&n.inputs[0]],
            n.inputs.get(1).map(|id| &p.values[id]),
            meta,
        )?;
        if n.op != Operation::Cast && n.inputs.iter().any(|id| p.values[id].dtype != meta.dtype) {
            return Err(bad(
                "arena arithmetic requires equal dtype; insert explicit cast",
            ));
        }
        for id in &n.inputs {
            let root = &roots[id];
            let r = intervals
                .get_mut(root)
                .ok_or_else(|| bad("missing interval"))?;
            r.last = r.last.max(step);
        }
        if alias(n.op) {
            let root = roots[&n.inputs[0]].clone();
            if bytes(meta)? != intervals[&root].bytes {
                return Err(bad("alias byte extent mismatch"));
            }
            roots.insert(n.id.clone(), root);
        } else {
            roots.insert(n.id.clone(), n.id.clone());
            intervals.insert(
                n.id.clone(),
                Interval {
                    root: n.id.clone(),
                    first: step,
                    last: step,
                    bytes: bytes(meta)?,
                    slot: usize::MAX,
                },
            );
        }
    }
    let end = p.node_order.len() + 1;
    for id in &g.outputs {
        let root = &roots[id];
        intervals
            .get_mut(root)
            .ok_or_else(|| bad("missing output root"))?
            .last = end;
    }
    let mut intervals: Vec<_> = intervals.into_values().collect();
    intervals.sort_by(|a, b| a.first.cmp(&b.first).then(a.root.cmp(&b.root)));
    let mut slots: Vec<Slot> = Vec::new();
    let mut no_reuse = 0;
    // Best-fit existing capacity; if none fit, grow the expired slot with
    // least incremental capacity. Strictly disjoint closed intervals only.
    for i in &mut intervals {
        no_reuse = add(no_reuse, i.bytes)?;
        let candidate = slots
            .iter()
            .enumerate()
            .filter(|(_, s)| reuse_enabled && s.last < i.first)
            .min_by_key(|(idx, s)| {
                (
                    i.bytes.saturating_sub(s.capacity),
                    s.capacity.saturating_sub(i.bytes),
                    *idx,
                )
            })
            .map(|(index, _)| index);
        let idx = if let Some(idx) = candidate {
            let s = &mut slots[idx];
            s.capacity = s.capacity.max(i.bytes);
            s.last = i.last;
            s.assignments.push(i.root.clone());
            idx
        } else {
            slots.push(Slot {
                capacity: i.bytes,
                last: i.last,
                assignments: vec![i.root.clone()],
            });
            slots.len() - 1
        };
        i.slot = idx;
    }
    // Delta sweep of intervals, allocating at first and releasing after last.
    let mut starts = vec![0usize; end + 2];
    let mut ends = vec![0usize; end + 2];
    for i in &intervals {
        starts[i.first] = add(starts[i.first], i.bytes)?;
        ends[i.last + 1] = add(ends[i.last + 1], i.bytes)?;
    }
    let (mut live, mut peak) = (0usize, 0usize);
    for step in 0..starts.len() {
        live = live
            .checked_sub(ends[step])
            .ok_or_else(|| bad("invalid lifetime sweep"))?;
        live = add(live, starts[step])?;
        peak = peak.max(live);
    }
    let slot_by_root: BTreeMap<_, _> = intervals.iter().map(|i| (i.root.clone(), i.slot)).collect();
    let mut values = BTreeMap::new();
    for (id, root) in roots {
        values.insert(
            id.clone(),
            Value {
                slot: slot_by_root[&root],
                root,
                meta: p.values[&id].clone(),
            },
        );
    }
    let arena_requested_bytes = slots.iter().try_fold(0usize, |n, s| add(n, s.capacity))?;
    Ok(Plan {
        reuse_enabled,
        order: p.node_order,
        values,
        intervals,
        slots,
        arena_requested_bytes,
        no_reuse_bytes: no_reuse,
        logical_live_peak_bytes: peak,
    })
}

#[derive(Debug, Serialize)]
pub struct Trace {
    pub id: String,
    pub op: &'static str,
    pub slot: usize,
    pub allocation_id: u64,
    pub alias: bool,
    pub elapsed_ns: u128,
}
#[derive(Debug, Serialize)]
pub struct PoolEvidence {
    pub accounted_payload_peak_upper_bytes: usize,
    pub physical_capacity_bytes: usize,
    pub peak_physical_capacity_bytes: usize,
    pub new_allocations: u64,
    pub cache_hits: u64,
    pub physical_slot_reassignments: usize,
    pub resolved_input_scalar_capacity_bytes: usize,
    pub output_scalar_capacity_bytes: usize,
    pub scalar_kernel_scratch_bound_bytes: usize,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub device: &'static str,
    pub fallback_used: bool,
    pub plan: Plan,
    pub evidence: PoolEvidence,
    pub outputs: TensorSet,
    pub trace: Vec<Trace>,
}

fn read(buffer: &Buffer, dt: FloatType, index: usize) -> Result<f64> {
    let offset = mul(index, dt.byte_size())?;
    let b = buffer.read(offset, dt.byte_size()).map_err(ext)?;
    Ok(match dt {
        FloatType::F32 => f64::from(f32::from_le_bytes(b.try_into().map_err(ext)?)),
        FloatType::F64 => f64::from_le_bytes(b.try_into().map_err(ext)?),
    })
}
fn write(buffer: &mut Buffer, dt: FloatType, index: usize, v: f64) -> Result<()> {
    let off = mul(index, dt.byte_size())?;
    match dt {
        FloatType::F32 => buffer.write(off, &(v as f32).to_le_bytes()),
        FloatType::F64 => buffer.write(off, &v.to_le_bytes()),
    }
    .map_err(ext)
}
fn broadcast_index(flat: usize, out: &[usize], input: &[usize]) -> Result<usize> {
    let mut index = 0;
    let mut stride = 1;
    let mut rest = flat;
    for (j, &dim) in out.iter().rev().enumerate() {
        if dim == 0 {
            return Err(bad("zero output has no valid coordinate"));
        }
        let coord = rest % dim;
        rest /= dim;
        if let Some(&d) = input.iter().rev().nth(j) {
            if d != 1 {
                index = add(index, mul(coord, stride)?)?;
            }
            stride = mul(stride, d)?;
        }
    }
    Ok(index)
}
fn binary(op: Operation, dt: FloatType, a: f64, b: f64) -> Result<f64> {
    let value = match dt {
        FloatType::F32 => {
            let (a, b) = (a as f32, b as f32);
            f64::from(match op {
                Operation::Add => a + b,
                Operation::Sub => a - b,
                Operation::Mul => a * b,
                Operation::Div => a / b,
                _ => return Err(bad("invalid binary operation")),
            })
        }
        FloatType::F64 => match op {
            Operation::Add => a + b,
            Operation::Sub => a - b,
            Operation::Mul => a * b,
            Operation::Div => a / b,
            _ => return Err(bad("invalid binary operation")),
        },
    };
    Ok(value)
}
fn execute_node(
    n: &aixr_graph::schema::Node,
    p: &Plan,
    buffers: &[Option<Buffer>],
    out: &mut Buffer,
) -> Result<()> {
    let m = &p.values[&n.id].meta;
    let a = &p.values[&n.inputs[0]];
    let ab = buffers[a.slot]
        .as_ref()
        .ok_or_else(|| bad("input aliases output slot"))?;
    use Operation::*;
    match n.op {
        Add | Sub | Mul | Div => {
            let b = &p.values[&n.inputs[1]];
            let bb = buffers[b.slot]
                .as_ref()
                .ok_or_else(|| bad("input aliases output slot"))?;
            for i in 0..m.elements {
                let x = read(
                    ab,
                    a.meta.dtype,
                    broadcast_index(i, &m.shape, &a.meta.shape)?,
                )?;
                let y = read(
                    bb,
                    b.meta.dtype,
                    broadcast_index(i, &m.shape, &b.meta.shape)?,
                )?;
                write(out, m.dtype, i, binary(n.op, m.dtype, x, y)?)?;
            }
        }
        Relu | Neg | Abs | Cast => {
            for i in 0..m.elements {
                let x = read(ab, a.meta.dtype, i)?;
                let y = match n.op {
                    Relu => {
                        if x.is_nan() {
                            x
                        } else if x <= 0.0 {
                            0.0
                        } else {
                            x
                        }
                    }
                    Neg => -x,
                    Abs => x.abs(),
                    Cast => x,
                    _ => unreachable!(),
                };
                write(out, m.dtype, i, y)?;
            }
        }
        Matmul | Sum | Mean | Max | Min | LogSumExp => {
            let b = n.inputs.get(1).map(|id| &p.values[id]);
            let bb = b
                .map(|v| {
                    buffers[v.slot]
                        .as_ref()
                        .ok_or_else(|| bad("input aliases output slot"))
                })
                .transpose()?;
            let work = indexed::prepare(n, &a.meta, b.map(|v| &v.meta), m)?
                .ok_or_else(|| bad("missing indexed plan"))?;
            let token = CancellationToken::new();
            for i in 0..m.elements {
                write(out, m.dtype, i, work.element(i, m.dtype, ab, bb, &token)?)?;
            }
        }
        _ => return Err(bad("unsupported materialized arena operation")),
    }
    Ok(())
}

/// Allocate each slot exactly once. Reassigning a slot overwrites the same
/// real Buffer allocation, not a synthetic metric or a core Tensor clone.
/// The budget limits retained host-pool byte capacity, not process RSS.
/// Input resolution/output Scalar serialization staging is separately reported.
pub fn run(g: &Graph, external: &TensorSet, l: &Limits, arena_budget: usize) -> Result<Report> {
    run_impl(g, external, l, arena_budget, true)
}
pub fn run_distinct(
    g: &Graph,
    external: &TensorSet,
    l: &Limits,
    arena_budget: usize,
) -> Result<Report> {
    run_impl(g, external, l, arena_budget, false)
}
fn run_impl(
    g: &Graph,
    external: &TensorSet,
    l: &Limits,
    arena_budget: usize,
    reuse_enabled: bool,
) -> Result<Report> {
    let p = plan_impl(g, l, reuse_enabled)?;
    if p.arena_requested_bytes > arena_budget {
        return Err(bad("arena logical capacity exceeds budget"));
    }
    let pool = BufferPool::new(PoolConfig::bounded(arena_budget)).map_err(ext)?;
    let mut buffers = Vec::with_capacity(p.slots.len());
    for slot in &p.slots {
        buffers.push(Some(
            pool.allocate(Request::new(slot.capacity, 8)).map_err(ext)?,
        ));
    }
    let input = aixr_graph::execute::resolve_inputs(g, external, l).map_err(ext)?;
    let mut input_scalar_bytes = 0;
    for (id, data) in input {
        input_scalar_bytes = add(
            input_scalar_bytes,
            mul(data.data.capacity(), std::mem::size_of::<Scalar>())?,
        )?;
        let value = &p.values[&id];
        let dst = buffers[value.slot]
            .as_mut()
            .ok_or_else(|| bad("missing input slot"))?;
        for (i, s) in data.data.into_iter().enumerate() {
            write(dst, value.meta.dtype, i, s.value())?;
        }
    }
    let mut trace = Vec::with_capacity(g.nodes.len());
    // Runtime claims tracked at slot granularity. Every assignment has a
    // corresponding physical Buffer id; reshape aliases do not write.
    let mut ownership = BTreeMap::<usize, String>::new();
    for i in &g.inputs {
        ownership.insert(p.values[&i.id].slot, i.id.clone());
    }
    let mut reassignments = 0usize;
    for &idx in &p.order {
        let n = &g.nodes[idx];
        let v = &p.values[&n.id];
        let now = Instant::now();
        for id in &n.inputs {
            let a = &p.values[id];
            if ownership.get(&a.slot) != Some(&a.root) {
                return Err(bad("arena lifetime violation"));
            }
        }
        let is_alias = alias(n.op);
        if !is_alias {
            let mut out = buffers[v.slot]
                .take()
                .ok_or_else(|| bad("missing output slot"))?;
            let id = out.id();
            execute_node(n, &p, &buffers, &mut out)?;
            if id != out.id() {
                return Err(bad("arena buffer unexpectedly reallocated"));
            }
            buffers[v.slot] = Some(out);
            if ownership.insert(v.slot, v.root.clone()).is_some() {
                reassignments += 1;
            }
        }
        let allocation_id = buffers[v.slot]
            .as_ref()
            .ok_or_else(|| bad("missing assigned buffer"))?
            .id()
            .0;
        trace.push(Trace {
            id: n.id.clone(),
            op: n.op.name(),
            slot: v.slot,
            allocation_id,
            alias: is_alias,
            elapsed_ns: now.elapsed().as_nanos(),
        });
    }
    let mut outputs = TensorSet::new();
    let mut output_scalar_bytes = 0usize;
    for id in &g.outputs {
        let v = &p.values[id];
        if ownership.get(&v.slot) != Some(&v.root) {
            return Err(bad("retained graph output overwritten"));
        }
        let b = buffers[v.slot]
            .as_ref()
            .ok_or_else(|| bad("missing retained slot"))?;
        let mut data = Vec::with_capacity(v.meta.elements);
        for i in 0..v.meta.elements {
            data.push(Scalar::from_value(read(b, v.meta.dtype, i)?));
        }
        output_scalar_bytes = add(
            output_scalar_bytes,
            mul(data.capacity(), std::mem::size_of::<Scalar>())?,
        )?;
        outputs.insert(
            id.clone(),
            TensorData {
                shape: v.meta.shape.clone(),
                dtype: v.meta.dtype,
                data,
            },
        );
    }
    pool.validate_accounting().map_err(ext)?;
    let stats = pool.stats();
    Ok(Report {
        device: "cpu:host_arena",
        fallback_used: false,
        plan: p,
        evidence: PoolEvidence {
            accounted_payload_peak_upper_bytes: add(
                add(stats.peak_physical_capacity_bytes, input_scalar_bytes)?,
                add(output_scalar_bytes, 256)?,
            )?,
            physical_capacity_bytes: stats.physical_capacity_bytes(),
            peak_physical_capacity_bytes: stats.peak_physical_capacity_bytes,
            new_allocations: stats.new_allocations,
            cache_hits: stats.cache_hits,
            physical_slot_reassignments: reassignments,
            resolved_input_scalar_capacity_bytes: input_scalar_bytes,
            output_scalar_capacity_bytes: output_scalar_bytes,
            // No per-element heap vectors. This conservative bound describes
            // scalar/index scratch payload only, not compiler stack frames.
            scalar_kernel_scratch_bound_bytes: 256,
        },
        outputs,
        trace,
    })
}
