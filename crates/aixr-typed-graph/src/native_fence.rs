//! Native signed I32/I64 event graph. Preflight rejects unsupported dtype/op
//! pairs on the actual selected context before native input traffic. Every
//! checked status comes from its own native compute fence, and one failure
//! prevents publication of all outputs (including unrelated branches).
use crate::{
    bad, CancellationToken, DType, Data, IntegerBinary, IntegerReduce, IntegerUnary, Literal, Op,
    Overflow, Result, TensorSet, TypedVulkanReport, TypedVulkanStats, ValidatedGraph,
};
use aixr_vulkan::{
    AsyncLimits, AsyncStats, SignedFenceDType, SignedFenceEvent, SignedFenceEventInfo,
    SignedFenceExecution, SignedFenceStatus, SignedFenceValues, TypedArithmetic, TypedOverflow,
    TypedReduction, TypedUnary, VulkanBackend,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TypedFenceStatistics {
    pub native_submissions: u64,
    pub native_fences_completed: u64,
    pub native_fences_failed: u64,
    pub native_dispatches_submitted: u64,
    pub fence_polls: u64,
    pub fence_waits: u64,
    pub fence_not_ready: u64,
    pub peak_unobserved_submissions: usize,
    pub unobserved_submissions: usize,
    pub live_events: usize,
    pub released_events: u64,
    pub retained_readback_bytes: u64,
    pub peak_retained_readback_bytes: u64,
}
impl From<AsyncStats> for TypedFenceStatistics {
    fn from(s: AsyncStats) -> Self {
        Self {
            native_submissions: s.native_submissions,
            native_fences_completed: s.native_fences_completed,
            native_fences_failed: s.native_fences_failed,
            native_dispatches_submitted: s.native_dispatches_submitted,
            fence_polls: s.fence_polls,
            fence_waits: s.fence_waits,
            fence_not_ready: s.fence_not_ready,
            peak_unobserved_submissions: s.peak_unobserved_submissions,
            unobserved_submissions: s.unobserved_submissions,
            live_events: s.live_events,
            released_events: s.released_events,
            retained_readback_bytes: s.retained_readback_bytes,
            peak_retained_readback_bytes: s.peak_retained_readback_bytes,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TypedFenceEvent {
    pub event: u64,
    pub role: &'static str,
    pub value: String,
    pub operation: &'static str,
    pub dependencies: Vec<u64>,
    pub native_submission: bool,
    pub validation_readback: bool,
    pub shape: Vec<usize>,
    pub dtype: DType,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TypedFenceEvidence {
    pub issue_mode: &'static str,
    /// Derived tensor-payload lifetime bound for the explicit issue schedule.
    /// Physical Vulkan allocation ledger and parameter/staging costs are
    /// independent limits, not included here.
    pub window_plan: Option<WindowedFencePlan>,
    pub submitted: TypedFenceStatistics,
    pub completed: TypedFenceStatistics,
    pub events: Vec<TypedFenceEvent>,
}
fn vk<T>(value: aixr_vulkan::Result<T>) -> Result<T> {
    value.map_err(|e| bad(e.to_string()))
}
fn signed_dtype(d: DType) -> Result<SignedFenceDType> {
    match d {
        DType::I32 => Ok(SignedFenceDType::I32),
        DType::I64 => Ok(SignedFenceDType::I64),
        _ => Err(bad(
            "native signed fence graph requires I32/I64; no synchronous or CPU fallback",
        )),
    }
}
fn arithmetic(op: IntegerBinary) -> TypedArithmetic {
    match op {
        IntegerBinary::Add => TypedArithmetic::Add,
        IntegerBinary::Sub => TypedArithmetic::Sub,
        IntegerBinary::Mul => TypedArithmetic::Mul,
        IntegerBinary::Div => TypedArithmetic::Div,
        IntegerBinary::Rem => TypedArithmetic::Rem,
        IntegerBinary::Min => TypedArithmetic::Min,
        IntegerBinary::Max => TypedArithmetic::Max,
    }
}
fn policy(p: Overflow) -> TypedOverflow {
    match p {
        Overflow::Checked => TypedOverflow::Checked,
        Overflow::Saturating => TypedOverflow::Saturating,
        Overflow::Wrapping => TypedOverflow::Wrapping,
    }
}
fn reduction(op: IntegerReduce) -> TypedReduction {
    match op {
        IntegerReduce::Sum => TypedReduction::Sum,
        IntegerReduce::Product => TypedReduction::Product,
        IntegerReduce::Min => TypedReduction::Min,
        IntegerReduce::Max => TypedReduction::Max,
    }
}
fn axes(axis: Option<usize>, rank: usize) -> Vec<usize> {
    axis.map_or_else(|| (0..rank).collect(), |a| vec![a])
}
fn alias(op: &Op, rank: usize) -> bool {
    match op {
        Op::Reshape { .. } => true,
        Op::IntegerReduce { axis, .. } => axis.is_none() && rank == 0,
        Op::IntegerReduceAxes { axes, .. } => axes.is_empty(),
        _ => false,
    }
}
/// Complete signed event-DAG admission, separate from synchronous support.
/// Input, output, operation and native event/readback caps are checked
/// against the actual selected adapter and native memory budget.
pub fn validate_vulkan_fence(
    g: &ValidatedGraph,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    limits: AsyncLimits,
) -> Result<u64> {
    validate_fence_mode(g, gpu, max_resident_bytes, limits, false).map(|(n, _)| n)
}

fn validate_fence_mode(
    g: &ValidatedGraph,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    limits: AsyncLimits,
    windowed: bool,
) -> Result<(u64, Option<WindowedFencePlan>)> {
    if limits.max_events == 0
        || limits.max_pending_submissions == 0
        || limits.max_pending_submissions > limits.max_events
    {
        return Err(bad("invalid signed native graph limits"));
    }
    for v in g.values.values() {
        signed_dtype(v.dtype)?;
    }
    let graph = &g.graph;
    for &i in g.order() {
        let node = &graph.nodes[i];
        match node.op {
            Op::IntegerBinary { .. }
            | Op::IntegerUnary { .. }
            | Op::Reshape { .. }
            | Op::Broadcast { .. }
            | Op::IntegerReduce { .. }
            | Op::IntegerReduceAxes { .. } => (),
            Op::IntegerMatmul { .. }
                if g.values[&node.inputs[0]].shape.len() == 2
                    && g.values[&node.inputs[1]].shape.len() == 2 => {}
            _ => {
                return Err(bad(format!(
                    "node {} unsupported by native signed fence graph; no fallback",
                    node.id
                )))
            }
        }
    }
    let events = graph
        .inputs
        .len()
        .checked_add(graph.nodes.len())
        .and_then(|n| n.checked_add(graph.outputs.len()))
        .ok_or_else(|| bad("signed event count overflow"))?;
    if events > limits.max_events {
        return Err(bad("signed native graph event limit exceeded"));
    }
    let mut native = graph
        .inputs
        .iter()
        .filter(|i| g.values[&i.id].elements != 0)
        .count();
    for n in &graph.nodes {
        if g.values[&n.id].elements != 0 && !alias(&n.op, g.values[&n.inputs[0]].shape.len()) {
            native = native
                .checked_add(1)
                .ok_or_else(|| bad("signed native submission count overflow"))?;
        }
    }
    let mut bytes = 0u64;
    for o in &graph.outputs {
        let v = &g.values[o];
        native = native
            .checked_add(usize::from(v.elements != 0))
            .ok_or_else(|| bad("signed native submission count overflow"))?;
        bytes = bytes
            .checked_add(
                (v.elements as u64)
                    .checked_mul(v.dtype.bytes() as u64)
                    .ok_or_else(|| bad("signed native readback byte overflow"))?,
            )
            .ok_or_else(|| bad("signed native readback bytes overflow"))?;
    }
    if !windowed && native > limits.max_pending_submissions {
        return Err(bad("signed native graph pending command limit exceeded"));
    }
    if bytes > limits.max_retained_readback_bytes {
        return Err(bad("signed native graph readback budget exceeded"));
    }
    // Current synchronous preflight covers the same checked shapes, dtype,
    // descriptor and reduction/matmul work contracts. It does not execute.
    if windowed {
        let cumulative = crate::validate_vulkan(g, gpu, u64::MAX)?;
        let plan = windowed_plan(g, limits.max_pending_submissions, cumulative)?;
        if plan.peak_tensor_payload_bytes > max_resident_bytes {
            return Err(bad(
                "typed native windowed tensor payload admission exceeded",
            ));
        }
        Ok((plan.peak_tensor_payload_bytes, Some(plan)))
    } else {
        crate::validate_vulkan(g, gpu, max_resident_bytes).map(|n| (n, None))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WindowedFencePlan {
    pub peak_tensor_payload_bytes: u64,
    pub cumulative_tensor_payload_bytes: u64,
    pub max_pending_submissions: usize,
    /// At each listed issue ordinal, all previous submissions must be
    /// observed and checked before the listed dead value leases retire.
    /// Logical reshape/identity aliases share one backing root.
    pub flush_before: BTreeMap<usize, Vec<String>>,
}

/// Strict full-graph preflight with a windowed tensor-payload lifetime bound,
/// distinct from physical driver allocations, parameters and staging pools.
pub fn validate_vulkan_fence_windowed(
    g: &ValidatedGraph,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    limits: AsyncLimits,
) -> Result<WindowedFencePlan> {
    validate_fence_mode(g, gpu, max_resident_bytes, limits, true)?
        .1
        .ok_or_else(|| bad("windowed fence plan absent"))
}

#[derive(Clone, Copy)]
struct WindowStep<'a> {
    value: Option<&'a str>,
    inputs: &'a [String],
    alias: bool,
    native: bool,
}

/// Build an explicit deterministic issue schedule from the validated
/// topological graph. A window can retire a backing only after its last
/// logical consumer issues AND all fences in the window complete. The
/// resulting bound counts one payload per distinct live backing (including
/// aliases) and includes births before deaths; never claims parameter or
/// physical allocation bytes. Native metadata events remain bounded by
/// max_events even when their data leases have retired.
fn windowed_plan(g: &ValidatedGraph, cap: usize, cumulative: u64) -> Result<WindowedFencePlan> {
    let graph = &g.graph;
    let mut steps = Vec::new();
    for input in &graph.inputs {
        steps.push(WindowStep {
            value: Some(&input.id),
            inputs: &[],
            alias: false,
            native: g.values[&input.id].elements != 0,
        });
    }
    for &index in g.order() {
        let n = &graph.nodes[index];
        let a = alias(&n.op, g.values[&n.inputs[0]].shape.len());
        steps.push(WindowStep {
            value: Some(&n.id),
            inputs: &n.inputs,
            alias: a,
            native: !a && g.values[&n.id].elements != 0,
        });
    }
    for output in &graph.outputs {
        steps.push(WindowStep {
            value: None,
            inputs: std::slice::from_ref(output),
            alias: false,
            native: g.values[output].elements != 0,
        });
    }
    let mut uses = BTreeMap::new();
    for step in &steps {
        for id in step.inputs {
            *uses.entry(id.as_str()).or_insert(0usize) += 1;
        }
    }
    let mut roots = BTreeMap::<&str, (&str, u64)>::new();
    let mut live_roots = BTreeMap::<&str, usize>::new();
    let mut dead = BTreeSet::<&str>::new();
    let mut live = 0u64;
    let mut peak = 0u64;
    let mut pending = 0usize;
    let mut flush_before = BTreeMap::new();
    for (i, step) in steps.iter().enumerate() {
        if pending >= cap {
            let retire = std::mem::take(&mut dead).into_iter().collect::<Vec<_>>();
            for id in &retire {
                let (root, bytes) = roots.remove(id).ok_or_else(|| bad("window root absent"))?;
                let count = live_roots
                    .get_mut(root)
                    .ok_or_else(|| bad("window live root absent"))?;
                *count = count
                    .checked_sub(1)
                    .ok_or_else(|| bad("window live root underflow"))?;
                if *count == 0 {
                    live_roots.remove(root);
                    live = live
                        .checked_sub(bytes)
                        .ok_or_else(|| bad("window live bytes underflow"))?;
                }
            }
            flush_before.insert(i, retire.into_iter().map(str::to_owned).collect());
            pending = 0;
        }
        if let Some(id) = step.value {
            let (root, bytes) = if step.alias {
                roots[step.inputs[0].as_str()]
            } else {
                let v = &g.values[id];
                let size = u64::try_from(v.elements.max(1))
                    .ok()
                    .and_then(|n| n.checked_mul(v.dtype.bytes() as u64))
                    .ok_or_else(|| bad("window backing size overflow"))?;
                (id, size)
            };
            let count = live_roots.entry(root).or_default();
            if *count == 0 {
                live = live
                    .checked_add(bytes)
                    .ok_or_else(|| bad("window backing total overflow"))?;
            }
            *count += 1;
            roots.insert(id, (root, bytes));
            peak = peak.max(live);
            if uses.get(id).copied().unwrap_or(0) == 0 {
                dead.insert(id);
            }
        }
        for input in step.inputs {
            let id = input.as_str();
            let count = uses
                .get_mut(id)
                .ok_or_else(|| bad("window use count absent"))?;
            *count = count
                .checked_sub(1)
                .ok_or_else(|| bad("window use count underflow"))?;
            if *count == 0 {
                dead.insert(id);
            }
        }
        pending += usize::from(step.native);
    }
    if uses.values().any(|&n| n != 0) {
        return Err(bad("window issue did not consume all values"));
    }
    Ok(WindowedFencePlan {
        peak_tensor_payload_bytes: peak,
        cumulative_tensor_payload_bytes: cumulative,
        max_pending_submissions: cap,
        flush_before,
    })
}

fn dispatch(
    q: &mut SignedFenceExecution,
    op: &Op,
    args: &[SignedFenceEvent],
    rank: usize,
) -> aixr_vulkan::Result<SignedFenceEvent> {
    let a = args[0];
    match op {
        Op::IntegerBinary { op, overflow } => {
            q.binary(arithmetic(*op), policy(*overflow), a, args[1])
        }
        Op::IntegerUnary { op, overflow } => q.unary(
            match op {
                IntegerUnary::Neg => TypedUnary::Neg,
                IntegerUnary::Abs => TypedUnary::Abs,
            },
            policy(*overflow),
            a,
        ),
        Op::IntegerMatmul { overflow } => q.matmul(a, args[1], policy(*overflow)),
        Op::Reshape { shape } => q.reshape(a, shape),
        Op::Broadcast { shape } => q.broadcast(a, shape),
        Op::IntegerReduce { op, axis, overflow } => q.reduce(
            a,
            &axes(*axis, rank),
            false,
            reduction(*op),
            policy(*overflow),
        ),
        Op::IntegerReduceAxes {
            op,
            axes,
            keepdim,
            overflow,
        } => q.reduce(a, axes, *keepdim, reduction(*op), policy(*overflow)),
        _ => Err(aixr_vulkan::Error::Unsupported(
            "signed fence operation not admitted".into(),
        )),
    }
}
fn operation(op: &Op) -> &'static str {
    match op {
        Op::IntegerBinary { op, .. } => match op {
            IntegerBinary::Add => "add",
            IntegerBinary::Sub => "sub",
            IntegerBinary::Mul => "mul",
            IntegerBinary::Div => "div",
            IntegerBinary::Rem => "rem",
            IntegerBinary::Min => "min",
            IntegerBinary::Max => "max",
        },
        Op::IntegerUnary { op, .. } => match op {
            IntegerUnary::Neg => "neg",
            IntegerUnary::Abs => "abs",
        },
        Op::IntegerMatmul { .. } => "integer_matmul",
        Op::Reshape { .. } => "reshape",
        Op::Broadcast { .. } => "broadcast",
        Op::IntegerReduce { op, .. } | Op::IntegerReduceAxes { op, .. } => match op {
            IntegerReduce::Sum => "sum",
            IntegerReduce::Product => "product",
            IntegerReduce::Min => "reduce_min",
            IntegerReduce::Max => "reduce_max",
        },
        _ => "unsupported",
    }
}
fn trace(
    info: SignedFenceEventInfo,
    role: &'static str,
    value: &str,
    operation: &'static str,
) -> TypedFenceEvent {
    TypedFenceEvent {
        event: info.event.sequence(),
        role,
        value: value.into(),
        operation,
        dependencies: info.dependencies.iter().map(|e| e.sequence()).collect(),
        native_submission: info.native_submission,
        validation_readback: info.validation_readback,
        shape: info.shape,
        dtype: match info.dtype {
            SignedFenceDType::I32 => DType::I32,
            SignedFenceDType::I64 => DType::I64,
        },
    }
}
/// Submit the full bounded signed DAG, observe actual native fences and drain
/// checked/native failure and cancellation before publication. All values
/// stay native until explicit readbacks. No intermediate host wait at issue.
pub fn execute_vulkan_fence(
    g: &ValidatedGraph,
    inputs: &TensorSet,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    limits: AsyncLimits,
    cancel: &CancellationToken,
) -> Result<TypedVulkanReport> {
    execute_fence_mode(g, inputs, gpu, max_resident_bytes, limits, cancel, false)
}

/// Explicit bounded-window native signed DAG route. Each window's actual
/// native completion is observed, checked and retired according to the
/// prevalidated issue plan. Cancellation and any native checked error
/// publish no partial outputs; pending resource leases drain on Drop.
pub fn execute_vulkan_fence_windowed(
    g: &ValidatedGraph,
    inputs: &TensorSet,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    limits: AsyncLimits,
    cancel: &CancellationToken,
) -> Result<TypedVulkanReport> {
    execute_fence_mode(g, inputs, gpu, max_resident_bytes, limits, cancel, true)
}

#[allow(clippy::too_many_arguments)]
fn execute_fence_mode(
    g: &ValidatedGraph,
    inputs: &TensorSet,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    limits: AsyncLimits,
    cancel: &CancellationToken,
    windowed: bool,
) -> Result<TypedVulkanReport> {
    let checkpoint = || {
        if cancel.is_cancelled() {
            Err(bad("typed signed fence job cancelled"))
        } else {
            Ok(())
        }
    };
    crate::execute::validate_external(g, inputs, Some(cancel))?;
    checkpoint()?;
    let (admitted, plan) = validate_fence_mode(g, gpu, max_resident_bytes, limits, windowed)?;
    let before = gpu.stats();
    let mut q = vk(gpu.signed_fence_execution(limits))?;
    let graph = &g.graph;
    let mut values = BTreeMap::new();
    let mut metadata = Vec::new();
    let mut ordinal = 0usize;
    let window = |q: &mut SignedFenceExecution,
                  values: &mut BTreeMap<&String, SignedFenceEvent>,
                  ordinal: usize|
     -> Result<()> {
        checkpoint()?;
        if let Some(retire) = plan.as_ref().and_then(|p| p.flush_before.get(&ordinal)) {
            // Observe the entire window; previously issued consumers retain
            // their own dependent leases, and every checked result is known
            // before a later window can execute.
            while q.stats().unobserved_submissions != 0 {
                checkpoint()?;
                vk(q.observe_for_issue(Duration::from_millis(2)))?;
            }
            for id in retire {
                let event = values
                    .remove(id)
                    .ok_or_else(|| bad("window retirement value absent"))?;
                vk(q.retire_value(event))?;
            }
        }
        if windowed && q.stats().unobserved_submissions >= limits.max_pending_submissions {
            return Err(bad(
                "window schedule differs from actual pending submissions",
            ));
        }
        Ok(())
    };
    for input in &graph.inputs {
        window(&mut q, &mut values, ordinal)?;
        ordinal += 1;
        let data = input
            .constant
            .as_ref()
            .unwrap_or_else(|| &inputs[&input.id].data);
        let host = match data {
            Data::I32(v) => SignedFenceValues::I32(v.clone()),
            Data::I64(v) => SignedFenceValues::I64(v.clone()),
            _ => return Err(bad("signed native graph input dtype")),
        };
        let event = vk(q.upload(&host, &input.shape))?;
        values.insert(&input.id, event);
        metadata.push(("input", input.id.as_str(), "upload"));
    }
    for &i in g.order() {
        window(&mut q, &mut values, ordinal)?;
        ordinal += 1;
        let n = &graph.nodes[i];
        let args: Vec<_> = n.inputs.iter().map(|id| values[id]).collect();
        let event = vk(dispatch(
            &mut q,
            &n.op,
            &args,
            g.values[&n.inputs[0]].shape.len(),
        ))
        .map_err(|e| bad(format!("node {}: {e}", n.id)))?;
        values.insert(&n.id, event);
        metadata.push(("node", n.id.as_str(), operation(&n.op)));
    }
    let mut readbacks = BTreeMap::new();
    for o in &graph.outputs {
        window(&mut q, &mut values, ordinal)?;
        ordinal += 1;
        let event = vk(q.download(values[o]))?;
        readbacks.insert(o, event);
        metadata.push(("output", o.as_str(), "download"));
    }
    let submitted = q.stats().into();
    loop {
        if cancel.is_cancelled() {
            q.cancel();
        }
        if q.wait(Duration::from_millis(2)).is_terminal() {
            break;
        }
    }
    checkpoint()?;
    match q.status() {
        SignedFenceStatus::Ready => (),
        SignedFenceStatus::Failed => {
            return Err(bad(format!(
                "native signed fence graph failed: {}",
                q.failure().expect("failed")
            )))
        }
        _ => return Err(bad("native signed fence graph cancelled")),
    }
    let mut outputs = TensorSet::new();
    for (id, event) in readbacks {
        let data = match vk(q.result(event))? {
            SignedFenceValues::I32(v) => Data::I32(v.clone()),
            SignedFenceValues::I64(v) => Data::I64(v.clone()),
        };
        outputs.insert(
            id.clone(),
            Literal {
                shape: g.values[id].shape.clone(),
                data,
            },
        );
    }
    let event_info = q.events();
    if metadata.len() != event_info.len() {
        return Err(bad("native signed fence trace count mismatch"));
    }
    let evidence = TypedFenceEvidence {
        issue_mode: if windowed {
            "windowed"
        } else {
            "complete_without_waits"
        },
        window_plan: plan,
        submitted,
        completed: q.stats().into(),
        events: event_info
            .into_iter()
            .zip(metadata)
            .map(|(e, (role, value, op))| trace(e, role, value, op))
            .collect(),
    };
    let after = gpu.stats();
    // Do not imply GPU/host counters if saturation prevents exact deltas.
    fn delta(a: u64, b: u64) -> Result<u64> {
        if a == u64::MAX || b == u64::MAX {
            return Err(bad("native signed fence counter saturated"));
        }
        a.checked_sub(b)
            .ok_or_else(|| bad("native signed fence counter regressed"))
    }
    Ok(TypedVulkanReport {
        device: "vulkan:typed_native",
        adapter_name: gpu.info().name.clone(),
        adapter_kind: format!("{:?}", gpu.info().kind),
        adapter_uuid: gpu.info().uuid,
        fallback_used: false,
        executed_nodes: g.order().len(),
        validated_logical_bytes: g.total_logical_bytes(),
        validated_scalar_work: g.estimated_scalar_work(),
        admitted_resident_word_bytes: admitted,
        stats: TypedVulkanStats {
            dispatches: delta(after.dispatches, before.dispatches)?,
            tensor_upload_bytes: delta(after.tensor_upload_bytes, before.tensor_upload_bytes)?,
            parameter_upload_bytes: delta(
                after.parameter_upload_bytes,
                before.parameter_upload_bytes,
            )?,
            download_bytes: delta(after.download_bytes, before.download_bytes)?,
            validation_download_bytes: delta(
                after.validation_download_bytes,
                before.validation_download_bytes,
            )?,
            submissions: delta(after.submissions, before.submissions)?,
        },
        native_fence: Some(evidence),
        outputs,
    })
}
