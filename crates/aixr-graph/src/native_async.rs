//! Opt-in nonblocking native graph submission. Reuse the same strict graph
//! validator/lowering as the synchronous Vulkan path. This executor supports a
//! bounded set of commands with native per-event fences. Unsupported lowering
//! modes fail before uploading any declared value; no CPU fallback.
use super::{adapter_report, commands, Command, VulkanAdapterReport};
use crate::{
    execute::resolve_inputs,
    schema::{FloatType, Graph, Limits, Scalar, TensorData, TensorSet},
    validate::{validate, ValidatedGraph},
    GraphError as E, Result,
};
use aixr_vulkan::{
    AsyncEvent, AsyncEventStatus, AsyncExecution, AsyncLimits, AsyncStats, DeviceInfo,
    RowReduction, VulkanBackend,
};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeGraphStatus {
    Pending,
    Ready,
    CancelledDraining,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NativeGraphEvent {
    pub event: u64,
    pub role: &'static str,
    pub value: String,
    pub operation: &'static str,
    pub dependencies: Vec<u64>,
    pub native_submission: bool,
    pub elements: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct NativeGraphStatistics {
    pub native_submissions: u64,
    pub native_fences_completed: u64,
    pub native_fences_failed: u64,
    pub fence_polls: u64,
    pub fence_waits: u64,
    pub fence_not_ready: u64,
    pub native_dispatches_submitted: u64,
    pub peak_unobserved_submissions: usize,
    pub unobserved_submissions: usize,
    pub live_events: usize,
    pub released_events: u64,
    pub retained_readback_bytes: u64,
    pub peak_retained_readback_bytes: u64,
}
impl From<AsyncStats> for NativeGraphStatistics {
    fn from(s: AsyncStats) -> Self {
        Self {
            native_submissions: s.native_submissions,
            native_fences_completed: s.native_fences_completed,
            native_fences_failed: s.native_fences_failed,
            fence_polls: s.fence_polls,
            fence_waits: s.fence_waits,
            fence_not_ready: s.fence_not_ready,
            native_dispatches_submitted: s.native_dispatches_submitted,
            peak_unobserved_submissions: s.peak_unobserved_submissions,
            unobserved_submissions: s.unobserved_submissions,
            live_events: s.live_events,
            released_events: s.released_events,
            retained_readback_bytes: s.retained_readback_bytes,
            peak_retained_readback_bytes: s.peak_retained_readback_bytes,
        }
    }
}
#[derive(Debug, Serialize)]
pub struct NativeGraphReport {
    pub schema_version: u32,
    pub backend: &'static str,
    pub adapter: VulkanAdapterReport,
    pub native_session_id: u64,
    /// Complete issue never waits; windowed issue observes native fences
    /// to enforce its outstanding-command cap and release dead leases.
    pub issue_mode: &'static str,
    pub fallback_used: bool,
    pub validation: ValidatedGraph,
    pub output: TensorSet,
    pub events: Vec<NativeGraphEvent>,
    /// Snapshot after issue. Complete issue has zero waits; windowed issue
    /// may have observed fences to enforce its admission/retirement policy.
    pub submitted: NativeGraphStatistics,
    pub completed: NativeGraphStatistics,
    /// Host elapsed including the time the caller chose not to poll.
    pub host_elapsed_ns: u128,
}

/// Actual fence observation and immutable DAG dependency evidence. No invented
/// per-node GPU timing; native fences are counted separately.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NativeFenceEvidence {
    pub issue_mode: &'static str,
    pub submitted: NativeGraphStatistics,
    pub completed: NativeGraphStatistics,
    pub events: Vec<NativeGraphEvent>,
}

fn execution_error(value: &str, e: aixr_vulkan::Error) -> E {
    match e {
        aixr_vulkan::Error::Limit { .. } | aixr_vulkan::Error::Overflow => {
            E::Limit(format!("native async {value}: {e}"))
        }
        aixr_vulkan::Error::Unsupported(_) => E::Unsupported(format!("native async {value}: {e}")),
        _ => E::Execution {
            node: value.into(),
            detail: e.to_string(),
        },
    }
}
fn unsupported(value: &str, detail: &str) -> E {
    E::Unsupported(format!("native async {value}: {detail}"))
}
fn num(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| E::Limit("native async dimension exceeds u32".into()))
}
fn shader_count(dims: &[usize]) -> Result<()> {
    dims.iter().try_fold(1u32, |product, &n| {
        product
            .checked_mul(num(n)?)
            .ok_or_else(|| E::Limit("native async shader index count overflow".into()))
    })?;
    Ok(())
}
fn elementwise_groups(elements: usize) -> Result<[u32; 3]> {
    Ok([num(elements)?.div_ceil(64), 1, 1])
}
fn preflight_one(
    command: Command,
    input_count: usize,
    elements: usize,
    value: &str,
    device: &DeviceInfo,
) -> Result<()> {
    let groups = match command {
        Command::Binary(_) | Command::Unary(_) | Command::Clamp { .. } => {
            elementwise_groups(elements)?
        }
        Command::Bias { rows, cols, .. } => {
            shader_count(&[rows, cols])?;
            elementwise_groups(elements)?
        }
        Command::Matmul { rows, inner, cols } => {
            shader_count(&[rows, inner])?;
            shader_count(&[inner, cols])?;
            shader_count(&[rows, cols])?;
            [num(cols)?.div_ceil(8), num(rows)?.div_ceil(8), 1]
        }
        Command::BatchedMatmul {
            batches,
            rows,
            inner,
            cols,
        } => {
            shader_count(&[rows, inner])?;
            shader_count(&[inner, cols])?;
            shader_count(&[rows, cols])?;
            shader_count(&[batches, rows, inner])?;
            shader_count(&[batches, inner, cols])?;
            shader_count(&[batches, rows, cols])?;
            [
                num(cols)?.div_ceil(8),
                num(rows)?.div_ceil(8),
                num(batches)?,
            ]
        }
        Command::Reduce { rows, cols, op } => {
            shader_count(&[rows, cols])?;
            if rows != 0 && cols == 0 && matches!(op, RowReduction::Max | RowReduction::Min) {
                return Err(E::Validation(format!(
                    "native async {value}: empty extrema lane"
                )));
            }
            [num(rows)?, 1, 1]
        }
        Command::Softmax { rows, cols, .. } => {
            shader_count(&[rows, cols])?;
            [num(rows)?, 1, 1]
        }
        Command::Norm { rows, cols, .. } => {
            if input_count != 1 {
                return Err(unsupported(
                    value,
                    "affine norm requires separate async kernel support",
                ));
            }
            shader_count(&[rows, cols])?;
            if rows != 0 && cols == 0 {
                return Err(E::Validation(format!(
                    "native async {value}: empty normalization lane"
                )));
            }
            [num(rows)?, 1, 1]
        }
        _ => {
            return Err(unsupported(
                value,
                "lowered command not supported by native async executor",
            ))
        }
    };
    if elements != 0 {
        if device.max_storage_buffer_range < 16
            || device.max_per_stage_descriptor_storage_buffers < 4
            || device.max_descriptor_set_storage_buffers < 4
        {
            return Err(unsupported(
                value,
                "native four-buffer descriptor or parameter limit",
            ));
        }
        if groups
            .into_iter()
            .zip(device.max_compute_work_group_count)
            .any(|(actual, max)| actual == 0 || actual > max)
        {
            return Err(E::Limit(format!(
                "native async {value}: workgroup count exceeds selected device limits"
            )));
        }
    }
    Ok(())
}
fn preflight_limits(
    graph: &Graph,
    plan: &ValidatedGraph,
    cmds: &[Command],
    device: &DeviceInfo,
    limits: AsyncLimits,
    windowed: bool,
) -> Result<()> {
    // Complete mode submits the complete bounded DAG without intermediate host
    // waits; reject a larger graph instead of silently chunking/synchronizing.
    let event_count = graph
        .inputs
        .len()
        .checked_add(graph.nodes.len())
        .and_then(|n| n.checked_add(graph.outputs.len()))
        .ok_or_else(|| E::Limit("native async event count overflow".into()))?;
    if limits.max_events == 0
        || limits.max_pending_submissions == 0
        || limits.max_pending_submissions > limits.max_events
    {
        return Err(E::Validation("invalid native graph async limits".into()));
    }
    if event_count > limits.max_events {
        return Err(E::Limit(
            "native async event count exceeds complete DAG cap".into(),
        ));
    }
    let mut native = 0usize;
    for (key, value) in &plan.values {
        let bytes = u64::from(num(value.elements)?)
            .checked_mul(4)
            .ok_or_else(|| E::Limit("native async byte count overflow".into()))?;
        if bytes.max(4) > u64::from(device.max_storage_buffer_range) {
            return Err(E::Limit(format!(
                "native async {key}: storage range exceeds device limit"
            )));
        }
        native += usize::from(value.elements != 0);
    }
    for (&i, &cmd) in plan.node_order.iter().zip(cmds) {
        let node = &graph.nodes[i];
        preflight_one(
            cmd,
            node.inputs.len(),
            plan.values[&node.id].elements,
            &node.id,
            device,
        )?;
    }
    let mut readback = 0u64;
    for key in &graph.outputs {
        let n = plan.values[key].elements;
        native = native
            .checked_add(usize::from(n != 0))
            .ok_or_else(|| E::Limit("native async submission count overflow".into()))?;
        readback = readback
            .checked_add(u64::from(num(n)?) * 4)
            .ok_or_else(|| E::Limit("native async readback byte count overflow".into()))?;
    }
    if !windowed && native > limits.max_pending_submissions {
        return Err(E::Limit(
            "native async pending submission cap smaller than complete DAG".into(),
        ));
    }
    if readback > limits.max_retained_readback_bytes {
        return Err(E::Limit(
            "native async readback payload exceeds budget".into(),
        ));
    }
    Ok(())
}

fn trace(
    q: &AsyncExecution,
    event: AsyncEvent,
    role: &'static str,
    value: &str,
    op: &'static str,
) -> Result<NativeGraphEvent> {
    let info = q.event_info(event).map_err(|e| execution_error(value, e))?;
    Ok(NativeGraphEvent {
        event: event.sequence(),
        role,
        value: value.into(),
        operation: op,
        dependencies: info.dependencies.iter().map(|e| e.sequence()).collect(),
        native_submission: info.native_submission,
        elements: info.elements,
    })
}
fn submit_one(
    q: &mut AsyncExecution,
    command: Command,
    args: &[AsyncEvent],
) -> aixr_vulkan::Result<AsyncEvent> {
    match command {
        Command::Binary(op) => q.binary(op, args[0], args[1]),
        Command::Unary(op) => q.unary(op, args[0]),
        Command::Clamp { lo, hi } => q.clamp(args[0], lo, hi),
        Command::Matmul { rows, inner, cols } => q.matmul(args[0], args[1], rows, inner, cols),
        Command::BatchedMatmul {
            batches,
            rows,
            inner,
            cols,
        } => q.batched_matmul(args[0], args[1], batches, rows, inner, cols),
        Command::Bias {
            matrix,
            bias,
            rows,
            cols,
        } => q.bias(args[matrix], args[bias], rows, cols, false),
        Command::Reduce { rows, cols, op } => q.reduce_rows(args[0], rows, cols, op),
        Command::Softmax {
            rows,
            cols,
            logarithmic,
        } => q.softmax_rows(args[0], rows, cols, logarithmic),
        Command::Norm {
            rows,
            cols,
            epsilon,
            rms,
        } => q.norm_rows(args[0], rows, cols, epsilon, rms),
        _ => Err(aixr_vulkan::Error::Unsupported(
            "native async command not preflighted".into(),
        )),
    }
}

/// A completely issued native graph. No host worker exists; the caller may
/// poll or wait the actual fences. After issue, completed non-readback events
/// retire promptly; pending descendants retain their own allocation leases.
pub struct NativeGraphJob {
    queue: AsyncExecution,
    adapter: VulkanAdapterReport,
    plan: ValidatedGraph,
    all: Vec<Option<AsyncEvent>>,
    outputs: BTreeMap<String, AsyncEvent>,
    trace: Vec<NativeGraphEvent>,
    submitted: NativeGraphStatistics,
    issue_mode: &'static str,
    start: Instant,
    cancelled: bool,
    failure: Option<String>,
}

/// Validate all shapes, inputs, unsupported operations, per-device dispatch
/// limits and complete-DAG event/readback caps before the first native upload.
/// Native allocation or submission failure later drains already issued work
/// on drop and returns the actual error without any output publication.
pub fn preflight_native_graph(
    graph: &Graph,
    limits: &Limits,
    device: &DeviceInfo,
    async_limits: AsyncLimits,
) -> Result<()> {
    let plan = validate(graph, limits)?;
    let cmds = commands(graph, &plan, limits)?;
    preflight_limits(graph, &plan, &cmds, device, async_limits, false)
}

pub fn submit_native_graph(
    backend: &VulkanBackend,
    graph: &Graph,
    external: &TensorSet,
    limits: &Limits,
    async_limits: AsyncLimits,
) -> Result<NativeGraphJob> {
    submit_mode(backend, graph, external, limits, async_limits, false)
}

/// Explicit bounded-window submission. Unlike complete-DAG issue, this
/// observes the oldest actual native fence whenever the outstanding command
/// cap is reached. Every node is preflighted before upload; no fallback.
/// Dead producer event references retire once their own native fence is
/// observed and all consumers have issued. Consumers independently own
/// predecessor backing. The wrapper may block while issuing large DAGs.
pub fn submit_native_graph_windowed(
    backend: &VulkanBackend,
    graph: &Graph,
    external: &TensorSet,
    limits: &Limits,
    async_limits: AsyncLimits,
) -> Result<NativeGraphJob> {
    submit_mode(backend, graph, external, limits, async_limits, true)
}
fn submit_mode(
    backend: &VulkanBackend,
    graph: &Graph,
    external: &TensorSet,
    limits: &Limits,
    async_limits: AsyncLimits,
    windowed: bool,
) -> Result<NativeGraphJob> {
    let plan = validate(graph, limits)?;
    let cmds = commands(graph, &plan, limits)?;
    preflight_limits(graph, &plan, &cmds, backend.info(), async_limits, windowed)?;
    let resolved = resolve_inputs(graph, external, limits)?;
    let start = Instant::now();
    let mut q = backend
        .async_execution(async_limits)
        .map_err(|e| execution_error("init", e))?;
    let mut values = BTreeMap::new();
    let mut all = Vec::new();
    let mut traces = Vec::new();
    let mut use_counts = BTreeMap::<&str, usize>::new();
    for node in &graph.nodes {
        for id in &node.inputs {
            *use_counts.entry(id).or_default() += 1;
        }
    }
    for id in &graph.outputs {
        *use_counts.entry(id).or_default() += 1;
    }
    let mut remaining = BTreeMap::new();
    let cap = async_limits.max_pending_submissions;
    for input in &graph.inputs {
        if windowed {
            window_room(&mut q, &mut all, &remaining, cap)?;
        }
        let data = resolved[&input.id]
            .data
            .iter()
            .map(|n| n.value() as f32)
            .collect::<Vec<_>>();
        let event = q.upload(&data).map_err(|e| execution_error(&input.id, e))?;
        traces.push(trace(&q, event, "input", &input.id, "upload")?);
        values.insert(input.id.clone(), event);
        all.push(Some(event));
        remaining.insert(
            event.sequence(),
            use_counts.get(input.id.as_str()).copied().unwrap_or(0),
        );
    }
    for (&i, command) in plan.node_order.iter().zip(cmds) {
        if windowed {
            window_room(&mut q, &mut all, &remaining, cap)?;
        }
        let node = &graph.nodes[i];
        let args = node.inputs.iter().map(|id| values[id]).collect::<Vec<_>>();
        let event = submit_one(&mut q, command, &args).map_err(|e| execution_error(&node.id, e))?;
        traces.push(trace(&q, event, "node", &node.id, node.op.name())?);
        values.insert(node.id.clone(), event);
        all.push(Some(event));
        remaining.insert(
            event.sequence(),
            use_counts.get(node.id.as_str()).copied().unwrap_or(0),
        );
        for argument in args {
            consume(&mut remaining, argument)?;
        }
    }
    let mut outputs = BTreeMap::new();
    for id in &graph.outputs {
        if windowed {
            window_room(&mut q, &mut all, &remaining, cap)?;
        }
        let event = q.download(values[id]).map_err(|e| execution_error(id, e))?;
        consume(&mut remaining, values[id])?;
        traces.push(trace(&q, event, "output", id, "download")?);
        outputs.insert(id.clone(), event);
        all.push(Some(event));
    }
    if windowed {
        retire_dead(&mut q, &mut all, &remaining)?;
    }
    let submitted = q.stats().into();
    Ok(NativeGraphJob {
        queue: q,
        adapter: adapter_report(backend.info()),
        plan,
        all,
        outputs,
        trace: traces,
        submitted,
        issue_mode: if windowed {
            "windowed"
        } else {
            "complete_without_waits"
        },
        start,
        cancelled: false,
        failure: None,
    })
}
fn consume(remaining: &mut BTreeMap<u64, usize>, event: AsyncEvent) -> Result<()> {
    let count = remaining
        .get_mut(&event.sequence())
        .ok_or_else(|| E::Validation("missing native value use count".into()))?;
    *count = count
        .checked_sub(1)
        .ok_or_else(|| E::Validation("native value use count underflow".into()))?;
    Ok(())
}

fn retire_dead(
    q: &mut AsyncExecution,
    all: &mut [Option<AsyncEvent>],
    remaining: &BTreeMap<u64, usize>,
) -> Result<()> {
    for slot in all {
        let Some(event) = *slot else { continue };
        if remaining.get(&event.sequence()) == Some(&0)
            && q.event_info(event)
                .map_err(|e| execution_error("liveness", e))?
                .status
                .is_terminal()
        {
            q.release(event)
                .map_err(|e| execution_error("liveness", e))?;
            *slot = None;
        }
    }
    Ok(())
}

/// Observe an actual previously submitted fence, never borrow a raw native
/// buffer beyond its checked owner. Before the next issue, retire dead
/// references. A completion error aborts issue; AsyncExecution Drop drains
/// every already submitted command before resources can be returned.
fn window_room(
    q: &mut AsyncExecution,
    all: &mut [Option<AsyncEvent>],
    remaining: &BTreeMap<u64, usize>,
    cap: usize,
) -> Result<()> {
    retire_dead(q, all, remaining)?;
    while q.stats().unobserved_submissions >= cap {
        let mut oldest = None;
        for event in all.iter().flatten().copied() {
            let info = q
                .event_info(event)
                .map_err(|e| execution_error("window", e))?;
            if !info.status.is_terminal() {
                oldest = Some(event);
                break;
            }
        }
        let event = oldest.ok_or_else(|| {
            E::Validation("native pending count disagrees with event table".into())
        })?;
        let status = q
            .wait(event, Duration::from_millis(2))
            .map_err(|e| execution_error("window", e))?;
        if status == AsyncEventStatus::Failed {
            return Err(E::Execution {
                node: "native async window".into(),
                detail: q
                    .failure(event)
                    .map_err(|e| execution_error("window", e))?
                    .map_or_else(|| "unknown native failure".into(), |e| e.to_string()),
            });
        }
        retire_dead(q, all, remaining)?;
    }
    Ok(())
}
impl NativeGraphJob {
    pub fn submitted(&self) -> NativeGraphStatistics {
        self.submitted
    }
    pub fn statistics(&self) -> NativeGraphStatistics {
        self.queue.stats().into()
    }
    pub fn evidence(&self) -> NativeFenceEvidence {
        NativeFenceEvidence {
            issue_mode: self.issue_mode,
            submitted: self.submitted(),
            completed: self.statistics(),
            events: self.trace.clone(),
        }
    }
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }
    pub fn status(&self) -> NativeGraphStatus {
        let pending = self.queue.stats().unobserved_submissions != 0;
        if pending {
            if self.cancelled || self.failure.is_some() {
                NativeGraphStatus::CancelledDraining
            } else {
                NativeGraphStatus::Pending
            }
        } else if self.failure.is_some() {
            NativeGraphStatus::Failed
        } else if self.cancelled {
            NativeGraphStatus::Cancelled
        } else {
            NativeGraphStatus::Ready
        }
    }
    /// Cancel all graph results (including already-ready results). Existing
    /// native submissions remain owned until their actual fences complete.
    pub fn cancel(&mut self) -> Result<NativeGraphStatus> {
        self.cancelled = true;
        self.discard_results()?;
        Ok(self.status())
    }
    fn discard_results(&mut self) -> Result<()> {
        for e in self.all.iter().flatten().copied() {
            self.queue
                .cancel(e)
                .map_err(|err| execution_error("cancel", err))?;
        }
        Ok(())
    }
    pub fn poll(&mut self) -> Result<NativeGraphStatus> {
        self.wait(Duration::ZERO)
    }
    /// Native fence wait timeout is a single budget, not multiplied by event
    /// count. Host result conversion may add overhead. Each pending native
    /// fence is observed independently.
    pub fn wait(&mut self, timeout: Duration) -> Result<NativeGraphStatus> {
        let start = Instant::now();
        for index in 0..self.all.len() {
            let Some(e) = self.all[index] else { continue };
            let remaining = timeout.saturating_sub(start.elapsed());
            let state = self
                .queue
                .wait(e, remaining)
                .map_err(|err| execution_error("wait", err))?;
            if state == AsyncEventStatus::Failed && self.failure.is_none() {
                self.failure = Some(
                    self.queue
                        .failure(e)
                        .map_err(|err| execution_error("failure", err))?
                        .map_or_else(|| "unknown fence failure".into(), |err| err.to_string()),
                );
                self.discard_results()?;
            }
            // All consumers have already been issued. Their pending resource
            // bundles pin producer backing until each native fence completes.
            // Retire completed value records instead of retaining an extra
            // graph-wide reference. Keep successful requested readbacks.
            let keep_result = !self.cancelled
                && self.failure.is_none()
                && self.outputs.values().any(|&out| out == e);
            if state.is_terminal() && !keep_result {
                self.queue
                    .release(e)
                    .map_err(|err| execution_error("retire", err))?;
                self.all[index] = None;
            }
        }
        Ok(self.status())
    }
    /// No partial outputs are published if any issued event failed or if
    /// cancellation occurred. Readback values use the existing graph schema.
    pub fn report(&self) -> Result<NativeGraphReport> {
        match self.status() {
            NativeGraphStatus::Ready => {}
            NativeGraphStatus::Failed => {
                return Err(E::Execution {
                    node: "native async graph".into(),
                    detail: self.failure.clone().unwrap_or_default(),
                })
            }
            status => {
                return Err(E::Validation(format!(
                    "native async graph is {status:?}, not Ready"
                )))
            }
        }
        let mut output = TensorSet::new();
        for (id, event) in &self.outputs {
            let values = self
                .queue
                .readback_result(*event)
                .map_err(|e| execution_error(id, e))?;
            let meta = &self.plan.values[id];
            if values.len() != meta.elements {
                return Err(E::Verification(format!(
                    "native async {id}: readback size mismatch"
                )));
            }
            output.insert(
                id.clone(),
                TensorData {
                    shape: meta.shape.clone(),
                    dtype: FloatType::F32,
                    data: values
                        .iter()
                        .map(|&n| Scalar::from_value(f64::from(n)))
                        .collect(),
                },
            );
        }
        // Trace data is small and bounded by the admitted event count.
        let events = self
            .trace
            .iter()
            .map(|e| NativeGraphEvent {
                event: e.event,
                role: e.role,
                value: e.value.clone(),
                operation: e.operation,
                dependencies: e.dependencies.clone(),
                native_submission: e.native_submission,
                elements: e.elements,
            })
            .collect();
        Ok(NativeGraphReport {
            schema_version: 1,
            backend: "native Vulkan fence DAG",
            adapter: VulkanAdapterReport {
                name: self.adapter.name.clone(),
                kind: self.adapter.kind.clone(),
                vendor_id: self.adapter.vendor_id,
                device_id: self.adapter.device_id,
                uuid: self.adapter.uuid.clone(),
                api_version: self.adapter.api_version,
                driver_version: self.adapter.driver_version,
                physical_gpu: self.adapter.physical_gpu,
            },
            native_session_id: self.queue.session_id(),
            issue_mode: self.issue_mode,
            fallback_used: false,
            validation: self.plan.clone(),
            output,
            events,
            submitted: self.submitted,
            completed: self.statistics(),
            host_elapsed_ns: self.start.elapsed().as_nanos(),
        })
    }
}
