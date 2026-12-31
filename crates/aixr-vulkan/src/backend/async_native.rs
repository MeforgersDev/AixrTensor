//! Opt-in, bounded, single-native-queue F32 event executor. An event is issued
//! only after vkQueueSubmit succeeded; there is no host worker. Dependencies
//! refer only to already issued events of this executor. Terminal buffer
//! barriers from each producer establish memory availability/visibility for
//! later compute and transfer reads in native queue order. Exposed handles
//! cannot access uncompleted device storage or readback.
use super::*;
use crate::{context::NativeSubmission, pipeline::Descriptors, staging_pool::StagingLease};
use std::collections::BTreeMap;

static NEXT_EXECUTION: AtomicU64 = AtomicU64::new(1);

fn execution_id() -> Result<u64> {
    NEXT_EXECUTION
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| Error::Overflow)
}

/// Process-local opaque event identity. It is not a Vulkan handle and does not
/// retain a buffer on its own. Release or executor destruction invalidates it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AsyncEvent {
    execution: u64,
    sequence: u64,
}
impl AsyncEvent {
    pub fn sequence(self) -> u64 {
        self.sequence
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncEventKind {
    Tensor,
    Readback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncEventStatus {
    /// Submitted, not yet observed complete. The fence might already be signalled.
    Pending,
    /// Cancellation discards results, not issued native commands.
    CancelledDraining,
    Ready,
    Cancelled,
    Failed,
}

impl AsyncEventStatus {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Ready | Self::Cancelled | Self::Failed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncEventInfo {
    pub kind: AsyncEventKind,
    pub status: AsyncEventStatus,
    /// Exact previously issued dependencies, deduplicated. Empty upload
    /// and explicit import events have no native submission.
    pub dependencies: Vec<AsyncEvent>,
    pub native_submission: bool,
    pub elements: usize,
}

/// Explicit limits protect event/descriptor/command-pool allocations. The
/// backend's separate MemoryBudget remains in effect for native memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncLimits {
    pub max_events: usize,
    pub max_pending_submissions: usize,
    /// Logical payload held or reserved by pending and ready readbacks.
    /// This is not process RSS; native staging has its separate MemoryBudget.
    pub max_retained_readback_bytes: u64,
}
impl Default for AsyncLimits {
    fn default() -> Self {
        Self {
            max_events: 256,
            max_pending_submissions: 32,
            max_retained_readback_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Actual native submissions and observed fence completion, not estimated
/// accelerator concurrency. Lookup/cancel/admission do not wait for fences.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AsyncStats {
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

/// The native fence must be dropped before its resource lease bundle, even
/// on unwinding. Each operation also retains copies of every referenced GPU
/// allocation. No external handle can recycle a pending buffer.
struct Pending {
    native: NativeSubmission,
    work: Work,
    cancelled: bool,
}

enum Work {
    Upload {
        output: GpuBuffer,
        staging: StagingLease,
    },
    Dispatch {
        output: GpuBuffer,
        _inputs: Vec<GpuBuffer>,
        _params: DeviceLease,
        _pipeline: Arc<Pipeline>,
        _descriptors: Descriptors,
        staging: StagingLease,
        parameter_bytes: u64,
    },
    Readback {
        _input: GpuBuffer,
        staging: StagingLease,
        elements: usize,
    },
    Copy {
        _input: GpuBuffer,
        output: GpuBuffer,
        bytes: u64,
    },
}
impl Work {
    fn tensor(&self) -> Option<&GpuBuffer> {
        match self {
            Self::Upload { output, .. }
            | Self::Dispatch { output, .. }
            | Self::Copy { output, .. } => Some(output),
            Self::Readback { .. } => None,
        }
    }

    /// Only called after a successful native fence observation. CPU transfer
    /// statistics count actual completed DMA even if a result was cancelled.
    fn finish(self, stats: &Stats, cancelled: bool) -> Result<Ready> {
        let result = match self {
            Self::Upload { output, staging } => {
                staging.finish();
                add_counter(&stats.tensor_upload_bytes, output.logical_bytes());
                Ready::Tensor(output)
            }
            Self::Dispatch {
                output,
                staging,
                parameter_bytes,
                ..
            } => {
                staging.finish();
                add_counter(&stats.parameter_upload_bytes, parameter_bytes);
                add_counter(&stats.dispatches, 1);
                Ready::Tensor(output)
            }
            Self::Readback {
                mut staging,
                elements,
                ..
            } => {
                add_counter(
                    &stats.download_bytes,
                    u64::try_from(elements).map_err(|_| Error::Overflow)? * 4,
                );
                if cancelled {
                    staging.finish();
                    return Err(Error::AsyncCancelled);
                }
                let values = staging.read_f32(elements)?;
                staging.finish();
                Ready::Readback(values)
            }
            Self::Copy { output, bytes, .. } => {
                add_counter(&stats.device_copy_bytes, bytes);
                Ready::Tensor(output)
            }
        };
        if cancelled {
            Err(Error::AsyncCancelled)
        } else {
            Ok(result)
        }
    }
}

enum Ready {
    Tensor(GpuBuffer),
    Readback(Vec<f32>),
}
enum State {
    Pending(Box<Pending>),
    Ready(Ready),
    Cancelled,
    Failed(Error),
}
impl State {
    fn status(&self) -> AsyncEventStatus {
        match self {
            Self::Pending(p) if p.cancelled => AsyncEventStatus::CancelledDraining,
            Self::Pending(_) => AsyncEventStatus::Pending,
            Self::Ready(_) => AsyncEventStatus::Ready,
            Self::Cancelled => AsyncEventStatus::Cancelled,
            Self::Failed(_) => AsyncEventStatus::Failed,
        }
    }
}
struct Record {
    kind: AsyncEventKind,
    elements: usize,
    dependencies: Vec<AsyncEvent>,
    native_submission: bool,
    state: State,
}

/// Actual native queue submissions with an explicit event DAG. This executor
/// does not create a worker thread or promise independent physical queues.
/// Issue operations through &mut self to serialize event identity/admission;
/// host callers may put separate executors on the same backend but cannot
/// cross-wire their pending events. Drop drains issued work, intentionally
/// blocking for safety. All tensor inputs/outputs remain immutable.
pub struct AsyncExecution {
    backend: VulkanBackend,
    identity: u64,
    next_sequence: u64,
    limits: AsyncLimits,
    events: BTreeMap<u64, Record>,
    stats: AsyncStats,
}

impl VulkanBackend {
    pub fn async_execution(&self, limits: AsyncLimits) -> Result<AsyncExecution> {
        self.check_health()?;
        if limits.max_events == 0
            || limits.max_pending_submissions == 0
            || limits.max_pending_submissions > limits.max_events
        {
            return Err(Error::InvalidShape("invalid async event limits".into()));
        }
        Ok(AsyncExecution {
            backend: self.clone(),
            identity: execution_id()?,
            next_sequence: 1,
            limits,
            events: BTreeMap::new(),
            stats: AsyncStats::default(),
        })
    }
}

impl AsyncExecution {
    pub fn stats(&self) -> AsyncStats {
        self.stats
    }
    pub fn session_id(&self) -> u64 {
        self.backend.session_id()
    }

    fn admit(&self, native: bool) -> Result<()> {
        self.backend.check_health()?;
        self.next_sequence.checked_add(1).ok_or(Error::Overflow)?;
        let checked = |n: usize, limit: usize, name: &'static str| -> Result<()> {
            if n >= limit {
                Err(Error::Limit {
                    name,
                    requested: u64::try_from(n.saturating_add(1)).unwrap_or(u64::MAX),
                    maximum: u64::try_from(limit).unwrap_or(u64::MAX),
                })
            } else {
                Ok(())
            }
        };
        checked(
            self.events.len(),
            self.limits.max_events,
            "async live events",
        )?;
        if native {
            checked(
                self.stats.unobserved_submissions,
                self.limits.max_pending_submissions,
                "async pending submissions",
            )?;
        }
        Ok(())
    }

    fn key(&self, event: AsyncEvent) -> Result<u64> {
        if event.execution != self.identity {
            Err(Error::ForeignEvent)
        } else if !self.events.contains_key(&event.sequence) {
            Err(Error::UnknownEvent)
        } else {
            Ok(event.sequence)
        }
    }
    fn record(&self, event: AsyncEvent) -> Result<&Record> {
        let key = self.key(event)?;
        Ok(&self.events[&key])
    }

    pub fn event_info(&self, event: AsyncEvent) -> Result<AsyncEventInfo> {
        let record = self.record(event)?;
        Ok(AsyncEventInfo {
            kind: record.kind,
            status: record.state.status(),
            dependencies: record.dependencies.clone(),
            native_submission: record.native_submission,
            elements: record.elements,
        })
    }

    fn tensor(&self, event: AsyncEvent) -> Result<GpuBuffer> {
        let record = self.record(event)?;
        if record.kind != AsyncEventKind::Tensor {
            return Err(Error::AsyncEventKindMismatch);
        }
        match &record.state {
            State::Pending(p) if p.cancelled => Err(Error::AsyncCancelled),
            State::Pending(p) => p
                .work
                .tensor()
                .cloned()
                .ok_or(Error::AsyncEventKindMismatch),
            State::Ready(Ready::Tensor(buffer)) => Ok(buffer.clone()),
            State::Ready(Ready::Readback(_)) => Err(Error::AsyncEventKindMismatch),
            State::Cancelled => Err(Error::AsyncCancelled),
            State::Failed(e) => Err(e.clone()),
        }
    }

    fn insert(
        &mut self,
        kind: AsyncEventKind,
        elements: usize,
        dependencies: &[AsyncEvent],
        state: State,
    ) -> AsyncEvent {
        // Every public insertion path must call admit before allocating or
        // submitting. next_sequence exhaustion is checked before submission.
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        let native_submission = matches!(&state, State::Pending(_));
        let mut deps = Vec::with_capacity(dependencies.len());
        for dep in dependencies {
            if !deps.contains(dep) {
                deps.push(*dep);
            }
        }
        let previous = self.events.insert(
            sequence,
            Record {
                kind,
                elements,
                dependencies: deps,
                native_submission,
                state,
            },
        );
        debug_assert!(previous.is_none());
        if native_submission {
            self.stats.native_submissions = self.stats.native_submissions.saturating_add(1);
            self.stats.unobserved_submissions += 1;
            self.stats.peak_unobserved_submissions = self
                .stats
                .peak_unobserved_submissions
                .max(self.stats.unobserved_submissions);
        }
        self.stats.live_events = self.events.len();
        AsyncEvent {
            execution: self.identity,
            sequence,
        }
    }

    /// Use a completed synchronous resident buffer in this event graph without
    /// a transfer. A foreign context is explicitly rejected.
    pub fn import_ready(&mut self, buffer: &GpuBuffer) -> Result<AsyncEvent> {
        self.backend.check(buffer)?;
        self.admit(false)?;
        Ok(self.insert(
            AsyncEventKind::Tensor,
            buffer.len(),
            &[],
            State::Ready(Ready::Tensor(buffer.clone())),
        ))
    }

    /// Copies the caller slice into staging before issuing one native upload.
    /// The caller slice is never retained. Empty tensors require no submission.
    pub fn upload(&mut self, values: &[f32]) -> Result<AsyncEvent> {
        self.admit(!values.is_empty())?;
        let output = self.backend.empty_or_output(values.len())?;
        let state = if values.is_empty() {
            State::Ready(Ready::Tensor(output))
        } else {
            let bytes = output.logical_bytes();
            let mut staging = self
                .backend
                .acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_f32(values)?;
            let ctx = &self.backend.ctx;
            let native = ctx.submit_native(|command| unsafe {
                record_upload(ctx, command, &staging, &output.allocation, bytes)
            })?;
            State::Pending(Box::new(Pending {
                native,
                work: Work::Upload { output, staging },
                cancelled: false,
            }))
        };
        Ok(self.insert(AsyncEventKind::Tensor, values.len(), &[], state))
    }

    pub fn binary(
        &mut self,
        op: BinaryOp,
        left: AsyncEvent,
        right: AsyncEvent,
    ) -> Result<AsyncEvent> {
        let a = self.tensor(left)?;
        let b = self.tensor(right)?;
        if a.len() != b.len() {
            return Err(Error::InvalidShape("async binary length mismatch".into()));
        }
        let count = u32::try_from(a.len()).map_err(|_| Error::Overflow)?;
        let n = a.len();
        self.dispatch(
            Kernel::Binary,
            [a, b],
            n,
            [count, op as u32, 0, 0],
            [groups_for(count, 64), 1, 1],
            &[left, right],
        )
    }

    pub fn unary(&mut self, op: UnaryOp, input: AsyncEvent) -> Result<AsyncEvent> {
        let a = self.tensor(input)?;
        let count = u32::try_from(a.len()).map_err(|_| Error::Overflow)?;
        let n = a.len();
        self.dispatch(
            Kernel::Unary,
            [a.clone(), a],
            n,
            [count, op as u32, 0, 0],
            [groups_for(count, 64), 1, 1],
            &[input],
        )
    }

    pub fn matmul(
        &mut self,
        left: AsyncEvent,
        right: AsyncEvent,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<AsyncEvent> {
        let a = self.tensor(left)?;
        let b = self.tensor(right)?;
        let shape = MatmulShape::new(a.len(), b.len(), rows, inner, cols)?;
        self.dispatch(
            Kernel::Matmul,
            [a, b],
            shape.output_count,
            [shape.rows, shape.inner, shape.cols, 0],
            [groups_for(shape.cols, 8), groups_for(shape.rows, 8), 1],
            &[left, right],
        )
    }

    pub fn clamp(&mut self, input: AsyncEvent, lo: f64, hi: f64) -> Result<AsyncEvent> {
        let (lo, hi) = clamp_bounds(lo, hi)?;
        let a = self.tensor(input)?;
        let count = u32::try_from(a.len()).map_err(|_| Error::Overflow)?;
        let n = a.len();
        self.dispatch(
            Kernel::Unary,
            [a.clone(), a],
            n,
            [count, 9, lo, hi],
            [groups_for(count, 64), 1, 1],
            &[input],
        )
    }

    pub fn batched_matmul(
        &mut self,
        left: AsyncEvent,
        right: AsyncEvent,
        batches: usize,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<AsyncEvent> {
        let a = self.tensor(left)?;
        let b = self.tensor(right)?;
        let shape = BatchedMatmulShape::new(a.len(), b.len(), batches, rows, inner, cols)?;
        self.dispatch(
            Kernel::BatchedMatmul,
            [a, b],
            shape.output_count,
            [shape.rows, shape.inner, shape.cols, shape.batches],
            [
                groups_for(shape.cols, 8),
                groups_for(shape.rows, 8),
                shape.batches,
            ],
            &[left, right],
        )
    }

    pub fn bias(
        &mut self,
        input: AsyncEvent,
        bias: AsyncEvent,
        rows: usize,
        cols: usize,
        relu: bool,
    ) -> Result<AsyncEvent> {
        let a = self.tensor(input)?;
        let b = self.tensor(bias)?;
        let rows_u = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let cols_u = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let count = checked_count(rows_u, cols_u)?;
        if a.len() != count || b.len() != cols {
            return Err(Error::InvalidShape("async row-bias shape mismatch".into()));
        }
        self.dispatch(
            Kernel::BiasRelu,
            [a, b],
            count,
            [count as u32, cols_u, u32::from(relu), 0],
            [groups_for(count as u32, 64), 1, 1],
            &[input, bias],
        )
    }

    pub fn reduce_rows(
        &mut self,
        input: AsyncEvent,
        rows: usize,
        cols: usize,
        op: RowReduction,
    ) -> Result<AsyncEvent> {
        let a = self.tensor(input)?;
        let shape = RowShape::new(a.len(), rows, cols)?;
        if shape.rows != 0 && shape.cols == 0 && matches!(op, RowReduction::Max | RowReduction::Min)
        {
            return Err(Error::InvalidShape(
                "max/min of an empty row is undefined".into(),
            ));
        }
        self.dispatch(
            Kernel::ReduceRows,
            [a.clone(), a],
            rows,
            [shape.rows, shape.cols, op as u32, 0],
            [shape.rows, 1, 1],
            &[input],
        )
    }

    pub fn softmax_rows(
        &mut self,
        input: AsyncEvent,
        rows: usize,
        cols: usize,
        logarithmic: bool,
    ) -> Result<AsyncEvent> {
        let a = self.tensor(input)?;
        let shape = RowShape::new(a.len(), rows, cols)?;
        self.dispatch(
            Kernel::SoftmaxRows,
            [a.clone(), a],
            shape.count,
            [shape.rows, shape.cols, u32::from(logarithmic), 0],
            [shape.rows, 1, 1],
            &[input],
        )
    }

    pub fn norm_rows(
        &mut self,
        input: AsyncEvent,
        rows: usize,
        cols: usize,
        epsilon: f32,
        rms: bool,
    ) -> Result<AsyncEvent> {
        let a = self.tensor(input)?;
        if epsilon <= 0.0 || !epsilon.is_normal() {
            return Err(Error::InvalidShape(
                "norm epsilon must be positive normal F32".into(),
            ));
        }
        let shape = RowShape::new(a.len(), rows, cols)?;
        if shape.rows != 0 && shape.cols == 0 {
            return Err(Error::InvalidShape("cannot normalize an empty row".into()));
        }
        self.dispatch(
            Kernel::NormRows,
            [a.clone(), a],
            shape.count,
            [shape.rows, shape.cols, u32::from(rms), epsilon.to_bits()],
            [shape.rows, 1, 1],
            &[input],
        )
    }

    fn dispatch(
        &mut self,
        kernel: Kernel,
        inputs: [GpuBuffer; 2],
        elements: usize,
        params: [u32; 4],
        groups: [u32; 3],
        deps: &[AsyncEvent],
    ) -> Result<AsyncEvent> {
        self.admit(elements != 0)?;
        let ctx = &self.backend.ctx;
        if elements != 0 {
            check_dispatch(groups, self.backend.info().max_compute_work_group_count)?;
            kernel.check_descriptor_limits(ctx)?;
        }
        let output = self.backend.empty_or_output(elements)?;
        let state = if elements == 0 {
            State::Ready(Ready::Tensor(output))
        } else {
            let parameter_bytes = memory::f32_buffer_bytes(
                params.len(),
                self.backend.info().max_storage_buffer_range,
            )?;
            let params_allocation = self
                .backend
                .acquire_device(parameter_bytes, DeviceKind::Parameter)?;
            let mut staging = self
                .backend
                .acquire_staging(parameter_bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(&params)?;
            let pipeline = self.backend.pipeline(kernel)?;
            let descriptors = pipeline.descriptors(&[
                &inputs[0].allocation,
                &inputs[1].allocation,
                &output.allocation,
                &params_allocation,
            ])?;
            let native = ctx.submit_native(|command| unsafe {
                // Parameters are copied and made shader-readable in the same
                // command buffer, not uploaded through a hidden sync submit.
                record_upload(ctx, command, &staging, &params_allocation, parameter_bytes);
                ctx.device.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.pipeline,
                );
                ctx.device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[descriptors.set],
                    &[],
                );
                ctx.device
                    .cmd_dispatch(command, groups[0], groups[1], groups[2]);
                barrier(
                    ctx,
                    command,
                    output.allocation.buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                );
            })?;
            self.stats.native_dispatches_submitted =
                self.stats.native_dispatches_submitted.saturating_add(1);
            State::Pending(Box::new(Pending {
                native,
                work: Work::Dispatch {
                    output,
                    _inputs: Vec::from(inputs),
                    _params: params_allocation,
                    _pipeline: pipeline,
                    _descriptors: descriptors,
                    staging,
                    parameter_bytes,
                },
                cancelled: false,
            }))
        };
        Ok(self.insert(AsyncEventKind::Tensor, elements, deps, state))
    }

    /// Exact-bit same-device contiguous region copy, ordered after its native
    /// producer. Copies do not dispatch compute or transfer via the CPU.
    pub fn copy(
        &mut self,
        input: AsyncEvent,
        range: std::ops::Range<usize>,
        budget: crate::TransferBudget,
    ) -> Result<AsyncEvent> {
        let source = self.tensor(input)?;
        let region = crate::transfer::TransferRegion::new(source.len(), range, budget)?;
        self.admit(region.bytes != 0)?;
        let output = self.backend.empty_or_output(region.elements)?;
        let state = if region.bytes == 0 {
            State::Ready(Ready::Tensor(output))
        } else {
            let ctx = &self.backend.ctx;
            let native = ctx.submit_native(|command| unsafe {
                ctx.device.cmd_copy_buffer(
                    command,
                    source.allocation.buffer,
                    output.allocation.buffer,
                    &[vk::BufferCopy::default()
                        .src_offset(region.offset)
                        .size(region.bytes)],
                );
                barrier(
                    ctx,
                    command,
                    output.allocation.buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                );
            })?;
            State::Pending(Box::new(Pending {
                native,
                work: Work::Copy {
                    _input: source,
                    output,
                    bytes: region.bytes,
                },
                cancelled: false,
            }))
        };
        Ok(self.insert(AsyncEventKind::Tensor, region.elements, &[input], state))
    }

    pub fn download(&mut self, input: AsyncEvent) -> Result<AsyncEvent> {
        let tensor = self.tensor(input)?;
        self.download_tensor(
            input,
            tensor,
            0..self.record(input)?.elements,
            crate::TransferBudget::UNLIMITED,
        )
    }
    pub fn download_range(
        &mut self,
        input: AsyncEvent,
        range: std::ops::Range<usize>,
        budget: crate::TransferBudget,
    ) -> Result<AsyncEvent> {
        let tensor = self.tensor(input)?;
        self.download_tensor(input, tensor, range, budget)
    }
    fn download_tensor(
        &mut self,
        input: AsyncEvent,
        tensor: GpuBuffer,
        range: std::ops::Range<usize>,
        budget: crate::TransferBudget,
    ) -> Result<AsyncEvent> {
        let region = crate::transfer::TransferRegion::new(tensor.len(), range, budget)?;
        self.admit(region.bytes != 0)?;
        let total_readback = self
            .stats
            .retained_readback_bytes
            .checked_add(region.bytes)
            .ok_or(Error::Overflow)?;
        if total_readback > self.limits.max_retained_readback_bytes {
            return Err(Error::Limit {
                name: "async retained readback bytes",
                requested: total_readback,
                maximum: self.limits.max_retained_readback_bytes,
            });
        }
        let state = if region.bytes == 0 {
            State::Ready(Ready::Readback(Vec::new()))
        } else {
            let staging = self
                .backend
                .acquire_staging(region.bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
            let ctx = &self.backend.ctx;
            let native = ctx.submit_native(|command| unsafe {
                ctx.device.cmd_copy_buffer(
                    command,
                    tensor.allocation.buffer,
                    staging.buffer,
                    &[vk::BufferCopy::default()
                        .src_offset(region.offset)
                        .size(region.bytes)],
                );
                barrier(
                    ctx,
                    command,
                    staging.buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            State::Pending(Box::new(Pending {
                native,
                work: Work::Readback {
                    _input: tensor,
                    staging,
                    elements: region.elements,
                },
                cancelled: false,
            }))
        };
        self.stats.retained_readback_bytes = total_readback;
        self.stats.peak_retained_readback_bytes =
            self.stats.peak_retained_readback_bytes.max(total_readback);
        Ok(self.insert(AsyncEventKind::Readback, region.elements, &[input], state))
    }

    pub fn poll(&mut self, event: AsyncEvent) -> Result<AsyncEventStatus> {
        self.wait(event, Duration::ZERO)
    }

    /// Wait at most the specified timeout on this event's actual native fence.
    /// A timeout is not an error and retains every pending lease. A completed
    /// readback is copied into an owned host Vec only at observation time.
    pub fn wait(&mut self, event: AsyncEvent, timeout: Duration) -> Result<AsyncEventStatus> {
        let key = self.key(event)?;
        let record = self.events.get_mut(&key).expect("existing event");
        let State::Pending(pending) = &mut record.state else {
            return Ok(record.state.status());
        };
        if timeout.is_zero() {
            self.stats.fence_polls = self.stats.fence_polls.saturating_add(1);
        } else {
            self.stats.fence_waits = self.stats.fence_waits.saturating_add(1);
        }
        let observation = pending.native.observe(timeout);
        if matches!(observation, Ok(None)) {
            self.stats.fence_not_ready = self.stats.fence_not_ready.saturating_add(1);
            return Ok(record.state.status());
        }
        let State::Pending(pending) = std::mem::replace(&mut record.state, State::Cancelled) else {
            unreachable!()
        };
        self.stats.unobserved_submissions -= 1;
        match observation {
            Ok(Some(_)) => {
                self.stats.native_fences_completed =
                    self.stats.native_fences_completed.saturating_add(1);
                // Existing synchronous wall-wait counter intentionally is
                // not credited with arbitrary time elapsed before polling.
                add_counter(&self.backend.stats.submissions, 1);
                let Pending {
                    native,
                    work,
                    cancelled,
                } = *pending;
                drop(native);
                record.state = match work.finish(&self.backend.stats, cancelled) {
                    Ok(result) => State::Ready(result),
                    Err(Error::AsyncCancelled) => State::Cancelled,
                    Err(err) => State::Failed(err),
                };
            }
            Err(err) => {
                self.stats.native_fences_failed = self.stats.native_fences_failed.saturating_add(1);
                drop(pending);
                record.state = State::Failed(err);
            }
            Ok(None) => unreachable!(),
        }
        if record.kind == AsyncEventKind::Readback && !matches!(record.state, State::Ready(_)) {
            self.stats.retained_readback_bytes -= (record.elements as u64) * 4;
        }
        Ok(record.state.status())
    }

    /// Discards this event's result, blocking neither on the native fence nor
    /// on a host worker. Already submitted descendants still execute using
    /// their retained inputs; future consumers of this event are rejected.
    /// Cancellation may also discard an already completed result.
    pub fn cancel(&mut self, event: AsyncEvent) -> Result<AsyncEventStatus> {
        let key = self.key(event)?;
        let record = self.events.get_mut(&key).expect("existing event");
        match &mut record.state {
            State::Pending(p) => p.cancelled = true,
            State::Ready(_) => {
                if record.kind == AsyncEventKind::Readback {
                    self.stats.retained_readback_bytes -= (record.elements as u64) * 4;
                }
                record.state = State::Cancelled;
            }
            State::Cancelled | State::Failed(_) => {}
        }
        Ok(record.state.status())
    }

    /// Returns independent immutable storage only after a successful fence
    /// observation. This result can be used by the synchronous backend.
    pub fn tensor_result(&self, event: AsyncEvent) -> Result<GpuBuffer> {
        let record = self.record(event)?;
        if record.kind != AsyncEventKind::Tensor {
            return Err(Error::AsyncEventKindMismatch);
        }
        match &record.state {
            State::Ready(Ready::Tensor(tensor)) => Ok(tensor.clone()),
            State::Pending(p) if p.cancelled => Err(Error::AsyncCancelled),
            State::Pending(_) => Err(Error::AsyncPending),
            State::Cancelled => Err(Error::AsyncCancelled),
            State::Failed(e) => Err(e.clone()),
            _ => Err(Error::AsyncEventKindMismatch),
        }
    }

    pub fn readback_result(&self, event: AsyncEvent) -> Result<&[f32]> {
        let record = self.record(event)?;
        if record.kind != AsyncEventKind::Readback {
            return Err(Error::AsyncEventKindMismatch);
        }
        match &record.state {
            State::Ready(Ready::Readback(values)) => Ok(values),
            State::Pending(p) if p.cancelled => Err(Error::AsyncCancelled),
            State::Pending(_) => Err(Error::AsyncPending),
            State::Cancelled => Err(Error::AsyncCancelled),
            State::Failed(e) => Err(e.clone()),
            _ => Err(Error::AsyncEventKindMismatch),
        }
    }

    /// The underlying failure, if observed. Status queries never hide an
    /// explicit error as success.
    pub fn failure(&self, event: AsyncEvent) -> Result<Option<&Error>> {
        Ok(match &self.record(event)?.state {
            State::Failed(e) => Some(e),
            _ => None,
        })
    }

    /// Release only a terminal event. Existing issued descendants retain their
    /// native resources even if this parent record is removed. IDs are never
    /// recycled. A pending event must be observed/drained explicitly.
    pub fn release(&mut self, event: AsyncEvent) -> Result<()> {
        let key = self.key(event)?;
        if !self.events[&key].state.status().is_terminal() {
            return Err(Error::AsyncPending);
        }
        let record = self.events.remove(&key).expect("existing event");
        if matches!(record.state, State::Ready(Ready::Readback(_))) {
            self.stats.retained_readback_bytes -= (record.elements as u64) * 4;
        }
        self.stats.live_events = self.events.len();
        self.stats.released_events = self.stats.released_events.saturating_add(1);
        Ok(())
    }

    /// Observe every pending submission to native completion. Failure on one
    /// event does not skip drain of others. Terminal results remain accessible
    /// until explicitly released. May block.
    pub fn drain(&mut self) -> Vec<(AsyncEvent, Result<AsyncEventStatus>)> {
        let handles: Vec<_> = self
            .events
            .keys()
            .map(|&sequence| AsyncEvent {
                execution: self.identity,
                sequence,
            })
            .collect();
        handles
            .into_iter()
            .map(|event| {
                let status = loop {
                    match self.wait(event, Duration::MAX) {
                        Ok(s) if !s.is_terminal() => continue,
                        terminal => break terminal,
                    }
                };
                (event, status)
            })
            .collect()
    }
}
impl Drop for AsyncExecution {
    fn drop(&mut self) {
        // Avoid materializing host readback results during destruction. All
        // native submissions still drain; cancellation does not preempt them.
        for entry in self.events.values_mut() {
            if let State::Pending(p) = &mut entry.state {
                p.cancelled = true;
            }
        }
        let _ = self.drain();
    }
}

pub(super) unsafe fn record_upload(
    ctx: &Context,
    command: vk::CommandBuffer,
    src: &Allocation,
    dst: &Allocation,
    bytes: u64,
) {
    unsafe {
        barrier(
            ctx,
            command,
            src.buffer,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::HOST_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        );
        ctx.device.cmd_copy_buffer(
            command,
            src.buffer,
            dst.buffer,
            &[vk::BufferCopy::default().size(bytes)],
        );
        // Parameter buffers lack TRANSFER_SRC, but the destination access mask
        // only controls visibility and does not perform a transfer access.
        barrier(
            ctx,
            command,
            dst.buffer,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
        );
    }
}
