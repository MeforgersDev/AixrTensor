//! Native signed integer complete-DAG executor. No host arithmetic, no
//! float-bit conversion. Every compute command, its status initialization and
//! optional 4-byte validation copy share a single native fence. Descendants
//! may be issued without waits, but no result is observable until the entire
//! DAG succeeds, so a hidden checked error can never leak a later result.
use super::*;
use crate::{
    backend::async_native::record_upload, context::NativeSubmission, pipeline::Descriptors,
    staging_pool::StagingLease,
};
use std::{collections::BTreeMap, time::Instant};

static NEXT_SIGNED_DAG: AtomicU64 = AtomicU64::new(1);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignedFenceDType {
    I32,
    I64,
}
impl SignedFenceDType {
    fn typed(self) -> TypedDType {
        match self {
            Self::I32 => TypedDType::I32,
            Self::I64 => TypedDType::I64,
        }
    }
    fn words(self) -> usize {
        match self {
            Self::I32 => 1,
            Self::I64 => 2,
        }
    }
    fn kernel(self) -> Kernel {
        match self {
            Self::I32 => Kernel::TypedWords,
            Self::I64 => Kernel::TypedI64,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignedFenceValues {
    I32(Vec<i32>),
    I64(Vec<i64>),
}
impl SignedFenceValues {
    pub fn dtype(&self) -> SignedFenceDType {
        match self {
            Self::I32(_) => SignedFenceDType::I32,
            Self::I64(_) => SignedFenceDType::I64,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn words(&self) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        out.try_reserve_exact(
            self.len()
                .checked_mul(self.dtype().words())
                .ok_or(Error::Overflow)?,
        )
        .map_err(|e| Error::Internal(format!("signed fence host words: {e}")))?;
        match self {
            Self::I32(v) => out.extend(v.iter().map(|&x| x as u32)),
            Self::I64(v) => {
                for &x in v {
                    out.extend([x as u32, ((x as u64) >> 32) as u32]);
                }
            }
        }
        Ok(out)
    }
    fn from_words(dtype: SignedFenceDType, words: Vec<u32>) -> Result<Self> {
        Ok(match dtype {
            SignedFenceDType::I32 => Self::I32(words.into_iter().map(|x| x as i32).collect()),
            SignedFenceDType::I64 => {
                let (pairs, rem) = words.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(Error::Internal("odd I64 native readback".into()));
                }
                Self::I64(
                    pairs
                        .iter()
                        .map(|&[lo, hi]| (u64::from(lo) | u64::from(hi) << 32) as i64)
                        .collect(),
                )
            }
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SignedFenceEvent {
    owner: u64,
    sequence: u64,
}
impl SignedFenceEvent {
    pub fn sequence(self) -> u64 {
        self.sequence
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignedFenceStatus {
    Open,
    Pending,
    CancelledDraining,
    FailedDraining,
    Ready,
    Cancelled,
    Failed,
}
impl SignedFenceStatus {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Ready | Self::Cancelled | Self::Failed)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedFenceEventInfo {
    pub event: SignedFenceEvent,
    pub dtype: SignedFenceDType,
    pub shape: Vec<usize>,
    pub dependencies: Vec<SignedFenceEvent>,
    pub native_submission: bool,
    pub readback: bool,
    pub validation_readback: bool,
}
#[derive(Clone)]
struct Value {
    buffer: GpuBuffer,
    dtype: SignedFenceDType,
    shape: Vec<usize>,
}
struct Pending {
    // Drop native fence before dependent resources, even on failed issue or
    // destructor fallback. NativeSubmission's recovery enforces safe health.
    native: NativeSubmission,
    work: Work,
}
struct DispatchWork {
    _value_leases: [GpuBuffer; 3],
    _status: GpuBuffer,
    _params: DeviceLease,
    _pipeline: Arc<Pipeline>,
    _descriptors: Descriptors,
    staging: StagingLease,
    parameter_bytes: u64,
    validation: Option<StagingLease>,
}
enum Work {
    Upload {
        output: GpuBuffer,
        staging: StagingLease,
    },
    Dispatch(Box<DispatchWork>),
    Readback {
        _source: GpuBuffer,
        staging: StagingLease,
        words: usize,
        dtype: SignedFenceDType,
        bytes: u64,
    },
}
impl Work {
    fn finish(self, stats: &Stats, discard: bool) -> Result<Option<SignedFenceValues>> {
        match self {
            Self::Upload { output, staging } => {
                staging.finish();
                add_counter(&stats.tensor_upload_bytes, output.logical_bytes());
                Ok(None)
            }
            Self::Dispatch(w) => {
                let DispatchWork {
                    staging,
                    parameter_bytes,
                    validation,
                    ..
                } = *w;
                staging.finish();
                add_counter(&stats.parameter_upload_bytes, parameter_bytes);
                add_counter(&stats.dispatches, 1);
                if let Some(mut stage) = validation {
                    add_counter(&stats.download_bytes, 4);
                    add_counter(&stats.validation_download_bytes, 4);
                    let status = if discard {
                        0
                    } else {
                        let words = stage.read_u32(1)?;
                        *words
                            .first()
                            .ok_or_else(|| Error::Internal("missing native signed status".into()))?
                    };
                    stage.finish();
                    match status {
                        0 => (),
                        1 => return Err(Error::TypedIntegerOverflow),
                        2 | 3 => return Err(Error::TypedZeroDivisor),
                        _ => {
                            return Err(Error::Internal("invalid native signed status bits".into()))
                        }
                    }
                }
                Ok(None)
            }
            Self::Readback {
                mut staging,
                words,
                dtype,
                bytes,
                ..
            } => {
                add_counter(&stats.download_bytes, bytes);
                let result = if discard {
                    None
                } else {
                    Some(SignedFenceValues::from_words(
                        dtype,
                        staging.read_u32(words)?,
                    )?)
                };
                staging.finish();
                Ok(result)
            }
        }
    }
}
struct EventPayload {
    value: Option<Value>,
    pending: Option<Pending>,
    readback: Option<SignedFenceValues>,
    validation: bool,
}
struct Record {
    info: SignedFenceEventInfo,
    value: Option<Value>,
    pending: Option<Pending>,
    readback: Option<SignedFenceValues>,
}
/// Signed integer native event execution. Once wait/cancel begins issue is
/// sealed. Every event has immutable earlier-value dependencies. A pending
/// descendant pins its native input leases and may execute before the host
/// observes a checked error in an ancestor; the entire transaction then
/// fails and none of its requested output data can be published. This
/// deliberately supports a bounded native signed subset, not U8/Bool/F32
/// interop or arbitrary raw native command buffers.
pub struct SignedFenceExecution {
    backend: VulkanBackend,
    owner: u64,
    limits: AsyncLimits,
    events: BTreeMap<u64, Record>,
    next: u64,
    sealed: bool,
    cancelled: bool,
    failure: Option<Error>,
    stats: AsyncStats,
}
impl VulkanBackend {
    pub fn signed_fence_execution(&self, limits: AsyncLimits) -> Result<SignedFenceExecution> {
        self.check_health()?;
        if limits.max_events == 0
            || limits.max_pending_submissions == 0
            || limits.max_pending_submissions > limits.max_events
        {
            return Err(Error::InvalidShape(
                "invalid signed native fence limits".into(),
            ));
        }
        let owner = NEXT_SIGNED_DAG
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| Error::Overflow)?;
        Ok(SignedFenceExecution {
            backend: self.clone(),
            owner,
            limits,
            events: BTreeMap::new(),
            next: 1,
            sealed: false,
            cancelled: false,
            failure: None,
            stats: AsyncStats::default(),
        })
    }
}

fn checked_shape(shape: &[usize]) -> Result<(usize, Vec<u32>)> {
    if shape.len() > 16 {
        return Err(Error::InvalidShape("signed fence rank exceeds 16".into()));
    }
    let mut count = 1u32;
    let mut steps = vec![0; shape.len()];
    for (i, &d) in shape.iter().enumerate().rev() {
        steps[i] = count;
        count = count
            .checked_mul(u32::try_from(d).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?;
    }
    Ok((count as usize, steps))
}
fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let x = i.checked_sub(rank - a.len()).map_or(1, |j| a[j]);
        let y = i.checked_sub(rank - b.len()).map_or(1, |j| b[j]);
        out.push(if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(Error::InvalidShape(
                "signed fence broadcast mismatch".into(),
            ));
        });
    }
    checked_shape(&out)?;
    Ok(out)
}
fn aligned_steps(shape: &[usize], target: &[usize]) -> Result<Vec<u32>> {
    if shape.len() > target.len() {
        return Err(Error::InvalidShape("signed fence broadcast rank".into()));
    }
    let (_, steps) = checked_shape(shape)?;
    let offset = target.len() - shape.len();
    let mut out = vec![0; offset];
    for (j, &d) in shape.iter().enumerate() {
        out.push(if d == target[offset + j] {
            steps[j]
        } else if d == 1 {
            0
        } else {
            return Err(Error::InvalidShape("signed fence broadcast extent".into()));
        });
    }
    Ok(out)
}
struct Plan {
    dtype: SignedFenceDType,
    shape: Vec<usize>,
    params: Vec<u32>,
    groups: [u32; 3],
    kernel: Kernel,
    validate: bool,
}
fn word_plan(
    a: &Value,
    b: &Value,
    shape: Vec<usize>,
    op: u32,
    policy: TypedOverflow,
    validate: bool,
) -> Result<Plan> {
    if a.dtype != b.dtype {
        return Err(Error::InvalidShape("signed fence dtype mismatch".into()));
    }
    let (n, _) = checked_shape(&shape)?;
    let x = aligned_steps(&a.shape, &shape)?;
    let y = aligned_steps(&b.shape, &shape)?;
    let mut params = vec![
        n as u32,
        op,
        policy as u32,
        a.dtype.typed() as u32,
        shape.len() as u32,
    ];
    for i in (0..shape.len()).rev() {
        params.extend([shape[i] as u32, x[i], y[i]]);
    }
    Ok(Plan {
        dtype: a.dtype,
        shape,
        params,
        groups: [groups_for(n as u32, 64), 1, 1],
        kernel: a.dtype.kernel(),
        validate,
    })
}
fn host_barrier(ctx: &Context, command: vk::CommandBuffer, staging: &Allocation) {
    // SAFETY: staging is owned by this native work bundle and command buffer.
    unsafe {
        barrier(
            ctx,
            command,
            staging.buffer,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::HOST_READ,
        );
    }
}

impl SignedFenceExecution {
    pub fn stats(&self) -> AsyncStats {
        self.stats
    }
    pub fn events(&self) -> Vec<SignedFenceEventInfo> {
        self.events.values().map(|r| r.info.clone()).collect()
    }
    pub fn failure(&self) -> Option<&Error> {
        self.failure.as_ref()
    }
    pub fn status(&self) -> SignedFenceStatus {
        if !self.sealed {
            return SignedFenceStatus::Open;
        }
        if self.stats.unobserved_submissions != 0 {
            if self.failure.is_some() {
                SignedFenceStatus::FailedDraining
            } else if self.cancelled {
                SignedFenceStatus::CancelledDraining
            } else {
                SignedFenceStatus::Pending
            }
        } else if self.failure.is_some() {
            SignedFenceStatus::Failed
        } else if self.cancelled {
            SignedFenceStatus::Cancelled
        } else {
            SignedFenceStatus::Ready
        }
    }
    fn admit(&self, native: bool) -> Result<()> {
        if self.sealed {
            return Err(Error::InvalidShape(
                "signed fence DAG issue is sealed".into(),
            ));
        }
        self.backend.check_health()?;
        self.next.checked_add(1).ok_or(Error::Overflow)?;
        let cap = if native {
            Some((
                self.stats.unobserved_submissions,
                self.limits.max_pending_submissions,
                "signed fence pending submissions",
            ))
        } else {
            None
        };
        for (n, max, name) in std::iter::once((
            self.events.len(),
            self.limits.max_events,
            "signed fence events",
        ))
        .chain(cap)
        {
            if n >= max {
                return Err(Error::Limit {
                    name,
                    requested: n.saturating_add(1) as u64,
                    maximum: max as u64,
                });
            }
        }
        Ok(())
    }
    fn record(&self, event: SignedFenceEvent) -> Result<&Record> {
        if event.owner != self.owner {
            return Err(Error::ForeignEvent);
        }
        self.events.get(&event.sequence).ok_or(Error::UnknownEvent)
    }
    fn value(&self, event: SignedFenceEvent) -> Result<Value> {
        if self.sealed {
            return Err(Error::InvalidShape(
                "signed fence DAG issue is sealed".into(),
            ));
        }
        self.record(event)?
            .value
            .clone()
            .ok_or(Error::AsyncEventKindMismatch)
    }
    fn insert(
        &mut self,
        dtype: SignedFenceDType,
        shape: Vec<usize>,
        deps: &[SignedFenceEvent],
        payload: EventPayload,
    ) -> SignedFenceEvent {
        let EventPayload {
            value,
            pending,
            readback,
            validation,
        } = payload;
        let sequence = self.next;
        self.next += 1; // checked by admit before issue
        let native = pending.is_some();
        let event = SignedFenceEvent {
            owner: self.owner,
            sequence,
        };
        let mut dependencies = Vec::new();
        for d in deps {
            if !dependencies.contains(d) {
                dependencies.push(*d);
            }
        }
        let info = SignedFenceEventInfo {
            event,
            dtype,
            shape,
            dependencies,
            native_submission: native,
            readback: value.is_none(),
            validation_readback: validation,
        };
        self.events.insert(
            sequence,
            Record {
                info,
                value,
                pending,
                readback,
            },
        );
        if native {
            self.stats.native_submissions = self.stats.native_submissions.saturating_add(1);
            self.stats.unobserved_submissions += 1;
            self.stats.peak_unobserved_submissions = self
                .stats
                .peak_unobserved_submissions
                .max(self.stats.unobserved_submissions);
        }
        self.stats.live_events = self.events.len() - self.stats.released_events as usize;
        event
    }
    pub fn upload(
        &mut self,
        host: &SignedFenceValues,
        shape: &[usize],
    ) -> Result<SignedFenceEvent> {
        let dtype = host.dtype();
        let n = self
            .backend
            .validate_typed_shape_dtype(shape, dtype.typed())?;
        if n != host.len() {
            return Err(Error::InvalidShape("signed fence upload length".into()));
        }
        self.admit(n != 0)?;
        let output = self
            .backend
            .empty_or_output(n.checked_mul(dtype.words()).ok_or(Error::Overflow)?)?;
        let pending = if n == 0 {
            None
        } else {
            let bytes = output.logical_bytes();
            let mut staging = self
                .backend
                .acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(&host.words()?)?;
            let ctx = &self.backend.ctx;
            let native = ctx.submit_native(|c| unsafe {
                record_upload(ctx, c, &staging, &output.allocation, bytes)
            })?;
            Some(Pending {
                native,
                work: Work::Upload {
                    output: output.clone(),
                    staging,
                },
            })
        };
        let value = Value {
            buffer: output,
            dtype,
            shape: shape.to_vec(),
        };
        Ok(self.insert(
            dtype,
            shape.to_vec(),
            &[],
            EventPayload {
                value: Some(value),
                pending,
                readback: None,
                validation: false,
            },
        ))
    }
    pub fn binary(
        &mut self,
        op: TypedArithmetic,
        policy: TypedOverflow,
        a: SignedFenceEvent,
        b: SignedFenceEvent,
    ) -> Result<SignedFenceEvent> {
        let x = self.value(a)?;
        let y = self.value(b)?;
        let shape = broadcast(&x.shape, &y.shape)?;
        let validate = matches!(op, TypedArithmetic::Div | TypedArithmetic::Rem)
            || (policy == TypedOverflow::Checked
                && matches!(
                    op,
                    TypedArithmetic::Add | TypedArithmetic::Sub | TypedArithmetic::Mul
                ));
        let plan = word_plan(&x, &y, shape, op as u32, policy, validate)?;
        self.dispatch([x, y], plan, &[a, b])
    }
    pub fn unary(
        &mut self,
        op: TypedUnary,
        policy: TypedOverflow,
        a: SignedFenceEvent,
    ) -> Result<SignedFenceEvent> {
        let x = self.value(a)?;
        let plan = word_plan(
            &x,
            &x,
            x.shape.clone(),
            op as u32,
            policy,
            policy == TypedOverflow::Checked,
        )?;
        self.dispatch([x.clone(), x], plan, &[a])
    }
    pub fn broadcast(&mut self, a: SignedFenceEvent, shape: &[usize]) -> Result<SignedFenceEvent> {
        let x = self.value(a)?;
        let plan = word_plan(&x, &x, shape.to_vec(), 19, TypedOverflow::Wrapping, false)?;
        self.dispatch([x.clone(), x], plan, &[a])
    }
    pub fn reshape(&mut self, a: SignedFenceEvent, shape: &[usize]) -> Result<SignedFenceEvent> {
        let mut x = self.value(a)?;
        let n = self
            .backend
            .validate_typed_shape_dtype(shape, x.dtype.typed())?;
        if n != checked_shape(&x.shape)?.0 {
            return Err(Error::InvalidShape(
                "signed fence reshape element count".into(),
            ));
        }
        self.admit(false)?;
        x.shape = shape.to_vec();
        Ok(self.insert(
            x.dtype,
            shape.to_vec(),
            &[a],
            EventPayload {
                value: Some(x),
                pending: None,
                readback: None,
                validation: false,
            },
        ))
    }
    /// Native rank-2 capability-gated tiled I32/I64 kernel. Other matmul rank contracts
    /// are rejected before issue by the graph preflight.
    pub fn matmul(
        &mut self,
        a: SignedFenceEvent,
        b: SignedFenceEvent,
        policy: TypedOverflow,
    ) -> Result<SignedFenceEvent> {
        let x = self.value(a)?;
        let y = self.value(b)?;
        if x.dtype != y.dtype || x.shape.len() != 2 || y.shape.len() != 2 {
            return Err(Error::InvalidShape(
                "signed fence matmul requires equal dtype rank-2".into(),
            ));
        }
        let (word, validate) =
            self.backend
                .typed_fence_matmul_plan(&x.shape, &y.shape, x.dtype.typed(), policy)?;
        let plan = Plan {
            dtype: x.dtype,
            shape: word.shape,
            params: word.params,
            groups: word.groups,
            kernel: word.kernel,
            validate,
        };
        self.dispatch([x, y], plan, &[a, b])
    }
    pub fn reduce(
        &mut self,
        a: SignedFenceEvent,
        axes: &[usize],
        keepdim: bool,
        op: TypedReduction,
        policy: TypedOverflow,
    ) -> Result<SignedFenceEvent> {
        let x = self.value(a)?;
        let (word, validate) = self.backend.typed_fence_reduce_plan(
            &x.shape,
            x.dtype.typed(),
            axes,
            keepdim,
            op,
            policy,
        )?;
        if axes.is_empty() {
            return self.reshape(a, &word.shape);
        }
        let plan = Plan {
            dtype: x.dtype,
            shape: word.shape,
            params: word.params,
            groups: word.groups,
            kernel: word.kernel,
            validate,
        };
        self.dispatch([x.clone(), x], plan, &[a])
    }
    fn dispatch(
        &mut self,
        [a, b]: [Value; 2],
        plan: Plan,
        deps: &[SignedFenceEvent],
    ) -> Result<SignedFenceEvent> {
        let n = self
            .backend
            .validate_typed_shape_dtype(&plan.shape, plan.dtype.typed())?;
        self.admit(n != 0)?;
        if n != 0 {
            plan.kernel.check_descriptor_limits(&self.backend.ctx)?;
            check_dispatch(
                plan.groups,
                self.backend.info().max_compute_work_group_count,
            )?;
        }
        let output = self
            .backend
            .empty_or_output(n.checked_mul(plan.dtype.words()).ok_or(Error::Overflow)?)?;
        let pending = if n == 0 {
            None
        } else {
            let ctx = &self.backend.ctx;
            let status = self.backend.empty_or_output(1)?;
            let parameter_bytes = memory::f32_buffer_bytes(
                plan.params.len(),
                self.backend.info().max_storage_buffer_range,
            )?;
            let params = self
                .backend
                .acquire_device(parameter_bytes, DeviceKind::Parameter)?;
            let mut staging = self
                .backend
                .acquire_staging(parameter_bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(&plan.params)?;
            let validation = if plan.validate {
                Some(
                    self.backend
                        .acquire_staging(4, vk::BufferUsageFlags::TRANSFER_DST)?,
                )
            } else {
                None
            };
            let pipeline = self.backend.pipeline(plan.kernel)?;
            let descriptors = pipeline.descriptors(&[
                &a.buffer.allocation,
                &b.buffer.allocation,
                &output.allocation,
                &status.allocation,
                &params,
            ])?;
            let native = ctx.submit_native(|c| unsafe {
                record_upload(ctx, c, &staging, &params, parameter_bytes);
                let dev = &ctx.device;
                dev.cmd_fill_buffer(c, status.allocation.buffer, 0, 4, 0);
                barrier(
                    ctx,
                    c,
                    status.allocation.buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                dev.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
                dev.cmd_bind_descriptor_sets(
                    c,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[descriptors.set],
                    &[],
                );
                dev.cmd_dispatch(c, plan.groups[0], plan.groups[1], plan.groups[2]);
                barrier(
                    ctx,
                    c,
                    output.allocation.buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                );
                if let Some(stage) = &validation {
                    barrier(
                        ctx,
                        c,
                        status.allocation.buffer,
                        vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                    dev.cmd_copy_buffer(
                        c,
                        status.allocation.buffer,
                        stage.buffer,
                        &[vk::BufferCopy::default().size(4)],
                    );
                    host_barrier(ctx, c, stage);
                }
            })?;
            self.stats.native_dispatches_submitted =
                self.stats.native_dispatches_submitted.saturating_add(1);
            Some(Pending {
                native,
                work: Work::Dispatch(Box::new(DispatchWork {
                    _value_leases: [a.buffer, b.buffer, output.clone()],
                    _status: status,
                    _params: params,
                    _pipeline: pipeline,
                    _descriptors: descriptors,
                    staging,
                    parameter_bytes,
                    validation,
                })),
            })
        };
        let dtype = plan.dtype;
        let shape = plan.shape;
        let value = Value {
            buffer: output,
            dtype,
            shape: shape.clone(),
        };
        Ok(self.insert(
            dtype,
            shape,
            deps,
            EventPayload {
                value: Some(value),
                pending,
                readback: None,
                validation: plan.validate && n != 0,
            },
        ))
    }
    pub fn download(&mut self, input: SignedFenceEvent) -> Result<SignedFenceEvent> {
        let x = self.value(input)?;
        let bytes = x.buffer.logical_bytes();
        let words = x.buffer.len();
        self.admit(bytes != 0)?;
        let total = self
            .stats
            .retained_readback_bytes
            .checked_add(bytes)
            .ok_or(Error::Overflow)?;
        if total > self.limits.max_retained_readback_bytes {
            return Err(Error::Limit {
                name: "signed fence readback bytes",
                requested: total,
                maximum: self.limits.max_retained_readback_bytes,
            });
        }
        let (pending, readback) = if bytes == 0 {
            (
                None,
                Some(SignedFenceValues::from_words(x.dtype, Vec::new())?),
            )
        } else {
            let staging = self
                .backend
                .acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
            let ctx = &self.backend.ctx;
            let native = ctx.submit_native(|c| unsafe {
                ctx.device.cmd_copy_buffer(
                    c,
                    x.buffer.allocation.buffer,
                    staging.buffer,
                    &[vk::BufferCopy::default().size(bytes)],
                );
                host_barrier(ctx, c, &staging);
            })?;
            (
                Some(Pending {
                    native,
                    work: Work::Readback {
                        _source: x.buffer,
                        staging,
                        words,
                        dtype: x.dtype,
                        bytes,
                    },
                }),
                None,
            )
        };
        self.stats.retained_readback_bytes = total;
        self.stats.peak_retained_readback_bytes =
            self.stats.peak_retained_readback_bytes.max(total);
        Ok(self.insert(
            x.dtype,
            x.shape,
            &[input],
            EventPayload {
                value: None,
                pending,
                readback,
                validation: false,
            },
        ))
    }
    pub fn cancel(&mut self) -> SignedFenceStatus {
        self.sealed = true;
        self.cancelled = true;
        for r in self.events.values_mut() {
            r.readback = None;
        }
        if self.stats.unobserved_submissions == 0 {
            self.stats.retained_readback_bytes = 0;
        }
        self.status()
    }
    pub fn poll(&mut self) -> SignedFenceStatus {
        self.wait(Duration::ZERO)
    }
    /// Observe submitted native work without sealing successful issue. The
    /// caller cannot observe readback results while the whole DAG is open.
    /// A checked or native failure seals the DAG immediately; Drop/Wait then
    /// drain every pending command before its dependent leases can retire.
    pub fn observe_for_issue(&mut self, timeout: Duration) -> Result<()> {
        if self.sealed {
            return Err(Error::InvalidShape(
                "signed fence DAG issue is sealed".into(),
            ));
        }
        self.observe(timeout, false);
        if let Some(error) = &self.failure {
            self.sealed = true;
            return Err(error.clone());
        }
        Ok(())
    }

    /// Retire one caller-named, fence-complete value. The record and its
    /// immutable dependency metadata remain for the bounded whole-DAG
    /// trace; issued descendants own their own native input leases. This is
    /// a consuming logical release, not cancellation of a native command.
    pub fn retire_value(&mut self, event: SignedFenceEvent) -> Result<()> {
        if self.sealed {
            return Err(Error::InvalidShape(
                "signed fence DAG issue is sealed".into(),
            ));
        }
        let record = self.record(event)?;
        if record.pending.is_some() {
            return Err(Error::AsyncPending);
        }
        if record.info.readback || record.value.is_none() {
            return Err(Error::AsyncEventKindMismatch);
        }
        self.events
            .get_mut(&event.sequence)
            .expect("validated event")
            .value = None;
        self.stats.released_events = self.stats.released_events.saturating_add(1);
        self.stats.live_events -= 1;
        Ok(())
    }

    /// Seal issue and observe every actual fence with one total monotonic
    /// timeout. Previous completed values retire; issued consumers' own
    /// leases keep backing safe. No partial output on any checked/native error.
    pub fn wait(&mut self, timeout: Duration) -> SignedFenceStatus {
        self.sealed = true;
        self.observe(timeout, true);
        self.status()
    }

    fn observe(&mut self, timeout: Duration, retire_values: bool) {
        let start = Instant::now();
        for r in self.events.values_mut() {
            if let Some(pending) = r.pending.as_mut() {
                let remaining = timeout.saturating_sub(start.elapsed());
                if remaining.is_zero() {
                    self.stats.fence_polls = self.stats.fence_polls.saturating_add(1);
                } else {
                    self.stats.fence_waits = self.stats.fence_waits.saturating_add(1);
                }
                let observation = pending.native.observe(remaining);
                if matches!(observation, Ok(None)) {
                    self.stats.fence_not_ready = self.stats.fence_not_ready.saturating_add(1);
                    continue;
                }
                let Pending { native, work } = r.pending.take().expect("observed pending");
                self.stats.unobserved_submissions -= 1;
                drop(native);
                let result = match observation {
                    Ok(Some(_)) => {
                        self.stats.native_fences_completed =
                            self.stats.native_fences_completed.saturating_add(1);
                        add_counter(&self.backend.stats.submissions, 1);
                        work.finish(
                            &self.backend.stats,
                            self.cancelled || self.failure.is_some(),
                        )
                    }
                    Err(e) => {
                        self.stats.native_fences_failed =
                            self.stats.native_fences_failed.saturating_add(1);
                        drop(work);
                        Err(e)
                    }
                    Ok(None) => unreachable!(),
                };
                match result {
                    Ok(out) => r.readback = out,
                    Err(e) => {
                        if self.failure.is_none() {
                            self.failure = Some(e);
                        }
                    }
                }
            }
            if retire_values && r.value.take().is_some() {
                self.stats.released_events = self.stats.released_events.saturating_add(1);
                self.stats.live_events -= 1;
            }
        }
        if self.cancelled || self.failure.is_some() {
            for r in self.events.values_mut() {
                r.readback = None;
            }
            if self.stats.unobserved_submissions == 0 {
                self.stats.retained_readback_bytes = 0;
            }
        }
    }
    pub fn result(&self, event: SignedFenceEvent) -> Result<&SignedFenceValues> {
        let r = self.record(event)?;
        if !r.info.readback {
            return Err(Error::AsyncEventKindMismatch);
        }
        match self.status() {
            SignedFenceStatus::Ready => r.readback.as_ref().ok_or(Error::AsyncEventKindMismatch),
            SignedFenceStatus::Failed => Err(self.failure.clone().expect("failed status")),
            SignedFenceStatus::Cancelled => Err(Error::AsyncCancelled),
            _ => Err(Error::AsyncPending),
        }
    }
}
impl Drop for SignedFenceExecution {
    fn drop(&mut self) {
        if !self.status().is_terminal() {
            self.cancel();
            while !self.wait(Duration::MAX).is_terminal() {}
        }
    }
}
