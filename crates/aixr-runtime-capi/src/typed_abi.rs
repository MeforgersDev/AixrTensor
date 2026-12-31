//! Native typed extension to ABI 1.0. Uses the same runtime/session token
//! registry, host charge and common dispatch workers; never routes I64 via F64.
use crate::{
    bridge,
    error::{boundary, err, Result},
    pointers::{copy_out, prepare_out, read, validate, with_bytes, write},
    types::*,
    Status, ABI_MISMATCH, DTYPE, INTERNAL, INVALID, OK, OVERFLOW,
};
use aixr_runtime::{typed_graph as tg, TypedJobPhase, TypedJobStatus, TypedRuntimeStats};
use std::{ffi::c_char, mem::size_of, time::Duration};

pub const I32: u32 = 3;
pub const I64: u32 = 4;
pub const U8: u32 = 5;
pub const BOOL: u32 = 6;
// Public typed ABI only submits queued jobs; Reserved exists in Rust, but
// this phase code lets a future observer represent it without relabeling.
pub const RESERVED: u32 = 6;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypedSessionConfig {
    pub struct_size: usize,
    pub workers: usize,
    pub queue_capacity: usize,
    pub max_inflight_jobs: usize,
    pub max_inflight_logical_bytes: usize,
}
impl TypedSessionConfig {
    pub(crate) fn for_runtime(c: Config) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            workers: 1,
            queue_capacity: c.max_session_inflight,
            max_inflight_jobs: c.max_session_inflight,
            max_inflight_logical_bytes: c.host_pool_budget_bytes,
        }
    }
    pub(crate) fn native(self, c: Config) -> Result<tg::SessionConfig> {
        if self.struct_size != size_of::<Self>() {
            return Err(err(ABI_MISMATCH, "typed session config size mismatch"));
        }
        let window = self
            .workers
            .checked_add(self.queue_capacity)
            .ok_or_else(|| err(OVERFLOW, "typed session queue overflow"))?;
        if self.workers == 0
            || self.workers > c.workers
            || self.queue_capacity == 0
            || self.queue_capacity > c.max_session_inflight
            || self.max_inflight_jobs == 0
            || self.max_inflight_jobs > c.max_session_inflight
            || self.max_inflight_jobs > window
            || self.max_inflight_logical_bytes == 0
            || self.max_inflight_logical_bytes > c.host_pool_budget_bytes
        {
            return Err(err(INVALID, "invalid typed session worker/byte limits"));
        }
        Ok(tg::SessionConfig {
            workers: tg::WorkerConfig {
                workers: self.workers,
                queue_capacity: self.queue_capacity,
            },
            max_inflight_jobs: self.max_inflight_jobs,
            max_inflight_logical_bytes: self.max_inflight_logical_bytes,
        })
    }
}
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TypedRuntimeInfo {
    pub sessions: usize,
    pub closed_draining_sessions: usize,
    pub reserved: usize,
    pub queued: usize,
    pub running: usize,
    pub terminal: usize,
    pub results_retained: usize,
    pub retained_output_slots: usize,
    pub native_compute_workers: usize,
    pub reserved_logical_bytes: usize,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
}
impl From<TypedRuntimeStats> for TypedRuntimeInfo {
    fn from(v: TypedRuntimeStats) -> Self {
        Self {
            sessions: v.sessions,
            closed_draining_sessions: v.closed_draining_sessions,
            reserved: v.reserved,
            queued: v.queued,
            running: v.running,
            terminal: v.terminal,
            results_retained: v.results_retained,
            retained_output_slots: v.retained_output_slots,
            native_compute_workers: v.worker_threads,
            reserved_logical_bytes: v.reserved_logical_bytes,
            completed: v.completed,
            failed: v.failed,
            cancelled: v.cancelled,
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TypedJobInfo {
    pub phase: u32,
    pub backend: u32,
    pub failure_status: Status,
    pub output_count: usize,
    pub cancel_requested: u8,
    pub result_available: u8,
    pub has_queued: u8,
    pub has_started: u8,
    pub has_finished: u8,
    pub has_dispatcher_worker: u8,
    pub dispatcher_worker: usize,
    pub reserved_ns: u64,
    pub queued_ns: u64,
    pub started_ns: u64,
    pub finished_ns: u64,
    pub native_graph_logical_bytes: usize,
    pub external_input_logical_bytes: usize,
    pub output_logical_bytes: usize,
    pub total_logical_bytes: usize,
    pub retained_charge_bytes: usize,
}
fn timestamp(v: u128) -> Result<u64> {
    u64::try_from(v).map_err(|_| err(OVERFLOW, "typed timestamp overflow"))
}
impl TryFrom<&TypedJobStatus> for TypedJobInfo {
    type Error = crate::error::Error;
    fn try_from(s: &TypedJobStatus) -> Result<Self> {
        let phase = match s.phase {
            TypedJobPhase::Reserved => RESERVED,
            TypedJobPhase::Queued => QUEUED,
            TypedJobPhase::Running => RUNNING,
            TypedJobPhase::Succeeded => SUCCEEDED,
            TypedJobPhase::Failed => FAILED,
            TypedJobPhase::Cancelled => CANCELLED,
        };
        let failure_status = s
            .failure
            .clone()
            .map_or(OK, |e| crate::error::Error::from(e).code);
        if (phase == FAILED) != (failure_status != OK) {
            return Err(err(INTERNAL, "typed terminal phase and diagnostic differ"));
        }
        let t = s.trace;
        let logical = s.logical_reservation;
        Ok(Self {
            phase,
            backend: match s.device_kind {
                aixr_runtime::DeviceKind::NativeCpu => CPU,
                aixr_runtime::DeviceKind::VulkanPhysical => TYPED_VULKAN_PHYSICAL,
                aixr_runtime::DeviceKind::VulkanSoftware => TYPED_VULKAN_SOFTWARE,
            },
            failure_status,
            output_count: s.output_count,
            cancel_requested: u8::from(s.cancel_requested),
            result_available: u8::from(s.result_available),
            has_queued: u8::from(t.queued_ns.is_some()),
            has_started: u8::from(t.started_ns.is_some()),
            has_finished: u8::from(t.finished_ns.is_some()),
            has_dispatcher_worker: u8::from(t.dispatcher_worker.is_some()),
            dispatcher_worker: t.dispatcher_worker.unwrap_or(0),
            reserved_ns: timestamp(t.reserved_ns)?,
            queued_ns: timestamp(t.queued_ns.unwrap_or(0))?,
            started_ns: timestamp(t.started_ns.unwrap_or(0))?,
            finished_ns: timestamp(t.finished_ns.unwrap_or(0))?,
            native_graph_logical_bytes: logical.native_graph_bytes,
            external_input_logical_bytes: logical.external_input_bytes,
            output_logical_bytes: logical.output_bytes,
            total_logical_bytes: logical.total_bytes,
            retained_charge_bytes: s.retained_charge_bytes,
        })
    }
}
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TypedResultInfo {
    pub native_job_id: u64,
    pub output_count: usize,
    pub executed_nodes: usize,
    pub validated_logical_bytes: usize,
    pub fallback_used: u8,
    pub dispatch: TypedJobInfo,
}
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TypedOutputInfo {
    pub dtype: u32,
    pub rank: usize,
    pub elements: usize,
    pub logical_bytes: usize,
}
fn dtype(t: tg::DType) -> u32 {
    match t {
        tg::DType::F32 => F32,
        tg::DType::F64 => F64,
        tg::DType::I32 => I32,
        tg::DType::I64 => I64,
        tg::DType::U8 => U8,
        tg::DType::Bool => BOOL,
    }
}
fn nul_text(s: &str) -> Vec<u8> {
    let mut bytes = s.as_bytes().to_vec();
    bytes
        .iter_mut()
        .filter(|b| **b == 0)
        .for_each(|b| *b = b'?');
    bytes.push(0);
    bytes
}
/// Typed extension ABI version; baseline aixr_async_abi_version is unchanged.
#[no_mangle]
pub extern "C" fn aixr_async_typed_abi_version() -> u32 {
    0x0001_0000
}
/// Populate a typed session config bounded by this existing runtime's config.
///
/// # Safety
/// out points to a valid writable TypedSessionConfig.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_session_config_default(
    runtime: RuntimeId,
    out: *mut TypedSessionConfig,
) -> Status {
    boundary(|| unsafe {
        write(
            out,
            TypedSessionConfig::for_runtime(bridge::get(runtime)?.config()),
        )
    })
}
/// Parse and validate immutable typed graph, and create real persistent native
/// compute workers attached to the existing Runtime's shared dispatcher.
///
/// # Safety
/// graph initialized readable byte range; nonnull config initialized and
/// aligned; out valid writable token, disjoint from input ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_session_open(
    runtime: RuntimeId,
    graph: *const u8,
    graph_len: usize,
    config: *const TypedSessionConfig,
    out: *mut SessionId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let b = bridge::get(runtime)?;
        let c = if config.is_null() {
            TypedSessionConfig::for_runtime(b.config())
        } else {
            if unsafe { read(config.cast::<usize>()) }? != size_of::<TypedSessionConfig>() {
                return Err(err(ABI_MISMATCH, "typed session config size mismatch"));
            }
            unsafe { read(config) }?
        };
        let id = unsafe {
            with_bytes(graph, graph_len, b.config().max_graph_bytes, |g| {
                b.open_typed(g, c)
            })
        }?;
        unsafe { write(out, id) }
    })
}
/// Submit owned exact typed input JSON to the common native dispatcher.
/// The caller may overwrite/free JSON immediately after this call.
///
/// # Safety
/// input initialized readable byte range, out valid writable token, disjoint.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_submit(
    runtime: RuntimeId,
    session: SessionId,
    input: *const u8,
    input_len: usize,
    out: *mut JobId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let b = bridge::get(runtime)?;
        let id = unsafe {
            with_bytes(input, input_len, b.config().max_input_bytes, |x| {
                b.submit_typed(session, x)
            })
        }?;
        unsafe { write(out, id) }
    })
}
/// Query typed-only accounting, complementing combined runtime_info.
///
/// # Safety
/// out points to a valid writable TypedRuntimeInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_runtime_info(
    runtime: RuntimeId,
    out: *mut TypedRuntimeInfo,
) -> Status {
    boundary(|| unsafe { write(out, bridge::get(runtime)?.typed_stats().into()) })
}
/// Poll an actual worker-owned typed event.
///
/// # Safety
/// out points to a valid writable TypedJobInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_job_poll(
    runtime: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut TypedJobInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let status = bridge::get(runtime)?.poll_typed(session, job)?;
        unsafe { write(out, TypedJobInfo::try_from(&status)?) }
    })
}
/// Wait without blocking another client's cancel/close. Timeout is not cancel.
///
/// # Safety
/// out valid writable TypedJobInfo for call duration.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_job_wait(
    runtime: RuntimeId,
    session: SessionId,
    job: JobId,
    timeout_ms: u64,
    out: *mut TypedJobInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let status =
            bridge::get(runtime)?.wait_typed(session, job, Duration::from_millis(timeout_ms))?;
        unsafe { write(out, TypedJobInfo::try_from(&status)?) }
    })
}
/// Remove queued work or request cooperative running cancellation.
///
/// # Safety
/// out points to a valid writable cancellation outcome code.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_job_cancel(
    runtime: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut u32,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let code = bridge::get(runtime)?.cancel_typed(session, job)?;
        unsafe { write(out, code) }
    })
}
/// Two-pass diagnostic copy (NUL inclusive; empty for nonfailed job).
///
/// # Safety
/// out and needed valid writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_job_error(
    runtime: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let status = bridge::get(runtime)?.poll_typed(session, job)?;
        let message = status.failure.map_or_else(String::new, |e| e.to_string());
        unsafe { copy_out(&nul_text(&message), out.cast(), capacity, needed) }
    })
}
/// Transfer one owning successful typed result without conversion. Registry
/// quota rejection leaves the native result retained for retry.
///
/// # Safety
/// out valid writable result token.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_job_take_result(
    runtime: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut ResultId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let result = bridge::get(runtime)?.take_typed(session, job)?;
        unsafe { write(out, result) }
    })
}
/// Discard a terminal typed job and any untaken report.
#[no_mangle]
pub extern "C" fn aixr_async_typed_job_release(
    runtime: RuntimeId,
    session: SessionId,
    job: JobId,
) -> Status {
    boundary(|| bridge::get(runtime)?.release_typed_job(session, job))
}
/// Release independently owned typed result; no live runtime token required.
#[no_mangle]
pub extern "C" fn aixr_async_typed_result_release(result: ResultId) -> Status {
    boundary(|| bridge::release_typed_result(result))
}
/// Query actual successful report, dispatch metadata and native node count.
///
/// # Safety
/// out valid writable TypedResultInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_result_info(
    result: ResultId,
    out: *mut TypedResultInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = bridge::typed_result(result)?;
        let report = &r.report.report;
        let mut dispatch = TypedJobInfo::try_from(&r.status)?;
        // Native job no longer retains result or admission after transfer.
        dispatch.result_available = 0;
        dispatch.retained_charge_bytes = 0;
        unsafe {
            write(
                out,
                TypedResultInfo {
                    native_job_id: report.job_id,
                    output_count: report.execution.outputs.len(),
                    executed_nodes: report.execution.executed_nodes,
                    validated_logical_bytes: report.execution.validated_logical_bytes,
                    fallback_used: u8::from(report.execution.fallback_used),
                    dispatch,
                },
            )
        }
    })
}
/// Copy the actual native typed compute thread identity; differs from
/// dispatcher's ordinal. NUL-inclusive two-pass UTF-8 bytes.
///
/// # Safety
/// out and needed valid writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_result_worker(
    result: ResultId,
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = bridge::typed_result(result)?;
        let name = &r.report.report.worker_thread;
        unsafe { copy_out(&nul_text(name), out.cast(), capacity, needed) }
    })
}
/// Metadata in original graph output declaration order.
///
/// # Safety
/// out valid writable TypedOutputInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_result_output_info(
    result: ResultId,
    index: usize,
    out: *mut TypedOutputInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = bridge::typed_result(result)?;
        let (_, output) = r.output(index)?;
        let dt = output.data.dtype();
        let logical_bytes = output
            .data
            .len()
            .checked_mul(dt.bytes())
            .ok_or_else(|| err(OVERFLOW, "typed output byte overflow"))?;
        unsafe {
            write(
                out,
                TypedOutputInfo {
                    dtype: dtype(dt),
                    rank: output.shape.len(),
                    elements: output.data.len(),
                    logical_bytes,
                },
            )
        }
    })
}
/// Output name, NUL-inclusive.
///
/// # Safety
/// out and needed writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_result_output_name(
    result: ResultId,
    index: usize,
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = bridge::typed_result(result)?;
        let (name, _) = r.output(index)?;
        unsafe { copy_out(&nul_text(name), out.cast(), capacity, needed) }
    })
}
/// Exact logical tensor shape. Rank zero has zero shape elements.
///
/// # Safety
/// out and needed writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_result_output_shape(
    result: ResultId,
    index: usize,
    out: *mut usize,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = bridge::typed_result(result)?;
        let (_, output) = r.output(index)?;
        unsafe { copy_out(&output.shape, out, capacity, needed) }
    })
}
macro_rules! read_exact {
    ($fn:ident,$ty:ty,$variant:ident) => {
        /// Copy exact native typed integer output, without float conversion.
        ///
        /// # Safety
        /// out and needed valid writable disjoint ranges.
        #[no_mangle]
        pub unsafe extern "C" fn $fn(
            result: ResultId,
            index: usize,
            out: *mut $ty,
            capacity: usize,
            needed: *mut usize,
        ) -> Status {
            boundary(|| {
                let r = bridge::typed_result(result)?;
                let (_, output) = r.output(index)?;
                let tg::Data::$variant(values) = &output.data else {
                    return Err(err(DTYPE, "typed read requires exact dtype"));
                };
                unsafe { copy_out(values, out, capacity, needed) }
            })
        }
    };
}
read_exact!(aixr_async_typed_result_read_i32, i32, I32);
read_exact!(aixr_async_typed_result_read_i64, i64, I64);
read_exact!(aixr_async_typed_result_read_u8, u8, U8);
macro_rules! read_float {
    ($fn:ident,$ty:ty,$variant:ident) => {
        /// Copy native floating result, preserving representable values and
        /// explicit nonfinite classes (NaN payloads not promised by graph dialect).
        ///
        /// # Safety
        /// out and needed valid writable disjoint ranges.
        #[no_mangle]
        pub unsafe extern "C" fn $fn(
            result: ResultId,
            index: usize,
            out: *mut $ty,
            capacity: usize,
            needed: *mut usize,
        ) -> Status {
            boundary(|| {
                let r = bridge::typed_result(result)?;
                let (_, output) = r.output(index)?;
                let tg::Data::$variant(values) = &output.data else {
                    return Err(err(DTYPE, "typed read requires exact dtype"));
                };
                if unsafe { prepare_out(values.len(), out, capacity, needed) }? {
                    for (i, v) in values.iter().enumerate() {
                        unsafe { out.add(i).write(v.value() as $ty) };
                    }
                }
                Ok(())
            })
        }
    };
}
read_float!(aixr_async_typed_result_read_f32, f32, F32);
read_float!(aixr_async_typed_result_read_f64, f64, F64);
/// Copy Bool output as canonical one-byte 0/1, not a C/Rust bool layout.
///
/// # Safety
/// out and needed valid writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_result_read_bool(
    result: ResultId,
    index: usize,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = bridge::typed_result(result)?;
        let (_, output) = r.output(index)?;
        let tg::Data::Bool(values) = &output.data else {
            return Err(err(DTYPE, "typed read requires Bool dtype"));
        };
        if unsafe { prepare_out(values.len(), out, capacity, needed) }? {
            for (i, v) in values.iter().enumerate() {
                unsafe { out.add(i).write(u8::from(*v)) };
            }
        }
        Ok(())
    })
}

pub const TYPED_VULKAN_PHYSICAL: u32 = 2;
pub const TYPED_VULKAN_SOFTWARE: u32 = 3;

/// Additive Vulkan registration; the original CPU constructor/config ABI is
/// unchanged. No implicit adapter selection or unbounded memory budget.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TypedVulkanConfig {
    pub struct_size: usize,
    pub adapter_index: usize,
    pub expected_uuid: [u8; 16],
    pub allow_software: u8,
    pub max_inflight: usize,
    pub max_contexts: usize,
    pub max_device_bytes_per_context: u64,
    pub max_staging_bytes_per_context: u64,
    pub max_total_bytes_per_context: u64,
    pub max_allocations_per_context: u64,
}
impl TypedVulkanConfig {
    fn native(self, config: Config) -> Result<aixr_runtime::VulkanDeviceConfig> {
        if self.struct_size != size_of::<Self>() {
            return Err(err(ABI_MISMATCH, "typed Vulkan config size mismatch"));
        }
        if self.expected_uuid == [0; 16]
            || self.allow_software > 1
            || self.max_contexts == 0
            || self.max_contexts > config.workers
            || self.max_inflight < self.max_contexts
            || self.max_inflight > config.max_inflight
            || self.max_device_bytes_per_context == 0
            || self.max_staging_bytes_per_context == 0
            || self.max_total_bytes_per_context < self.max_device_bytes_per_context
            || self.max_total_bytes_per_context < self.max_staging_bytes_per_context
            || self.max_allocations_per_context == 0
        {
            return Err(err(INVALID, "invalid explicit typed Vulkan registration"));
        }
        let mut native =
            aixr_runtime::VulkanDeviceConfig::new(self.adapter_index, self.allow_software == 1);
        native.expected_uuid = Some(
            self.expected_uuid
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect(),
        );
        native.max_inflight = self.max_inflight;
        native.max_contexts = self.max_contexts;
        native.device_memory_budget_per_context = Some(aixr_runtime::VulkanMemoryBudget {
            max_device_bytes: self.max_device_bytes_per_context,
            max_staging_bytes: self.max_staging_bytes_per_context,
            max_total_bytes: self.max_total_bytes_per_context,
            max_allocations: self.max_allocations_per_context,
        });
        Ok(native)
    }
}
/// Create a Runtime with registered CPU and one explicit Vulkan device.
/// Without the optional feature, returns UNSUPPORTED and does not create one.
///
/// # Safety
/// Configuration pointers (when nonnull) are readable initialized structs;
/// out is writable and disjoint from configuration.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_vulkan_runtime_create(
    config: *const Config,
    vulkan: *const TypedVulkanConfig,
    out: *mut RuntimeId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let config = if config.is_null() {
            Config::default()
        } else {
            if unsafe { read(config.cast::<usize>()) }? != size_of::<Config>() {
                return Err(err(ABI_MISMATCH, "runtime config size mismatch"));
            }
            unsafe { read(config) }?
        };
        if unsafe { read(vulkan.cast::<usize>()) }? != size_of::<TypedVulkanConfig>() {
            return Err(err(ABI_MISMATCH, "typed Vulkan config size mismatch"));
        }
        let vk = unsafe { read(vulkan) }?.native(config)?;
        let mut native = config.native()?;
        native.vulkan_devices.push(vk);
        let id = bridge::create_native(config, native)?;
        unsafe { write(out, id) }
    })
}
/// Open a strict typed session on one registered Vulkan adapter, with an
/// explicit per-job resident-word bound in bytes. No CPU fallback.
///
/// # Safety
/// graph initialized readable bytes; config initialized readable struct;
/// out valid, writable and disjoint from all input.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_vulkan_session_open(
    runtime: RuntimeId,
    adapter_index: usize,
    max_resident_word_bytes: u64,
    graph: *const u8,
    graph_len: usize,
    config: *const TypedSessionConfig,
    out: *mut SessionId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let b = bridge::get(runtime)?;
        if unsafe { read(config.cast::<usize>()) }? != size_of::<TypedSessionConfig>() {
            return Err(err(ABI_MISMATCH, "typed session config size mismatch"));
        }
        let c = unsafe { read(config) }?;
        let id = unsafe {
            with_bytes(graph, graph_len, b.config().max_graph_bytes, |g| {
                b.open_typed_vulkan(g, c, adapter_index, max_resident_word_bytes)
            })
        }?;
        unsafe { write(out, id) }
    })
}
/// Exact successful native counter deltas and registered device identity.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TypedVulkanResultInfo {
    pub backend: u32,
    pub adapter_index: usize,
    pub adapter_uuid: [u8; 16],
    pub context_index: usize,
    pub context_job_id: u64,
    pub admitted_resident_word_bytes: u64,
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    pub validation_download_bytes: u64,
    pub submissions: u64,
}
/// Read actual native trace from an independently owned typed result.
/// CPU results return UNSUPPORTED; out remains unchanged.
///
/// # Safety
/// out valid writable TypedVulkanResultInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_vulkan_result_info(
    result: ResultId,
    out: *mut TypedVulkanResultInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = bridge::typed_result(result)?;
        let trace = r
            .report
            .vulkan
            .as_ref()
            .ok_or_else(|| err(crate::UNSUPPORTED, "not a Vulkan typed result"))?;
        let mut uuid = [0; 16];
        if trace.adapter.uuid.len() != 32 {
            return Err(err(INTERNAL, "invalid registered UUID"));
        }
        for (value, hex) in uuid
            .iter_mut()
            .zip(trace.adapter.uuid.as_bytes().as_chunks::<2>().0.iter())
        {
            let text =
                std::str::from_utf8(hex).map_err(|_| err(INTERNAL, "invalid registered UUID"))?;
            *value = u8::from_str_radix(text, 16)
                .map_err(|_| err(INTERNAL, "invalid registered UUID"))?;
        }
        let backend = if trace.adapter.physical_gpu {
            TYPED_VULKAN_PHYSICAL
        } else {
            TYPED_VULKAN_SOFTWARE
        };
        unsafe {
            write(
                out,
                TypedVulkanResultInfo {
                    backend,
                    adapter_index: trace.adapter.adapter_index,
                    adapter_uuid: uuid,
                    context_index: trace.context_index,
                    context_job_id: trace.context_job_id,
                    admitted_resident_word_bytes: trace.admitted_resident_word_bytes,
                    dispatches: trace.dispatches,
                    tensor_upload_bytes: trace.tensor_upload_bytes,
                    parameter_upload_bytes: trace.parameter_upload_bytes,
                    download_bytes: trace.download_bytes,
                    validation_download_bytes: trace.validation_download_bytes,
                    submissions: trace.submissions,
                },
            )
        }
    })
}
