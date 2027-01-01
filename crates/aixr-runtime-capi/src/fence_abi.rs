//! Additive native fence graph C ABI. Existing CPU symbols and struct sizes
//! remain unchanged; the selected context is the same registered Vulkan
//! runtime used by the typed session API.
use crate::{
    bridge,
    error::{boundary, err, Error},
    pointers::{read, validate, with_bytes, write},
    types::*,
    Status, ABI_MISMATCH, INTERNAL, INVALID, NO_RESULT,
};
use std::{ffi::c_void, mem::size_of};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FenceConfig {
    pub struct_size: usize,
    pub max_events: usize,
    pub max_pending_submissions: usize,
    pub max_retained_readback_bytes: u64,
}

/// Submit an explicit F32 native graph to the given registered Vulkan adapter.
/// # Safety
/// Same readable graph/input arrays as aixr_async_submit; config readable
/// initialized and out writable/disjoint.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_submit_vulkan_fence(
    id: RuntimeId,
    session: SessionId,
    adapter_index: usize,
    config: *const FenceConfig,
    graph: *const u8,
    graph_len: usize,
    format: u32,
    input: *const u8,
    input_len: usize,
    out: *mut JobId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        if unsafe { read(config.cast::<usize>()) }? != size_of::<FenceConfig>() {
            return Err(err(ABI_MISMATCH, "native fence config size"));
        }
        let config = unsafe { read(config) }?;
        let limits = aixr_runtime::NativeFenceLimits {
            max_events: config.max_events,
            max_pending_submissions: config.max_pending_submissions,
            max_retained_readback_bytes: config.max_retained_readback_bytes,
        };
        let b = bridge::get(id)?;
        let c = b.config();
        let job = unsafe {
            with_bytes(graph, graph_len, c.max_graph_bytes, |g| {
                with_bytes(input, input_len, c.max_input_bytes, |x| {
                    b.submit_vulkan_fence(session, adapter_index, limits, g, format, x)
                })
            })
        }?;
        unsafe { write(out, job) }
    })
}

/// A terminal completion snapshot; callback is delivered on the native
/// Runtime completion thread, outside registry locks, possibly before this
/// registration returns. The context pointer is opaque and never dereferenced
/// by AixrTensor. Registration is exactly once per floating job.
/// # Safety
/// Non-null callback must remain callable until invocation returns, context
/// owned/lifetime-managed by the caller. Must not unwind across C ABI or
/// wait for the same completion callback to return.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_job_set_completion_callback(
    id: RuntimeId,
    session: SessionId,
    job: JobId,
    callback: Option<unsafe extern "C" fn(JobId, u32, Status, *mut c_void)>,
    user: *mut c_void,
) -> Status {
    boundary(|| {
        let callback = callback.ok_or_else(|| err(INVALID, "null completion function"))?;
        // Opaque pointer provenance is retained in the usize round-trip;
        // the Rust worker does not access the referenced data.
        let user = user.expose_provenance();
        bridge::get(id)?.set_completion_callback(session, job, move |s| {
            let (phase, failure) = match s.phase {
                aixr_runtime::JobPhase::Succeeded(_) => (SUCCEEDED, crate::OK),
                aixr_runtime::JobPhase::Cancelled => (CANCELLED, crate::OK),
                aixr_runtime::JobPhase::Failed(error) => (FAILED, Error::from(error).code),
                _ => (FAILED, INTERNAL),
            };
            // SAFETY: callback/user lifetime follows the registration contract.
            unsafe {
                callback(
                    job,
                    phase,
                    failure,
                    std::ptr::with_exposed_provenance_mut(user),
                );
            }
        })
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FenceInfo {
    pub struct_size: usize,
    pub context_index: usize,
    pub context_job_id: u64,
    pub submitted_commands: u64,
    pub submitted_dispatches: u64,
    pub issue_fence_waits: u64,
    pub issue_fence_polls: u64,
    pub completed_fences: u64,
    pub failed_fences: u64,
    pub total_fence_waits: u64,
    pub total_fence_polls: u64,
    pub peak_pending_commands: usize,
    pub remaining_pending_commands: usize,
    pub retired_value_events: u64,
    pub live_events: usize,
    pub peak_retained_readback_bytes: u64,
    pub recorded_events: usize,
    pub actual_tensor_upload_bytes: u64,
    pub actual_parameter_upload_bytes: u64,
    pub actual_download_bytes: u64,
}
fn info(status: &aixr_runtime::EventStatus) -> crate::error::Result<FenceInfo> {
    let trace = status
        .trace
        .vulkan
        .as_ref()
        .ok_or_else(|| err(NO_RESULT, "no native Vulkan trace"))?;
    let f = trace
        .native_fence
        .as_ref()
        .ok_or_else(|| err(NO_RESULT, "no native fence evidence"))?;
    Ok(info_from_trace(
        f,
        trace.context_index,
        trace.context_job_id,
        trace.tensor_upload_bytes,
        trace.parameter_upload_bytes,
        trace.download_bytes,
    ))
}
fn info_from_trace(
    f: &aixr_runtime::NativeFenceTrace,
    context_index: usize,
    context_job_id: u64,
    tensor_upload_bytes: u64,
    parameter_upload_bytes: u64,
    download_bytes: u64,
) -> FenceInfo {
    FenceInfo {
        struct_size: size_of::<FenceInfo>(),
        context_index,
        context_job_id,
        submitted_commands: f.submitted.submissions,
        submitted_dispatches: f.submitted.dispatches_submitted,
        issue_fence_waits: f.submitted.fence_waits,
        issue_fence_polls: f.submitted.fence_polls,
        completed_fences: f.completed.fences_completed,
        failed_fences: f.completed.fences_failed,
        total_fence_waits: f.completed.fence_waits,
        total_fence_polls: f.completed.fence_polls,
        peak_pending_commands: f.submitted.peak_unobserved_submissions,
        remaining_pending_commands: f.completed.unobserved_submissions,
        retired_value_events: f.completed.released_events,
        live_events: f.completed.live_events,
        peak_retained_readback_bytes: f.completed.peak_retained_readback_bytes,
        recorded_events: f.events.len(),
        actual_tensor_upload_bytes: tensor_upload_bytes,
        actual_parameter_upload_bytes: parameter_upload_bytes,
        actual_download_bytes: download_bytes,
    }
}
/// Native fence trace for a completed job, including observed cancelled/failed
/// jobs if actual native events were issued. No fake evidence on preflight error.
/// # Safety
/// out points to writable initialized/current-size FenceInfo storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_job_native_fence_info(
    id: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut FenceInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let s = bridge::get(id)?.poll(session, job)?;
        unsafe { write(out, info(&s)?) }
    })
}
/// Native evidence persists on an owned successful result after runtime closure.
/// # Safety
/// out points to writable/current-size FenceInfo storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_result_native_fence_info(
    id: ResultId,
    out: *mut FenceInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        unsafe { write(out, info(&bridge::result(id)?.status)?) }
    })
}

/// Open an immutable signed I32/I64 typed native-fence session in the same
/// registered Runtime context pool and C typed result ownership tables.
/// # Safety
/// Both configs readable initialized current-version structures, graph
/// initialized readable bytes, out writable/disjoint.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_vulkan_fence_session_open(
    runtime: RuntimeId,
    adapter_index: usize,
    max_resident_word_bytes: u64,
    graph: *const u8,
    graph_len: usize,
    config: *const crate::TypedSessionConfig,
    fence: *const FenceConfig,
    out: *mut SessionId,
) -> Status {
    unsafe {
        open_typed_fence_session(
            runtime,
            adapter_index,
            max_resident_word_bytes,
            graph,
            graph_len,
            config,
            fence,
            out,
            false,
        )
    }
}
/// Explicit bounded-window signed native session. Completed dead value
/// backing is retired between native windows; no fallback to CPU or the
/// complete-issue API. The existing FenceInfo records actual issue waits
/// and retirement with the same ABI-v1 layout.
/// # Safety
/// Both configs readable initialized current-version structures, graph
/// initialized readable bytes, out writable/disjoint.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_vulkan_fence_windowed_session_open(
    runtime: RuntimeId,
    adapter_index: usize,
    max_resident_word_bytes: u64,
    graph: *const u8,
    graph_len: usize,
    config: *const crate::TypedSessionConfig,
    fence: *const FenceConfig,
    out: *mut SessionId,
) -> Status {
    unsafe {
        open_typed_fence_session(
            runtime,
            adapter_index,
            max_resident_word_bytes,
            graph,
            graph_len,
            config,
            fence,
            out,
            true,
        )
    }
}
#[allow(clippy::too_many_arguments)]
unsafe fn open_typed_fence_session(
    runtime: RuntimeId,
    adapter_index: usize,
    max_resident_word_bytes: u64,
    graph: *const u8,
    graph_len: usize,
    config: *const crate::TypedSessionConfig,
    fence: *const FenceConfig,
    out: *mut SessionId,
    windowed: bool,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        if unsafe { read(config.cast::<usize>()) }? != size_of::<crate::TypedSessionConfig>()
            || unsafe { read(fence.cast::<usize>()) }? != size_of::<FenceConfig>()
        {
            return Err(err(ABI_MISMATCH, "typed native fence config size mismatch"));
        }
        let config = unsafe { read(config) }?;
        let fence = unsafe { read(fence) }?;
        let limits = aixr_runtime::NativeFenceLimits {
            max_events: fence.max_events,
            max_pending_submissions: fence.max_pending_submissions,
            max_retained_readback_bytes: fence.max_retained_readback_bytes,
        };
        let b = bridge::get(runtime)?;
        let id = unsafe {
            with_bytes(graph, graph_len, b.config().max_graph_bytes, |g| {
                b.open_typed_vulkan_fence(
                    g,
                    config,
                    adapter_index,
                    max_resident_word_bytes,
                    limits,
                    windowed,
                )
            })
        }?;
        unsafe { write(out, id) }
    })
}
/// Read exact typed native fence trace from an owned signed typed result.
/// Non-fence and CPU results return NO_RESULT.
/// # Safety
/// out writable current-size FenceInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_result_native_fence_info(
    result: ResultId,
    out: *mut FenceInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = bridge::typed_result(result)?;
        let t = r
            .report
            .vulkan
            .as_ref()
            .ok_or_else(|| err(NO_RESULT, "not a typed Vulkan result"))?;
        let f = t
            .native_fence
            .as_ref()
            .ok_or_else(|| err(NO_RESULT, "not a signed native fence result"))?;
        unsafe {
            write(
                out,
                info_from_trace(
                    f,
                    t.context_index,
                    t.context_job_id,
                    t.tensor_upload_bytes,
                    t.parameter_upload_bytes,
                    t.download_bytes,
                ),
            )
        }
    })
}

/// Register one terminal callback on a submitted typed CPU/Vulkan job.
/// Reserved jobs must be queued before registering.
/// # Safety
/// Same callback/user lifetime and non-unwind contract as floating callback.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_typed_job_set_completion_callback(
    id: RuntimeId,
    session: SessionId,
    job: JobId,
    callback: Option<unsafe extern "C" fn(JobId, u32, Status, *mut c_void)>,
    user: *mut c_void,
) -> Status {
    boundary(|| {
        let callback = callback.ok_or_else(|| err(INVALID, "null completion function"))?;
        let user = user.expose_provenance();
        bridge::get(id)?.set_typed_completion_callback(session, job, move |s| {
            let (phase, failure) = match s.phase {
                aixr_runtime::TypedJobPhase::Succeeded => (SUCCEEDED, crate::OK),
                aixr_runtime::TypedJobPhase::Cancelled => (CANCELLED, crate::OK),
                aixr_runtime::TypedJobPhase::Failed => {
                    (FAILED, s.failure.map_or(INTERNAL, |e| Error::from(e).code))
                }
                _ => (FAILED, INTERNAL),
            };
            unsafe {
                callback(
                    job,
                    phase,
                    failure,
                    std::ptr::with_exposed_provenance_mut(user),
                );
            }
        })
    })
}
