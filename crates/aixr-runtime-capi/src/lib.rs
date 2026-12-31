#![deny(unsafe_op_in_unsafe_fn)]
//! Native async CPU runtime C ABI. Uses the actual aixr-runtime worker queue,
//! bounded host staging and graph dispatch. The bridge does not create fake
//! background jobs or return success for unsupported devices.
mod bridge;
mod cpu_abi;
mod error;
mod fence_abi;
mod pointers;
mod typed_abi;
mod types;
use aixr_graph::schema::FloatType;
pub use cpu_abi::*;
use error::{boundary, err, query};
pub use error::{
    Status, ABI_MISMATCH, ALREADY_TAKEN, BOUNDS, BUSY, DTYPE, EXECUTION, FOREIGN, HANDLE, INTERNAL,
    INVALID, LIMIT, MEMORY, NOT_TERMINAL, NO_RESULT, NULL, OK, OVERFLOW, PANIC, PARSE, SHUTDOWN,
    TIMEOUT, TOO_SMALL, UNSUPPORTED, VALIDATION,
};
pub use fence_abi::*;
use pointers::{copy_out, prepare_out, read, validate, with_bytes, write};
use std::{ffi::c_char, time::Duration};
pub use typed_abi::*;
pub use types::*;

#[no_mangle]
pub extern "C" fn aixr_async_abi_version() -> u32 {
    0x0001_0000
}
#[no_mangle]
pub extern "C" fn aixr_async_last_error_code() -> Status {
    std::panic::catch_unwind(|| error::last().map_or(OK, |e| e.code)).unwrap_or(PANIC)
}
/// Copy thread-local diagnostic including NUL; this query does not clear it.
///
/// # Safety
/// out and needed are writable disjoint ranges for given counts.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_last_error_message(
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    query(|| {
        let mut b = error::last().map_or_else(Vec::new, |e| e.message.into_bytes());
        b.iter_mut().filter(|b| **b == 0).for_each(|b| *b = b'?');
        b.push(0);
        unsafe { copy_out(&b, out.cast(), capacity, needed) }
    })
}
/// Populate bounded default native CPU configuration.
///
/// # Safety
/// out points to valid writable Config.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_config_default(out: *mut Config) -> Status {
    boundary(|| unsafe { write(out, Config::default()) })
}
/// Start the actual bounded CPU worker runtime. Null config means defaults.
///
/// # Safety
/// Non-null config points to readable current-version Config; out writable and disjoint.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_runtime_create(
    config: *const Config,
    out: *mut RuntimeId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let config = if config.is_null() {
            Config::default()
        } else {
            if unsafe { read(config.cast::<usize>()) }? != std::mem::size_of::<Config>() {
                return Err(err(ABI_MISMATCH, "runtime config size mismatch"));
            }
            unsafe { read(config) }?
        };
        let id = bridge::create(config)?;
        unsafe { write(out, id) }
    })
}
/// Destroy runtime token, cancel outstanding session jobs and join workers.
/// Existing taken results remain owned independently.
#[no_mangle]
pub extern "C" fn aixr_async_runtime_destroy(id: RuntimeId) -> Status {
    boundary(|| bridge::destroy(id))
}
/// Query native worker counts and host-pool accounting.
///
/// # Safety
/// out valid writable RuntimeInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_runtime_info(id: RuntimeId, out: *mut RuntimeInfo) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let b = bridge::get(id)?;
        unsafe { write(out, b.info()) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_async_runtime_validate_accounting(id: RuntimeId) -> Status {
    boundary(|| bridge::get(id)?.validate_accounting())
}
/// Release only idle host-pool cache and return bytes purged.
///
/// # Safety
/// out valid writable size_t.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_runtime_purge(id: RuntimeId, out: *mut usize) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let n = bridge::get(id)?.purge();
        unsafe { write(out, n) }
    })
}
/// Pause queued dispatch, not active native arithmetic.
#[no_mangle]
pub extern "C" fn aixr_async_runtime_pause(id: RuntimeId) -> Status {
    boundary(|| bridge::get(id)?.pause())
}
#[no_mangle]
pub extern "C" fn aixr_async_runtime_resume(id: RuntimeId) -> Status {
    boundary(|| bridge::get(id)?.resume())
}
/// Open an actual runtime session.
///
/// # Safety
/// out valid writable session token object.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_session_open(id: RuntimeId, out: *mut SessionId) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let s = bridge::get(id)?.open()?;
        unsafe { write(out, s) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_async_session_close(id: RuntimeId, session: SessionId) -> Status {
    boundary(|| bridge::get(id)?.close(session))
}
/// Parse bounded graph JSON/typed inputs synchronously, then submit a real
/// native CPU worker job; graph and input memory are not retained by borrowing.
///
/// # Safety
/// graph and input readable initialized byte arrays for explicit lengths,
/// out valid writable token storage disjoint from inputs.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_submit(
    id: RuntimeId,
    session: SessionId,
    backend: u32,
    graph: *const u8,
    graph_len: usize,
    format: u32,
    input: *const u8,
    input_len: usize,
    out: *mut JobId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        if backend != CPU {
            return Err(err(
                UNSUPPORTED,
                "only explicit native CPU device supported",
            ));
        }
        let b = bridge::get(id)?;
        let c = b.config();
        let job = unsafe {
            with_bytes(graph, graph_len, c.max_graph_bytes, |g| {
                with_bytes(input, input_len, c.max_input_bytes, |x| {
                    b.submit(session, backend, g, format, x)
                })
            })
        }?;
        unsafe { write(out, job) }
    })
}
/// Query actual native job phase (including failed/cancelled terminal outcomes).
///
/// # Safety
/// out valid writable JobInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_job_poll(
    id: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut JobInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let s = bridge::get(id)?.poll(session, job)?;
        unsafe { write(out, JobInfo::try_from(&s)?) }
    })
}
/// Wait for terminal phase, bounded by timeout in milliseconds. Timeout leaves
/// output unchanged; it is not cancellation. Does not lock out concurrent cancel.
///
/// # Safety
/// out valid writable JobInfo for duration of call.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_job_wait(
    id: RuntimeId,
    session: SessionId,
    job: JobId,
    timeout_ms: u64,
    out: *mut JobInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let s = bridge::get(id)?.wait(session, job, Duration::from_millis(timeout_ms))?;
        unsafe { write(out, JobInfo::try_from(&s)?) }
    })
}
/// Request actual cancellation; returns queued-cancelled, running-requested,
/// or already-terminal. Running native execution only cancels cooperatively.
///
/// # Safety
/// out valid writable u32 cancellation outcome.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_job_cancel(
    id: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut u32,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let c = bridge::get(id)?.cancel(session, job)?;
        unsafe { write(out, c) }
    })
}
/// Copy terminal execution diagnostic (NUL-inclusive). Empty for nonfailed phase.
///
/// # Safety
/// out and needed writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_job_error(
    id: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let state = bridge::get(id)?.poll(session, job)?;
        let mut text = if let aixr_runtime::JobPhase::Failed(e) = state.phase {
            e.to_string().into_bytes()
        } else {
            Vec::new()
        };
        text.iter_mut().filter(|b| **b == 0).for_each(|b| *b = b'?');
        text.push(0);
        unsafe { copy_out(&text, out.cast(), capacity, needed) }
    })
}
/// Transfer exactly once an independent owning result for a successful job.
/// Native event resources remain until job release or session close.
///
/// # Safety
/// out valid writable result token storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_job_take_result(
    id: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut ResultId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = bridge::get(id)?.take_result(session, job)?;
        unsafe { write(out, r) }
    })
}
/// Release native terminal job and its native output handles; existing result
/// token independently retains shared pooled backing. Nonterminal release fails.
#[no_mangle]
pub extern "C" fn aixr_async_job_release(id: RuntimeId, session: SessionId, job: JobId) -> Status {
    boundary(|| bridge::get(id)?.release_job(session, job))
}
#[no_mangle]
pub extern "C" fn aixr_async_result_release(id: ResultId) -> Status {
    boundary(|| bridge::release_result(id))
}
/// Query final native execution trace summary from the independently owned result.
///
/// # Safety
/// out writable JobInfo; result token need not have a live runtime/session token.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_result_info(id: ResultId, out: *mut JobInfo) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = bridge::result(id)?;
        let info = JobInfo::try_from(&r.status)?;
        if info.output_count != r.count() {
            return Err(err(INTERNAL, "result count differs from native report"));
        }
        unsafe { write(out, info) }
    })
}
/// Query actual native pooled output metadata in graph declaration order.
///
/// # Safety
/// out writable OutputInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_result_output_info(
    id: ResultId,
    index: usize,
    out: *mut OutputInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = bridge::result(id)?;
        unsafe { write(out, r.info(index)?) }
    })
}
/// Copy NUL-terminated output name.
///
/// # Safety
/// out and needed valid writable nonoverlapping ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_result_output_name(
    id: ResultId,
    index: usize,
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = bridge::result(id)?;
        let mut name = r.name(index)?.as_bytes().to_vec();
        name.push(0);
        unsafe { copy_out(&name, out.cast(), capacity, needed) }
    })
}
/// Copy output logical dimensions.
///
/// # Safety
/// out and needed valid writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_result_output_shape(
    id: ResultId,
    index: usize,
    out: *mut usize,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = bridge::result(id)?;
        unsafe { copy_out(r.tensor(index)?.shape(), out, capacity, needed) }
    })
}
macro_rules! read_typed {
    ($name:ident,$ty:ty,$dt:expr,$size:literal) => {
        /// Exact native pooled output dtype, copy and decode little-endian storage.
        ///
        /// # Safety
        /// out and needed valid writable disjoint ranges.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            id: ResultId,
            index: usize,
            out: *mut $ty,
            capacity: usize,
            needed: *mut usize,
        ) -> Status {
            boundary(|| {
                let r = bridge::result(id)?;
                let tensor = r.tensor(index)?;
                if tensor.dtype() != $dt {
                    return Err(err(DTYPE, "requested dtype differs from native output"));
                }
                let (values, tail) = tensor.as_bytes().as_chunks::<$size>();
                if !tail.is_empty() {
                    return Err(err(INTERNAL, "native output truncated"));
                }
                if !unsafe { prepare_out(values.len(), out, capacity, needed) }? {
                    return Ok(());
                }
                for (i, value) in values.iter().enumerate() {
                    unsafe { out.add(i).write(<$ty>::from_le_bytes(*value)) };
                }
                Ok(())
            })
        }
    };
}
read_typed!(aixr_async_result_read_f32, f32, FloatType::F32, 4);
read_typed!(aixr_async_result_read_f64, f64, FloatType::F64, 8);
/// Query an actual completed CPU node's host wall timing.
///
/// # Safety
/// out valid writable NodeInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_result_node_info(
    id: ResultId,
    index: usize,
    out: *mut NodeInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = bridge::result(id)?;
        let node = r
            .status
            .trace
            .nodes
            .get(index)
            .ok_or_else(|| err(BOUNDS, "trace node index out of range"))?;
        unsafe { write(out, NodeInfo::try_from(node)?) }
    })
}
/// Copy actual native trace node string (1=id, 2=operation, 3=backend,
/// 4=device, 5=timing scope), NUL-inclusive.
///
/// # Safety
/// out and needed valid writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_result_node_string(
    id: ResultId,
    index: usize,
    field: u32,
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = bridge::result(id)?;
        let n = r
            .status
            .trace
            .nodes
            .get(index)
            .ok_or_else(|| err(BOUNDS, "trace node index out of range"))?;
        let s = match field {
            1 => n.id.as_str(),
            2 => n.operation,
            3 => n.backend,
            4 => n.device.as_str(),
            5 => n.timing_scope,
            _ => return Err(err(INVALID, "unknown trace string field")),
        };
        let mut text = s.as_bytes().to_vec();
        text.push(0);
        unsafe { copy_out(&text, out.cast(), capacity, needed) }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panic_boundary_contained_and_next_call_works() {
        assert_eq!(boundary(|| panic!("explicit test fault")), PANIC);
        assert_eq!(aixr_async_last_error_code(), PANIC);
        assert_eq!(boundary(|| Ok(())), OK);
        assert_eq!(aixr_async_last_error_code(), OK);
    }
}
