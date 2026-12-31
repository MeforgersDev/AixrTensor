//! Synchronous typed native CPU graph C ABI. All foreign memory validity is a
//! caller obligation; owned session/result tokens never expose process addresses.
#![allow(clippy::missing_safety_doc)]
mod error;
mod pointers;
mod registry;
mod session;
pub use error::*;
use registry::lock;
pub use registry::{AdmissionStats, Context, RequestHandle, ResultHandle, SessionHandle, Stats};
use session::{copy_data, kind, GRAPH_CAP, INPUT_CAP};
use std::ffi::c_void;
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct ResultInfo {
    pub outputs: usize,
    pub executed_nodes: usize,
    pub validated_logical_bytes: usize,
    pub fallback_used: u32,
}
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct OutputInfo {
    pub dtype: u32,
    pub rank: usize,
    pub elements: usize,
    pub bytes: usize,
}
#[no_mangle]
pub extern "C" fn aixr_tgraph_abi_version() -> u32 {
    1
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_last_error(
    dst: *mut u8,
    capacity: usize,
    required: *mut usize,
) -> Status {
    query(|| {
        let mut v = last().message.into_bytes();
        v.push(0);
        unsafe { pointers::copy_output(&v, dst, capacity, required) }
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_context_create(budget: usize, out: *mut Context) -> Status {
    boundary(|| {
        pointers::validate(out, 1)?;
        let c = lock()?.open(budget)?;
        unsafe { pointers::write_one(out, c) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_tgraph_context_release(c: Context) -> Status {
    boundary(|| {
        let old = lock()?.close(c)?;
        drop(old);
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_context_stats(c: Context, out: *mut Stats) -> Status {
    boundary(|| unsafe { pointers::write_one(out, lock()?.scope(c)?.stats()) })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_session_create(
    c: Context,
    device: u32,
    graph: *const u8,
    len: usize,
    out: *mut SessionHandle,
) -> Status {
    boundary(|| {
        if device != 1 {
            return Err(Failure::new(
                UNSUPPORTED,
                "only native typed CPU device 1 is supported",
            ));
        }
        if len > GRAPH_CAP || len == 0 {
            return Err(Failure::new(LIMIT, "graph size outside bounds"));
        }
        pointers::validate(out, 1)?;
        let mut g = lock()?;
        let bytes = unsafe { pointers::copy_input(graph, len)? };
        let h = g.compile(c, &bytes)?;
        unsafe { pointers::write_one(out, h) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_tgraph_session_release(c: Context, h: SessionHandle) -> Status {
    boundary(|| {
        let old = lock()?.scope(c)?.drop_session(h)?;
        drop(old);
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_run(
    c: Context,
    h: SessionHandle,
    input: *const u8,
    len: usize,
    out: *mut ResultHandle,
) -> Status {
    boundary(|| run(c, h, None, input, len, u64::MAX, out))
}
#[no_mangle]
pub extern "C" fn aixr_tgraph_result_release(c: Context, h: ResultHandle) -> Status {
    boundary(|| lock()?.scope(c)?.drop_result(h))
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_result_info(
    c: Context,
    h: ResultHandle,
    out: *mut ResultInfo,
) -> Status {
    boundary(|| {
        let mut g = lock()?;
        let r = g.scope(c)?.result(h)?;
        unsafe {
            pointers::write_one(
                out,
                ResultInfo {
                    outputs: r.names.len(),
                    executed_nodes: r.report.executed_nodes,
                    validated_logical_bytes: r.report.validated_logical_bytes,
                    fallback_used: u32::from(r.report.fallback_used),
                },
            )
        }
    })
}
fn text_copy(s: &str, dst: *mut u8, capacity: usize, required: *mut usize) -> Result<()> {
    let mut v = s.as_bytes().to_vec();
    v.push(0);
    unsafe { pointers::copy_output(&v, dst, capacity, required) }
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_result_device(
    c: Context,
    h: ResultHandle,
    dst: *mut u8,
    capacity: usize,
    required: *mut usize,
) -> Status {
    boundary(|| {
        let mut g = lock()?;
        text_copy(
            g.scope(c)?.result(h)?.report.device,
            dst,
            capacity,
            required,
        )
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_output_name(
    c: Context,
    h: ResultHandle,
    index: usize,
    dst: *mut u8,
    capacity: usize,
    required: *mut usize,
) -> Status {
    boundary(|| {
        let mut g = lock()?;
        let (name, _) = g.scope(c)?.result(h)?.output(index)?;
        text_copy(name, dst, capacity, required)
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_output_info(
    c: Context,
    h: ResultHandle,
    index: usize,
    out: *mut OutputInfo,
) -> Status {
    boundary(|| {
        let mut g = lock()?;
        let (_, v) = g.scope(c)?.result(h)?.output(index)?;
        unsafe {
            pointers::write_one(
                out,
                OutputInfo {
                    dtype: kind(v.data.dtype()),
                    rank: v.shape.len(),
                    elements: v.data.len(),
                    bytes: v
                        .data
                        .len()
                        .checked_mul(v.data.dtype().bytes())
                        .ok_or_else(|| Failure::new(OVERFLOW, "output byte overflow"))?,
                },
            )
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_output_shape(
    c: Context,
    h: ResultHandle,
    index: usize,
    dst: *mut usize,
    capacity: usize,
    required: *mut usize,
) -> Status {
    boundary(|| {
        let mut g = lock()?;
        let (_, v) = g.scope(c)?.result(h)?.output(index)?;
        unsafe { pointers::copy_output(&v.shape, dst, capacity, required) }
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_output_read(
    c: Context,
    h: ResultHandle,
    index: usize,
    dtype: u32,
    dst: *mut c_void,
    capacity: usize,
    required: *mut usize,
) -> Status {
    boundary(|| {
        let mut g = lock()?;
        let (_, v) = g.scope(c)?.result(h)?.output(index)?;
        copy_data(&v.data, dtype, dst, capacity, required)
    })
}

/// Synchronous request, started by the calling C thread. The request token
/// is one-shot and allows another thread to cancel while the caller waits.
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_request_create(
    c: Context,
    h: SessionHandle,
    out: *mut RequestHandle,
) -> Status {
    boundary(|| {
        pointers::validate(out, 1)?;
        let r = lock()?.scope(c)?.request_create(c, h)?;
        unsafe { pointers::write_one(out, r) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_tgraph_request_cancel(c: Context, h: RequestHandle) -> Status {
    boundary(|| lock()?.scope(c)?.request_cancel(h))
}
#[no_mangle]
pub extern "C" fn aixr_tgraph_request_release(c: Context, h: RequestHandle) -> Status {
    boundary(|| lock()?.scope(c)?.request_release(h))
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_run_request(
    c: Context,
    h: SessionHandle,
    r: RequestHandle,
    input: *const u8,
    len: usize,
    timeout_ms: u64,
    out: *mut ResultHandle,
) -> Status {
    boundary(|| run(c, h, Some(r), input, len, timeout_ms, out))
}
fn run(
    c: Context,
    h: SessionHandle,
    r: Option<RequestHandle>,
    input: *const u8,
    len: usize,
    timeout_ms: u64,
    out: *mut ResultHandle,
) -> Result<()> {
    if len > INPUT_CAP || len == 0 {
        return Err(Failure::new(LIMIT, "input size outside bounds"));
    }
    if timeout_ms != u64::MAX && timeout_ms > 86_400_000 {
        return Err(Failure::new(INVALID_ARGUMENT, "timeout exceeds one day"));
    }
    pointers::validate(out, 1)?;
    pointers::validate(input, len)?;
    let permit = lock()?.begin(c, h, r)?;
    // The registry is unlocked. Permit reserves the future result bytes,
    // prevents release of active session/context and keeps workers alive.
    let execute = || {
        let bytes = unsafe { pointers::copy_input(input, len)? };
        permit.session.run(&bytes, &permit.cancel)
    };
    let v = if timeout_ms == u64::MAX {
        execute()?
    } else if timeout_ms == 0 {
        permit.cancel.cancel();
        // Native worker's cancellation check observes token before admission.
        let _ = execute();
        return Err(Failure::new(TIMEOUT, "zero timeout"));
    } else {
        use std::{
            sync::{
                atomic::{AtomicBool, Ordering},
                mpsc,
            },
            time::{Duration, Instant},
        };
        let timed_out = AtomicBool::new(false);
        let deadline = Instant::now()
            .checked_add(Duration::from_millis(timeout_ms))
            .ok_or_else(|| Failure::new(OVERFLOW, "deadline overflow"))?;
        let result = std::thread::scope(|scope| {
            let (done, rx) = mpsc::channel::<()>();
            let token = permit.cancel.clone();
            let flag = &timed_out;
            let timer = std::thread::Builder::new()
                .name("aixr-tgraph-deadline".into())
                .spawn_scoped(scope, move || {
                    if matches!(
                        rx.recv_timeout(deadline.saturating_duration_since(Instant::now())),
                        Err(mpsc::RecvTimeoutError::Timeout)
                    ) {
                        flag.store(true, Ordering::Release);
                        token.cancel();
                    }
                })
                .map_err(|e| Failure::new(INTERNAL, e.to_string()))?;
            let result = execute();
            if Instant::now() >= deadline {
                timed_out.store(true, Ordering::Release);
                permit.cancel.cancel();
            }
            let _ = done.send(());
            let _ = timer.join();
            result
        });
        if timed_out.load(Ordering::Acquire) {
            return Err(Failure::new(
                TIMEOUT,
                "deadline elapsed; cancellation drained",
            ));
        }
        result?
    };
    let handle = permit.publish(v)?;
    unsafe { pointers::write_one(out, handle) }
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_session_admission(
    c: Context,
    h: SessionHandle,
    out: *mut AdmissionStats,
) -> Status {
    boundary(|| unsafe { pointers::write_one(out, lock()?.scope(c)?.admission(h)?) })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_tgraph_result_worker(
    c: Context,
    h: ResultHandle,
    job_id: *mut u64,
    worker: *mut u8,
    capacity: usize,
    required: *mut usize,
) -> Status {
    boundary(|| {
        pointers::validate(job_id, 1)?;
        let mut g = lock()?;
        let r = g.scope(c)?.result(h)?;
        text_copy(&r.worker_thread, worker, capacity, required)?;
        unsafe { pointers::write_one(job_id, r.native_job_id) }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panic_contained() {
        assert_eq!(boundary(|| panic!("panic injection")), PANIC)
    }
}
