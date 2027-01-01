#![deny(unsafe_op_in_unsafe_fn)]
//! C ABI for the native bounded asynchronous heterogeneous pipeline runtime.
//! No raw Rust object pointers cross the ABI. All opaque handles are scoped
//! monotonically allocated integers; JSON results are copied to caller memory.
use aixr_graph::schema::TensorSet;
use aixr_pipeline_runtime::{
    asynchronous::{
        AsyncPipelineRuntime, CancelResult, Completion, JobId, QueueError, QueueLimits, SessionId,
    },
    parse, PipelineLimits, VulkanRegistration,
};
use serde::{Deserialize, Serialize};
mod suballocation_abi;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    io::{self, Write},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard, OnceLock,
    },
    time::Duration,
};
pub use suballocation_abi::*;

pub const OK: i32 = 0;
pub const INVALID: i32 = 1;
pub const STALE: i32 = 2;
pub const FOREIGN: i32 = 3;
pub const BUSY: i32 = 4;
pub const TIMEOUT: i32 = 5;
pub const NOT_TERMINAL: i32 = 6;
pub const SHUTDOWN: i32 = 7;
pub const BUFFER_TOO_SMALL: i32 = 8;
pub const INTERNAL: i32 = 9;
const MAX_RUNTIMES: usize = 64;
const MAX_CONFIG_BYTES: usize = 64 * 1024;
const MAX_JSON_BYTES: usize = 128 * 1024 * 1024;
const MAX_LOGICAL_BYTES: usize = 1024 * 1024 * 1024;
const MAX_ERROR_BYTES: usize = 16 * 1024;

#[derive(Debug)]
struct Failure {
    status: i32,
    message: String,
}
type Result<T> = std::result::Result<T, Failure>;
fn fail(status: i32, message: impl Into<String>) -> Failure {
    Failure {
        status,
        message: message.into(),
    }
}
fn invalid(m: impl Into<String>) -> Failure {
    fail(INVALID, m)
}
fn internal(m: impl Into<String>) -> Failure {
    fail(INTERNAL, m)
}
fn queue(e: QueueError) -> Failure {
    let status = match e {
        QueueError::InvalidConfig(_) | QueueError::InvalidSubmission(_) => INVALID,
        QueueError::StaleJob | QueueError::StaleSession => STALE,
        QueueError::ForeignHandle => FOREIGN,
        QueueError::Busy { .. } => BUSY,
        QueueError::Timeout => TIMEOUT,
        QueueError::NotTerminal => NOT_TERMINAL,
        QueueError::Shutdown => SHUTDOWN,
        _ => INTERNAL,
    };
    fail(status, e.to_string())
}
thread_local! {static LAST_ERROR:RefCell<String>=const{RefCell::new(String::new())};}
fn set_error(message: &str) {
    let mut end = message.len().min(MAX_ERROR_BYTES);
    while !message.is_char_boundary(end) {
        end -= 1;
    }
    LAST_ERROR.with(|s| *s.borrow_mut() = message[..end].into());
}
fn ffi(f: impl FnOnce() -> Result<()>) -> i32 {
    set_error("");
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => {
            set_error(&e.message);
            e.status
        }
        Err(_) => {
            set_error("panic caught at C ABI boundary");
            INTERNAL
        }
    }
}
fn mutex<T>(m: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    m.lock().map_err(|_| internal("registry lock poisoned"))
}
const TOKEN_NAMESPACE: u64 = 0xA106_0000_0000_0000;
const TOKEN_LOCAL_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;
static NEXT: AtomicU64 = AtomicU64::new(1);
fn handle() -> Result<u64> {
    handle_from(&NEXT)
}
fn handle_from(counter: &AtomicU64) -> Result<u64> {
    loop {
        let x = counter.load(Ordering::Relaxed);
        if x > TOKEN_LOCAL_MASK {
            return Err(internal("opaque handle generation exhausted"));
        }
        let n = x
            .checked_add(1)
            .ok_or_else(|| internal("opaque handle overflow"))?;
        if counter
            .compare_exchange_weak(x, n, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Ok(TOKEN_NAMESPACE | x);
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    max_sessions: usize,
    max_jobs: usize,
    max_inflight: usize,
    max_session_inflight: usize,
    max_logical_bytes: usize,
    max_session_logical_bytes: usize,
    max_results: usize,
    max_result_logical_bytes: usize,
    devices: Vec<VulkanRegistration>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            max_sessions: 32,
            max_jobs: 64,
            max_inflight: 8,
            max_session_inflight: 4,
            max_logical_bytes: 64 << 20,
            max_session_logical_bytes: 64 << 20,
            max_results: 64,
            max_result_logical_bytes: 64 << 20,
            devices: vec![],
        }
    }
}
impl Config {
    fn limits(&self) -> Result<QueueLimits> {
        if self.max_sessions > 1024
            || self.max_jobs > 4096
            || self.max_inflight > 4096
            || self.max_session_inflight > 4096
            || self.max_results == 0
            || self.max_results > 4096
            || self.max_result_logical_bytes == 0
            || self.max_result_logical_bytes > MAX_LOGICAL_BYTES
            || self.max_logical_bytes > MAX_LOGICAL_BYTES
            || self.max_session_logical_bytes > MAX_LOGICAL_BYTES
        {
            return Err(invalid("C ABI hard count or logical-byte cap exceeded"));
        }
        Ok(QueueLimits {
            max_sessions: self.max_sessions,
            max_inflight: self.max_inflight,
            max_session_inflight: self.max_session_inflight,
            max_jobs: self.max_jobs,
            max_logical_bytes: self.max_logical_bytes,
            max_session_logical_bytes: self.max_session_logical_bytes,
        })
    }
}
struct ResultRecord {
    owner: u64,
    charge: usize,
    value: Arc<Completion>,
}
#[derive(Default)]
struct Handles {
    sessions: BTreeMap<u64, SessionId>,
    jobs: BTreeMap<u64, (u64, JobId)>,
    results: BTreeMap<u64, ResultRecord>,
    pending_results: usize,
    pending_charge: usize,
}
struct RuntimeRecord {
    inner: AsyncPipelineRuntime,
    limits: PipelineLimits,
    handles: Mutex<Handles>,
    max_results: usize,
    max_result_bytes: usize,
    closed: AtomicBool,
}
#[derive(Default)]
struct Registry {
    runtimes: BTreeMap<u64, Arc<RuntimeRecord>>,
    pending: usize,
}
fn registry() -> &'static Mutex<Registry> {
    static R: OnceLock<Mutex<Registry>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(Registry::default()))
}
struct Ticket(bool);
impl Ticket {
    fn reserve() -> Result<Self> {
        let mut r = mutex(registry())?;
        if r.runtimes.len() + r.pending >= MAX_RUNTIMES {
            return Err(fail(BUSY, "runtime count cap"));
        }
        r.pending += 1;
        Ok(Self(true))
    }
    fn publish(mut self, id: u64, runtime: Arc<RuntimeRecord>) -> Result<()> {
        let mut r = mutex(registry())?;
        r.pending -= 1;
        self.0 = false;
        r.runtimes.insert(id, runtime);
        Ok(())
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        if self.0 {
            if let Ok(mut r) = registry().lock() {
                r.pending -= 1;
            }
        }
    }
}
fn runtime(id: u64) -> Result<Arc<RuntimeRecord>> {
    let r = mutex(registry())?
        .runtimes
        .get(&id)
        .cloned()
        .ok_or_else(|| fail(STALE, "runtime handle invalid"))?;
    if r.closed.load(Ordering::Acquire) {
        return Err(fail(SHUTDOWN, "runtime destroyed"));
    }
    Ok(r)
}
fn session(r: &RuntimeRecord, s: u64) -> Result<SessionId> {
    mutex(&r.handles)?
        .sessions
        .get(&s)
        .copied()
        .ok_or_else(|| fail(STALE, "session handle invalid"))
}
fn job(r: &RuntimeRecord, s: u64, j: u64) -> Result<(SessionId, JobId)> {
    let h = mutex(&r.handles)?;
    let sid = *h
        .sessions
        .get(&s)
        .ok_or_else(|| fail(STALE, "session handle invalid"))?;
    let (owner, jid) = *h
        .jobs
        .get(&j)
        .ok_or_else(|| fail(STALE, "job handle invalid"))?;
    if owner != s {
        return Err(fail(FOREIGN, "job belongs to another session"));
    }
    Ok((sid, jid))
}
struct ResultReservation {
    r: Arc<RuntimeRecord>,
    owner: u64,
    charge: usize,
    id: u64,
    active: bool,
}
impl ResultReservation {
    fn new(r: Arc<RuntimeRecord>, owner: u64, charge: usize) -> Result<Self> {
        let id = handle()?;
        {
            let mut h = mutex(&r.handles)?;
            let n = h
                .results
                .len()
                .checked_add(h.pending_results)
                .ok_or_else(|| internal("result count overflow"))?;
            if n >= r.max_results {
                return Err(fail(BUSY, "owned result record limit"));
            }
            let used = h
                .results
                .values()
                .try_fold(h.pending_charge, |a, b| a.checked_add(b.charge))
                .ok_or_else(|| internal("result charge overflow"))?;
            if used
                .checked_add(charge)
                .is_none_or(|n| n > r.max_result_bytes)
            {
                return Err(fail(BUSY, "owned result logical-byte limit"));
            }
            h.pending_results += 1;
            h.pending_charge += charge;
        }
        Ok(Self {
            r,
            owner,
            charge,
            id,
            active: true,
        })
    }
    fn publish(mut self, completion: Completion, job_id: u64) -> Result<u64> {
        let mut h = mutex(&self.r.handles)?;
        h.pending_results -= 1;
        h.pending_charge -= self.charge;
        self.active = false;
        h.jobs.remove(&job_id);
        if self.r.closed.load(Ordering::Acquire) || !h.sessions.contains_key(&self.owner) {
            return Err(fail(STALE, "owner closed during result take"));
        }
        h.results.insert(
            self.id,
            ResultRecord {
                owner: self.owner,
                charge: self.charge,
                value: Arc::new(completion),
            },
        );
        Ok(self.id)
    }
}
impl Drop for ResultReservation {
    fn drop(&mut self) {
        if self.active {
            if let Ok(mut h) = self.r.handles.lock() {
                h.pending_results -= 1;
                h.pending_charge -= self.charge;
            }
        }
    }
}

unsafe fn input<'a>(data: *const u8, len: usize, limit: usize) -> Result<&'a [u8]> {
    if len > limit || len > isize::MAX as usize {
        return Err(invalid("caller JSON length exceeds cap"));
    }
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() {
        return Err(invalid("null input with nonzero length"));
    }
    // SAFETY: non-null, byte alignment, length bounded; C caller guarantees
    // a readable region of this length for the duration of the call.
    Ok(unsafe { slice::from_raw_parts(data, len) })
}
fn valid_out<T>(p: *mut T) -> Result<()> {
    if p.is_null() || !p.is_aligned() {
        return Err(invalid("null or unaligned output pointer"));
    }
    Ok(())
}
unsafe fn put<T>(out: *mut T, value: T) -> Result<()> {
    valid_out(out)?;
    // SAFETY: validated address/alignment; caller guarantees writable storage.
    unsafe { ptr::write(out, value) };
    Ok(())
}
struct Count {
    len: usize,
}
impl Write for Count {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.len = self
            .len
            .checked_add(bytes.len())
            .filter(|&n| n <= MAX_JSON_BYTES)
            .ok_or_else(|| io::Error::other("result JSON byte cap"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
/// Copy a JSON value into caller-owned memory. Two-pass sizing avoids a
/// second retained Rust allocation and guarantees short buffers are untouched.
unsafe fn copy_json<T: Serialize>(
    value: &T,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> Result<()> {
    valid_out(needed)?;
    let mut count = Count { len: 0 };
    serde_json::to_writer(&mut count, value).map_err(|e| fail(BUSY, e.to_string()))?;
    unsafe {
        put(needed, count.len)?;
    }
    if out.is_null() && capacity == 0 {
        return Ok(());
    }
    if out.is_null() || capacity > isize::MAX as usize {
        return Err(invalid("invalid copy destination"));
    }
    if capacity < count.len {
        return Err(fail(BUFFER_TOO_SMALL, "caller buffer too small"));
    }
    // SAFETY: exact counted length <= provided capacity; C caller owns writable
    // bytes disjoint from needed pointer and any input memory.
    let bytes = unsafe { slice::from_raw_parts_mut(out, count.len) };
    let mut writer = bytes;
    serde_json::to_writer(&mut writer, value)
        .map_err(|e| internal(format!("JSON second pass: {e}")))?;
    if !writer.is_empty() {
        return Err(internal("JSON sizing changed during copy"));
    }
    Ok(())
}

/// ABI version of this independent pipeline C interface.
#[no_mangle]
pub extern "C" fn aixr_pipeline_abi_version() -> u32 {
    1
}

/// # Safety
/// Config points to readable bytes of len (or NULL,0 for defaults).
/// out points to writable aligned u64 storage, disjoint from config.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_runtime_create(
    config: *const u8,
    len: usize,
    out: *mut u64,
) -> i32 {
    ffi(|| {
        unsafe {
            put(out, 0)?;
        }
        let b = unsafe { input(config, len, MAX_CONFIG_BYTES)? };
        let c: Config = if b.is_empty() {
            Config::default()
        } else {
            serde_json::from_slice(b).map_err(|e| invalid(e.to_string()))?
        };
        let q = c.limits()?;
        let ticket = Ticket::reserve()?;
        let id = handle()?;
        let limits = PipelineLimits::default();
        let inner = AsyncPipelineRuntime::open(&c.devices, limits.clone(), q).map_err(queue)?;
        let r = Arc::new(RuntimeRecord {
            inner,
            limits,
            handles: Mutex::new(Handles::default()),
            max_results: c.max_results,
            max_result_bytes: c.max_result_logical_bytes,
            closed: AtomicBool::new(false),
        });
        ticket.publish(id, r)?;
        unsafe { put(out, id) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_pipeline_runtime_destroy(id: u64) -> i32 {
    ffi(|| {
        let r = mutex(registry())?
            .runtimes
            .remove(&id)
            .ok_or_else(|| fail(STALE, "runtime handle invalid"))?;
        r.closed.store(true, Ordering::Release);
        r.inner.shutdown().map_err(queue)
    })
}
/// # Safety
/// out must point to writable aligned u64 storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_session_open(rid: u64, out: *mut u64) -> i32 {
    ffi(|| {
        unsafe {
            put(out, 0)?;
        }
        let r = runtime(rid)?;
        let h = handle()?;
        let sid = r.inner.open_session().map_err(queue)?;
        let mut records = mutex(&r.handles)?;
        if r.closed.load(Ordering::Acquire) {
            drop(records);
            let _ = r.inner.close_session(sid);
            return Err(fail(SHUTDOWN, "runtime destroyed while opening session"));
        }
        records.sessions.insert(h, sid);
        unsafe { put(out, h) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_pipeline_session_close(rid: u64, sid: u64) -> i32 {
    ffi(|| {
        let r = runtime(rid)?;
        let s = {
            let mut h = mutex(&r.handles)?;
            let s = h
                .sessions
                .remove(&sid)
                .ok_or_else(|| fail(STALE, "session handle invalid"))?;
            h.jobs.retain(|_, (owner, _)| *owner != sid);
            h.results.retain(|_, v| v.owner != sid);
            s
        };
        r.inner.close_session(s).map_err(queue)
    })
}
/// # Safety
/// Pipeline and input JSON pointers must be valid readable regions of their
/// given lengths. out must be writable, aligned and nonoverlapping.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_submit(
    rid: u64,
    sid: u64,
    pipeline: *const u8,
    pipeline_len: usize,
    inputs: *const u8,
    inputs_len: usize,
    out: *mut u64,
) -> i32 {
    ffi(|| {
        unsafe {
            put(out, 0)?;
        }
        let r = runtime(rid)?;
        let s = session(&r, sid)?;
        let p = parse(
            unsafe { input(pipeline, pipeline_len, r.limits.pipeline_file_bytes)? },
            &r.limits,
        )
        .map_err(|e| invalid(e.to_string()))?;
        let b = unsafe { input(inputs, inputs_len, r.limits.graph.input_file_bytes)? };
        let x: TensorSet = if b.is_empty() {
            TensorSet::new()
        } else {
            aixr_graph::io::parse_json_inputs(b, &r.limits.graph)
                .map_err(|e| invalid(e.to_string()))?
        };
        let h = handle()?;
        let j = r.inner.submit(s, p, x).map_err(queue)?;
        let mut records = mutex(&r.handles)?;
        if r.closed.load(Ordering::Acquire) || !records.sessions.contains_key(&sid) {
            drop(records);
            let _ = r.inner.cancel(s, j);
            return Err(fail(STALE, "session closed during submission"));
        }
        records.jobs.insert(h, (sid, j));
        unsafe { put(out, h) }
    })
}
/// # Safety
/// out is NULL/0 for size query, otherwise writable capacity bytes; needed
/// must point to writable aligned usize, disjoint from out.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_poll(
    rid: u64,
    sid: u64,
    jid: u64,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> i32 {
    ffi(|| {
        let r = runtime(rid)?;
        let (s, j) = job(&r, sid, jid)?;
        let status = r.inner.poll(s, j).map_err(queue)?;
        unsafe { copy_json(&status, out, capacity, needed) }
    })
}
/// # Safety
/// Same pointer contract as poll. No registry lock is held while waiting.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_wait(
    rid: u64,
    sid: u64,
    jid: u64,
    timeout_ms: u64,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> i32 {
    ffi(|| {
        let r = runtime(rid)?;
        let (s, j) = job(&r, sid, jid)?;
        let status = r
            .inner
            .wait(s, j, Duration::from_millis(timeout_ms))
            .map_err(queue)?;
        unsafe { copy_json(&status, out, capacity, needed) }
    })
}
/// # Safety
/// out must point to writable aligned u32; 1 queued cancelled, 2 requested
/// running cancellation, 3 already terminal.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_cancel(rid: u64, sid: u64, jid: u64, out: *mut u32) -> i32 {
    ffi(|| {
        unsafe {
            put(out, 0)?;
        }
        let r = runtime(rid)?;
        let (s, j) = job(&r, sid, jid)?;
        let result = match r.inner.cancel(s, j).map_err(queue)? {
            CancelResult::CancelledQueued => 1,
            CancelResult::RequestedRunning => 2,
            CancelResult::AlreadyTerminal => 3,
        };
        unsafe { put(out, result) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_pipeline_job_release(rid: u64, sid: u64, jid: u64) -> i32 {
    ffi(|| {
        let r = runtime(rid)?;
        let (s, j) = job(&r, sid, jid)?;
        r.inner.release(s, j).map_err(queue)?;
        mutex(&r.handles)?.jobs.remove(&jid);
        Ok(())
    })
}
/// # Safety
/// out must point to writable aligned u64. A successful take invalidates the
/// job handle and returns a separate session-owned immutable result handle.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_take(rid: u64, sid: u64, jid: u64, out: *mut u64) -> i32 {
    ffi(|| {
        unsafe {
            put(out, 0)?;
        }
        let r = runtime(rid)?;
        let (s, j) = job(&r, sid, jid)?;
        let status = r.inner.poll(s, j).map_err(queue)?;
        if !status.phase.is_terminal() {
            return Err(fail(NOT_TERMINAL, "job still queued/running"));
        }
        let reservation = ResultReservation::new(r.clone(), sid, status.charged_logical_bytes)?;
        let done = r.inner.take_result(s, j).map_err(queue)?;
        let h = reservation.publish(done, jid)?;
        unsafe { put(out, h) }
    })
}
/// # Safety
/// Same pointer contract as poll. Immutable JSON is copied into caller memory.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_result_copy(
    rid: u64,
    sid: u64,
    id: u64,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> i32 {
    ffi(|| {
        let r = runtime(rid)?;
        let value = {
            let h = mutex(&r.handles)?;
            if !h.sessions.contains_key(&sid) {
                return Err(fail(STALE, "session handle invalid"));
            }
            let v = h
                .results
                .get(&id)
                .ok_or_else(|| fail(STALE, "result handle invalid"))?;
            if v.owner != sid {
                return Err(fail(FOREIGN, "result belongs to another session"));
            }
            v.value.clone()
        };
        unsafe { copy_json(&*value, out, capacity, needed) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_pipeline_result_release(rid: u64, sid: u64, id: u64) -> i32 {
    ffi(|| {
        let r = runtime(rid)?;
        let mut h = mutex(&r.handles)?;
        if !h.sessions.contains_key(&sid) {
            return Err(fail(STALE, "session handle invalid"));
        }
        if h.results
            .get(&id)
            .ok_or_else(|| fail(STALE, "result handle invalid"))?
            .owner
            != sid
        {
            return Err(fail(FOREIGN, "result belongs to another session"));
        }
        h.results.remove(&id);
        Ok(())
    })
}
#[derive(Serialize)]
struct Stats<'a, T: Serialize> {
    queue: &'a T,
    owned_results: usize,
    owned_result_logical_bytes: usize,
    pending_results: usize,
}
/// # Safety
/// Same pointer contract as poll.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_stats(
    rid: u64,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> i32 {
    ffi(|| {
        let r = runtime(rid)?;
        let q = r.inner.stats().map_err(queue)?;
        let (count, bytes, pending) = {
            let h = mutex(&r.handles)?;
            (
                h.results.len(),
                h.results
                    .values()
                    .try_fold(0usize, |a, b| a.checked_add(b.charge))
                    .ok_or_else(|| internal("result bytes overflow"))?,
                h.pending_results,
            )
        };
        unsafe {
            copy_json(
                &Stats {
                    queue: &q,
                    owned_results: count,
                    owned_result_logical_bytes: bytes,
                    pending_results: pending,
                },
                out,
                capacity,
                needed,
            )
        }
    })
}
#[no_mangle]
pub extern "C" fn aixr_pipeline_pause(rid: u64) -> i32 {
    ffi(|| runtime(rid)?.inner.pause_dispatch().map_err(queue))
}
#[no_mangle]
pub extern "C" fn aixr_pipeline_resume(rid: u64) -> i32 {
    ffi(|| runtime(rid)?.inner.resume_dispatch().map_err(queue))
}
/// # Safety
/// Same pointer contract as poll. Copies UTF-8 error bytes without NUL;
/// does not erase the thread-local error during a size query or short copy.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_last_error(
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR.with(|s| {
            let b = s.borrow();
            unsafe {
                put(needed, b.len())?;
            }
            if out.is_null() && capacity == 0 {
                return Ok(());
            }
            if out.is_null() || capacity > isize::MAX as usize {
                return Err(invalid("invalid error buffer"));
            }
            if capacity < b.len() {
                return Err(fail(BUFFER_TOO_SMALL, "error buffer too small"));
            }
            unsafe {
                ptr::copy_nonoverlapping(b.as_ptr(), out, b.len());
            }
            Ok(())
        })
    })) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => e.status,
        Err(_) => INTERNAL,
    }
}

/// Fixed output of one explicit purge, never a side-effecting two-pass copy.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AixrPipelineStagingPurge {
    pub removed_bytes: u64,
    pub removed_allocations: u64,
}
/// Wait for the named native context's current graph job, then discard its
/// idle staging allocations. Does not cancel work or purge resident tensors.
/// # Safety
/// The device ID points to readable UTF-8 bytes for the call duration and
/// out points to a valid, writable aligned struct, nonoverlapping the input.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_purge_staging(
    rid: u64,
    device: *const u8,
    device_len: usize,
    out: *mut AixrPipelineStagingPurge,
) -> i32 {
    ffi(|| {
        valid_out(out)?;
        let id = std::str::from_utf8(unsafe { input(device, device_len, 256)? })
            .map_err(|_| invalid("device ID is not UTF-8"))?;
        if id.is_empty() {
            return Err(invalid("empty device ID"));
        }
        // Resolve runtime without holding registry or session-handle locks
        // across the native context wait.
        let r = runtime(rid)?;
        let p = r.inner.purge_staging_pool(id).map_err(queue)?;
        unsafe {
            put(
                out,
                AixrPipelineStagingPurge {
                    removed_bytes: p.removed_bytes,
                    removed_allocations: p.removed_allocations,
                },
            )
        }
    })
}

/// Native staging snapshots, independently locked per registered context.
/// This can wait for a current Vulkan stage; queue stats stay nonblocking.
/// # Safety
/// Same writable buffer contract as aixr_pipeline_stats. The JSON consists
/// of a list of snapshots in sorted device-ID order.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_staging_stats(
    rid: u64,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> i32 {
    ffi(|| {
        valid_out(needed)?;
        let r = runtime(rid)?;
        let snapshots = r.inner.staging_pool_stats().map_err(queue)?;
        unsafe { copy_json(&snapshots, out, capacity, needed) }
    })
}

/// Native device allocation cache stats. Locks contexts, not queue registry.
/// # Safety
/// Same pointer contract as aixr_pipeline_staging_stats.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_device_pool_stats(
    rid: u64,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> i32 {
    ffi(|| {
        valid_out(needed)?;
        let r = runtime(rid)?;
        let snapshots = r.inner.device_pool_stats().map_err(queue)?;
        unsafe { copy_json(&snapshots, out, capacity, needed) }
    })
}

/// Purge idle device allocations, not resident constants or active aliases.
/// # Safety
/// Same pointer contract as aixr_pipeline_purge_staging.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_purge_device_pool(
    rid: u64,
    device: *const u8,
    device_len: usize,
    out: *mut AixrPipelineStagingPurge,
) -> i32 {
    ffi(|| {
        valid_out(out)?;
        let id = std::str::from_utf8(unsafe { input(device, device_len, 256)? })
            .map_err(|_| invalid("device ID is not UTF-8"))?;
        if id.is_empty() {
            return Err(invalid("empty device ID"));
        }
        let r = runtime(rid)?;
        let p = r.inner.purge_device_pool(id).map_err(queue)?;
        unsafe {
            put(
                out,
                AixrPipelineStagingPurge {
                    removed_bytes: p.removed_bytes,
                    removed_allocations: p.removed_allocations,
                },
            )
        }
    })
}

#[cfg(test)]
mod namespace_boundary_tests {
    use super::*;
    #[test]
    fn final_pipeline_generation_never_wraps() {
        let counter = AtomicU64::new(TOKEN_LOCAL_MASK);
        assert_eq!(
            handle_from(&counter).unwrap(),
            TOKEN_NAMESPACE | TOKEN_LOCAL_MASK
        );
        assert!(handle_from(&counter).is_err());
    }
}
