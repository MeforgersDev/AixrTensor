//! Native managed input/output request binding. Prepare validates typed ports,
//! owns input/byte argument and reserves destination geometry. A native worker
//! executes the same compiled callable, then commits destination only on
//! success and at a cancellation-linearized boundary.
use crate::{
    c_api::{boundary, DlHandle, Status},
    callable::{prepare, CallArg, PreparedCall},
    error::{err, ErrorKind as K, Result},
    pointers,
    retained::{lookup, OutputReservation},
    ImportLimits,
};
use std::{
    collections::BTreeMap,
    sync::{atomic::AtomicU64, Arc, Condvar, Mutex, OnceLock},
    time::Duration,
};

pub const PREPARED: u32 = 1;
pub const RUNNING: u32 = 2;
pub const SUCCEEDED: u32 = 3;
pub const FAILED: u32 = 4;
pub const CANCELLED: u32 = 5;
const MAX_JOBS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PortArg {
    pub port: u32,
    pub reserved: u32,
    pub arg: CallArg,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OutputPort {
    pub handle: DlHandle,
    pub version: u64,
    pub shape: *const usize,
    pub strides: *const i64,
    pub rank: usize,
    pub offset: u64,
}
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RequestInfo {
    pub phase: u32,
    pub error: i32,
    pub output_version: u64,
}

struct Work {
    call: PreparedCall,
    output: OutputReservation,
}
struct State {
    info: RequestInfo,
    work: Option<Work>,
    cancel: bool,
    worker: Option<std::thread::JoinHandle<()>>,
}
struct Job {
    state: Mutex<State>,
    cv: Condvar,
}
type Jobs = BTreeMap<DlHandle, Arc<Job>>;
fn jobs() -> &'static Mutex<Jobs> {
    static JOBS: OnceLock<Mutex<Jobs>> = OnceLock::new();
    JOBS.get_or_init(|| Mutex::new(BTreeMap::new()))
}
static NEXT: AtomicU64 = AtomicU64::new(1);
fn job(h: DlHandle) -> Result<Arc<Job>> {
    jobs()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&h)
        .cloned()
        .ok_or_else(|| err(K::InvalidHandle, "unknown request handle"))
}
fn terminal(phase: u32) -> bool {
    matches!(phase, SUCCEEDED | FAILED | CANCELLED)
}
fn admit(work: Work) -> Result<DlHandle> {
    let mut entries = jobs().lock().unwrap_or_else(|e| e.into_inner());
    if entries.len() >= MAX_JOBS {
        return Err(err(K::Limit, "native request count cap"));
    }
    let h = crate::epoch::allocate(0xD1A2_0000_0000_0000, &NEXT)?;
    entries.insert(
        h,
        Arc::new(Job {
            state: Mutex::new(State {
                info: RequestInfo {
                    phase: PREPARED,
                    error: 0,
                    output_version: 0,
                },
                work: Some(work),
                cancel: false,
                worker: None,
            }),
            cv: Condvar::new(),
        }),
    );
    Ok(h)
}
/// # Safety
/// Valid port array, readable byte mask and output geometry arrays; out
/// disjoint writable slot. Foreign owners follow managed import contract.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_request_prepare(
    id: u32,
    ports: *const PortArg,
    count: usize,
    output: *const OutputPort,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        if count != 4 {
            return Err(err(K::InvalidData, "request needs four ports"));
        }
        let ports = unsafe { pointers::copy(ports, count) }?;
        let mut ordered = [None; 4];
        for port in ports {
            if port.reserved != 0 || port.port >= 4 || ordered[port.port as usize].is_some() {
                return Err(err(K::InvalidData, "duplicate or unknown port identity"));
            }
            ordered[port.port as usize] = Some(port.arg);
        }
        let args = ordered.map(|a| a.expect("four unique validated ports"));
        let call = unsafe { prepare(id, &args) }?;
        let output = unsafe { pointers::read(output) }?;
        if output.rank > aixr_core::MAX_RANK {
            return Err(err(K::InvalidRank, "output rank cap"));
        }
        let shape = unsafe { pointers::copy(output.shape, output.rank) }?;
        let strides = unsafe { pointers::copy(output.strides, output.rank) }?;
        if shape != call.shape() {
            return Err(err(
                K::InvalidShape,
                "output port shape differs from callable result",
            ));
        }
        let binding = lookup(output.handle)?;
        let output = binding.reserve_output(
            output.version,
            call.dtype(),
            &shape,
            &strides,
            output.offset,
            ImportLimits::default(),
        )?;
        let h = admit(Work { call, output })?;
        unsafe { pointers::write(out, h) }
    })
}
fn run(j: Arc<Job>, mut work: Work) {
    let computed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.call.run()))
        .unwrap_or_else(|_| Err(err(K::Panic, "native request panic")));
    // Serialize cancellation with actual output mutation. No foreign owner
    // callback while holding the job lock: work ownership drops after unlock.
    let mut state = j.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.cancel {
        state.info.phase = CANCELLED;
    } else {
        match computed.and_then(|native| work.output.commit(&native, ImportLimits::default())) {
            Ok(v) => {
                state.info.phase = SUCCEEDED;
                state.info.output_version = v;
            }
            Err(e) => {
                state.info.phase = FAILED;
                state.info.error = e.kind as i32;
            }
        }
    }
    // Drop output reservation before publishing terminal visibility, but
    // release managed input after unlocking to allow reentrant producer callbacks.
    let Work { call, mut output } = work;
    output.unpin();
    j.cv.notify_all();
    drop(state);
    drop(output);
    drop(call);
}
#[no_mangle]
pub extern "C" fn aixr_dlpack_request_start(h: DlHandle) -> Status {
    boundary(|| {
        let j = job(h)?;
        let mut state = j.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.info.phase != PREPARED {
            return Err(err(K::InvalidHandle, "request not prepared"));
        }
        let work = state
            .work
            .take()
            .ok_or_else(|| err(K::InvalidHandle, "request work missing"))?;
        state.info.phase = RUNNING;
        // Keep work in an Arc slot so an OS thread-creation failure does not
        // destroy owner while the job mutex is held.
        let slot = Arc::new(Mutex::new(Some(work)));
        let thread_slot = slot.clone();
        let worker = j.clone();
        let launched = std::thread::Builder::new()
            .name("aixr-managed-port".into())
            .spawn(move || {
                let work = thread_slot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .expect("single worker");
                run(worker, work);
            });
        match launched {
            Ok(worker) => state.worker = Some(worker),
            Err(_) => {
                state.info.phase = FAILED;
                state.info.error = K::Allocation as i32;
                let mut work = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(w) = work.as_mut() {
                    w.output.unpin();
                }
                j.cv.notify_all();
                drop(state);
                drop(work);
                return Err(err(K::Allocation, "request thread launch failed"));
            }
        }
        Ok(())
    })
}
#[no_mangle]
pub extern "C" fn aixr_dlpack_request_cancel(h: DlHandle) -> Status {
    boundary(|| {
        let j = job(h)?;
        let mut state = j.state.lock().unwrap_or_else(|e| e.into_inner());
        let work = if state.info.phase == PREPARED {
            state.info.phase = CANCELLED;
            let work = state.work.take();
            // Release destination reservation before publishing terminal.
            let mut work = work;
            if let Some(w) = work.as_mut() {
                w.output.unpin();
            }
            j.cv.notify_all();
            work
        } else if state.info.phase == RUNNING {
            state.cancel = true;
            None
        } else {
            return Err(err(K::InvalidHandle, "request already terminal"));
        };
        drop(state);
        drop(work);
        Ok(())
    })
}
/// # Safety
/// Writable result slot. Timeout is milliseconds; 0 performs a poll.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_request_wait(
    h: DlHandle,
    timeout_ms: u32,
    out: *mut RequestInfo,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let j = job(h)?;
        let state = j.state.lock().unwrap_or_else(|e| e.into_inner());
        let (state, _) =
            j.cv.wait_timeout_while(state, Duration::from_millis(timeout_ms.into()), |s| {
                !terminal(s.info.phase)
            })
            .unwrap_or_else(|e| e.into_inner());
        unsafe { pointers::write(out, state.info) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_dlpack_request_release(h: DlHandle) -> Status {
    boundary(|| {
        let j = job(h)?;
        let mut state = j.state.lock().unwrap_or_else(|e| e.into_inner());
        if !terminal(state.info.phase) {
            return Err(err(K::InvalidHandle, "request not terminal"));
        }
        let entry = jobs()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&h)
            .ok_or_else(|| err(K::InvalidHandle, "request already released"))?;
        let worker = state.worker.take();
        drop(state);
        drop(entry);
        drop(j);
        // Join outside locks so producer callbacks can reenter. A callback
        // on this very worker may release its own terminal request.
        if let Some(worker) = worker {
            if worker.thread().id() != std::thread::current().id() {
                worker
                    .join()
                    .map_err(|_| err(K::Panic, "request worker panicked"))?;
            }
        }
        Ok(())
    })
}
