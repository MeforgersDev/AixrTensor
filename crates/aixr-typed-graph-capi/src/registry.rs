use crate::{
    error::*,
    session::{OwnedResult, Session},
};
use aixr_typed_graph::CancellationToken;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, OnceLock},
};
const TOKEN_NAMESPACE: u64 = 0xA104_0000_0000_0000;
const TOKEN_LOCAL_BITS: u32 = 24;
const TOKEN_LOCAL_MASK: u64 = (1 << TOKEN_LOCAL_BITS) - 1;
macro_rules! token {
    ($t:ident) => {
        #[repr(C)]
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
        pub struct $t {
            pub token: u64,
        }
    };
}
token!(Context);
token!(SessionHandle);
token!(ResultHandle);
token!(RequestHandle);
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub sessions: usize,
    pub results: usize,
    pub charged_bytes: usize,
    pub budget_bytes: usize,
}
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct AdmissionStats {
    pub active_c_calls: usize,
    pub reserved_result_bytes: usize,
    pub inflight_jobs: usize,
    pub inflight_logical_bytes: usize,
    pub peak_inflight_jobs: usize,
    pub peak_inflight_logical_bytes: usize,
    pub admitted_jobs: u64,
    pub successful_jobs: u64,
    pub failed_jobs: u64,
    pub cancelled_jobs: u64,
    pub rejected_capacity: u64,
    pub rejected_input: u64,
    pub cancelled_before_admission: u64,
    pub worker_submitted: usize,
    pub worker_completed_snapshot: usize,
    pub worker_panicked: usize,
    pub worker_peak_queued: usize,
    pub per_job_native_graph_bytes: usize,
    pub per_job_external_input_bytes: usize,
    pub per_job_output_bytes: usize,
    pub per_job_total_bytes: usize,
}
struct Entry {
    session: Arc<Session>,
    active: usize,
}
#[derive(PartialEq, Eq)]
enum RequestState {
    Ready,
    Active,
    Done,
}
struct Request {
    owner: u64,
    state: RequestState,
    cancel: CancellationToken,
}
pub struct Scope {
    sessions: HashMap<u64, Entry>,
    results: HashMap<u64, OwnedResult>,
    requests: HashMap<u64, Request>,
    used: usize,
    budget: usize,
    next: u64,
    active: usize,
    reserved: usize,
}
pub struct Registry {
    scopes: HashMap<u64, Scope>,
    next: u64,
}
static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
pub fn lock() -> Result<MutexGuard<'static, Registry>> {
    REG.get_or_init(|| {
        Mutex::new(Registry {
            scopes: HashMap::new(),
            next: 1,
        })
    })
    .lock()
    .map_err(|_| Failure::new(INTERNAL, "typed graph registry poisoned"))
}
fn invalid() -> Failure {
    Failure::new(
        INVALID_HANDLE,
        "invalid, stale, wrong-kind or foreign token",
    )
}
fn limit() -> Failure {
    Failure::new(LIMIT, "registry descriptor or byte limit")
}
fn busy() -> Failure {
    Failure::new(BUSY, "active request prevents operation")
}
impl Registry {
    pub fn open(&mut self, budget: usize) -> Result<Context> {
        if self.scopes.len() >= 8
            || budget == 0
            || budget > 256 * 1024 * 1024
            || self.next > TOKEN_LOCAL_MASK
        {
            return Err(limit());
        }
        let id = TOKEN_NAMESPACE | (self.next << TOKEN_LOCAL_BITS);
        self.next += 1;
        self.scopes.insert(
            id,
            Scope {
                sessions: HashMap::new(),
                results: HashMap::new(),
                requests: HashMap::new(),
                used: 0,
                budget,
                next: 1,
                active: 0,
                reserved: 0,
            },
        );
        Ok(Context { token: id })
    }
    pub fn close(&mut self, c: Context) -> Result<Scope> {
        if self.scope(c)?.active != 0 {
            return Err(busy());
        }
        self.scopes.remove(&c.token).ok_or_else(invalid)
    }
    pub fn scope(&mut self, c: Context) -> Result<&mut Scope> {
        self.scopes.get_mut(&c.token).ok_or_else(invalid)
    }
    pub fn compile(&mut self, c: Context, bytes: &[u8]) -> Result<SessionHandle> {
        if self
            .scopes
            .values()
            .map(|s| s.sessions.len())
            .sum::<usize>()
            >= 64
        {
            return Err(limit());
        }
        self.scope(c)?.compile(c, bytes)
    }
    pub fn begin(
        &mut self,
        c: Context,
        h: SessionHandle,
        request: Option<RequestHandle>,
    ) -> Result<RunPermit> {
        if self.scopes.values().map(|s| s.active).sum::<usize>() >= 32 {
            return Err(limit());
        }
        self.scope(c)?.begin(c, h, request)
    }
}
impl Scope {
    fn reserve(&self, n: usize) -> Result<()> {
        if self
            .used
            .checked_add(self.reserved)
            .and_then(|v| v.checked_add(n))
            .is_none_or(|v| v > self.budget)
            || self.next > TOKEN_LOCAL_MASK
        {
            return Err(limit());
        }
        Ok(())
    }
    fn id(&mut self, c: Context) -> u64 {
        let id = c.token | self.next;
        self.next += 1;
        id
    }
    fn compile(&mut self, c: Context, bytes: &[u8]) -> Result<SessionHandle> {
        if self.sessions.len() >= 64 {
            return Err(limit());
        }
        self.reserve(bytes.len())?;
        let v = Session::compile(bytes, self.budget - self.used - self.reserved - bytes.len())?;
        self.reserve(v.charge)?;
        let id = self.id(c);
        self.used += v.charge;
        self.sessions.insert(
            id,
            Entry {
                session: Arc::new(v),
                active: 0,
            },
        );
        Ok(SessionHandle { token: id })
    }
    fn entry(&self, h: SessionHandle) -> Result<&Entry> {
        self.sessions.get(&h.token).ok_or_else(invalid)
    }
    pub fn drop_session(&mut self, h: SessionHandle) -> Result<Arc<Session>> {
        if self.entry(h)?.active != 0 {
            return Err(busy());
        }
        let v = self.sessions.remove(&h.token).ok_or_else(invalid)?;
        self.used -= v.session.charge;
        self.requests.retain(|_, r| r.owner != h.token);
        Ok(v.session)
    }
    pub fn request_create(&mut self, c: Context, h: SessionHandle) -> Result<RequestHandle> {
        self.entry(h)?;
        if self.requests.len() >= 256 {
            return Err(limit());
        }
        self.reserve(0)?;
        let id = self.id(c);
        self.requests.insert(
            id,
            Request {
                owner: h.token,
                state: RequestState::Ready,
                cancel: CancellationToken::new(),
            },
        );
        Ok(RequestHandle { token: id })
    }
    pub fn request_cancel(&self, h: RequestHandle) -> Result<()> {
        let r = self.requests.get(&h.token).ok_or_else(invalid)?;
        if r.state == RequestState::Done {
            return Err(Failure::new(INVALID_ARGUMENT, "request already terminal"));
        }
        r.cancel.cancel();
        Ok(())
    }
    pub fn request_release(&mut self, h: RequestHandle) -> Result<()> {
        if self.requests.get(&h.token).ok_or_else(invalid)?.state == RequestState::Active {
            return Err(busy());
        }
        self.requests.remove(&h.token);
        Ok(())
    }
    fn begin(
        &mut self,
        c: Context,
        h: SessionHandle,
        request: Option<RequestHandle>,
    ) -> Result<RunPermit> {
        let e = self.entry(h)?;
        if e.active >= 8 || self.results.len() + self.active >= 256 {
            return Err(limit());
        }
        let s = e.session.clone();
        self.reserve(s.result_charge)?;
        let cancel = if let Some(hd) = request {
            let r = self.requests.get_mut(&hd.token).ok_or_else(invalid)?;
            if r.owner != h.token {
                return Err(invalid());
            }
            if r.state != RequestState::Ready {
                return Err(Failure::new(INVALID_ARGUMENT, "request already consumed"));
            }
            r.state = RequestState::Active;
            r.cancel.clone()
        } else {
            CancellationToken::new()
        };
        // Reserve monotonic result ID at admission. A failed run burns an ID,
        // never a token or result charge; future creates cannot exhaust ID before publication.
        let id = self.id(c);
        self.active += 1;
        self.reserved += s.result_charge;
        self.sessions
            .get_mut(&h.token)
            .expect("checked entry")
            .active += 1;
        Ok(RunPermit {
            context: c,
            session_handle: h,
            session: s,
            request,
            cancel,
            id,
            finished: false,
        })
    }
    fn end(&mut self, p: &RunPermit) {
        self.active -= 1;
        self.reserved -= p.session.result_charge;
        self.sessions
            .get_mut(&p.session_handle.token)
            .expect("active entry")
            .active -= 1;
        if let Some(h) = p.request {
            self.requests
                .get_mut(&h.token)
                .expect("active request")
                .state = RequestState::Done
        }
    }
    pub fn result(&self, h: ResultHandle) -> Result<&OwnedResult> {
        self.results.get(&h.token).ok_or_else(invalid)
    }
    pub fn drop_result(&mut self, h: ResultHandle) -> Result<()> {
        let v = self.results.remove(&h.token).ok_or_else(invalid)?;
        self.used -= v.charge;
        Ok(())
    }
    pub fn stats(&self) -> Stats {
        Stats {
            sessions: self.sessions.len(),
            results: self.results.len(),
            charged_bytes: self.used,
            budget_bytes: self.budget,
        }
    }
    pub fn admission(&self, h: SessionHandle) -> Result<AdmissionStats> {
        let e = self.entry(h)?;
        let s = e.session.worker.stats();
        let r = e.session.worker.reservation();
        Ok(AdmissionStats {
            active_c_calls: e.active,
            reserved_result_bytes: e.active * e.session.result_charge,
            inflight_jobs: s.inflight_jobs,
            inflight_logical_bytes: s.inflight_logical_bytes,
            peak_inflight_jobs: s.peak_inflight_jobs,
            peak_inflight_logical_bytes: s.peak_inflight_logical_bytes,
            admitted_jobs: s.admitted_jobs,
            successful_jobs: s.successful_jobs,
            failed_jobs: s.failed_jobs,
            cancelled_jobs: s.cancelled_jobs,
            rejected_capacity: s.rejected_capacity,
            rejected_input: s.rejected_input,
            cancelled_before_admission: s.cancelled_before_admission,
            worker_submitted: s.worker_submitted,
            worker_completed_snapshot: s.worker_completed_snapshot,
            worker_panicked: s.worker_panicked,
            worker_peak_queued: s.worker_peak_queued,
            per_job_native_graph_bytes: r.native_graph_bytes,
            per_job_external_input_bytes: r.external_input_bytes,
            per_job_output_bytes: r.output_bytes,
            per_job_total_bytes: r.total_bytes,
        })
    }
}
pub struct RunPermit {
    context: Context,
    session_handle: SessionHandle,
    pub session: Arc<Session>,
    request: Option<RequestHandle>,
    pub cancel: CancellationToken,
    id: u64,
    finished: bool,
}
impl RunPermit {
    pub fn publish(mut self, value: OwnedResult) -> Result<ResultHandle> {
        let mut g = lock()?;
        let s = g.scope(self.context)?;
        if self.cancel.is_cancelled() {
            return Err(Failure::new(
                CANCELLED,
                "cancelled before C result publication",
            ));
        }
        if value.charge != self.session.result_charge {
            return Err(Failure::new(
                INTERNAL,
                "result differs from reserved charge",
            ));
        }
        s.end(&self);
        s.used += value.charge;
        s.results.insert(self.id, value);
        self.finished = true;
        Ok(ResultHandle { token: self.id })
    }
}
impl Drop for RunPermit {
    fn drop(&mut self) {
        if !self.finished {
            if let Ok(mut g) = lock() {
                if let Ok(s) = g.scope(self.context) {
                    s.end(self)
                }
            }
        }
    }
}

#[cfg(test)]
mod namespace_boundary_tests {
    use super::*;
    #[test]
    fn final_scope_and_reserved_id_cannot_wrap() {
        let mut registry = Registry {
            scopes: HashMap::new(),
            next: TOKEN_LOCAL_MASK,
        };
        let c = registry.open(4096).unwrap();
        assert_eq!(
            c.token,
            TOKEN_NAMESPACE | (TOKEN_LOCAL_MASK << TOKEN_LOCAL_BITS)
        );
        let scope = registry.scope(c).unwrap();
        scope.next = TOKEN_LOCAL_MASK;
        scope.reserve(0).unwrap();
        assert_eq!(scope.id(c), TOKEN_NAMESPACE | 0x0000_FFFF_FFFF_FFFF);
        assert!(scope.reserve(0).is_err());
        registry.close(c).unwrap();
        assert!(registry.open(4096).is_err());
    }
}
