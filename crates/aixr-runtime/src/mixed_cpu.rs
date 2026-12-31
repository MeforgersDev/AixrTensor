//! Native retained mixed CPU runtime with a unified logical byte reservation
//! for the actual shared weight cache, per-session reusable arena and owned
//! result payload. This is an opt-in CPU-specific runtime, not a provider
//! fallback or an emulation of the general Vulkan job dispatcher. Borrowed
//! inputs and graph/control metadata are independently bounded; reservations
//! are not operating-system RSS or allocator overhead measurements.
use aixr_cpu_opt::{CpuError, KernelPolicy, MixedRun, MixedSession, WeightCache};
pub use aixr_cpu_opt::{
    GraphStorage, GraphValue, GraphWeight, LinearPostOp, MixedEvidence, MixedGraph, MixedLimits,
    MixedOp, MixedOutput, WeightCacheLimits, WeightCacheStats, WeightFormat, WeightHandle,
    WeightSource,
};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard, TryLockError,
    },
    time::Duration,
};

type Result<T> = std::result::Result<T, CpuError>;
fn bad(s: &str) -> CpuError {
    CpuError::InvalidConfig(s.into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(CpuError::Overflow)
}
static RUNTIME_IDS: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy)]
pub struct MixedHostConfig {
    /// Maximum owned cache/arena/retained-result payload reservation.
    pub owned_payload_bytes: usize,
    pub weight_cache: WeightCacheLimits,
    pub max_sessions: usize,
    pub max_inflight_jobs: usize,
    pub max_retained_results: usize,
}
impl Default for MixedHostConfig {
    fn default() -> Self {
        Self {
            owned_payload_bytes: 512 * 1024 * 1024,
            weight_cache: WeightCacheLimits::default(),
            max_sessions: 64,
            max_inflight_jobs: 64,
            max_retained_results: 64,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MixedHostStats {
    pub max_owned_payload_bytes: usize,
    pub reserved_cache_capacity_bytes: usize,
    pub reserved_arena_capacity_bytes: usize,
    pub reserved_session_count: usize,
    pub reserved_result_capacity_bytes: usize,
    pub result_count: usize,
    pub inflight_jobs: usize,
    pub current_reserved_bytes: usize,
    pub peak_reserved_bytes: usize,
    pub actual_weight_cache: Option<WeightCacheStats>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MixedSessionHandle {
    runtime: u64,
    session: u64,
}
#[derive(Debug, Clone, Copy)]
enum Kind {
    Arena,
    Result,
    Job,
}
struct Budget {
    config: MixedHostConfig,
    state: Mutex<MixedHostStats>,
}
impl Budget {
    fn lock(&self) -> Result<MutexGuard<'_, MixedHostStats>> {
        self.state
            .lock()
            .map_err(|_| bad("mixed runtime accounting lock poisoned"))
    }
    fn reserve(self: &Arc<Self>, kind: Kind, bytes: usize) -> Result<Reservation> {
        let mut s = self.lock()?;
        let total = add(s.current_reserved_bytes, bytes)?;
        if total > self.config.owned_payload_bytes {
            return Err(bad("mixed runtime shared owned payload budget"));
        }
        match kind {
            Kind::Arena => {
                if s.reserved_session_count >= self.config.max_sessions {
                    return Err(bad("mixed runtime session reservation count"));
                }
                s.reserved_arena_capacity_bytes = add(s.reserved_arena_capacity_bytes, bytes)?;
                s.reserved_session_count += 1;
            }
            Kind::Result => {
                if s.result_count >= self.config.max_retained_results {
                    return Err(bad("mixed runtime retained result count"));
                }
                s.reserved_result_capacity_bytes = add(s.reserved_result_capacity_bytes, bytes)?;
                s.result_count += 1;
            }
            Kind::Job => {
                if bytes != 0 || s.inflight_jobs >= self.config.max_inflight_jobs {
                    return Err(bad("mixed runtime inflight count"));
                }
                s.inflight_jobs += 1;
            }
        }
        s.current_reserved_bytes = total;
        s.peak_reserved_bytes = s.peak_reserved_bytes.max(total);
        Ok(Reservation {
            budget: self.clone(),
            kind,
            bytes,
        })
    }
}
struct Reservation {
    budget: Arc<Budget>,
    kind: Kind,
    bytes: usize,
}
impl Reservation {
    /// Actual result capacity replaces pre-admitted result cap once known.
    fn shrink_result(&mut self, actual: usize) -> Result<()> {
        if !matches!(self.kind, Kind::Result) || actual > self.bytes {
            return Err(bad("mixed runtime result exceeded reservation"));
        }
        let released = self.bytes - actual;
        let mut s = self.budget.lock()?;
        s.reserved_result_capacity_bytes -= released;
        s.current_reserved_bytes -= released;
        self.bytes = actual;
        Ok(())
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if let Ok(mut s) = self.budget.state.lock() {
            match self.kind {
                Kind::Arena => {
                    s.reserved_session_count -= 1;
                    s.reserved_arena_capacity_bytes -= self.bytes;
                }
                Kind::Result => {
                    s.result_count -= 1;
                    s.reserved_result_capacity_bytes -= self.bytes;
                }
                Kind::Job => {
                    s.inflight_jobs -= 1;
                }
            }
            s.current_reserved_bytes -= self.bytes;
        }
    }
}
struct Session {
    execution: Mutex<MixedSession>,
    output_cap: usize,
    _arena: Reservation,
}
/// Owned result remains charged to the runtime budget even after session or
/// runtime closes. Accessors borrow results; cloning output into independently
/// managed caller allocations is explicit outside the runtime accounting.
pub struct MixedHostResult {
    report: MixedRun,
    _reservation: Reservation,
}
impl MixedHostResult {
    pub fn outputs(&self) -> &[MixedOutput] {
        &self.report.outputs
    }
    pub fn evidence(&self) -> MixedEvidence {
        self.report.evidence
    }
    /// Live budget snapshot survives runtime destruction through result lease.
    pub fn retained_budget(&self) -> Result<MixedHostStats> {
        Ok(*self._reservation.budget.lock()?)
    }
}
#[derive(Default)]
struct Registry {
    next: u64,
    sessions: BTreeMap<u64, Arc<Session>>,
}

pub struct MixedHostRuntime {
    id: u64,
    weights: WeightCache,
    budget: Arc<Budget>,
    registry: Mutex<Registry>,
}
impl MixedHostRuntime {
    pub fn new(config: MixedHostConfig) -> Result<Self> {
        if config.weight_cache.payload_bytes > config.owned_payload_bytes
            || config.max_sessions == 0
            || config.max_inflight_jobs == 0
            || config.max_retained_results == 0
        {
            return Err(bad("mixed runtime config limits"));
        }
        let id = RUNTIME_IDS
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| CpuError::Overflow)?;
        let weights = WeightCache::new(config.weight_cache)?;
        let reserved = config.weight_cache.payload_bytes;
        let budget = Arc::new(Budget {
            config,
            state: Mutex::new(MixedHostStats {
                max_owned_payload_bytes: config.owned_payload_bytes,
                reserved_cache_capacity_bytes: reserved,
                current_reserved_bytes: reserved,
                peak_reserved_bytes: reserved,
                ..Default::default()
            }),
        });
        Ok(Self {
            id,
            weights,
            budget,
            registry: Mutex::new(Registry::default()),
        })
    }
    fn registry(&self) -> Result<MutexGuard<'_, Registry>> {
        self.registry
            .lock()
            .map_err(|_| bad("mixed runtime session registry poisoned"))
    }
    pub fn publish_weight(
        &self,
        identity: u64,
        version: u64,
        source: WeightSource<'_>,
        policy: KernelPolicy,
    ) -> Result<WeightHandle> {
        self.weights.publish(identity, version, source, policy)
    }
    pub fn purge_idle_weights(&self) -> Result<usize> {
        self.weights.purge_idle()
    }
    pub fn open_session(
        &self,
        graph: MixedGraph,
        limits: MixedLimits,
    ) -> Result<MixedSessionHandle> {
        let execution = MixedSession::new(graph, limits)?;
        let reservation = self
            .budget
            .reserve(Kind::Arena, limits.arena_capacity_bytes)?;
        let session = Arc::new(Session {
            execution: Mutex::new(execution),
            output_cap: limits.output_capacity_bytes,
            _arena: reservation,
        });
        let mut r = self.registry()?;
        let id = r.next.checked_add(1).ok_or(CpuError::Overflow)?;
        r.next = id;
        r.sessions.insert(id, session);
        Ok(MixedSessionHandle {
            runtime: self.id,
            session: id,
        })
    }
    fn get(&self, h: MixedSessionHandle) -> Result<Arc<Session>> {
        if h.runtime != self.id {
            return Err(bad("foreign mixed runtime session"));
        }
        self.registry()?
            .sessions
            .get(&h.session)
            .cloned()
            .ok_or_else(|| bad("stale mixed runtime session"))
    }
    pub fn close_session(&self, h: MixedSessionHandle) -> Result<()> {
        if h.runtime != self.id {
            return Err(bad("foreign mixed runtime session"));
        }
        let old = self
            .registry()?
            .sessions
            .remove(&h.session)
            .ok_or_else(|| bad("stale mixed runtime session"))?;
        drop(old);
        // Active operations that acquired the session beforehand hold its
        // arena and reservation until completion, no use-after-close.
        Ok(())
    }
    pub fn run(
        &self,
        h: MixedSessionHandle,
        rows: usize,
        feeds: &[&[u8]],
        weights: &[WeightHandle],
        cancel: &AtomicBool,
    ) -> Result<MixedHostResult> {
        if cancel.load(Ordering::Acquire) {
            return Err(CpuError::Cancelled);
        }
        let session = self.get(h)?;
        let _job = self.budget.reserve(Kind::Job, 0)?;
        let mut reservation = self.budget.reserve(Kind::Result, session.output_cap)?;
        // A session runs serially, but others share the same immutable pack
        // cache and global budget. Cancelled waiters do not block forever.
        let mut execution = loop {
            if cancel.load(Ordering::Acquire) {
                return Err(CpuError::Cancelled);
            }
            match session.execution.try_lock() {
                Ok(x) => break x,
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(1)),
                Err(TryLockError::Poisoned(_)) => {
                    return Err(bad("mixed runtime session poisoned"))
                }
            }
        };
        let report = execution.run(&self.weights, rows, feeds, weights, || {
            cancel.load(Ordering::Acquire)
        })?;
        reservation.shrink_result(report.evidence.output_capacity_bytes)?;
        Ok(MixedHostResult {
            report,
            _reservation: reservation,
        })
    }
    pub fn stats(&self) -> Result<MixedHostStats> {
        let mut s = *self.budget.lock()?;
        s.actual_weight_cache = Some(self.weights.stats()?);
        Ok(s)
    }
}
impl Drop for MixedHostRuntime {
    fn drop(&mut self) {
        // No public borrowed weight leases; runtime cannot drop during an
        // executing method. Release cache's reserved bytes, and session
        // reservations are released by each registry's Session Arc.
        if let Ok(mut s) = self.budget.state.lock() {
            s.current_reserved_bytes -= s.reserved_cache_capacity_bytes;
            s.reserved_cache_capacity_bytes = 0;
        }
    }
}
