//! Bounded registry of owning session/result tokens. No Rust allocation addresses
//! exposed to C. Session snapshots remain owned across concurrent release.
use crate::{
    error::*,
    session::{GraphResult, Session},
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard, OnceLock},
};
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SessionId {
    pub token: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ResultId {
    pub token: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegistryInfo {
    pub sessions: usize,
    pub results: usize,
    pub inflight: usize,
    pub reserved_sessions: usize,
    pub reserved_results: usize,
    pub logical_charge_bytes: usize,
}
const MAX_SESSIONS: usize = 64;
const TOKEN_NAMESPACE: u64 = 0xA103_0000_0000_0000;
const TOKEN_LOCAL_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;
const MAX_RESULTS: usize = 256;
const MAX_INFLIGHT: usize = 8;
const MAX_BYTES: usize = 512 * 1024 * 1024;
#[derive(Default)]
struct Registry {
    sessions: BTreeMap<SessionId, Arc<Session>>,
    results: BTreeMap<ResultId, Arc<GraphResult>>,
    next: u64,
    stats: RegistryInfo,
}
fn lock() -> MutexGuard<'static, Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| {
        Mutex::new(Registry {
            next: 1,
            ..Registry::default()
        })
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}
#[derive(Clone, Copy)]
pub enum PermitKind {
    Session,
    Result,
}
pub struct Permit {
    kind: PermitKind,
    active: bool,
}
impl Permit {
    pub fn begin(kind: PermitKind) -> Result<Self> {
        let mut r = lock();
        if r.stats.inflight >= MAX_INFLIGHT {
            return Err(err(BUSY, "global graph operation limit reached"));
        }
        match kind {
            PermitKind::Session => {
                if r.stats.sessions + r.stats.reserved_sessions >= MAX_SESSIONS {
                    return Err(err(LIMIT, "session registry limit"));
                }
                r.stats.reserved_sessions += 1;
            }
            PermitKind::Result => {
                if r.stats.results + r.stats.reserved_results >= MAX_RESULTS {
                    return Err(err(LIMIT, "result registry limit"));
                }
                r.stats.reserved_results += 1;
            }
        }
        r.stats.inflight += 1;
        Ok(Self { kind, active: true })
    }
    fn settle(&mut self, r: &mut Registry) {
        match self.kind {
            PermitKind::Session => r.stats.reserved_sessions -= 1,
            PermitKind::Result => r.stats.reserved_results -= 1,
        }
        r.stats.inflight -= 1;
        self.active = false;
    }
    fn next(r: &mut Registry, kind: u64) -> Result<u64> {
        let n = r
            .next
            .checked_mul(2)
            .and_then(|v| v.checked_add(kind))
            .filter(|v| *v <= TOKEN_LOCAL_MASK)
            .ok_or_else(|| err(OVERFLOW, "graph token space exhausted"))?;
        r.next = r
            .next
            .checked_add(1)
            .ok_or_else(|| err(OVERFLOW, "graph token space exhausted"))?;
        Ok(TOKEN_NAMESPACE | n)
    }
    pub fn publish_session(mut self, value: Session) -> Result<SessionId> {
        if !matches!(self.kind, PermitKind::Session) {
            return Err(err(INTERNAL, "wrong permit kind"));
        }
        let charge = value.info.registered_logical_charge;
        let mut r = lock();
        if charge > MAX_BYTES - r.stats.logical_charge_bytes {
            return Err(err(LIMIT, "registered logical byte quota exceeded"));
        }
        let id = SessionId {
            token: Self::next(&mut r, 0)?,
        };
        r.sessions.insert(id, Arc::new(value));
        r.stats.sessions += 1;
        r.stats.logical_charge_bytes += charge;
        self.settle(&mut r);
        Ok(id)
    }
    pub fn publish_result(mut self, value: GraphResult) -> Result<ResultId> {
        if !matches!(self.kind, PermitKind::Result) {
            return Err(err(INTERNAL, "wrong permit kind"));
        }
        let charge = value.logical_charge()?;
        let mut r = lock();
        if charge > MAX_BYTES - r.stats.logical_charge_bytes {
            return Err(err(LIMIT, "registered logical byte quota exceeded"));
        }
        let id = ResultId {
            token: Self::next(&mut r, 1)?,
        };
        r.results.insert(id, Arc::new(value));
        r.stats.results += 1;
        r.stats.logical_charge_bytes += charge;
        self.settle(&mut r);
        Ok(id)
    }
}
impl Drop for Permit {
    fn drop(&mut self) {
        if self.active {
            let mut r = lock();
            self.settle(&mut r);
        }
    }
}
pub fn session(id: SessionId) -> Result<Arc<Session>> {
    lock()
        .sessions
        .get(&id)
        .cloned()
        .ok_or_else(|| err(HANDLE, "invalid or stale graph session"))
}
pub fn result(id: ResultId) -> Result<Arc<GraphResult>> {
    lock()
        .results
        .get(&id)
        .cloned()
        .ok_or_else(|| err(HANDLE, "invalid or stale graph result"))
}
pub fn release_session(id: SessionId) -> Result<()> {
    let mut r = lock();
    let s = r
        .sessions
        .remove(&id)
        .ok_or_else(|| err(HANDLE, "invalid or stale graph session"))?;
    r.stats.sessions -= 1;
    r.stats.logical_charge_bytes -= s.info.registered_logical_charge;
    drop(r);
    drop(s);
    Ok(())
}
pub fn release_result(id: ResultId) -> Result<()> {
    let mut r = lock();
    let s = r
        .results
        .remove(&id)
        .ok_or_else(|| err(HANDLE, "invalid or stale graph result"))?;
    r.stats.results -= 1;
    r.stats.logical_charge_bytes -= s.logical_charge()?;
    drop(r);
    drop(s);
    Ok(())
}
pub fn info() -> RegistryInfo {
    lock().stats
}

#[cfg(test)]
mod namespace_boundary_tests {
    use super::*;
    #[test]
    fn last_graph_token_is_namespaced_and_exhaustion_is_sticky() {
        let mut registry = Registry {
            next: TOKEN_LOCAL_MASK / 2,
            ..Registry::default()
        };
        assert_eq!(
            Permit::next(&mut registry, 1).unwrap(),
            TOKEN_NAMESPACE | TOKEN_LOCAL_MASK
        );
        assert!(Permit::next(&mut registry, 1).is_err());
        assert!(Permit::next(&mut registry, 0).is_err());
    }
}
