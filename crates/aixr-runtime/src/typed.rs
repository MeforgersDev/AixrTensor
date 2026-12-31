//! Typed CPU admission records owned by the Runtime scheduler. The actual
//! reusable graph executor is aixr_typed_graph::TypedSession.
use crate::{DeviceId, SessionId};
use aixr_memory::Reservation;
use aixr_typed_graph::{CancellationToken, TypedSession};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypedJobId {
    pub(crate) runtime: u64,
    pub(crate) session: u64,
    pub(crate) seq: u64,
}
impl TypedJobId {
    pub fn runtime_id(self) -> u64 {
        self.runtime
    }
    pub fn sequence(self) -> u64 {
        self.seq
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedJobPhase {
    Reserved,
    Running,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypedJobStatus {
    pub id: TypedJobId,
    pub device: DeviceId,
    pub phase: TypedJobPhase,
    pub cancel_requested: bool,
}
#[derive(Debug)]
pub struct TypedRuntimeReport {
    pub id: TypedJobId,
    pub device: DeviceId,
    pub report: aixr_typed_graph::JobReport,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TypedRuntimeStats {
    pub sessions: usize,
    pub closed_draining_sessions: usize,
    pub reserved: usize,
    pub running: usize,
    pub worker_threads: usize,
    pub reserved_logical_bytes: usize,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
}
pub(crate) struct TypedOwner {
    pub executor: Arc<TypedSession>,
    pub workers: usize,
}
pub(crate) struct TypedJob {
    pub phase: TypedJobPhase,
    pub cancel: CancellationToken,
    pub logical_bytes: usize,
    pub _reservation: Reservation,
}
#[derive(Default)]
pub(crate) struct TypedState {
    pub owners: BTreeMap<SessionId, TypedOwner>,
    pub jobs: BTreeMap<TypedJobId, TypedJob>,
    pub next_job: u64,
    pub retiring_workers: usize,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
}
impl TypedState {
    pub fn count(&self, owner: SessionId) -> usize {
        self.jobs.keys().filter(|j| j.session == owner.seq).count()
    }
    pub fn workers(&self) -> usize {
        self.retiring_workers + self.owners.values().map(|v| v.workers).sum::<usize>()
    }
    pub fn running(&self) -> usize {
        self.jobs
            .values()
            .filter(|j| j.phase == TypedJobPhase::Running)
            .count()
    }
}
