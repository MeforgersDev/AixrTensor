//! Typed CPU ownership records for the shared Runtime dispatch queue.
//! Actual graph arithmetic remains in the persistent TypedSession CPU pools.
use crate::typed_executor::TypedExecutor;
use crate::{DeviceId, Error, SessionId};
use aixr_memory::Reservation;
use aixr_typed_graph::{CancellationToken, LogicalReservation, TensorSet};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Arc,
};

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
    pub(crate) fn owner(self) -> SessionId {
        SessionId {
            runtime: self.runtime,
            seq: self.session,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedJobPhase {
    Reserved,
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}
impl TypedJobPhase {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}
/// Reserved cancellation flags an unused reservation without dispatch;
/// queued cancellation drops owned payloads immediately; running cancellation
/// is cooperative at typed graph boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedCancelResult {
    MarkedReserved,
    CancelledQueued,
    RequestedRunning,
    AlreadyTerminal,
}
/// Times are monotonic host-wall nanoseconds from Runtime creation. The
/// dispatcher worker is shared with floating and explicit Vulkan graph jobs;
/// the actual typed compute worker identity is in the successful JobReport.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TypedJobTrace {
    pub reserved_ns: u128,
    pub queued_ns: Option<u128>,
    pub started_ns: Option<u128>,
    pub finished_ns: Option<u128>,
    pub dispatcher_worker: Option<usize>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedJobStatus {
    pub device_kind: crate::DeviceKind,
    /// Conservative per-job native resident word bytes (not allocator peak).
    pub admitted_resident_word_bytes: Option<u64>,
    pub id: TypedJobId,
    pub device: DeviceId,
    pub phase: TypedJobPhase,
    pub cancel_requested: bool,
    pub failure: Option<Error>,
    pub result_available: bool,
    pub output_count: usize,
    pub logical_reservation: LogicalReservation,
    pub retained_charge_bytes: usize,
    pub trace: TypedJobTrace,
}
#[derive(Debug)]
pub struct TypedRuntimeReport {
    pub vulkan: Option<TypedVulkanTrace>,
    pub id: TypedJobId,
    pub device: DeviceId,
    pub report: aixr_typed_graph::JobReport,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TypedRuntimeStats {
    pub sessions: usize,
    pub closed_draining_sessions: usize,
    pub reserved: usize,
    pub queued: usize,
    pub running: usize,
    pub terminal: usize,
    pub results_retained: usize,
    pub retained_output_slots: usize,
    /// Persistent typed compute workers, separate from shared dispatch workers.
    pub worker_threads: usize,
    /// Logical admission bytes currently charged, including untaken successful
    /// results. This is a conservative bound, not actual native allocator RSS.
    pub reserved_logical_bytes: usize,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
}
pub(crate) struct TypedOwner {
    pub executor: Arc<TypedExecutor>,
    pub device: DeviceId,
    pub device_kind: crate::DeviceKind,
    pub workers: usize,
    pub external_inputs: BTreeSet<String>,
    pub output_slots: usize,
}
/// One record owns the admission charge from reservation through dispatch and,
/// on successful async completion, until one-time result transfer/discard.
pub(crate) struct TypedJob {
    pub status: TypedJobStatus,
    pub callback: Option<Box<dyn FnOnce(TypedJobStatus) + Send + 'static>>,
    pub callback_registered: bool,
    pub cancel: CancellationToken,
    pub reservation: Option<Reservation>,
    pub output_slots: usize,
    pub result: Option<TypedRuntimeReport>,
    /// Synchronous convenience calls use the same queue; only the submitting
    /// call may harvest their result. Other clients may still observe/cancel.
    pub synchronous: bool,
}
impl TypedJob {
    pub fn snapshot(&self) -> TypedJobStatus {
        let mut status = self.status.clone();
        status.cancel_requested = self.cancel.is_cancelled();
        status.result_available = self.result.is_some();
        status.retained_charge_bytes = self
            .reservation
            .as_ref()
            .map_or(0, Reservation::charge_bytes);
        status
    }
    pub fn clear_charge(&mut self) {
        self.output_slots = 0;
        self.reservation.take();
    }
}
pub(crate) struct TypedQueuedJob {
    pub id: TypedJobId,
    pub external: TensorSet,
}
#[derive(Default)]
pub(crate) struct TypedState {
    pub owners: BTreeMap<SessionId, TypedOwner>,
    pub jobs: BTreeMap<TypedJobId, TypedJob>,
    pub queue: VecDeque<TypedQueuedJob>,
    /// Alternate admission-eligible float and typed jobs when both are ready.
    pub prefer_typed: bool,
    pub next_job: u64,
    pub retiring_workers: usize,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
}
impl TypedState {
    pub fn count(&self, owner: SessionId) -> usize {
        self.jobs.keys().filter(|j| j.owner() == owner).count()
    }
    pub fn active_count(&self, owner: SessionId) -> usize {
        self.jobs
            .iter()
            .filter(|(id, j)| id.owner() == owner && !j.status.phase.is_terminal())
            .count()
    }
    pub fn charged_bytes(&self, owner: SessionId) -> Option<usize> {
        self.jobs
            .iter()
            .filter(|(id, j)| id.owner() == owner && j.reservation.is_some())
            .try_fold(0usize, |sum, (_, j)| {
                sum.checked_add(j.status.logical_reservation.total_bytes)
            })
    }
    pub fn workers(&self) -> usize {
        self.retiring_workers + self.owners.values().map(|v| v.workers).sum::<usize>()
    }
    pub fn phase_count(&self, phase: TypedJobPhase) -> usize {
        self.jobs
            .values()
            .filter(|j| j.status.phase == phase)
            .count()
    }
    pub fn running(&self) -> usize {
        self.phase_count(TypedJobPhase::Running)
    }
    pub fn inflight(&self) -> usize {
        self.jobs
            .values()
            .filter(|j| !j.status.phase.is_terminal())
            .count()
    }
    pub fn reserved_output_slots(&self) -> usize {
        self.jobs
            .values()
            .filter(|j| !j.status.phase.is_terminal())
            .map(|j| j.output_slots)
            .sum()
    }
    pub fn retained_output_slots(&self) -> usize {
        self.jobs
            .values()
            .filter(|j| j.status.phase.is_terminal())
            .map(|j| j.output_slots)
            .sum()
    }
    pub fn output_slots(&self) -> usize {
        self.reserved_output_slots() + self.retained_output_slots()
    }
}

/// Per-job native measured counter deltas on an exclusive registered context.
/// This is not a physical GPU guarantee: adapter.kind distinguishes software.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedVulkanTrace {
    pub adapter: crate::VulkanAdapterInfo,
    pub context_index: usize,
    pub context_job_id: u64,
    pub native_fence: Option<crate::NativeFenceTrace>,
    pub admitted_resident_word_bytes: u64,
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    pub validation_download_bytes: u64,
    pub submissions: u64,
}
