//! A typed session owns one immutable graph. CPU work has persistent native
//! workers; GPU jobs reuse the registered context pool and shared dispatcher.
#[cfg(feature = "vulkan")]
use crate::backend::GraphBackend;
use crate::{Error, Result, TypedVulkanTrace};
use aixr_typed_graph::{
    CancellationToken, Graph, JobReport, Limits, LogicalReservation, SessionConfig, SessionStats,
    TensorSet, TypedSession, ValidatedGraph,
};
#[cfg(feature = "vulkan")]
use std::sync::Arc;
#[cfg(feature = "vulkan")]
use std::sync::Mutex;

pub(crate) enum TypedExecutor {
    Cpu(TypedSession),
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanExecutor),
}
#[cfg(feature = "vulkan")]
pub(crate) struct VulkanExecutor {
    graph: ValidatedGraph,
    config: SessionConfig,
    reservation: LogicalReservation,
    backend: Arc<dyn GraphBackend>,
    max_resident_bytes: u64,
    native_fence: Option<crate::NativeFenceLimits>,
    admitted_resident_bytes: u64,
    stats: Mutex<SessionStats>,
}

impl TypedExecutor {
    pub fn cpu(graph: &Graph, limits: &Limits, config: SessionConfig) -> Result<Self> {
        let executor = TypedSession::new(graph, limits, config)
            .map_err(|error| Error::GraphValidation(error.to_string()))?;
        Ok(Self::Cpu(executor))
    }
    #[cfg(feature = "vulkan")]
    pub fn vulkan(
        graph: ValidatedGraph,
        config: SessionConfig,
        backend: Arc<dyn GraphBackend>,
        max_resident_bytes: u64,
        native_fence: Option<crate::NativeFenceLimits>,
    ) -> Result<Self> {
        let reservation = aixr_typed_graph::reservation(&graph)
            .map_err(|e| Error::GraphValidation(e.to_string()))?;
        if config.max_inflight_jobs == 0
            || reservation.total_bytes > config.max_inflight_logical_bytes
        {
            return Err(Error::InvalidConfig("typed Vulkan session job/byte limits"));
        }
        let admitted_resident_bytes =
            backend.typed_preflight(&graph, max_resident_bytes, native_fence)?;
        Ok(Self::Vulkan(VulkanExecutor {
            graph,
            config,
            reservation,
            backend,
            max_resident_bytes,
            native_fence,
            admitted_resident_bytes,
            stats: Mutex::default(),
        }))
    }
    pub fn graph(&self) -> &ValidatedGraph {
        match self {
            Self::Cpu(s) => s.graph(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(s) => &s.graph,
        }
    }
    pub fn config(&self) -> SessionConfig {
        match self {
            Self::Cpu(s) => s.config(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(s) => s.config,
        }
    }
    pub fn reservation(&self) -> LogicalReservation {
        match self {
            Self::Cpu(s) => s.reservation(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(s) => s.reservation,
        }
    }
    pub fn stats(&self) -> SessionStats {
        match self {
            Self::Cpu(s) => s.stats(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(s) => *s.stats.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }
    pub fn resident_bytes(&self) -> Option<u64> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(feature = "vulkan")]
            Self::Vulkan(s) => Some(s.admitted_resident_bytes),
        }
    }
    pub fn run(
        &self,
        external: TensorSet,
        cancel: &CancellationToken,
    ) -> Result<(JobReport, Option<TypedVulkanTrace>)> {
        match self {
            Self::Cpu(s) => s
                .run(external, cancel)
                .map(|r| (r, None))
                .map_err(|e| Error::GraphExecution(e.to_string())),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(s) => s.run(external, cancel),
        }
    }
}
#[cfg(feature = "vulkan")]
struct Permit<'a> {
    stats: &'a Mutex<SessionStats>,
    bytes: usize,
    outcome: Outcome,
}
#[cfg(feature = "vulkan")]
#[derive(Clone, Copy)]
enum Outcome {
    Success,
    Failure,
    Cancelled,
}
#[cfg(feature = "vulkan")]
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut s = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        s.inflight_jobs -= 1;
        s.inflight_logical_bytes -= self.bytes;
        let counter = match self.outcome {
            Outcome::Success => &mut s.successful_jobs,
            Outcome::Failure => &mut s.failed_jobs,
            Outcome::Cancelled => &mut s.cancelled_jobs,
        };
        *counter = counter.saturating_add(1);
    }
}
#[cfg(feature = "vulkan")]
impl VulkanExecutor {
    fn run(
        &self,
        external: TensorSet,
        cancel: &CancellationToken,
    ) -> Result<(JobReport, Option<TypedVulkanTrace>)> {
        // Runtime already charged the owned payload and reserved slots. Keep
        // execution-level stats independently, without another CPU pool or
        // duplicate device allocation reservation.
        let mut s = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        if cancel.is_cancelled() {
            s.cancelled_before_admission = s.cancelled_before_admission.saturating_add(1);
            return Err(Error::GraphExecution("typed Vulkan cancelled".into()));
        }
        let id = s.admitted_jobs.checked_add(1).ok_or(Error::Overflow)?;
        let bytes = self.reservation.total_bytes;
        s.admitted_jobs = id;
        s.inflight_jobs += 1;
        s.inflight_logical_bytes += bytes;
        s.peak_inflight_jobs = s.peak_inflight_jobs.max(s.inflight_jobs);
        s.peak_inflight_logical_bytes = s.peak_inflight_logical_bytes.max(s.inflight_logical_bytes);
        drop(s);
        let mut permit = Permit {
            stats: &self.stats,
            bytes,
            outcome: Outcome::Failure,
        };
        let result = self.backend.dispatch_typed(
            &self.graph,
            &external,
            self.max_resident_bytes,
            cancel,
            self.native_fence,
        );
        drop(external);
        if cancel.is_cancelled() {
            permit.outcome = Outcome::Cancelled;
            return Err(Error::GraphExecution("typed Vulkan cancelled".into()));
        }
        let (execution, trace) = result?;
        if trace.admitted_resident_word_bytes != self.admitted_resident_bytes {
            return Err(Error::Internal("typed Vulkan preflight byte count changed"));
        }
        permit.outcome = Outcome::Success;
        Ok((
            JobReport {
                job_id: id,
                // No separate CPU compute worker; this is the host dispatcher
                // identity that recorded/submitted/waited on native device work.
                worker_thread: format!("{:?}", std::thread::current().id()),
                logical_reservation: self.reservation,
                execution,
            },
            Some(trace),
        ))
    }
}
