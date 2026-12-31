//! Opt-in CPU job backend. A context retains one structural graph and its
//! arena/worker pool; crossing resource session ownership evicts it first.
use crate::{
    backend::{DispatchOutcome, GraphBackend, JobCancellation},
    types::{CpuArenaTrace, PreparedCpuConfig, SessionId},
    Error, Result,
};
use aixr_execution_plan::{ParallelConfig, PreparedExecution, WorkerConfig};
use aixr_graph::{execute::NodeTrace, schema::TensorSet, Graph, Limits, RunReport};
use std::{
    sync::{Condvar, Mutex},
    time::{Duration, Instant},
};

struct BoundedKey {
    bytes: Vec<u8>,
    limit: usize,
}
impl std::io::Write for BoundedKey {
    fn write(&mut self, chunk: &[u8]) -> std::io::Result<usize> {
        if chunk.len() > self.limit.saturating_sub(self.bytes.len()) {
            return Err(std::io::Error::other(
                "prepared structural key exceeds graph byte cap",
            ));
        }
        let required = self.bytes.len() + chunk.len();
        if required > self.bytes.capacity() {
            let target = required
                .max(self.bytes.capacity().saturating_mul(2))
                .min(self.limit);
            self.bytes
                .try_reserve_exact(target - self.bytes.len())
                .map_err(std::io::Error::other)?;
        }
        self.bytes.extend_from_slice(chunk);
        Ok(chunk.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
struct Entry {
    owner: Option<SessionId>,
    key: Vec<u8>,
    prepared: PreparedExecution,
}
pub(crate) struct PreparedCpu {
    config: PreparedCpuConfig,
    contexts: Vec<Mutex<Option<Entry>>>,
    free: Mutex<Vec<usize>>,
    wake: Condvar,
}
struct Lease<'a> {
    pool: &'a PreparedCpu,
    index: usize,
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Ok(mut f) = self.pool.free.lock() {
            f.push(self.index);
            self.pool.wake.notify_one();
        }
    }
}
impl PreparedCpu {
    pub fn new(config: PreparedCpuConfig) -> Self {
        Self {
            contexts: (0..config.contexts).map(|_| Mutex::new(None)).collect(),
            free: Mutex::new((0..config.contexts).rev().collect()),
            wake: Condvar::new(),
            config,
        }
    }
    fn lease(&self, cancel: &JobCancellation) -> Result<Option<Lease<'_>>> {
        let mut f = self
            .free
            .lock()
            .map_err(|_| Error::Internal("prepared CPU lease poisoned"))?;
        loop {
            if cancel.requested() {
                return Ok(None);
            }
            if let Some(index) = f.pop() {
                return Ok(Some(Lease { pool: self, index }));
            }
            f = self
                .wake
                .wait_timeout(f, Duration::from_millis(10))
                .map_err(|_| Error::Internal("prepared CPU lease poisoned"))?
                .0;
        }
    }
}
fn cancelled() -> DispatchOutcome {
    DispatchOutcome {
        report: None,
        trace: None,
        cpu_arena: None,
        failure: None,
        cancelled: true,
    }
}
impl GraphBackend for PreparedCpu {
    fn dispatch(&self, g: &Graph, x: &TensorSet, l: &Limits) -> Result<RunReport> {
        let r = self.dispatch_job(g, x, l, None, &JobCancellation::new())?;
        if let Some(e) = r.failure {
            return Err(e);
        }
        r.report
            .ok_or(Error::Internal("prepared CPU report missing"))
    }
    fn dispatch_job(
        &self,
        g: &Graph,
        x: &TensorSet,
        l: &Limits,
        owner: Option<SessionId>,
        cancel: &JobCancellation,
    ) -> Result<DispatchOutcome> {
        let Some(lease) = self.lease(cancel)? else {
            return Ok(cancelled());
        };
        // Runtime staging removed all inline payloads. Refuse any accidental
        // caller-provided inline values rather than retain mutable data.
        if g.inputs.iter().any(|i| i.data.is_some()) {
            return Err(Error::Internal(
                "prepared CPU graph includes unstaged values",
            ));
        }
        let mut key = BoundedKey {
            bytes: Vec::new(),
            limit: l.graph_file_bytes,
        };
        serde_json::to_writer(&mut key, g).map_err(|e| Error::GraphValidation(e.to_string()))?;
        let key = key.bytes;
        let validation =
            aixr_graph::validate(g, l).map_err(|e| Error::GraphValidation(e.to_string()))?;
        let start = Instant::now();
        let mut entry = self.contexts[lease.index]
            .lock()
            .map_err(|_| Error::Internal("prepared CPU context poisoned"))?;
        let hit = entry
            .as_ref()
            .is_some_and(|e| e.owner == owner && e.key == key);
        if !hit {
            // Drop old arena and workers *before* preparing replacement.
            drop(entry.take());
            if cancel.requested() {
                return Ok(cancelled());
            }
            let config = ParallelConfig {
                arena_budget: self.config.arena_budget_per_context,
                scratch_budget: self.config.scratch_budget_per_context,
                tile_elements: self.config.tile_elements,
                workers: WorkerConfig {
                    workers: self.config.workers_per_context,
                    queue_capacity: self.config.worker_queue_capacity,
                },
            };
            let prepared = PreparedExecution::new(g, l, config).map_err(|e| {
                let s = e.to_string();
                if s.starts_with("unsupported") {
                    Error::GraphUnsupported(s)
                } else {
                    Error::GraphExecution(s)
                }
            })?;
            *entry = Some(Entry {
                owner,
                key,
                prepared,
            });
        }
        let e = entry
            .as_mut()
            .ok_or(Error::Internal("prepared CPU entry absent"))?;
        let actual = match e.prepared.execute(x, &cancel.cpu_token) {
            Ok(r) => r,
            Err(_) if cancel.requested() => return Ok(cancelled()),
            Err(e) => return Err(Error::GraphExecution(e.to_string())),
        };
        if actual.fallback_used || actual.device != "cpu:parallel_host_arena" {
            return Err(Error::Internal("prepared CPU fallback/device mismatch"));
        }
        let e = &actual.evidence;
        let cpu_arena = CpuArenaTrace {
            context_index: lease.index,
            prepared_hit: hit,
            run_index: actual.run_index,
            arena_requested_bytes: e.arena_requested_bytes,
            arena_physical_capacity_bytes: e.arena_physical_capacity_bytes,
            arena_lifetime_new_allocations: e.arena_lifetime_new_allocations,
            arena_new_allocations_this_run: e.arena_new_allocations_this_run,
            physical_slot_reassignments: e.physical_slot_reassignments,
            scratch_peak_capacity_bytes: e.scratch_peak_capacity_bytes,
            scratch_preflight_bound_bytes: e.scratch_preflight_bound_bytes,
            input_scalar_capacity_bytes: e.input_scalar_capacity_bytes,
            output_scalar_capacity_bytes: e.output_scalar_capacity_bytes,
            configured_workers: e.workers.configured_workers,
            distinct_workers_used: e.workers.distinct_workers_used,
            tiles_executed: e.workers.tiles_executed,
        };
        let trace = actual
            .trace
            .into_iter()
            .map(|n| NodeTrace {
                id: n.id.clone(),
                operation: n.op,
                backend: "aixr-execution-plan native CPU arena",
                device: actual.device.into(),
                output: validation.values[&n.id].clone(),
                timing_scope: "host_wall_cpu_tile_barrier",
                elapsed_ns: n.elapsed_ns,
            })
            .collect();
        Ok(DispatchOutcome {
            report: Some(RunReport {
                schema_version: 1,
                device: actual.device.into(),
                fallback_used: false,
                vulkan: None,
                validation,
                outputs: actual.outputs,
                trace,
                elapsed_ns: start.elapsed().as_nanos(),
            }),
            trace: None,
            cpu_arena: Some(cpu_arena),
            failure: None,
            cancelled: false,
        })
    }
}
