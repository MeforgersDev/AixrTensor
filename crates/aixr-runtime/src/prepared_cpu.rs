//! Opt-in CPU job backend. A context retains one structural graph and its
//! arena/worker pool; crossing resource session ownership evicts it first.
use crate::{
    backend::{DispatchOutcome, GraphBackend, JobCancellation},
    types::{CpuArenaTrace, PreparedCpuConfig, SessionId},
    Error, Result,
};
use aixr_execution_plan::{
    PackedExecutionOptions, ParallelConfig, PreparedExecution, WorkerConfig,
};
use aixr_graph::{execute::NodeTrace, schema::TensorSet, Graph, Limits, RunReport};
use std::{
    borrow::Cow,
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
    options: Option<PackedExecutionOptions>,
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
    pub fn new(config: PreparedCpuConfig, options: Option<PackedExecutionOptions>) -> Self {
        Self {
            contexts: (0..config.contexts).map(|_| Mutex::new(None)).collect(),
            free: Mutex::new((0..config.contexts).rev().collect()),
            wake: Condvar::new(),
            config,
            options,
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
        let r = self.dispatch_job(g, x, l, None, &JobCancellation::new(), None)?;
        if let Some(e) = r.failure {
            return Err(e);
        }
        r.report
            .ok_or(Error::Internal("prepared CPU report missing"))
    }
    fn preserves_inline(&self) -> bool {
        self.config.packed_rhs.is_some()
    }
    fn dispatch_job(
        &self,
        g: &Graph,
        x: &TensorSet,
        l: &Limits,
        owner: Option<SessionId>,
        cancel: &JobCancellation,
        native_fence: Option<crate::NativeFenceLimits>,
    ) -> Result<DispatchOutcome> {
        if native_fence.is_some() {
            return Err(Error::UnsupportedDevice(
                "native fence mode requires Vulkan".into(),
            ));
        }
        let Some(lease) = self.lease(cancel)? else {
            return Ok(cancelled());
        };
        // Packed mode receives restored staged inline inputs (not arbitrary
        // external weights). Keep only eligible B definitions inline in the
        // checked context key; all other inputs refresh per job as before.
        // The key contains the exact normalized values, not a hash with a
        // collision or mutable external pointer identity.
        let (g, x) = if self.config.packed_rhs.is_some() {
            let (graph, inputs) =
                packed_graph(g, x, l, self.options.is_some_and(|o| o.fuse_epilogues))?;
            (Cow::Owned(graph), Cow::Owned(inputs))
        } else {
            if g.inputs.iter().any(|i| i.data.is_some()) {
                return Err(Error::Internal(
                    "prepared CPU graph includes unstaged values",
                ));
            }
            (Cow::Borrowed(g), Cow::Borrowed(x))
        };
        let mut key = BoundedKey {
            bytes: Vec::new(),
            limit: l.graph_file_bytes,
        };
        serde_json::to_writer(&mut key, g.as_ref())
            .map_err(|e| Error::GraphValidation(e.to_string()))?;
        let key = key.bytes;
        let validation = aixr_graph::validate(g.as_ref(), l)
            .map_err(|e| Error::GraphValidation(e.to_string()))?;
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
            let prepared = match (self.config.packed_rhs, self.options) {
                (Some(packing), Some(options)) => {
                    PreparedExecution::new_packed_optimized(g.as_ref(), l, config, packing, options)
                }
                (Some(packing), None) => {
                    PreparedExecution::new_packed(g.as_ref(), l, config, packing)
                }
                (None, None) => PreparedExecution::new(g.as_ref(), l, config),
                (None, Some(_)) => {
                    return Err(Error::Internal("packed CPU optimization configuration"))
                }
            }
            .map_err(|e| {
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
        let actual = match e.prepared.execute(x.as_ref(), &cancel.cpu_token) {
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
            resident_rhs_count: e.resident_rhs_count,
            resident_rhs_allocations: e.resident_rhs_allocations,
            resident_rhs_capacity_bytes: e.resident_rhs_capacity_bytes,
            resident_rhs_cache_allocations_this_run: e.resident_rhs_cache_allocations_this_run,
            resident_rhs_allocations_this_job: if hit { 0 } else { e.resident_rhs_allocations },
            packed_simd_groups: e.packed_simd_groups,
            packed_multirow_blocks: e.packed_multirow_blocks,
            packed_scalar_elements: e.packed_scalar_elements,
            packed_k_panels: e.packed_k_panels,
            fused_post_ops: e.fused_post_ops,
            fused_post_op_values: e.fused_post_op_values,
            epilogue_constant_capacity_bytes: e.epilogue_constant_capacity_bytes,
            tuner_scratch_reservation_bytes: e.tuner_scratch_reservation_bytes,
            tuner_peak_trial_capacity_bytes: e.tuner_peak_trial_capacity_bytes,
            tuner_hits: e.tuner_hits,
            tuner_misses: e.tuner_misses,
            tuned_single_row_tiles: e.tuned_single_row_tiles,
            tuned_multirow_tiles: e.tuned_multirow_tiles,
            tuned_blocked_tiles: e.tuned_blocked_tiles,
        };
        let trace = actual
            .trace
            .into_iter()
            .map(|n| NodeTrace {
                id: n.id.clone(),
                operation: n.op,
                backend: match n.route {
                    "resident_rhs_avx2" => "aixr-execution-plan native resident RHS AVX2",
                    "resident_rhs_scalar" => "aixr-execution-plan native resident RHS scalar",
                    "resident_rhs_blocked" => "aixr-execution-plan native blocked resident RHS",
                    "resident_rhs_tuned" => "aixr-execution-plan native tuned resident RHS",
                    "resident_rhs_fused_epilogue" => {
                        "aixr-execution-plan native resident RHS fused epilogue"
                    }
                    _ => "aixr-execution-plan native CPU arena",
                },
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

/// Preserve exact inline RHS definitions used by rank-two-B matmul.
/// Other staged inline values are ordinary job data and do not evict a
/// prepared context. No caller supplied external weight is implicitly
/// promoted into the persistent cache.
fn packed_graph(g: &Graph, x: &TensorSet, l: &Limits, fuse: bool) -> Result<(Graph, TensorSet)> {
    let validation =
        aixr_graph::validate(g, l).map_err(|e| Error::GraphValidation(e.to_string()))?;
    let mut weights: std::collections::BTreeSet<String> = g
        .nodes
        .iter()
        .filter(|n| {
            n.op == aixr_graph::schema::Operation::Matmul
                && !validation.values[&n.inputs[0]].shape.is_empty()
                && validation.values[&n.inputs[1]].shape.len() == 2
        })
        .map(|n| n.inputs[1].clone())
        .collect();
    if fuse {
        weights.extend(
            aixr_execution_plan::fusion_constant_ids(g, l)
                .map_err(|e| Error::GraphValidation(e.to_string()))?,
        );
    }
    let mut graph = g.clone();
    let mut inputs = x.clone();
    for i in &mut graph.inputs {
        if i.data.is_none() {
            continue;
        }
        if inputs.contains_key(&i.id) {
            return Err(Error::GraphValidation(format!(
                "both inline and external values supplied for {}",
                i.id
            )));
        }
        if !weights.contains(i.id.as_str()) {
            let data = i.data.take().expect("inline checked");
            inputs.insert(
                i.id.clone(),
                aixr_graph::schema::TensorData {
                    shape: i.shape.clone(),
                    dtype: i.dtype,
                    data,
                },
            );
        }
    }
    Ok((graph, inputs))
}
