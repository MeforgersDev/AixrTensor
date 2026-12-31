//! Retained arena + persistent CPU workers. Each node completes all tiles
//! before its lifetime claim is published and before later nodes start.
use super::{
    add, alias, bad, binary, broadcast_index, ext, mul, plan_impl, read, write, Plan, PlanError,
    Result,
};
use aixr_cpu_executor::{
    CancellationToken, CpuPool, ExecutorError, PoolConfig as WorkerConfig, Tile,
};
use aixr_cpu_opt::{
    KernelPolicy, ResidentAlgorithm, ResidentRhs, ResidentTuneConfig, ResidentTuner, ResolvedKernel,
};
use aixr_graph::schema::{FloatType, Graph, Limits, Operation, Scalar, TensorData, TensorSet};
use aixr_memory::{Buffer, BufferPool, PoolConfig, Request};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashSet},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, RwLock,
    },
    thread::ThreadId,
    time::Instant,
};

#[derive(Debug, Clone, Copy)]
pub struct ParallelConfig {
    pub arena_budget: usize,
    pub scratch_budget: usize,
    pub tile_elements: usize,
    pub workers: WorkerConfig,
}
/// Opt-in immutable rank-two RHS panel cache. Its actual retained capacity
/// is bounded independently of the existing host arena and tile scratch.
#[derive(Debug, Clone, Copy)]
pub struct PreparedPackedConfig {
    pub max_cache_bytes: usize,
    pub kernel: KernelPolicy,
}

#[derive(Debug, Clone, Copy)]
pub struct PackedExecutionOptions {
    pub algorithm: ResidentAlgorithm,
    pub fuse_epilogues: bool,
    pub tuning: Option<ResidentTuneConfig>,
}
impl Default for PackedExecutionOptions {
    fn default() -> Self {
        Self {
            algorithm: ResidentAlgorithm::MultiRow,
            fuse_epilogues: false,
            tuning: None,
        }
    }
}
impl PackedExecutionOptions {
    pub fn validate(self) -> Result<()> {
        self.algorithm.validate().map_err(ext)?;
        if let Some(t) = self.tuning {
            t.validate().map_err(ext)?;
        }
        Ok(())
    }
}
#[derive(Debug, Serialize)]
pub struct WorkerEvidence {
    pub configured_workers: usize,
    pub queue_capacity: usize,
    pub distinct_workers_used: usize,
    pub lifetime_submitted: usize,
    /// Worker bookkeeping may lag completion delivery momentarily.
    pub lifetime_completed_snapshot: usize,
    pub lifetime_panicked: usize,
    pub lifetime_peak_queued: usize,
    pub tiles_executed: usize,
}
#[derive(Debug, Serialize)]
pub struct ParallelEvidence {
    pub arena_requested_bytes: usize,
    pub arena_physical_capacity_bytes: usize,
    pub arena_lifetime_new_allocations: u64,
    pub arena_new_allocations_this_run: u64,
    pub physical_slot_reassignments: usize,
    pub scratch_peak_capacity_bytes: usize,
    pub scratch_preflight_bound_bytes: usize,
    pub input_scalar_capacity_bytes: usize,
    pub output_scalar_capacity_bytes: usize,
    pub workers: WorkerEvidence,
    pub resident_rhs_count: usize,
    /// Actual nonempty packed Vec allocations retained by this context.
    pub resident_rhs_allocations: usize,
    pub resident_rhs_capacity_bytes: usize,
    pub resident_rhs_cache_allocations_this_run: usize,
    pub epilogue_constant_capacity_bytes: usize,
    pub tuner_scratch_reservation_bytes: usize,
    pub tuner_peak_trial_capacity_bytes: usize,
    pub packed_simd_groups: usize,
    pub packed_multirow_blocks: usize,
    pub packed_scalar_elements: usize,
    pub packed_k_panels: usize,
    pub fused_post_ops: usize,
    pub fused_post_op_values: usize,
    pub tuner_hits: usize,
    pub tuner_misses: usize,
    pub tuned_single_row_tiles: usize,
    pub tuned_multirow_tiles: usize,
    pub tuned_blocked_tiles: usize,
}
#[derive(Debug, Serialize)]
pub struct ParallelNodeTrace {
    pub id: String,
    pub op: &'static str,
    pub slot: usize,
    pub allocation_id: u64,
    pub alias: bool,
    pub tiles_executed: usize,
    pub elapsed_ns: u128,
    pub route: &'static str,
    pub packed_simd_groups: usize,
    pub packed_multirow_blocks: usize,
    pub packed_scalar_elements: usize,
    pub packed_k_panels: usize,
    pub fused_post_ops: usize,
    pub fused_post_op_values: usize,
    pub tuner_hits: usize,
    pub tuner_misses: usize,
    pub tuned_single_row_tiles: usize,
    pub tuned_multirow_tiles: usize,
    pub tuned_blocked_tiles: usize,
}
#[derive(Debug, Serialize)]
pub struct ParallelReport {
    pub device: &'static str,
    pub fallback_used: bool,
    pub run_index: usize,
    pub evidence: ParallelEvidence,
    pub outputs: TensorSet,
    pub trace: Vec<ParallelNodeTrace>,
}
type SlotBuffer = Arc<RwLock<Buffer>>;

/// The reusable arena owns each buffer exclusively (no Buffer clones); Arc
/// shares lock handles only. Immutable input locks can run concurrently.
/// Each worker computes into its bounded tile scratch and commits the bytes
/// under an exclusive output lock. Node barriers prevent reuse while live.
pub struct PreparedExecution {
    graph: Graph,
    limits: Limits,
    config: ParallelConfig,
    plan: Plan,
    arena_pool: BufferPool,
    buffers: Vec<SlotBuffer>,
    worker_pool: CpuPool,
    indexed: Vec<Option<Arc<super::indexed::Indexed>>>,
    scratch_bound: usize,
    packed: Vec<Option<PackedUse>>,
    packed_count: usize,
    packed_allocations: usize,
    packed_bytes: usize,
    epilogue_bytes: usize,
    tuner_scratch: usize,
    successful_runs: usize,
}
impl PreparedExecution {
    pub fn new(g: &Graph, l: &Limits, config: ParallelConfig) -> Result<Self> {
        Self::prepare(g, l, config, true, None, PackedExecutionOptions::default())
    }
    pub fn new_distinct(g: &Graph, l: &Limits, config: ParallelConfig) -> Result<Self> {
        Self::prepare(g, l, config, false, None, PackedExecutionOptions::default())
    }
    /// Enable actual retained rank-two RHS for compatible inline matmul
    /// weights, including vector and batch-invariant RHS. Other nodes use the ordinary arena route, and each
    /// route is reported. Failure to fit an eligible weight is an error.
    pub fn new_packed(
        g: &Graph,
        l: &Limits,
        config: ParallelConfig,
        packing: PreparedPackedConfig,
    ) -> Result<Self> {
        Self::prepare(
            g,
            l,
            config,
            true,
            Some(packing),
            PackedExecutionOptions::default(),
        )
    }
    pub fn new_packed_optimized(
        g: &Graph,
        l: &Limits,
        config: ParallelConfig,
        packing: PreparedPackedConfig,
        options: PackedExecutionOptions,
    ) -> Result<Self> {
        Self::prepare(g, l, config, true, Some(packing), options)
    }
    fn prepare(
        g: &Graph,
        l: &Limits,
        config: ParallelConfig,
        reuse: bool,
        packing: Option<PreparedPackedConfig>,
        options: PackedExecutionOptions,
    ) -> Result<Self> {
        if config.tile_elements == 0 {
            return Err(bad("tile_elements must be positive"));
        }
        options.validate()?;
        let (graph, epilogues, epilogue_bytes) = if options.fuse_epilogues {
            let budget = packing
                .ok_or_else(|| bad("fusion requires packed mode"))?
                .max_cache_bytes;
            super::fused::lower(g, l, budget)?
        } else {
            (g.clone(), BTreeMap::new(), 0)
        };
        let g = &graph;
        let p = plan_impl(g, l, reuse)?;
        if p.arena_requested_bytes > config.arena_budget {
            return Err(bad("arena logical capacity exceeds budget"));
        }
        // Number of simultaneous tiles is bounded by both worker count and the
        // largest node tile count. Use dtype-specific bytes per tile.
        let mut scratch_bound = 0;
        for n in &g.nodes {
            if alias(n.op) {
                continue;
            }
            let meta = &p.values[&n.id].meta;
            let tiles = meta.elements.div_ceil(config.tile_elements);
            let concurrent = tiles.min(config.workers.workers);
            let peak = mul(
                mul(concurrent, meta.elements.min(config.tile_elements))?,
                meta.dtype.byte_size(),
            )?;
            scratch_bound = scratch_bound.max(peak);
        }
        let tuner_scratch = options.tuning.map_or(0, |x| x.max_trial_scratch_bytes);
        if add(scratch_bound, tuner_scratch)? > config.scratch_budget {
            return Err(bad("tile scratch preflight exceeds budget"));
        }
        let packing = packing.map(|mut p| {
            p.max_cache_bytes -= epilogue_bytes;
            p
        });
        let (packed, packed_count, packed_allocations, packed_bytes) =
            prepare_packed(g, &p, packing, options, epilogues)?;
        let arena_pool = BufferPool::new(PoolConfig::bounded(config.arena_budget)).map_err(ext)?;
        let mut buffers = Vec::new();
        buffers.try_reserve_exact(p.slots.len()).map_err(ext)?;
        for slot in &p.slots {
            let b = arena_pool
                .allocate(Request::new(slot.capacity, 8))
                .map_err(ext)?;
            buffers.push(Arc::new(RwLock::new(b)));
        }
        let mut indexed = Vec::new();
        indexed.try_reserve_exact(g.nodes.len()).map_err(ext)?;
        for n in &g.nodes {
            let a = &p.values[&n.inputs[0]].meta;
            let b = n.inputs.get(1).map(|id| &p.values[id].meta);
            let out = &p.values[&n.id].meta;
            indexed.push(super::indexed::prepare(n, a, b, out)?.map(Arc::new));
        }
        let worker_pool = CpuPool::new(config.workers).map_err(ext)?;
        Ok(Self {
            graph: g.clone(),
            limits: l.clone(),
            config,
            plan: p,
            arena_pool,
            buffers,
            worker_pool,
            indexed,
            scratch_bound,
            packed,
            packed_count,
            packed_allocations,
            packed_bytes,
            epilogue_bytes,
            tuner_scratch,
            successful_runs: 0,
        })
    }
    /// Snapshot measured process-local profiles. No disk import/export or
    /// portable reuse; every successful miss is independently qualified.
    pub fn resident_tuning_profiles(&self) -> Result<Vec<aixr_cpu_opt::ResidentTuneReport>> {
        let Some(tuner) = self.packed.iter().flatten().find_map(|p| p.tuner.as_ref()) else {
            return Ok(Vec::new());
        };
        Ok(tuner.lock().map_err(ext)?.profiles().cloned().collect())
    }
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    /// On error/cancellation no output is returned. All admitted tiles are
    /// drained by CpuPool; next execution reloads inputs and resets claims.
    pub fn execute(
        &mut self,
        external: &TensorSet,
        cancel: &CancellationToken,
    ) -> Result<ParallelReport> {
        cancel.check().map_err(ext)?;
        let input = aixr_graph::execute::resolve_inputs(&self.graph, external, &self.limits)
            .map_err(ext)?;
        let before = self.arena_pool.stats();
        let mut input_scalar_bytes = 0;
        for (id, data) in input {
            cancel.check().map_err(ext)?;
            input_scalar_bytes = add(
                input_scalar_bytes,
                mul(data.data.capacity(), std::mem::size_of::<Scalar>())?,
            )?;
            let v = &self.plan.values[&id];
            let mut dst = self.buffers[v.slot].write().map_err(ext)?;
            for (i, s) in data.data.into_iter().enumerate() {
                if i % 4096 == 0 {
                    cancel.check().map_err(ext)?;
                }
                write(&mut dst, v.meta.dtype, i, s.value())?;
            }
        }
        let mut ownership = BTreeMap::<usize, String>::new();
        for i in &self.graph.inputs {
            ownership.insert(self.plan.values[&i.id].slot, i.id.clone());
        }
        let scratch = Arc::new(ScratchTracker::new(
            self.config.scratch_budget - self.tuner_scratch,
        ));
        let actual = Arc::new(ActualWork::default());
        let mut trace = Vec::new();
        trace
            .try_reserve_exact(self.graph.nodes.len())
            .map_err(ext)?;
        let mut reassignments = 0;
        for &idx in &self.plan.order {
            cancel.check().map_err(ext)?;
            let n = &self.graph.nodes[idx];
            let v = &self.plan.values[&n.id];
            let start = Instant::now();
            for id in &n.inputs {
                let a = &self.plan.values[id];
                if ownership.get(&a.slot) != Some(&a.root) {
                    return Err(bad("arena lifetime violation"));
                }
            }
            let before_tiles = actual.tiles.load(Ordering::Relaxed);
            let before_simd = actual.packed_simd.load(Ordering::Relaxed);
            let before_multirow = actual.packed_multirow.load(Ordering::Relaxed);
            let before_scalar = actual.packed_scalar.load(Ordering::Relaxed);
            let before_k = actual.k_panels.load(Ordering::Relaxed);
            let before_fused = actual.fused_values.load(Ordering::Relaxed);
            let before_hits = actual.tuner_hits.load(Ordering::Relaxed);
            let before_misses = actual.tuner_misses.load(Ordering::Relaxed);
            let before_single = actual.tuned_single.load(Ordering::Relaxed);
            let before_multi = actual.tuned_multi.load(Ordering::Relaxed);
            let before_blocked = actual.tuned_blocked.load(Ordering::Relaxed);
            if !alias(n.op) {
                let a = &self.plan.values[&n.inputs[0]];
                let b = n.inputs.get(1).map(|id| &self.plan.values[id]);
                if a.slot == v.slot || b.is_some_and(|b| b.slot == v.slot) {
                    return Err(bad("output overlaps live input"));
                }
                let op = NodeWork {
                    operation: n.op,
                    indexed: self.indexed[idx].clone(),
                    packed: self.packed[idx].clone(),
                    a: self.buffers[a.slot].clone(),
                    a_meta: a.meta.clone(),
                    b: b.map(|b| (self.buffers[b.slot].clone(), b.meta.clone())),
                    out: self.buffers[v.slot].clone(),
                    out_meta: v.meta.clone(),
                    scratch: scratch.clone(),
                    actual: actual.clone(),
                };
                let id = op.out.read().map_err(ext)?.id();
                self.worker_pool
                    .map_tiles(
                        v.meta.elements,
                        self.config.tile_elements,
                        cancel,
                        move |tile, token| {
                            op.execute(tile, token)
                                .map_err(|e| ExecutorError::Task(e.to_string()))
                        },
                    )
                    .map_err(ext)?;
                if id != self.buffers[v.slot].read().map_err(ext)?.id() {
                    return Err(bad("arena allocation unexpectedly changed"));
                }
                if ownership.insert(v.slot, v.root.clone()).is_some() {
                    reassignments += 1;
                }
            }
            trace.push(ParallelNodeTrace {
                id: n.id.clone(),
                op: n.op.name(),
                slot: v.slot,
                allocation_id: self.buffers[v.slot].read().map_err(ext)?.id().0,
                alias: alias(n.op),
                tiles_executed: actual.tiles.load(Ordering::Relaxed) - before_tiles,
                elapsed_ns: start.elapsed().as_nanos(),
                route: match self.packed[idx].as_ref().map(|p| p.rhs.kernel()) {
                    Some(_)
                        if self.packed[idx]
                            .as_ref()
                            .is_some_and(|p| p.epilogue.is_some()) =>
                    {
                        "resident_rhs_fused_epilogue"
                    }
                    Some(_) if self.packed[idx].as_ref().is_some_and(|p| p.tuner.is_some()) => {
                        "resident_rhs_tuned"
                    }
                    Some(_)
                        if self.packed[idx].as_ref().is_some_and(|p| {
                            matches!(p.algorithm, ResidentAlgorithm::Blocked { .. })
                        }) =>
                    {
                        "resident_rhs_blocked"
                    }
                    Some(ResolvedKernel::Avx2) => "resident_rhs_avx2",
                    Some(ResolvedKernel::Scalar) => "resident_rhs_scalar",
                    _ if alias(n.op) => "view_alias",
                    _ => "arena_scalar",
                },
                packed_simd_groups: actual.packed_simd.load(Ordering::Relaxed) - before_simd,
                packed_multirow_blocks: actual.packed_multirow.load(Ordering::Relaxed)
                    - before_multirow,
                packed_scalar_elements: actual.packed_scalar.load(Ordering::Relaxed)
                    - before_scalar,
                packed_k_panels: actual.k_panels.load(Ordering::Relaxed) - before_k,
                fused_post_ops: self.packed[idx]
                    .as_ref()
                    .and_then(|p| p.epilogue.as_ref())
                    .map_or(0, |e| e.removed),
                fused_post_op_values: actual.fused_values.load(Ordering::Relaxed) - before_fused,
                tuner_hits: actual.tuner_hits.load(Ordering::Relaxed) - before_hits,
                tuner_misses: actual.tuner_misses.load(Ordering::Relaxed) - before_misses,
                tuned_single_row_tiles: actual.tuned_single.load(Ordering::Relaxed) - before_single,
                tuned_multirow_tiles: actual.tuned_multi.load(Ordering::Relaxed) - before_multi,
                tuned_blocked_tiles: actual.tuned_blocked.load(Ordering::Relaxed) - before_blocked,
            });
        }
        let mut outputs = TensorSet::new();
        let mut output_scalar_bytes = 0;
        for id in &self.graph.outputs {
            cancel.check().map_err(ext)?;
            let v = &self.plan.values[id];
            if ownership.get(&v.slot) != Some(&v.root) {
                return Err(bad("retained graph output overwritten"));
            }
            let b = self.buffers[v.slot].read().map_err(ext)?;
            let mut data = Vec::new();
            data.try_reserve_exact(v.meta.elements).map_err(ext)?;
            for i in 0..v.meta.elements {
                if i % 4096 == 0 {
                    cancel.check().map_err(ext)?;
                }
                data.push(Scalar::from_value(read(&b, v.meta.dtype, i)?));
            }
            output_scalar_bytes = add(
                output_scalar_bytes,
                mul(data.capacity(), std::mem::size_of::<Scalar>())?,
            )?;
            outputs.insert(
                id.clone(),
                TensorData {
                    shape: v.meta.shape.clone(),
                    dtype: v.meta.dtype,
                    data,
                },
            );
        }
        cancel.check().map_err(ext)?;
        self.arena_pool.validate_accounting().map_err(ext)?;
        if scratch.live.load(Ordering::Relaxed) != 0 {
            return Err(bad("scratch not released at node barrier"));
        }
        let stats = self.arena_pool.stats();
        let worker = self.worker_pool.stats();
        if stats.new_allocations != before.new_allocations {
            return Err(bad("unexpected arena allocation during execution"));
        }
        let run_index = self
            .successful_runs
            .checked_add(1)
            .ok_or_else(|| bad("run counter overflow"))?;
        self.successful_runs = run_index;
        let distinct_workers_used = actual.threads.lock().map_err(ext)?.len();
        Ok(ParallelReport {
            device: "cpu:parallel_host_arena",
            fallback_used: false,
            run_index,
            evidence: ParallelEvidence {
                arena_requested_bytes: self.plan.arena_requested_bytes,
                arena_physical_capacity_bytes: stats.physical_capacity_bytes(),
                arena_lifetime_new_allocations: stats.new_allocations,
                arena_new_allocations_this_run: stats.new_allocations - before.new_allocations,
                physical_slot_reassignments: reassignments,
                scratch_peak_capacity_bytes: scratch.peak.load(Ordering::Relaxed),
                scratch_preflight_bound_bytes: add(self.scratch_bound, self.tuner_scratch)?,
                input_scalar_capacity_bytes: input_scalar_bytes,
                output_scalar_capacity_bytes: output_scalar_bytes,
                resident_rhs_count: self.packed_count,
                resident_rhs_allocations: self.packed_allocations,
                resident_rhs_capacity_bytes: self.packed_bytes,
                resident_rhs_cache_allocations_this_run: 0,
                epilogue_constant_capacity_bytes: self.epilogue_bytes,
                tuner_scratch_reservation_bytes: self.tuner_scratch,
                tuner_peak_trial_capacity_bytes: actual.tuner_trial_peak.load(Ordering::Relaxed),
                packed_simd_groups: actual.packed_simd.load(Ordering::Relaxed),
                packed_multirow_blocks: actual.packed_multirow.load(Ordering::Relaxed),
                packed_scalar_elements: actual.packed_scalar.load(Ordering::Relaxed),
                packed_k_panels: actual.k_panels.load(Ordering::Relaxed),
                fused_post_ops: self
                    .packed
                    .iter()
                    .flatten()
                    .filter_map(|p| p.epilogue.as_ref())
                    .map(|e| e.removed)
                    .sum(),
                fused_post_op_values: actual.fused_values.load(Ordering::Relaxed),
                tuner_hits: actual.tuner_hits.load(Ordering::Relaxed),
                tuner_misses: actual.tuner_misses.load(Ordering::Relaxed),
                tuned_single_row_tiles: actual.tuned_single.load(Ordering::Relaxed),
                tuned_multirow_tiles: actual.tuned_multi.load(Ordering::Relaxed),
                tuned_blocked_tiles: actual.tuned_blocked.load(Ordering::Relaxed),
                workers: WorkerEvidence {
                    configured_workers: self.config.workers.workers,
                    queue_capacity: self.config.workers.queue_capacity,
                    distinct_workers_used,
                    lifetime_submitted: worker.submitted,
                    lifetime_completed_snapshot: worker.completed,
                    lifetime_panicked: worker.panicked,
                    lifetime_peak_queued: worker.peak_queued,
                    tiles_executed: actual.tiles.load(Ordering::Relaxed),
                },
            },
            outputs,
            trace,
        })
    }
}
#[derive(Clone)]
struct PackedUse {
    rhs: Arc<ResidentRhs>,
    rows: usize,
    algorithm: ResidentAlgorithm,
    tuner: Option<Arc<Mutex<ResidentTuner>>>,
    epilogue: Option<Arc<super::fused::Epilogue>>,
}
type PackedPreparation = (Vec<Option<PackedUse>>, usize, usize, usize);
fn prepare_packed(
    g: &Graph,
    plan: &Plan,
    cfg: Option<PreparedPackedConfig>,
    options: PackedExecutionOptions,
    mut epilogues: BTreeMap<String, super::fused::Epilogue>,
) -> Result<PackedPreparation> {
    let mut nodes = vec![None; g.nodes.len()];
    let Some(cfg) = cfg else {
        return Ok((nodes, 0, 0, 0));
    };
    let tuner = options
        .tuning
        .map(ResidentTuner::new)
        .transpose()
        .map_err(ext)?
        .map(|t| Arc::new(Mutex::new(t)));
    let mut cache: BTreeMap<&str, Arc<ResidentRhs>> = BTreeMap::new();
    let mut bytes = 0;
    // Input definitions are immutable in this cloned graph and external
    // replacement of inline data is rejected by resolve_inputs.
    for (index, node) in g.nodes.iter().enumerate() {
        if node.op != Operation::Matmul {
            continue;
        }
        let a = &plan.values[&node.inputs[0]].meta;
        let b = &plan.values[&node.inputs[1]].meta;
        if a.shape.is_empty() || b.shape.len() != 2 {
            continue;
        }
        let id = node.inputs[1].as_str();
        let Some(input) = g.inputs.iter().find(|i| i.id == id) else {
            continue;
        };
        let Some(data) = input.data.as_ref() else {
            continue;
        };
        let packed = if let Some(packed) = cache.get(id) {
            packed.clone()
        } else {
            let remaining = cfg
                .max_cache_bytes
                .checked_sub(bytes)
                .ok_or_else(|| bad("resident RHS budget"))?;
            let packed = ResidentRhs::new(
                b.dtype.core(),
                b.shape[0],
                b.shape[1],
                data.iter().map(|s| s.value()),
                remaining,
                cfg.kernel,
            )
            .map_err(ext)?;
            bytes = add(bytes, packed.capacity_bytes())?;
            let packed = Arc::new(packed);
            cache.insert(id, packed.clone());
            packed
        };
        // A rank-two RHS shared across all leading batch rows permits
        // folding the contiguous LHS into one row matrix, without
        // broadcast expansion. A vector contributes exactly one row.
        let rows = a.shape[..a.shape.len() - 1]
            .iter()
            .try_fold(1, |rows, &dim| mul(rows, dim))?;
        if mul(rows, b.shape[0])? != a.elements
            || mul(rows, b.shape[1])? != plan.values[&node.id].meta.elements
        {
            return Err(bad("resident RHS folded row extent"));
        }
        nodes[index] = Some(PackedUse {
            rhs: packed,
            rows,
            algorithm: options.algorithm,
            tuner: tuner.clone(),
            epilogue: epilogues.remove(&node.id).map(Arc::new),
        });
    }
    if !epilogues.is_empty() {
        return Err(bad("fused epilogue missing eligible packed matmul"));
    }
    if cache.is_empty() {
        return Err(bad(
            "packed execution requires an inline rank-two RHS matmul",
        ));
    }
    let allocations = cache
        .values()
        .filter(|rhs| rhs.capacity_bytes() != 0)
        .count();
    Ok((nodes, cache.len(), allocations, bytes))
}
#[derive(Default)]
struct ActualWork {
    packed_simd: AtomicUsize,
    packed_multirow: AtomicUsize,
    packed_scalar: AtomicUsize,
    k_panels: AtomicUsize,
    fused_values: AtomicUsize,
    tuner_hits: AtomicUsize,
    tuner_misses: AtomicUsize,
    tuned_single: AtomicUsize,
    tuned_multi: AtomicUsize,
    tuned_blocked: AtomicUsize,
    tuner_trial_peak: AtomicUsize,
    tiles: AtomicUsize,
    threads: Mutex<HashSet<ThreadId>>,
}
struct ScratchTracker {
    budget: usize,
    live: AtomicUsize,
    peak: AtomicUsize,
}
impl ScratchTracker {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }
    fn allocate(&self, n: usize) -> Result<Scratch<'_>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(n).map_err(ext)?;
        // Track actual allocator capacity, not merely requested length.
        let cap = bytes.capacity();
        let mut old = self.live.load(Ordering::Relaxed);
        loop {
            let next = add(old, cap)?;
            if next > self.budget {
                return Err(bad("actual tile scratch capacity exceeds budget"));
            }
            match self
                .live
                .compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    self.peak.fetch_max(next, Ordering::Relaxed);
                    break;
                }
                Err(v) => old = v,
            }
        }
        Ok(Scratch {
            bytes,
            tracker: self,
        })
    }
}
struct Scratch<'a> {
    bytes: Vec<u8>,
    tracker: &'a ScratchTracker,
}
impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        let cap = self.bytes.capacity();
        drop(std::mem::take(&mut self.bytes));
        self.tracker.live.fetch_sub(cap, Ordering::AcqRel);
    }
}
use aixr_graph::validate::ValueInfo;
struct NodeWork {
    operation: Operation,
    indexed: Option<Arc<super::indexed::Indexed>>,
    packed: Option<PackedUse>,
    a: SlotBuffer,
    a_meta: ValueInfo,
    b: Option<(SlotBuffer, ValueInfo)>,
    out: SlotBuffer,
    out_meta: ValueInfo,
    scratch: Arc<ScratchTracker>,
    actual: Arc<ActualWork>,
}
impl NodeWork {
    fn execute(&self, tile: Tile, cancel: &CancellationToken) -> Result<()> {
        let dt = self.out_meta.dtype;
        let size = mul(tile.end - tile.start, dt.byte_size())?;
        let mut scratch = self.scratch.allocate(size)?;
        if let Some(packed) = &self.packed {
            let a = self.a.read().map_err(ext)?;
            scratch.bytes.resize(size, 0);
            let lhs = a
                .read(0, mul(self.a_meta.elements, dt.byte_size())?)
                .map_err(ext)?;
            let algorithm = if let Some(tuner) = &packed.tuner {
                if packed.rhs.shape()[0] == 0 {
                    packed.algorithm
                } else {
                    let report = tuner
                        .lock()
                        .map_err(ext)?
                        .select_algorithm(&packed.rhs, packed.rows, lhs, tile.range(), || {
                            cancel.is_cancelled()
                        })
                        .map_err(ext)?;
                    if report.cache_hit {
                        self.actual.tuner_hits.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.actual.tuner_misses.fetch_add(1, Ordering::Relaxed);
                        self.actual
                            .tuner_trial_peak
                            .fetch_max(report.trial_scratch_capacity_bytes, Ordering::Relaxed);
                    }
                    let counter = match report.selected {
                        ResidentAlgorithm::SingleRow => &self.actual.tuned_single,
                        ResidentAlgorithm::MultiRow => &self.actual.tuned_multi,
                        ResidentAlgorithm::Blocked { .. } => &self.actual.tuned_blocked,
                    };
                    counter.fetch_add(1, Ordering::Relaxed);
                    report.selected
                }
            } else {
                packed.algorithm
            };
            let stats = packed
                .rhs
                .multiply_tile_algorithm(
                    packed.rows,
                    lhs,
                    tile.range(),
                    &mut scratch.bytes,
                    || cancel.is_cancelled(),
                    algorithm,
                )
                .map_err(ext)?;
            self.actual
                .k_panels
                .fetch_add(stats.k_panels, Ordering::Relaxed);
            if let Some(epilogue) = &packed.epilogue {
                let values = epilogue.apply(
                    dt,
                    packed.rhs.shape()[1],
                    tile.range(),
                    &mut scratch.bytes,
                    || cancel.is_cancelled(),
                )?;
                self.actual
                    .fused_values
                    .fetch_add(values, Ordering::Relaxed);
            }
            self.actual
                .packed_simd
                .fetch_add(stats.simd_groups, Ordering::Relaxed);
            self.actual
                .packed_multirow
                .fetch_add(stats.multirow_blocks, Ordering::Relaxed);
            self.actual
                .packed_scalar
                .fetch_add(stats.scalar_elements, Ordering::Relaxed);
        } else {
            let a = self.a.read().map_err(ext)?;
            let b = self
                .b
                .as_ref()
                .map(|(b, _)| b.read().map_err(ext))
                .transpose()?;
            for i in tile.range() {
                if i % 64 == 0 {
                    cancel.check().map_err(ext)?;
                }
                let y = self.element(i, &a, b.as_deref(), cancel)?;
                match dt {
                    FloatType::F32 => scratch.bytes.extend_from_slice(&(y as f32).to_le_bytes()),
                    FloatType::F64 => scratch.bytes.extend_from_slice(&y.to_le_bytes()),
                }
            }
        }
        cancel.check().map_err(ext)?;
        if scratch.bytes.len() != size {
            return Err(bad("tile byte size mismatch"));
        }
        self.out
            .write()
            .map_err(ext)?
            .write(mul(tile.start, dt.byte_size())?, &scratch.bytes)
            .map_err(ext)?;
        drop(scratch);
        self.actual
            .threads
            .lock()
            .map_err(ext)?
            .insert(std::thread::current().id());
        self.actual.tiles.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn element(
        &self,
        i: usize,
        a: &Buffer,
        b: Option<&Buffer>,
        cancel: &CancellationToken,
    ) -> Result<f64> {
        use Operation::*;
        let m = &self.out_meta;
        let am = &self.a_meta;
        match self.operation {
            Add | Sub | Mul | Div => {
                let bm = &self
                    .b
                    .as_ref()
                    .ok_or_else(|| bad("missing binary input"))?
                    .1;
                let b = b.ok_or_else(|| bad("missing binary buffer"))?;
                binary(
                    self.operation,
                    m.dtype,
                    read(a, am.dtype, broadcast_index(i, &m.shape, &am.shape)?)?,
                    read(b, bm.dtype, broadcast_index(i, &m.shape, &bm.shape)?)?,
                )
            }
            Relu | Neg | Abs | Cast => {
                let x = read(a, am.dtype, i)?;
                Ok(match self.operation {
                    Relu => {
                        if x.is_nan() {
                            x
                        } else if x <= 0. {
                            0.
                        } else {
                            x
                        }
                    }
                    Neg => -x,
                    Abs => x.abs(),
                    Cast => x,
                    _ => unreachable!(),
                })
            }
            Matmul | Sum | Mean | Max | Min | LogSumExp => self
                .indexed
                .as_ref()
                .ok_or_else(|| bad("missing indexed worker plan"))?
                .element(i, m.dtype, a, b, cancel),
            _ => Err(PlanError("unsupported parallel arena operation".into())),
        }
    }
}
