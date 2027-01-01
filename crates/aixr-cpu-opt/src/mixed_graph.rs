//! Native prepared mixed-storage CPU graph. Specializes a checked DAG for
//! bounded dynamic row counts. Activations occupy reusable liveness-planned
//! byte slots; immutable external RHS packs are acquired for the whole run.
//! Explicit compact casts are actual F16/BF16 storage, not dtype labels.
//! Supported fused linear epilogues execute on the same disjoint output
//! tile; no standalone intermediate result or dense weight conversion.
use crate::{
    CpuError, Result, WeightCache, WeightCacheStats, WeightFormat, WeightHandle, WeightLease,
    WeightLeft, WeightTileEvidence,
};
use aixr_core::DType;
use aixr_precision::FloatFormat;
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

fn bad(s: &str) -> CpuError {
    CpuError::InvalidConfig(s.into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(CpuError::Overflow)
}
fn take_bytes(size: usize) -> Result<Vec<u8>> {
    let mut x = Vec::new();
    x.try_reserve_exact(size)
        .map_err(|_| CpuError::Allocation { elements: size })?;
    x.resize(size, 0);
    Ok(x)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphStorage {
    F32,
    F64,
    Compact(FloatFormat),
}
impl GraphStorage {
    pub fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
            Self::Compact(_) => 2,
        }
    }
    fn left(self, bytes: &[u8]) -> WeightLeft<'_> {
        match self {
            Self::F32 => WeightLeft::F32(bytes),
            Self::F64 => WeightLeft::F64(bytes),
            Self::Compact(format) => WeightLeft::CompactLe { format, bytes },
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphValue {
    pub width: usize,
    pub storage: GraphStorage,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphWeight {
    pub k: usize,
    pub n: usize,
    pub format: WeightFormat,
}
impl GraphWeight {
    fn output(self, lhs: GraphStorage) -> Result<GraphStorage> {
        match (self.format, lhs) {
            (WeightFormat::F32, GraphStorage::F32) => Ok(GraphStorage::F32),
            (WeightFormat::F64, GraphStorage::F64) => Ok(GraphStorage::F64),
            (
                WeightFormat::Compact(_) | WeightFormat::Symmetric(_) | WeightFormat::AffineU8,
                GraphStorage::F32 | GraphStorage::Compact(_),
            ) => Ok(GraphStorage::F32),
            _ => Err(bad("incompatible graph storage/weight precision")),
        }
    }
}
/// Epilogue is intentionally ordered and explicit. F32 constants round once
/// per operation to F32, and no contraction/FMA or reordering is allowed.
#[derive(Debug, Clone, PartialEq)]
pub enum LinearPostOp {
    Bias(Vec<f64>),
    Scale(Vec<f64>),
    Relu,
}
impl LinearPostOp {
    fn validate(&self, n: usize) -> Result<()> {
        if let Self::Bias(v) | Self::Scale(v) = self {
            if !(v.len() == 1 || v.len() == n) {
                return Err(CpuError::Shape("linear post-op width".into()));
            }
        }
        Ok(())
    }
}
/// All references are earlier globally indexed values: first graph inputs,
/// then one value per node in provided topological order.
#[derive(Debug, Clone, PartialEq)]
pub enum MixedOp {
    Linear {
        input: usize,
        weight: usize,
        post_ops: Vec<LinearPostOp>,
    },
    Add {
        left: usize,
        right: usize,
    },
    CastCompact {
        input: usize,
        format: FloatFormat,
    },
    DecodeCompact {
        input: usize,
    },
    Alias {
        input: usize,
    },
}
impl MixedOp {
    fn inputs(&self) -> [Option<usize>; 2] {
        match self {
            Self::Linear { input, .. }
            | Self::CastCompact { input, .. }
            | Self::DecodeCompact { input }
            | Self::Alias { input } => [Some(*input), None],
            Self::Add { left, right } => [Some(*left), Some(*right)],
        }
    }
}
#[derive(Debug, Clone)]
pub struct MixedGraph {
    pub inputs: Vec<GraphValue>,
    pub weights: Vec<GraphWeight>,
    pub nodes: Vec<MixedOp>,
    pub outputs: Vec<usize>,
}
#[derive(Debug, Clone, Copy)]
pub struct MixedLimits {
    pub max_nodes: usize,
    pub max_inputs: usize,
    pub max_weights: usize,
    pub max_outputs: usize,
    pub max_width: usize,
    pub max_rows: usize,
    pub max_work_terms: usize,
    /// All retained specialization activation slots, including their actual
    /// Vec capacities, excluding borrowed graph inputs and returned output
    /// buffers (separate caps). Not a process RSS guarantee.
    pub arena_capacity_bytes: usize,
    pub output_capacity_bytes: usize,
    pub input_bytes: usize,
    pub max_specializations: usize,
    pub max_post_op_elements: usize,
    pub tile_elements: usize,
}
impl Default for MixedLimits {
    fn default() -> Self {
        Self {
            max_nodes: 1024,
            max_inputs: 64,
            max_weights: 1024,
            max_outputs: 64,
            max_width: 65536,
            max_rows: 4096,
            max_work_terms: 1_000_000_000,
            arena_capacity_bytes: 256 * 1024 * 1024,
            output_capacity_bytes: 64 * 1024 * 1024,
            input_bytes: 64 * 1024 * 1024,
            max_specializations: 4,
            max_post_op_elements: 1_000_000,
            tile_elements: 16 * 1024,
        }
    }
}
struct Validated {
    graph: MixedGraph,
    metas: Vec<GraphValue>,
    last_use: Vec<usize>,
    work_per_row: usize,
}
impl Validated {
    fn check(graph: MixedGraph, limits: MixedLimits) -> Result<Self> {
        if graph.nodes.len() > limits.max_nodes
            || graph.inputs.len() > limits.max_inputs
            || graph.weights.len() > limits.max_weights
            || graph.outputs.len() > limits.max_outputs
            || graph.outputs.is_empty()
            || limits.max_specializations == 0
            || limits.tile_elements == 0
            || limits.max_work_terms == 0
        {
            return Err(bad("mixed graph limits"));
        }
        let count = add(graph.nodes.len(), graph.inputs.len())?;
        let mut metas = Vec::with_capacity(count);
        metas.extend_from_slice(&graph.inputs);
        let mut canonical: Vec<_> = (0..graph.inputs.len()).collect();
        for m in &graph.inputs {
            if m.width > limits.max_width {
                return Err(bad("input width cap"));
            }
        }
        for w in &graph.weights {
            if w.k > limits.max_width || w.n > limits.max_width {
                return Err(bad("weight width cap"));
            }
        }
        let mut work = 0;
        let mut post_elements = 0;
        for (step, node) in graph.nodes.iter().enumerate() {
            let i = add(graph.inputs.len(), step)?;
            let get = |id: usize| {
                metas
                    .get(id)
                    .copied()
                    .ok_or_else(|| bad("mixed graph reference must be earlier"))
            };
            let meta = match node {
                MixedOp::Linear {
                    input,
                    weight,
                    post_ops,
                } => {
                    let lhs = get(*input)?;
                    let w = graph
                        .weights
                        .get(*weight)
                        .copied()
                        .ok_or_else(|| bad("mixed graph weight index"))?;
                    if lhs.width != w.k || post_ops.len() > 16 {
                        return Err(CpuError::Shape(
                            "mixed linear dimension or epilogue cap".into(),
                        ));
                    }
                    let dtype = w.output(lhs.storage)?;
                    for p in post_ops {
                        p.validate(w.n)?;
                        if let LinearPostOp::Bias(v) | LinearPostOp::Scale(v) = p {
                            post_elements = add(post_elements, v.len())?;
                            if post_elements > limits.max_post_op_elements {
                                return Err(bad("mixed epilogue data cap"));
                            }
                        }
                    }
                    work = add(work, mul(w.n, add(w.k, post_ops.len())?)?)?;
                    // Zero K still writes all output elements and iterates tiles.
                    work = add(work, w.n)?;
                    GraphValue {
                        width: w.n,
                        storage: dtype,
                    }
                }
                MixedOp::Add { left, right } => {
                    let l = get(*left)?;
                    let r = get(*right)?;
                    if l != r || matches!(l.storage, GraphStorage::Compact(_)) {
                        return Err(CpuError::Shape(
                            "mixed Add exact dense shape and dtype".into(),
                        ));
                    }
                    work = add(work, l.width)?;
                    l
                }
                MixedOp::CastCompact { input, format } => {
                    let a = get(*input)?;
                    if a.storage != GraphStorage::F32 {
                        return Err(bad("compact cast requires F32"));
                    }
                    work = add(work, a.width)?;
                    GraphValue {
                        width: a.width,
                        storage: GraphStorage::Compact(*format),
                    }
                }
                MixedOp::DecodeCompact { input } => {
                    let a = get(*input)?;
                    if !matches!(a.storage, GraphStorage::Compact(_)) {
                        return Err(bad("decode requires compact input"));
                    }
                    work = add(work, a.width)?;
                    GraphValue {
                        width: a.width,
                        storage: GraphStorage::F32,
                    }
                }
                MixedOp::Alias { input } => get(*input)?,
            };
            let c = if let MixedOp::Alias { input } = node {
                canonical[*input]
            } else {
                i
            };
            canonical.push(c);
            metas.push(meta);
        }
        let mut last_use = vec![0; count];
        // Each node creates a value even if unused (no implicit DCE).
        for (step, node) in graph.nodes.iter().enumerate() {
            let id = graph.inputs.len() + step;
            if canonical[id] == id {
                last_use[id] = step;
            }
            for input in node.inputs().into_iter().flatten() {
                let c = canonical[input];
                last_use[c] = last_use[c].max(step);
            }
        }
        for &output in &graph.outputs {
            let c = *canonical
                .get(output)
                .ok_or_else(|| bad("mixed graph output index"))?;
            last_use[c] = graph.nodes.len();
        }
        Ok(Self {
            graph,
            metas,
            last_use,
            work_per_row: work,
        })
    }
    fn bytes(&self, id: usize, rows: usize) -> Result<usize> {
        let meta = self.metas[id];
        mul(mul(rows, meta.width)?, meta.storage.element_bytes())
    }
}
#[derive(Debug, Clone, Copy)]
enum Place {
    Input(usize),
    Arena(usize),
}
#[derive(Debug)]
struct Plan {
    rows: usize,
    locations: Vec<Place>,
    slots: Vec<Vec<u8>>,
    capacity: usize,
    reuse_events: usize,
    peak_live_bytes: usize,
}
impl Plan {
    fn make(v: &Validated, rows: usize, capacity_budget: usize) -> Result<Self> {
        let mut locations = Vec::with_capacity(v.metas.len());
        locations.extend((0..v.graph.inputs.len()).map(Place::Input));
        let mut sizes: Vec<usize> = Vec::new();
        let mut owners: Vec<Option<usize>> = Vec::new();
        let mut reuse_events = 0;
        let mut live = 0;
        let mut peak = 0;
        let mut reserved = 0;
        for (step, node) in v.graph.nodes.iter().enumerate() {
            for owner in &mut owners {
                if owner.is_some_and(|o| v.last_use[o] < step) {
                    let id = owner.take().expect("checked owner");
                    live -= v.bytes(id, rows)?;
                }
            }
            let id = v.graph.inputs.len() + step;
            if let MixedOp::Alias { input } = node {
                locations.push(locations[*input]);
                continue;
            }
            let size = v.bytes(id, rows)?;
            let best = sizes
                .iter()
                .enumerate()
                .filter(|(i, &s)| owners[*i].is_none() && s >= size)
                .min_by_key(|(i, &s)| (s, *i))
                .map(|(i, _)| i);
            let slot = if let Some(i) = best {
                reuse_events += 1;
                i
            } else {
                reserved = add(reserved, size)?;
                if reserved > capacity_budget {
                    return Err(bad("mixed arena specialization cap"));
                }
                sizes.push(size);
                owners.push(None);
                sizes.len() - 1
            };
            owners[slot] = Some(id);
            locations.push(Place::Arena(slot));
            live = add(live, size)?;
            peak = peak.max(live);
        }
        let mut slots = Vec::with_capacity(sizes.len());
        let mut capacity = 0;
        for size in sizes {
            let x = take_bytes(size)?;
            capacity = add(capacity, x.capacity())?;
            if capacity > capacity_budget {
                return Err(bad("mixed actual arena capacity cap"));
            }
            slots.push(x);
        }
        Ok(Self {
            rows,
            locations,
            slots,
            capacity,
            reuse_events,
            peak_live_bytes: peak,
        })
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MixedSessionStats {
    pub retained_specializations: usize,
    pub retained_arena_bytes: usize,
    pub plan_hits: u64,
    pub plan_misses: u64,
    pub plan_evictions: u64,
    pub actual_slot_allocations: u64,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MixedEvidence {
    pub rows: usize,
    pub work_terms: usize,
    pub node_dispatches: usize,
    pub linear_tiles: usize,
    pub simd_groups: usize,
    pub scalar_outputs: usize,
    pub decoded_weights: usize,
    pub compact_left_reads: usize,
    pub fused_post_ops: usize,
    pub aliases: usize,
    pub compact_cast_elements: usize,
    pub dense_conversion_bytes: usize,
    pub arena_slots: usize,
    pub arena_capacity_bytes: usize,
    pub peak_live_activation_bytes: usize,
    pub allocation_reuse_events: usize,
    pub arena_reused: bool,
    pub output_capacity_bytes: usize,
    pub elapsed_ns: u128,
    pub cache: WeightCacheStats,
    pub session: MixedSessionStats,
    /// Actual compiled CPU route only; legacy serial path leaves these zero.
    pub compiled_linear_hits: usize,
    pub compiled_linear_misses: usize,
    pub compiled_workers: usize,
    pub compiled_verified_pinned_workers: usize,
    pub compiled_outer_k_panels: usize,
    pub compiled_inner_k_panels: usize,
    pub compiled_n_panels: usize,
    pub compiled_decoded_left_scalars: usize,
    pub worker_scratch_capacity_bytes: usize,
}
#[derive(Debug)]
pub struct MixedOutput {
    pub meta: GraphValue,
    pub rows: usize,
    pub bytes: Vec<u8>,
}
impl MixedOutput {
    pub fn f32_values(&self) -> Result<Vec<f32>> {
        if self.meta.storage != GraphStorage::F32 {
            return Err(bad("output is not F32"));
        }
        Ok(self
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect())
    }
    pub fn f64_values(&self) -> Result<Vec<f64>> {
        if self.meta.storage != GraphStorage::F64 {
            return Err(bad("output is not F64"));
        }
        Ok(self
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|x| f64::from_le_bytes(*x))
            .collect())
    }
}
#[derive(Debug)]
pub struct MixedRun {
    pub outputs: Vec<MixedOutput>,
    pub evidence: MixedEvidence,
}
pub struct MixedSession {
    validated: Validated,
    limits: MixedLimits,
    plans: VecDeque<Plan>,
    stats: MixedSessionStats,
}
impl MixedSession {
    pub fn new(graph: MixedGraph, limits: MixedLimits) -> Result<Self> {
        Ok(Self {
            validated: Validated::check(graph, limits)?,
            limits,
            plans: VecDeque::new(),
            stats: MixedSessionStats::default(),
        })
    }
    pub fn stats(&self) -> MixedSessionStats {
        self.stats
    }
    fn acquire_plan(&mut self, rows: usize) -> Result<(Plan, bool)> {
        if let Some(i) = self.plans.iter().position(|p| p.rows == rows) {
            self.stats.plan_hits = self.stats.plan_hits.saturating_add(1);
            let p = self.plans.remove(i).expect("plan found");
            self.stats.retained_arena_bytes -= p.capacity;
            self.stats.retained_specializations -= 1;
            return Ok((p, true));
        }
        self.stats.plan_misses = self.stats.plan_misses.saturating_add(1);
        // Compute theoretical arena plan separately before actual admission;
        // temporarily pessimistic policy attempts max available, evicts one
        // idle specialization and retries only on arena capacity rejection.
        loop {
            let available = self.limits.arena_capacity_bytes - self.stats.retained_arena_bytes;
            if self.plans.len() < self.limits.max_specializations {
                match Plan::make(&self.validated, rows, available) {
                    Ok(p) => {
                        self.stats.actual_slot_allocations = self
                            .stats
                            .actual_slot_allocations
                            .saturating_add(p.slots.len() as u64);
                        return Ok((p, false));
                    }
                    Err(CpuError::InvalidConfig(s))
                        if s == "mixed arena specialization cap"
                            || s == "mixed actual arena capacity cap" => {}
                    Err(e) => return Err(e),
                }
            }
            if let Some(p) = self.plans.pop_front() {
                self.stats.plan_evictions = self.stats.plan_evictions.saturating_add(1);
                self.stats.retained_arena_bytes -= p.capacity;
                self.stats.retained_specializations -= 1;
            } else {
                return Err(bad("mixed arena specialization exceeds global cap"));
            }
        }
    }
    fn return_plan(&mut self, p: Plan) {
        self.stats.retained_arena_bytes += p.capacity;
        self.stats.retained_specializations += 1;
        self.plans.push_back(p);
    }
    /// Validate feeds, shapes, dtype and all versioned handles before the
    /// first native operation. Legacy handles never silently use new bytes.
    /// The checked leases hold their weight generations through execution;
    /// partial output cannot escape on cancellation or native failure.
    pub fn run(
        &mut self,
        cache: &WeightCache,
        rows: usize,
        feeds: &[&[u8]],
        handles: &[WeightHandle],
        cancel: impl FnMut() -> bool,
    ) -> Result<MixedRun> {
        self.run_inner(cache, rows, feeds, handles, cancel, None)
    }

    /// Real shared compiled linear route, with per-job caller-accounted
    /// worker scratch. Each mutable activation remains session-local.
    pub fn run_compiled(
        &mut self,
        cache: &WeightCache,
        rows: usize,
        feeds: &[&[u8]],
        handles: &[WeightHandle],
        plan: CompiledGraphExecution<'_>,
    ) -> Result<MixedRun> {
        let cancel = plan.cancel;
        self.run_inner(
            cache,
            rows,
            feeds,
            handles,
            || cancel.load(Ordering::Acquire),
            Some(plan),
        )
    }

    fn run_inner(
        &mut self,
        cache: &WeightCache,
        rows: usize,
        feeds: &[&[u8]],
        handles: &[WeightHandle],
        mut cancel: impl FnMut() -> bool,
        compiled: Option<CompiledGraphExecution<'_>>,
    ) -> Result<MixedRun> {
        let v = &self.validated;
        if rows > self.limits.max_rows
            || feeds.len() != v.graph.inputs.len()
            || handles.len() != v.graph.weights.len()
        {
            return Err(bad("mixed row/feed/weight admission"));
        }
        let terms = mul(rows, v.work_per_row)?;
        if terms > self.limits.max_work_terms {
            return Err(bad("mixed work bound"));
        }
        let mut input_bytes = 0;
        for (i, f) in feeds.iter().enumerate() {
            let b = v.bytes(i, rows)?;
            if b != f.len() {
                return Err(CpuError::Shape("mixed exact feed byte size".into()));
            }
            input_bytes = add(input_bytes, b)?;
        }
        if input_bytes > self.limits.input_bytes {
            return Err(bad("mixed input byte cap"));
        }
        let output_bytes = v
            .graph
            .outputs
            .iter()
            .try_fold(0, |a, &id| add(a, v.bytes(id, rows)?))?;
        if output_bytes > self.limits.output_capacity_bytes {
            return Err(bad("mixed output byte cap"));
        }
        // A repeated constant handle is acquired once per run, even when
        // referenced through separate graph weight slots. Cloning a lease
        // shares the actual immutable pack and never re-packs or copies it.
        let mut unique = std::collections::HashMap::<WeightHandle, WeightLease>::new();
        let weights = handles
            .iter()
            .zip(&v.graph.weights)
            .map(|(&h, w)| {
                let lease = if let Some(lease) = unique.get(&h) {
                    lease.clone()
                } else {
                    let lease = cache.acquire(h)?;
                    unique.insert(h, lease.clone());
                    lease
                };
                if lease.shape() != [w.k, w.n] || lease.format() != w.format {
                    return Err(bad("mixed exact weight descriptor mismatch"));
                }
                Ok(lease)
            })
            .collect::<Result<Vec<_>>>()?;
        if cancel() {
            return Err(CpuError::Cancelled);
        }
        let (mut plan, hit) = self.acquire_plan(rows)?;
        let now = Instant::now();
        let result = execute(
            &self.validated,
            self.limits,
            &mut plan,
            feeds,
            &weights,
            &mut cancel,
            compiled,
        );
        self.return_plan(plan);
        let (outputs, mut e) = result?;
        e.rows = rows;
        e.work_terms = terms;
        e.arena_reused = hit;
        e.elapsed_ns = now.elapsed().as_nanos();
        e.cache = cache.stats()?;
        e.session = self.stats;
        Ok(MixedRun {
            outputs,
            evidence: e,
        })
    }
}
fn read_place<'a>(
    place: Place,
    feeds: &[&'a [u8]],
    before: &'a [Vec<u8>],
    after: &'a [Vec<u8>],
    boundary: usize,
    len: usize,
) -> Result<&'a [u8]> {
    let data = match place {
        Place::Input(i) => feeds[i],
        Place::Arena(i) if i < boundary => &before[i],
        Place::Arena(i) if i > boundary => &after[i - boundary - 1],
        _ => {
            return Err(CpuError::InternalShape(
                "mixed live input/output alias".into(),
            ))
        }
    };
    data.get(..len)
        .ok_or_else(|| CpuError::InternalShape("mixed planned extent".into()))
}
fn add_evidence(e: &mut MixedEvidence, s: WeightTileEvidence) -> Result<()> {
    e.simd_groups = add(e.simd_groups, s.simd_groups)?;
    e.scalar_outputs = add(e.scalar_outputs, s.scalar_outputs)?;
    e.decoded_weights = add(e.decoded_weights, s.decoded_weights)?;
    e.compact_left_reads = add(e.compact_left_reads, s.compact_left_reads)?;
    e.dense_conversion_bytes = add(e.dense_conversion_bytes, s.dense_conversion_bytes)?;
    Ok(())
}
pub(crate) fn epilogue(
    dtype: DType,
    n: usize,
    flat_start: usize,
    out: &mut [u8],
    ops: &[LinearPostOp],
    cancel: &mut impl FnMut() -> bool,
) -> Result<()> {
    // Every tile has exact output dtype alignment, even if n is zero.
    macro_rules! run {
        ($t:ty,$size:literal) => {
            for (i, x) in out.as_chunks_mut::<$size>().0.iter_mut().enumerate() {
                if i % 64 == 0 && cancel() {
                    return Err(CpuError::Cancelled);
                }
                let c = (flat_start + i) % n;
                let mut v = <$t>::from_le_bytes(*x);
                for op in ops {
                    match op {
                        LinearPostOp::Bias(a) => v += a[if a.len() == 1 { 0 } else { c }] as $t,
                        LinearPostOp::Scale(a) => v *= a[if a.len() == 1 { 0 } else { c }] as $t,
                        LinearPostOp::Relu => {
                            if v <= 0.0 {
                                v = 0.0
                            }
                        }
                    }
                }
                *x = v.to_le_bytes();
            }
        };
    }
    match dtype {
        DType::F32 => run!(f32, 4),
        DType::F64 => run!(f64, 8),
    }
    Ok(())
}
pub struct CompiledGraphExecution<'a> {
    pub cache: &'a crate::PrimitiveCache,
    pub scratch: &'a mut crate::WorkerScratchSet,
    pub cancel: &'a AtomicBool,
}
fn execute(
    v: &Validated,
    l: MixedLimits,
    p: &mut Plan,
    feeds: &[&[u8]],
    weights: &[WeightLease],
    cancel: &mut impl FnMut() -> bool,
    mut compiled: Option<CompiledGraphExecution<'_>>,
) -> Result<(Vec<MixedOutput>, MixedEvidence)> {
    let mut e = MixedEvidence {
        arena_slots: p.slots.len(),
        arena_capacity_bytes: p.capacity,
        peak_live_activation_bytes: p.peak_live_bytes,
        allocation_reuse_events: p.reuse_events,
        ..Default::default()
    };
    let rows = p.rows;
    for (step, node) in v.graph.nodes.iter().enumerate() {
        if cancel() {
            return Err(CpuError::Cancelled);
        }
        let id = v.graph.inputs.len() + step;
        if matches!(node, MixedOp::Alias { .. }) {
            e.aliases += 1;
            continue;
        }
        let Place::Arena(slot) = p.locations[id] else {
            return Err(CpuError::InternalShape(
                "mixed node output not arena".into(),
            ));
        };
        let (before, rest) = p.slots.split_at_mut(slot);
        let (out, after) = rest.split_first_mut().expect("checked slot");
        let b = v.bytes(id, rows)?;
        let out = &mut out[..b];
        let read = |i: usize| {
            read_place(
                p.locations[i],
                feeds,
                before,
                after,
                slot,
                v.bytes(i, rows)?,
            )
        };
        let meta = v.metas[id];
        let count = mul(rows, meta.width)?;
        e.node_dispatches += 1;
        match node {
            MixedOp::Linear {
                input,
                weight,
                post_ops,
            } => {
                let lease = &weights[*weight];
                let a = read(*input)?;
                let size = meta.storage.element_bytes();
                let dt = lease.output_dtype();
                if let Some(native) = compiled.as_mut() {
                    let report = native.cache.execute(
                        crate::PrimitiveShape {
                            rows,
                            k: v.metas[*input].width,
                            n: meta.width,
                            lhs_storage: v.metas[*input].storage,
                            weight_format: lease.format(),
                            kernel: lease.kernel(),
                            tile_elements: l.tile_elements,
                        },
                        post_ops,
                        lease,
                        v.metas[*input].storage.left(a),
                        out,
                        native.scratch,
                        native.cancel,
                    )?;
                    e.compiled_linear_hits =
                        add(e.compiled_linear_hits, usize::from(report.cache_hit))?;
                    e.compiled_linear_misses =
                        add(e.compiled_linear_misses, usize::from(!report.cache_hit))?;
                    e.compiled_workers = add(e.compiled_workers, report.workers)?;
                    e.compiled_verified_pinned_workers = add(
                        e.compiled_verified_pinned_workers,
                        report.verified_pinned_workers,
                    )?;
                    e.compiled_outer_k_panels =
                        add(e.compiled_outer_k_panels, report.outer_k_panels)?;
                    e.compiled_inner_k_panels =
                        add(e.compiled_inner_k_panels, report.inner_k_panels)?;
                    e.compiled_n_panels = add(e.compiled_n_panels, report.n_panels)?;
                    e.compiled_decoded_left_scalars =
                        add(e.compiled_decoded_left_scalars, report.decoded_left_scalars)?;
                    e.worker_scratch_capacity_bytes = e
                        .worker_scratch_capacity_bytes
                        .max(report.worker_scratch_payload_bytes);
                    e.linear_tiles = add(e.linear_tiles, report.tiles)?;
                    e.fused_post_ops = add(e.fused_post_ops, report.fused_post_ops)?;
                    add_evidence(&mut e, report.tile)?;
                    continue;
                }
                for start in (0..count).step_by(l.tile_elements) {
                    let end = start.saturating_add(l.tile_elements).min(count);
                    let tile = &mut out[start * size..end * size];
                    let s = lease.multiply_tile(
                        rows,
                        v.metas[*input].storage.left(a),
                        start..end,
                        tile,
                        &mut *cancel,
                    )?;
                    add_evidence(&mut e, s)?;
                    e.linear_tiles += 1;
                    if !post_ops.is_empty() {
                        epilogue(dt, meta.width, start, tile, post_ops, cancel)?;
                        e.fused_post_ops =
                            add(e.fused_post_ops, mul(end - start, post_ops.len())?)?;
                    }
                }
            }
            MixedOp::Add { left, right } => {
                let a = read(*left)?;
                let b = read(*right)?;
                macro_rules! sum {
                    ($t:ty,$size:literal) => {
                        for (i, ((x, y), z)) in a
                            .as_chunks::<$size>()
                            .0
                            .iter()
                            .zip(b.as_chunks::<$size>().0)
                            .zip(out.as_chunks_mut::<$size>().0)
                            .enumerate()
                        {
                            if i % 64 == 0 && cancel() {
                                return Err(CpuError::Cancelled);
                            }
                            *z = (<$t>::from_le_bytes(*x) + <$t>::from_le_bytes(*y)).to_le_bytes();
                        }
                    };
                }
                match meta.storage {
                    GraphStorage::F32 => sum!(f32, 4),
                    GraphStorage::F64 => sum!(f64, 8),
                    _ => return Err(bad("mixed add dtype")),
                }
            }
            MixedOp::CastCompact { input, format } => {
                let a = read(*input)?;
                for (i, (x, y)) in a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<2>().0)
                    .enumerate()
                {
                    if i % 64 == 0 && cancel() {
                        return Err(CpuError::Cancelled);
                    }
                    *y = format.encode_f32(f32::from_le_bytes(*x)).to_le_bytes();
                }
                e.compact_cast_elements = add(e.compact_cast_elements, count)?;
            }
            MixedOp::DecodeCompact { input } => {
                let a = read(*input)?;
                let GraphStorage::Compact(format) = v.metas[*input].storage else {
                    return Err(bad("mixed decode dtype"));
                };
                for (i, (x, y)) in a
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<4>().0)
                    .enumerate()
                {
                    if i % 64 == 0 && cancel() {
                        return Err(CpuError::Cancelled);
                    }
                    *y = format.decode_f32(u16::from_le_bytes(*x)).to_le_bytes();
                }
                // This is an explicitly requested activation conversion;
                // not an implicit weight or LHS materialization in GEMM.
                e.dense_conversion_bytes = add(e.dense_conversion_bytes, out.len())?;
            }
            MixedOp::Alias { .. } => unreachable!(),
        }
    }
    let mut outputs = Vec::with_capacity(v.graph.outputs.len());
    for &id in &v.graph.outputs {
        if cancel() {
            return Err(CpuError::Cancelled);
        }
        let data = match p.locations[id] {
            Place::Input(i) => feeds[i],
            Place::Arena(i) => &p.slots[i],
        };
        let size = v.bytes(id, rows)?;
        let mut bytes = take_bytes(size)?;
        e.output_capacity_bytes = add(e.output_capacity_bytes, bytes.capacity())?;
        if e.output_capacity_bytes > l.output_capacity_bytes {
            return Err(bad("mixed actual output capacity cap"));
        }
        bytes.copy_from_slice(&data[..size]);
        outputs.push(MixedOutput {
            meta: v.metas[id],
            rows,
            bytes,
        });
    }
    if cancel() {
        return Err(CpuError::Cancelled);
    }
    Ok((outputs, e))
}
