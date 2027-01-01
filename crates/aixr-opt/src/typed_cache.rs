//! Bounded reusable CPU-native compiler plan cache. Graph, exact constants,
//! shape/dtype, source layout, every verifier limit, native backend contract
//! and pass policy are part of the canonical specialization identity. A
//! retained caller lease prevents eviction; no stale plan may be mutated.
//! Bytes charged are deliberately conservative logical/serialized bytes,
//! not a claim about allocator RSS.
use crate::typed::{optimize_typed, TypedOptimizationOptions, TypedOptimizedGraph};
use crate::{OptError, Result};
use aixr_typed_graph as tg;
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum PlanProvider {
    CpuNative,
    VulkanStrict,
}
const PLAN_ABI: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FeedLayout {
    /// Signed strides in scalar-element units. Negative and zero strides
    /// are legal read-only views, with independent owned output materialization.
    pub strides: Vec<i64>,
    pub offset: usize,
    pub storage_elements: usize,
}
pub type FeedLayouts = BTreeMap<String, FeedLayout>;
pub type PhysicalFeeds = BTreeMap<String, Vec<u8>>;

fn invalid(e: impl ToString) -> OptError {
    OptError::Invariant(e.to_string())
}
fn overflow(label: &'static str) -> OptError {
    OptError::ArithmeticOverflow(label)
}

impl FeedLayout {
    pub fn dense(shape: &[usize]) -> Result<Self> {
        let layout = aixr_core::Layout::contiguous(shape).map_err(invalid)?;
        Ok(Self {
            strides: layout
                .strides()
                .iter()
                .map(|&x| i64::try_from(x).map_err(|_| overflow("dense stride")))
                .collect::<Result<_>>()?,
            offset: 0,
            storage_elements: aixr_core::Layout::checked_numel(shape).map_err(invalid)?,
        })
    }
    fn validate(&self, shape: &[usize]) -> Result<usize> {
        if self.strides.len() != shape.len() {
            return Err(invalid("feed layout rank mismatch"));
        }
        let n = aixr_core::Layout::checked_numel(shape).map_err(invalid)?;
        if n == 0 {
            if self.offset > self.storage_elements {
                return Err(invalid("empty view offset beyond backing"));
            }
            return Ok(0);
        }
        let mut min = i128::try_from(self.offset).map_err(|_| overflow("feed base offset"))?;
        let mut max = min;
        for (&extent, &stride) in shape.iter().zip(&self.strides) {
            let delta = i128::try_from(extent - 1)
                .map_err(|_| overflow("feed extent"))?
                .checked_mul(i128::from(stride))
                .ok_or_else(|| overflow("feed span"))?;
            if delta < 0 {
                min = min
                    .checked_add(delta)
                    .ok_or_else(|| overflow("feed lower span"))?;
            } else {
                max = max
                    .checked_add(delta)
                    .ok_or_else(|| overflow("feed upper span"))?;
            }
        }
        if min < 0
            || max
                >= i128::try_from(self.storage_elements)
                    .map_err(|_| overflow("feed backing size"))?
        {
            return Err(invalid("feed layout addresses outside backing"));
        }
        Ok(n)
    }
    fn materialize(
        &self,
        shape: &[usize],
        dtype: tg::DType,
        physical: &[u8],
    ) -> Result<tg::BinaryLiteral> {
        let count = self.validate(shape)?;
        let scalar = dtype.bytes();
        let physical_bytes = self
            .storage_elements
            .checked_mul(scalar)
            .ok_or_else(|| overflow("physical feed bytes"))?;
        if physical.len() != physical_bytes {
            return Err(invalid(
                "physical feed byte count differs from specialization",
            ));
        }
        let logical_bytes = count
            .checked_mul(scalar)
            .ok_or_else(|| overflow("logical feed bytes"))?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(logical_bytes)
            .map_err(|_| invalid("logical feed allocation failed"))?;
        for linear in 0..count {
            let mut remainder = linear;
            let mut addr = i128::try_from(self.offset).map_err(|_| overflow("feed offset"))?;
            for (&extent, &stride) in shape.iter().zip(&self.strides).rev() {
                let index = remainder % extent;
                remainder /= extent;
                let delta = i128::try_from(index)
                    .map_err(|_| overflow("logical coordinate"))?
                    .checked_mul(i128::from(stride))
                    .ok_or_else(|| overflow("strided coordinate"))?;
                addr = addr
                    .checked_add(delta)
                    .ok_or_else(|| overflow("strided address"))?;
            }
            let addr =
                usize::try_from(addr).map_err(|_| invalid("negative or oversized address"))?;
            let start = addr
                .checked_mul(scalar)
                .ok_or_else(|| overflow("physical address byte offset"))?;
            let end = start
                .checked_add(scalar)
                .ok_or_else(|| overflow("physical address end"))?;
            let lane = physical
                .get(start..end)
                .ok_or_else(|| invalid("feed lane outside backing"))?;
            if dtype == tg::DType::Bool && lane[0] > 1 {
                return Err(invalid("noncanonical selected BOOL byte"));
            }
            output.extend_from_slice(lane);
        }
        Ok(tg::BinaryLiteral {
            shape: shape.to_vec(),
            dtype,
            bytes: output,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheCapacity {
    pub max_entries: usize,
    pub max_charged_bytes: usize,
    pub max_key_bytes: usize,
}
impl Default for CacheCapacity {
    fn default() -> Self {
        Self {
            max_entries: 16,
            max_charged_bytes: 128 * 1024 * 1024,
            max_key_bytes: 8 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub compilations: u64,
    pub rejections: u64,
    pub evictions: u64,
    pub entries: usize,
    pub charged_bytes: usize,
    pub leased_entries: usize,
}
#[derive(Debug)]
pub struct CachedPlan {
    optimized: TypedOptimizedGraph,
    limits: tg::Limits,
    layouts: FeedLayouts,
    charged_bytes: usize,
    physical_input_bytes: usize,
    materialized_input_bytes: usize,
}
impl CachedPlan {
    pub fn graph(&self) -> &tg::Graph {
        self.optimized.graph()
    }
    pub fn report(&self) -> &crate::typed::TypedOptimizationReport {
        self.optimized.report()
    }
    pub fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }
    pub fn physical_input_bytes(&self) -> usize {
        self.physical_input_bytes
    }
    pub fn materialized_input_bytes(&self) -> usize {
        self.materialized_input_bytes
    }
    pub fn layouts(&self) -> &FeedLayouts {
        &self.layouts
    }
    pub fn execute(&self, inputs: &PhysicalFeeds) -> Result<tg::BinaryTensorSet> {
        if inputs.len() != self.layouts.len()
            || inputs.keys().any(|id| !self.layouts.contains_key(id))
        {
            return Err(invalid("unexpected or missing physical feed IDs"));
        }
        let mut feeds = tg::BinaryTensorSet::new();
        for input in self.graph().inputs.iter().filter(|i| i.constant.is_none()) {
            let physical = inputs
                .get(&input.id)
                .ok_or_else(|| invalid("missing physical feed"))?;
            let layout = self
                .layouts
                .get(&input.id)
                .ok_or_else(|| invalid("missing feed layout"))?;
            feeds.insert(
                input.id.clone(),
                layout.materialize(&input.shape, input.dtype, physical)?,
            );
        }
        self.optimized
            .execute_binary(&feeds, &self.limits)
            .map_err(invalid)
    }
}
#[derive(Debug)]
struct Entry {
    plan: Arc<CachedPlan>,
    last_use: u64,
}
#[derive(Debug, Default)]
struct State {
    entries: BTreeMap<Vec<u8>, Entry>,
    stamp: u64,
    stats: CacheStats,
}

#[derive(Debug)]
pub struct TypedPlanCache {
    capacity: CacheCapacity,
    state: Mutex<State>,
}

struct BoundedKey {
    bytes: Vec<u8>,
    max: usize,
}
impl Write for BoundedKey {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.max.saturating_sub(self.bytes.len()) {
            return Err(io::Error::other("canonical plan key exceeds byte cap"));
        }
        self.bytes
            .try_reserve(bytes.len())
            .map_err(|_| io::Error::other("key allocation failed"))?;
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
fn limits_key(l: &tg::Limits) -> [u128; 10] {
    [
        l.max_inputs as u128,
        l.max_nodes as u128,
        l.max_outputs as u128,
        l.max_edges as u128,
        l.max_rank as u128,
        l.max_elements as u128,
        l.max_logical_bytes as u128,
        u128::from(l.max_scalar_work),
        l.max_id_bytes as u128,
        l.max_file_bytes as u128,
    ]
}
fn validate_layouts(
    graph: &tg::Graph,
    layouts: &FeedLayouts,
    limits: &tg::Limits,
) -> Result<(usize, usize)> {
    if graph.inputs.iter().filter(|i| i.constant.is_none()).count() != layouts.len() {
        return Err(invalid("feed layout count differs from signature"));
    }
    let mut physical = 0usize;
    let mut logical = 0usize;
    for input in &graph.inputs {
        if input.constant.is_some() {
            if layouts.contains_key(&input.id) {
                return Err(invalid("constant cannot be supplied as physical feed"));
            }
            continue;
        }
        let layout = layouts
            .get(&input.id)
            .ok_or_else(|| invalid("missing layout for external input"))?;
        let n = layout.validate(&input.shape)?;
        let storage_bytes = layout
            .storage_elements
            .checked_mul(input.dtype.bytes())
            .ok_or_else(|| overflow("feed backing bytes"))?;
        let num_bytes = n
            .checked_mul(input.dtype.bytes())
            .ok_or_else(|| overflow("materialized feed bytes"))?;
        physical = physical
            .checked_add(storage_bytes)
            .ok_or_else(|| overflow("total physical bytes"))?;
        logical = logical
            .checked_add(num_bytes)
            .ok_or_else(|| overflow("total logical feed bytes"))?;
    }
    if physical > limits.max_logical_bytes || logical > limits.max_logical_bytes {
        return Err(invalid(
            "physical or logical feed bytes exceed specialization limit",
        ));
    }
    Ok((physical, logical))
}

impl TypedPlanCache {
    pub fn new(capacity: CacheCapacity) -> Result<Self> {
        if capacity.max_entries == 0
            || capacity.max_charged_bytes == 0
            || capacity.max_key_bytes == 0
        {
            return Err(invalid("nonzero cache capacities required"));
        }
        Ok(Self {
            capacity,
            state: Mutex::new(State::default()),
        })
    }
    pub fn stats(&self) -> Result<CacheStats> {
        let state = self
            .state
            .lock()
            .map_err(|_| invalid("cache lock poisoned"))?;
        let mut stats = state.stats.clone();
        stats.entries = state.entries.len();
        stats.leased_entries = state
            .entries
            .values()
            .filter(|e| Arc::strong_count(&e.plan) > 1)
            .count();
        Ok(stats)
    }
    /// Return a plan lease. The lock serializes cache misses and compilation,
    /// not execution: actual graph executions can proceed concurrently on
    /// independent immutable feeds. A failed miss never evicts valid plans.
    pub fn specialize(
        &self,
        graph: &tg::Graph,
        layouts: &FeedLayouts,
        provider: PlanProvider,
        limits: &tg::Limits,
        options: &TypedOptimizationOptions,
    ) -> Result<Arc<CachedPlan>> {
        if provider != PlanProvider::CpuNative {
            return Err(OptError::Unsupported(
                "strict Vulkan compiler cache not implemented; CPU fallback forbidden".into(),
            ));
        }
        // Key is structured and collision-free, not a truncated digest.
        // Bound serialization before allocation; only misses re-run the
        // expensive native graph verifier. Every hit matches exact bytes
        // of a previously validated immutable graph and its limits.
        let (physical, logical) = validate_layouts(graph, layouts, limits)?;
        let mut writer = BoundedKey {
            bytes: Vec::new(),
            max: self.capacity.max_key_bytes.min(limits.max_file_bytes),
        };
        serde_json::to_writer(
            &mut writer,
            &(
                PLAN_ABI,
                provider,
                limits_key(limits),
                options,
                layouts,
                graph,
            ),
        )
        .map_err(invalid)?;
        let key = writer.bytes;
        let mut state = self
            .state
            .lock()
            .map_err(|_| invalid("cache lock poisoned"))?;
        state.stamp = state
            .stamp
            .checked_add(1)
            .ok_or_else(|| overflow("cache clock"))?;
        let stamp = state.stamp;
        if let Some(entry) = state.entries.get_mut(&key) {
            entry.last_use = stamp;
            let plan = Arc::clone(&entry.plan);
            state.stats.hits = state.stats.hits.saturating_add(1);
            return Ok(plan);
        }
        state.stats.misses = state.stats.misses.saturating_add(1);
        let validated = match tg::validate(graph, limits) {
            Ok(v) => v,
            Err(e) => {
                state.stats.rejections = state.stats.rejections.saturating_add(1);
                return Err(invalid(e));
            }
        };

        // The source native logical bytes plus physical and materialized
        // inputs is a conservative per-plan admission estimate. Account
        // separately for two immutable optimized graph snapshots, validation
        // value descriptors through serialized graph length, and cache key.
        let optimized = match optimize_typed(graph, limits, options) {
            Ok(p) => p,
            Err(e) => {
                state.stats.rejections = state.stats.rejections.saturating_add(1);
                return Err(e);
            }
        };
        let optimized_bytes = serde_json::to_vec(optimized.graph())
            .map_err(invalid)?
            .len();
        let report_bytes = serde_json::to_vec(optimized.report())
            .map_err(invalid)?
            .len();
        let charged = key
            .len()
            .checked_add(
                optimized_bytes
                    .checked_mul(2)
                    .ok_or_else(|| overflow("graph snapshots"))?,
            )
            .and_then(|n| n.checked_add(report_bytes))
            .and_then(|n| n.checked_add(validated.total_logical_bytes()))
            .and_then(|n| n.checked_add(optimized.validated().total_logical_bytes()))
            .and_then(|n| n.checked_add(physical))
            .and_then(|n| n.checked_add(logical))
            .ok_or_else(|| overflow("cache plan charge"))?;
        if charged > self.capacity.max_charged_bytes {
            state.stats.rejections = state.stats.rejections.saturating_add(1);
            return Err(invalid("plan charge exceeds entire cache capacity"));
        }
        // Select idle LRU victims first; do not mutate state until enough
        // capacity is proved reclaimable, even if other plans are leased.
        let mut candidates: Vec<_> = state
            .entries
            .iter()
            .filter(|(_, e)| Arc::strong_count(&e.plan) == 1)
            .map(|(key, e)| (e.last_use, key.clone(), e.plan.charged_bytes))
            .collect();
        candidates.sort_unstable_by_key(|c| c.0);
        let mut remaining_count = state.entries.len();
        let mut remaining_bytes = state.stats.charged_bytes;
        let mut victims = Vec::new();
        let fits = |count: usize, bytes: usize| {
            count < self.capacity.max_entries && bytes <= self.capacity.max_charged_bytes - charged
        };
        for (_, victim, bytes) in candidates {
            if fits(remaining_count, remaining_bytes) {
                break;
            }
            remaining_count -= 1;
            remaining_bytes = remaining_bytes
                .checked_sub(bytes)
                .ok_or_else(|| invalid("cache accounting underflow"))?;
            victims.push(victim);
        }
        if !fits(remaining_count, remaining_bytes) {
            state.stats.rejections = state.stats.rejections.saturating_add(1);
            return Err(invalid("cache pressure: live plan leases prevent eviction"));
        }
        for victim in victims {
            state.entries.remove(&victim);
            state.stats.evictions = state.stats.evictions.saturating_add(1);
        }
        let plan = Arc::new(CachedPlan {
            optimized,
            limits: limits.clone(),
            layouts: layouts.clone(),
            charged_bytes: charged,
            physical_input_bytes: physical,
            materialized_input_bytes: logical,
        });
        state.entries.insert(
            key,
            Entry {
                plan: Arc::clone(&plan),
                last_use: stamp,
            },
        );
        state.stats.charged_bytes = remaining_bytes + charged;
        state.stats.compilations = state.stats.compilations.saturating_add(1);
        Ok(plan)
    }

    /// Drop idle cache ownership only. Leased executable resources stay
    /// charged; a caller can release them and invoke this again.
    pub fn clear_idle(&self) -> Result<usize> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| invalid("cache lock poisoned"))?;
        let victims: Vec<_> = state
            .entries
            .iter()
            .filter(|(_, e)| Arc::strong_count(&e.plan) == 1)
            .map(|(k, _)| k.clone())
            .collect();
        for key in &victims {
            let entry = state
                .entries
                .remove(key)
                .ok_or_else(|| invalid("idle entry disappeared"))?;
            state.stats.charged_bytes = state
                .stats
                .charged_bytes
                .checked_sub(entry.plan.charged_bytes)
                .ok_or_else(|| invalid("cache accounting underflow"))?;
            state.stats.evictions = state.stats.evictions.saturating_add(1);
        }
        Ok(victims.len())
    }
}
