//! Process-local CPU compiled-linear primitive cache and worker execution.
//! Cache identity includes shape, canonical storage/stride, resolved ISA,
//! ordered post-op bit payloads, and actual algorithm/partition decisions.
//! Cached descriptors are immutable and shareable across graph sessions;
//! mutable scratch and outputs belong exclusively to the running job.
use crate::{
    CpuCapabilities, CpuError, GraphStorage, HierarchicalConfig, HierarchicalEvidence,
    HierarchicalScratch, LinearPostOp, ResolvedKernel, Result, WeightFormat, WeightLease,
    WeightLeft, WeightTileEvidence, WorkerPlacement,
};
use std::{
    collections::VecDeque,
    ops::Range,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

const REVISION: u32 = 1;
static CACHE_IDS: AtomicU64 = AtomicU64::new(1);
fn bad(s: &str) -> CpuError {
    CpuError::InvalidConfig(s.into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(CpuError::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}

#[derive(Debug, Clone)]
pub struct NativeHostConfig {
    pub primitive_capacity_bytes: usize,
    pub max_primitives: usize,
    pub max_tiles_per_primitive: usize,
    pub workers: usize,
    pub placement: WorkerPlacement,
    pub hierarchy: HierarchicalConfig,
    /// Maximum exact payload capacity of scratch allocated to one worker.
    pub max_worker_scratch_bytes: usize,
}
impl Default for NativeHostConfig {
    fn default() -> Self {
        Self {
            primitive_capacity_bytes: 8 * 1024 * 1024,
            max_primitives: 128,
            max_tiles_per_primitive: 16384,
            workers: 1,
            placement: WorkerPlacement::Unpinned,
            hierarchy: HierarchicalConfig::default(),
            max_worker_scratch_bytes: 256 * 1024,
        }
    }
}
impl NativeHostConfig {
    pub fn validate(&self) -> Result<()> {
        if self.primitive_capacity_bytes == 0
            || !(1..=65536).contains(&self.max_primitives)
            || !(1..=1_000_000).contains(&self.max_tiles_per_primitive)
            || !(1..=256).contains(&self.workers)
            || self.hierarchy.scratch_bytes()? > self.max_worker_scratch_bytes
        {
            return Err(bad("native host compiler/workers/scratch limits"));
        }
        validate_placement(self)?;
        Ok(())
    }
    pub fn with_topology(mut self, policy: crate::TopologyPolicy) -> Result<Self> {
        self.placement = crate::CpuTopology::discover_placement(self.workers, policy)?;
        self.validate()?;
        Ok(self)
    }
    pub fn scratch_reservation_bytes(&self) -> Result<usize> {
        self.validate()?;
        mul(self.workers, self.max_worker_scratch_bytes)
    }
}
fn validate_placement(config: &NativeHostConfig) -> Result<()> {
    if let WorkerPlacement::Pinned(ids) = &config.placement {
        crate::resident_parallel::validate_allowed(ids, config.workers)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAlgorithm {
    StrictHierarchical(HierarchicalConfig),
    StrictCompact,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrimitiveShape {
    pub rows: usize,
    pub k: usize,
    pub n: usize,
    pub lhs_storage: GraphStorage,
    pub weight_format: WeightFormat,
    pub kernel: ResolvedKernel,
    pub tile_elements: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DeviceKey {
    // process-local cache never persisted to disk/cross-device. Driver here
    // means the compiled native CPU kernel ABI and runtime capability snapshot.
    architecture: &'static str,
    os: &'static str,
    capabilities: CpuCapabilities,
    revision: u32,
}
impl DeviceKey {
    fn actual() -> Self {
        Self {
            architecture: std::env::consts::ARCH,
            os: std::env::consts::OS,
            capabilities: CpuCapabilities::detect(),
            revision: REVISION,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Descriptor {
    shape: PrimitiveShape,
    /// Contiguous LE row-major left/output, retained panel-major RHS.
    left_row_stride_bytes: usize,
    output_row_stride_bytes: usize,
    algorithm: NativeAlgorithm,
    workers: usize,
    device: DeviceKey,
}
fn descriptor(
    shape: PrimitiveShape,
    config: &NativeHostConfig,
    device: DeviceKey,
) -> Result<Descriptor> {
    if shape.tile_elements == 0 || shape.kernel == ResolvedKernel::Avx2Fma {
        return Err(bad("primitive tile/non-FMA contract"));
    }
    if shape.kernel == ResolvedKernel::Avx2 && !device.capabilities.avx2 {
        return Err(CpuError::UnsupportedKernel(
            "compiled AVX2 capability no longer present".into(),
        ));
    }
    let (algorithm, out_size) = match (shape.weight_format, shape.lhs_storage) {
        (WeightFormat::F32, GraphStorage::F32) => {
            (NativeAlgorithm::StrictHierarchical(config.hierarchy), 4)
        }
        (WeightFormat::F64, GraphStorage::F64) => {
            (NativeAlgorithm::StrictHierarchical(config.hierarchy), 8)
        }
        (
            WeightFormat::Compact(_) | WeightFormat::Symmetric(_) | WeightFormat::AffineU8,
            GraphStorage::F32 | GraphStorage::Compact(_),
        ) => (NativeAlgorithm::StrictCompact, 4),
        _ => return Err(bad("primitive storage/precision mismatch")),
    };
    let lhs_stride = mul(shape.k, shape.lhs_storage.element_bytes())?;
    let out_stride = mul(shape.n, out_size)?;
    mul(shape.rows, lhs_stride)?;
    mul(shape.rows, out_stride)?;
    Ok(Descriptor {
        shape,
        left_row_stride_bytes: lhs_stride,
        output_row_stride_bytes: out_stride,
        algorithm,
        workers: config.workers,
        device,
    })
}
fn ops_match(x: &[LinearPostOp], y: &[LinearPostOp]) -> bool {
    x.len() == y.len()
        && x.iter().zip(y).all(|(a, b)| match (a, b) {
            (LinearPostOp::Relu, LinearPostOp::Relu) => true,
            (LinearPostOp::Bias(a), LinearPostOp::Bias(b))
            | (LinearPostOp::Scale(a), LinearPostOp::Scale(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            _ => false,
        })
}
fn reserve<T>(v: &mut Vec<T>, count: usize) -> Result<()> {
    v.try_reserve_exact(count)
        .map_err(|_| CpuError::Allocation { elements: count })
}
fn clone_ops(ops: &[LinearPostOp], n: usize, cap: usize) -> Result<(Vec<LinearPostOp>, usize)> {
    if ops.len() > 16 {
        return Err(bad("primitive epilogue count"));
    }
    let mut copy = Vec::new();
    let preliminary = mul(ops.len(), std::mem::size_of::<LinearPostOp>())?;
    if preliminary > cap {
        return Err(bad("primitive metadata capacity"));
    }
    reserve(&mut copy, ops.len())?;
    let mut size = mul(copy.capacity(), std::mem::size_of::<LinearPostOp>())?;
    for op in ops {
        let cloned = match op {
            LinearPostOp::Relu => LinearPostOp::Relu,
            LinearPostOp::Bias(data) | LinearPostOp::Scale(data) => {
                if !(data.len() == 1 || data.len() == n) {
                    return Err(bad("primitive epilogue width"));
                }
                if add(size, mul(data.len(), 8)?)? > cap {
                    return Err(bad("primitive metadata capacity"));
                }
                let mut vals = Vec::new();
                reserve(&mut vals, data.len())?;
                vals.extend_from_slice(data);
                size = add(size, mul(vals.capacity(), 8)?)?;
                if size > cap {
                    return Err(bad("primitive actual epilogue capacity"));
                }
                if matches!(op, LinearPostOp::Bias(_)) {
                    LinearPostOp::Bias(vals)
                } else {
                    LinearPostOp::Scale(vals)
                }
            }
        };
        copy.push(cloned);
    }
    Ok((copy, size))
}
#[derive(Debug)]
struct StreamPlan {
    range: Range<usize>,
    tiles: Vec<Range<usize>>,
}
#[derive(Debug)]
struct Primitive {
    descriptor: Descriptor,
    ops: Vec<LinearPostOp>,
    streams: Vec<StreamPlan>,
    bytes: usize,
    generation: u64,
}
impl Primitive {
    /// Compute the minimum payload without allocating any candidate. This
    /// preflight ensures pressure caused by leased plans cannot transiently
    /// construct an unadmitted descriptor alongside those plans.
    fn required_bytes(
        d: Descriptor,
        ops: &[LinearPostOp],
        config: &NativeHostConfig,
    ) -> Result<usize> {
        if ops.len() > 16 {
            return Err(bad("primitive epilogue count"));
        }
        let mut bytes = add(
            std::mem::size_of::<Self>(),
            mul(ops.len(), std::mem::size_of::<LinearPostOp>())?,
        )?;
        for op in ops {
            if let LinearPostOp::Bias(data) | LinearPostOp::Scale(data) = op {
                if !(data.len() == 1 || data.len() == d.shape.n) {
                    return Err(bad("primitive epilogue width"));
                }
                bytes = add(bytes, mul(data.len(), 8)?)?;
            }
        }
        let count = mul(d.shape.rows, d.shape.n)?;
        let streams = if count == 0 {
            0
        } else {
            d.workers.min(d.shape.rows)
        };
        bytes = add(bytes, mul(streams, std::mem::size_of::<StreamPlan>())?)?;
        let mut total_tiles = 0;
        for i in 0..streams {
            let rows = d.shape.rows / streams + usize::from(i < d.shape.rows % streams);
            total_tiles = add(
                total_tiles,
                mul(rows, d.shape.n)?.div_ceil(d.shape.tile_elements),
            )?;
        }
        if total_tiles > config.max_tiles_per_primitive {
            return Err(bad("primitive tile metadata cap"));
        }
        bytes = add(
            bytes,
            mul(total_tiles, std::mem::size_of::<Range<usize>>())?,
        )?;
        if bytes > config.primitive_capacity_bytes {
            return Err(bad("primitive descriptor capacity"));
        }
        Ok(bytes)
    }
    fn compile(
        d: Descriptor,
        ops: &[LinearPostOp],
        config: &NativeHostConfig,
        generation: u64,
        cap: usize,
    ) -> Result<Self> {
        let header = std::mem::size_of::<Self>();
        if header > cap {
            return Err(bad("primitive descriptor capacity"));
        }
        let (ops, op_bytes) = clone_ops(ops, d.shape.n, cap - header)?;
        let mut bytes = add(header, op_bytes)?;
        let count = mul(d.shape.rows, d.shape.n)?;
        let streams = if count == 0 {
            0
        } else {
            d.workers.min(d.shape.rows)
        };
        if add(bytes, mul(streams, std::mem::size_of::<StreamPlan>())?)? > cap {
            return Err(bad("primitive stream metadata cap"));
        }
        let mut plans = Vec::new();
        reserve(&mut plans, streams)?;
        bytes = add(
            bytes,
            mul(plans.capacity(), std::mem::size_of::<StreamPlan>())?,
        )?;
        let mut start = 0;
        let mut total_tiles = 0;
        for i in 0..streams {
            let rows = d.shape.rows / streams + usize::from(i < d.shape.rows % streams);
            let end = add(start, mul(rows, d.shape.n)?)?;
            let length = end - start;
            let wanted = length.div_ceil(d.shape.tile_elements);
            total_tiles = add(total_tiles, wanted)?;
            if total_tiles > config.max_tiles_per_primitive
                || add(bytes, mul(wanted, std::mem::size_of::<Range<usize>>())?)? > cap
            {
                return Err(bad("primitive tile metadata cap"));
            }
            let mut tiles = Vec::new();
            reserve(&mut tiles, wanted)?;
            for first in (start..end).step_by(d.shape.tile_elements) {
                tiles.push(first..first.saturating_add(d.shape.tile_elements).min(end));
            }
            bytes = add(
                bytes,
                mul(tiles.capacity(), std::mem::size_of::<Range<usize>>())?,
            )?;
            plans.push(StreamPlan {
                range: start..end,
                tiles,
            });
            start = end;
        }
        if bytes > cap {
            return Err(bad("primitive actual metadata cap"));
        }
        Ok(Self {
            descriptor: d,
            ops,
            streams: plans,
            bytes,
            generation,
        })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrimitiveCacheStats {
    pub entries: usize,
    pub retained_descriptor_bytes: usize,
    pub active_leases: usize,
    pub hits: u64,
    pub misses: u64,
    pub compilations: u64,
    pub evictions: u64,
    pub stale_rejections: u64,
    pub generation: u64,
}
#[derive(Default)]
struct State {
    lru: VecDeque<Arc<Primitive>>,
    stats: PrimitiveCacheStats,
}
pub struct PrimitiveCache {
    id: u64,
    config: NativeHostConfig,
    device: DeviceKey,
    state: Mutex<State>,
}
#[derive(Debug, Clone)]
pub struct PrimitiveLease {
    cache_id: u64,
    inner: Arc<Primitive>,
}
impl PrimitiveLease {
    pub fn shape(&self) -> PrimitiveShape {
        self.inner.descriptor.shape
    }
    pub fn algorithm(&self) -> NativeAlgorithm {
        self.inner.descriptor.algorithm
    }
    pub fn retained_descriptor_bytes(&self) -> usize {
        self.inner.bytes
    }
    pub fn generation(&self) -> u64 {
        self.inner.generation
    }
}
impl PrimitiveCache {
    pub fn new(config: NativeHostConfig) -> Result<Self> {
        config.validate()?;
        let id = CACHE_IDS
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| CpuError::Overflow)?;
        let mut state = State::default();
        state.stats.generation = 1;
        Ok(Self {
            id,
            config,
            device: DeviceKey::actual(),
            state: Mutex::new(state),
        })
    }
    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| bad("primitive cache poisoned"))
    }
    pub fn config(&self) -> &NativeHostConfig {
        &self.config
    }
    pub fn get_or_compile(
        &self,
        shape: PrimitiveShape,
        ops: &[LinearPostOp],
    ) -> Result<(PrimitiveLease, bool)> {
        // Affinity may change after construction; old device plans are not
        // silently reused on a changed capability identity.
        let actual = DeviceKey::actual();
        if actual != self.device {
            return Err(bad("stale compiled CPU capability identity"));
        }
        let d = descriptor(shape, &self.config, actual)?;
        let mut s = self.lock()?;
        if let Some(i) = s.lru.iter().position(|p| {
            p.generation == s.stats.generation && p.descriptor == d && ops_match(&p.ops, ops)
        }) {
            let p = s.lru.remove(i).unwrap();
            s.lru.push_back(p.clone());
            s.stats.hits = s.stats.hits.saturating_add(1);
            return Ok((
                PrimitiveLease {
                    cache_id: self.id,
                    inner: p,
                },
                true,
            ));
        }
        s.stats.misses = s.stats.misses.saturating_add(1);
        let needed = Primitive::required_bytes(d, ops, &self.config)?;
        let mut free_count = 0;
        let mut free_bytes = 0;
        for old in &s.lru {
            if Arc::strong_count(old) == 1 {
                free_count += 1;
                free_bytes = add(free_bytes, old.bytes)?;
            }
        }
        if needed
            > self.config.primitive_capacity_bytes
                - (s.stats.retained_descriptor_bytes - free_bytes)
            || s.lru.len() - free_count >= self.config.max_primitives
        {
            return Err(bad("compiled primitives retained by active jobs"));
        }
        while needed > self.config.primitive_capacity_bytes - s.stats.retained_descriptor_bytes
            || s.lru.len() >= self.config.max_primitives
        {
            let i = s
                .lru
                .iter()
                .position(|old| Arc::strong_count(old) == 1)
                .ok_or_else(|| bad("primitive cache no idle eviction"))?;
            let old = s.lru.remove(i).unwrap();
            s.stats.retained_descriptor_bytes -= old.bytes;
            s.stats.evictions = s.stats.evictions.saturating_add(1);
        }
        let p = Arc::new(Primitive::compile(
            d,
            ops,
            &self.config,
            s.stats.generation,
            self.config.primitive_capacity_bytes - s.stats.retained_descriptor_bytes,
        )?);
        s.stats.retained_descriptor_bytes = add(s.stats.retained_descriptor_bytes, p.bytes)?;
        s.stats.compilations = s.stats.compilations.saturating_add(1);
        s.lru.push_back(p.clone());
        Ok((
            PrimitiveLease {
                cache_id: self.id,
                inner: p,
            },
            false,
        ))
    }
    /// Retires previous generation. Existing active jobs retain descriptors
    /// until drop; stale leases are explicitly rejected at new admission.
    pub fn invalidate(&self) -> Result<()> {
        let mut s = self.lock()?;
        s.stats.generation = s
            .stats
            .generation
            .checked_add(1)
            .ok_or(CpuError::Overflow)?;
        let mut i = 0;
        while i < s.lru.len() {
            if Arc::strong_count(&s.lru[i]) == 1 {
                let old = s.lru.remove(i).unwrap();
                s.stats.retained_descriptor_bytes -= old.bytes;
                s.stats.evictions = s.stats.evictions.saturating_add(1);
            } else {
                i += 1;
            }
        }
        Ok(())
    }
    pub fn validate_lease(&self, lease: &PrimitiveLease) -> Result<()> {
        let mut s = self.lock()?;
        if lease.cache_id != self.id
            || lease.inner.generation != s.stats.generation
            || DeviceKey::actual() != self.device
        {
            s.stats.stale_rejections = s.stats.stale_rejections.saturating_add(1);
            return Err(bad("stale or foreign primitive lease"));
        }
        Ok(())
    }
    pub fn stats(&self) -> Result<PrimitiveCacheStats> {
        let s = self.lock()?;
        Ok(PrimitiveCacheStats {
            entries: s.lru.len(),
            active_leases: s.lru.iter().filter(|p| Arc::strong_count(p) > 1).count(),
            ..s.stats
        })
    }
}
#[derive(Debug)]
pub struct WorkerScratchSet {
    slots: Vec<HierarchicalScratch>,
    payload_bytes: usize,
}
impl WorkerScratchSet {
    pub fn new(config: &NativeHostConfig, reservation: usize) -> Result<Self> {
        if config.scratch_reservation_bytes()? > reservation {
            return Err(bad("global worker scratch reservation"));
        }
        let mut slots = Vec::new();
        reserve(&mut slots, config.workers)?;
        let mut payload = 0;
        for _ in 0..config.workers {
            let scratch = HierarchicalScratch::new(
                config.hierarchy,
                config.max_worker_scratch_bytes.min(reservation - payload),
            )?;
            payload = add(payload, scratch.capacity_bytes())?;
            slots.push(scratch);
        }
        Ok(Self {
            slots,
            payload_bytes: payload,
        })
    }
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativePrimitiveReport {
    pub cache_hit: bool,
    pub workers: usize,
    pub verified_pinned_workers: usize,
    pub tiles: usize,
    pub fused_post_ops: usize,
    pub outer_k_panels: usize,
    pub inner_k_panels: usize,
    pub n_panels: usize,
    pub decoded_left_scalars: usize,
    pub worker_scratch_payload_bytes: usize,
    pub tile: WeightTileEvidence,
}
impl NativePrimitiveReport {
    fn accumulate(
        &mut self,
        tile: WeightTileEvidence,
        h: Option<HierarchicalEvidence>,
    ) -> Result<()> {
        self.tiles = add(self.tiles, 1)?;
        self.tile.simd_groups = add(self.tile.simd_groups, tile.simd_groups)?;
        self.tile.scalar_outputs = add(self.tile.scalar_outputs, tile.scalar_outputs)?;
        self.tile.decoded_weights = add(self.tile.decoded_weights, tile.decoded_weights)?;
        self.tile.compact_left_reads = add(self.tile.compact_left_reads, tile.compact_left_reads)?;
        self.tile.dense_conversion_bytes = add(
            self.tile.dense_conversion_bytes,
            tile.dense_conversion_bytes,
        )?;
        if let Some(h) = h {
            self.outer_k_panels = add(self.outer_k_panels, h.outer_k_panels)?;
            self.inner_k_panels = add(self.inner_k_panels, h.inner_k_panels)?;
            self.n_panels = add(self.n_panels, h.n_panels)?;
            self.decoded_left_scalars = add(self.decoded_left_scalars, h.decoded_left_scalars)?;
        }
        Ok(())
    }
    fn merge(&mut self, r: Self) -> Result<()> {
        macro_rules! sum{($($f:ident),*)=>{$(self.$f=add(self.$f,r.$f)?;)*};}
        sum!(
            workers,
            verified_pinned_workers,
            tiles,
            fused_post_ops,
            outer_k_panels,
            inner_k_panels,
            n_panels,
            decoded_left_scalars
        );
        self.tile.simd_groups = add(self.tile.simd_groups, r.tile.simd_groups)?;
        self.tile.scalar_outputs = add(self.tile.scalar_outputs, r.tile.scalar_outputs)?;
        self.tile.decoded_weights = add(self.tile.decoded_weights, r.tile.decoded_weights)?;
        self.tile.compact_left_reads =
            add(self.tile.compact_left_reads, r.tile.compact_left_reads)?;
        self.tile.dense_conversion_bytes = add(
            self.tile.dense_conversion_bytes,
            r.tile.dense_conversion_bytes,
        )?;
        Ok(())
    }
}

impl PrimitiveCache {
    /// Executes the compiled stream/tile plan, not a cache of prior output.
    /// Weight bytes, shape and ISA come from the live weight lease. All
    /// output slices are disjoint; every worker joins before publication.
    // Explicit borrowed input, output, scratch and cancellation arguments document ownership.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute(
        &self,
        shape: PrimitiveShape,
        ops: &[LinearPostOp],
        weight: &WeightLease,
        left: WeightLeft<'_>,
        out: &mut [u8],
        scratch: &mut WorkerScratchSet,
        cancel: &AtomicBool,
    ) -> Result<NativePrimitiveReport> {
        self.execute_cancel(shape, ops, weight, left, out, scratch, &|| {
            cancel.load(Ordering::Acquire)
        })
    }

    // Same production dispatch with a cooperative predicate. Keeping the
    // predicate at the worker boundary permits deterministic cancellation
    // conformance independent of scheduler timing.
    #[allow(clippy::too_many_arguments)]
    fn execute_cancel(
        &self,
        shape: PrimitiveShape,
        ops: &[LinearPostOp],
        weight: &WeightLease,
        left: WeightLeft<'_>,
        out: &mut [u8],
        scratch: &mut WorkerScratchSet,
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> Result<NativePrimitiveReport> {
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        if weight.shape() != [shape.k, shape.n]
            || weight.format() != shape.weight_format
            || weight.kernel() != shape.kernel
        {
            return Err(bad("compiled primitive live weight mismatch"));
        }
        let (lease, hit) = self.get_or_compile(shape, ops)?;
        self.validate_lease(&lease)?;
        // Validate LHS extent/type even for an empty plan.
        weight.multiply_tile(shape.rows, left, 0..0, &mut [], cancelled)?;
        let p = &lease.inner;
        let size = weight.output_dtype().size_bytes();
        if out.len() != mul(shape.rows, p.descriptor.output_row_stride_bytes)?
            || scratch.slots.len() != self.config.workers
        {
            return Err(bad("compiled primitive output/scratch extent"));
        }
        let mut result = NativePrimitiveReport {
            cache_hit: hit,
            worker_scratch_payload_bytes: scratch.payload_bytes(),
            ..Default::default()
        };
        if p.streams.is_empty() {
            return Ok(result);
        }
        validate_placement(&self.config)?;
        let abort = AtomicBool::new(false);
        let stopped = || abort.load(Ordering::Acquire) || cancelled();
        let worker_results = std::thread::scope(|scope| {
            let mut joins = Vec::with_capacity(p.streams.len());
            let mut remaining = out;
            let mut failure = None;
            for (i, (plan, slot)) in p.streams.iter().zip(&mut scratch.slots).enumerate() {
                let length = (plan.range.end - plan.range.start) * size;
                let (part, rest) = remaining.split_at_mut(length);
                remaining = rest;
                let pinned = match &self.config.placement {
                    WorkerPlacement::Pinned(ids) => Some(ids[i]),
                    WorkerPlacement::Unpinned => None,
                };
                let stopped = &stopped;
                let abort = &abort;
                let spawn = std::thread::Builder::new()
                    .name(format!("aixr-primitive-{i}"))
                    .spawn_scoped(scope, move || {
                        let r = (|| {
                            if let Some(cpu) = pinned {
                                crate::resident_parallel::pin(cpu)?;
                            }
                            let mut report = NativePrimitiveReport {
                                workers: 1,
                                ..Default::default()
                            };
                            for tile in &plan.tiles {
                                if stopped() {
                                    return Err(CpuError::Cancelled);
                                }
                                let from = (tile.start - plan.range.start) * size;
                                let to = (tile.end - plan.range.start) * size;
                                let data = &mut part[from..to];
                                let (e, h) = match p.descriptor.algorithm {
                                    NativeAlgorithm::StrictHierarchical(config) => weight
                                        .multiply_compiled_hierarchical(
                                            shape.rows,
                                            left,
                                            tile.clone(),
                                            data,
                                            config,
                                            slot,
                                            stopped,
                                        )?,
                                    NativeAlgorithm::StrictCompact => (
                                        weight.multiply_tile(
                                            shape.rows,
                                            left,
                                            tile.clone(),
                                            data,
                                            stopped,
                                        )?,
                                        None,
                                    ),
                                };
                                report.accumulate(e, h)?;
                                if !p.ops.is_empty() {
                                    crate::mixed_graph::epilogue(
                                        weight.output_dtype(),
                                        shape.n,
                                        tile.start,
                                        data,
                                        &p.ops,
                                        &mut || stopped(),
                                    )?;
                                    report.fused_post_ops = add(
                                        report.fused_post_ops,
                                        mul(tile.end - tile.start, p.ops.len())?,
                                    )?;
                                }
                            }
                            if let Some(cpu) = pinned {
                                if crate::resident_parallel::observe() != Some(cpu) {
                                    return Err(bad("compiled worker affinity not observed"));
                                }
                                report.verified_pinned_workers = 1;
                            }
                            Ok(report)
                        })();
                        if r.is_err() {
                            abort.store(true, Ordering::Release);
                        }
                        r
                    });
                match spawn {
                    Ok(j) => joins.push(j),
                    Err(e) => {
                        abort.store(true, Ordering::Release);
                        failure = Some(CpuError::WorkerSpawn(e.to_string()));
                        break;
                    }
                }
            }
            let mut reports = Vec::with_capacity(joins.len());
            for j in joins {
                match j.join() {
                    Ok(Ok(r)) => reports.push(r),
                    Ok(Err(e)) => {
                        if failure.is_none()
                            || (matches!(failure, Some(CpuError::Cancelled))
                                && !matches!(e, CpuError::Cancelled))
                        {
                            failure = Some(e);
                        }
                    }
                    Err(_) => {
                        abort.store(true, Ordering::Release);
                        failure = Some(CpuError::WorkerPanic);
                    }
                }
            }
            if let Some(e) = failure {
                Err(e)
            } else {
                Ok(reports)
            }
        })?;
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        for r in worker_results {
            result.merge(r)?;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KernelPolicy, WeightCache, WeightCacheLimits, WeightSource};
    use std::sync::atomic::AtomicUsize;
    #[test]
    fn worker_cancellation_mid_kernel_joins_before_scratch_reuse() {
        let (m, k, n) = (7, 19, 17);
        let config = NativeHostConfig {
            workers: 3,
            hierarchy: HierarchicalConfig {
                outer_k: 7,
                inner_k: 3,
                vectors_per_n_panel: 2,
            },
            ..Default::default()
        };
        let cache = PrimitiveCache::new(config.clone()).unwrap();
        let mut scratch =
            WorkerScratchSet::new(&config, config.scratch_reservation_bytes().unwrap()).unwrap();
        let weights = WeightCache::new(WeightCacheLimits::default()).unwrap();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 13 % 23) as f32 - 11.) / 8.)
            .collect();
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7 % 19) as f32 - 9.) / 16.)
            .collect();
        let handle = weights
            .publish(
                1,
                1,
                WeightSource::F32 { k, n, values: &b },
                KernelPolicy::Auto,
            )
            .unwrap();
        let w = weights.acquire(handle).unwrap();
        let input: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
        let shape = PrimitiveShape {
            rows: m,
            k,
            n,
            lhs_storage: GraphStorage::F32,
            weight_format: WeightFormat::F32,
            kernel: w.kernel(),
            tile_elements: 32,
        };
        let mut out = vec![0xff; m * n * 4];
        let calls = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let stop = || {
            let worker = std::thread::current();
            if worker
                .name()
                .is_some_and(|s| s.starts_with("aixr-primitive-"))
                && calls.fetch_add(1, Ordering::AcqRel) >= 30
            {
                aborted.store(true, Ordering::Release);
            }
            aborted.load(Ordering::Acquire)
        };
        assert!(matches!(
            cache.execute_cancel(
                shape,
                &[],
                &w,
                WeightLeft::F32(&input),
                &mut out,
                &mut scratch,
                &stop
            ),
            Err(CpuError::Cancelled)
        ));
        assert!(calls.load(Ordering::Acquire) >= 31);
        assert_eq!(cache.stats().unwrap().active_leases, 0);
        // Output is caller-private after failure; no report/publication.
        // Subsequent job reuses scratch and compiled plan, fully overwrites
        // the discarded partial output and exactly matches independent math.
        let retry = cache
            .execute(
                shape,
                &[],
                &w,
                WeightLeft::F32(&input),
                &mut out,
                &mut scratch,
                &AtomicBool::new(false),
            )
            .unwrap();
        assert!(retry.cache_hit);
        assert_eq!(retry.workers, 3);
        for (q, actual) in out.as_chunks::<4>().0.iter().enumerate() {
            let row = q / n;
            let col = q % n;
            let exact = (0..k)
                .map(|p| f64::from(a[row * k + p]) * f64::from(b[p * n + col]))
                .sum::<f64>() as f32;
            assert_eq!(f32::from_le_bytes(*actual), exact);
        }
    }
}
