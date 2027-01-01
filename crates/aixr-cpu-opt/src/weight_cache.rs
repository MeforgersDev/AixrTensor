//! Concurrent immutable externally named weight packs. Handles are bound to
//! cache identity, monotonic source version, source digest and admission
//! generation. Only acquired leases keep retired storage alive. The cache
//! bounds total allocated payload bytes (including leased old generations),
//! metadata identities and pack count separately. Digest is SHA-256, not an
//! authorization secret: callers still control identity and source version.
use crate::{
    AffineWeights, CompressedFormat, CompressedLeft, CpuError, KernelPolicy, ResidentCompressedRhs,
    ResidentRhs, ResolvedKernel, Result,
};
use aixr_core::DType;
use aixr_precision::FloatFormat;
use aixr_quant::{Granularity, PackedWeights, QuantFormat};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

static CACHE_IDS: AtomicU64 = AtomicU64::new(1);
fn bad(message: &str) -> CpuError {
    CpuError::InvalidConfig(message.into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(CpuError::Overflow)
}
fn dim(h: &mut Sha256, n: usize) -> Result<()> {
    h.update(
        u64::try_from(n)
            .map_err(|_| CpuError::Overflow)?
            .to_le_bytes(),
    );
    Ok(())
}

/// Canonical contiguous storage for one rank-2 RHS. Dense and compact use
/// [K,N] row order, symmetric/affine codes use [N,K] output-channel order.
#[derive(Debug, Clone, Copy)]
pub enum WeightSource<'a> {
    F32 {
        k: usize,
        n: usize,
        values: &'a [f32],
    },
    F64 {
        k: usize,
        n: usize,
        values: &'a [f64],
    },
    Compact {
        k: usize,
        n: usize,
        format: FloatFormat,
        bits: &'a [u16],
    },
    Symmetric(&'a PackedWeights),
    Affine(&'a AffineWeights),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    F32,
    F64,
    Compact(FloatFormat),
    Symmetric(QuantFormat),
    AffineU8,
}

impl WeightSource<'_> {
    fn metadata(self) -> Result<([usize; 2], WeightFormat, usize, usize)> {
        // source bytes, actual minimum packed bytes (column padding)
        let (k, n, format, source, packed) = match self {
            Self::F32 { k, n, values } => {
                if values.len() != mul(k, n)? {
                    return Err(CpuError::Shape("weight F32 extent".into()));
                }
                (
                    k,
                    n,
                    WeightFormat::F32,
                    mul(values.len(), 4)?,
                    mul(mul(n.div_ceil(8), k)?, 32)?,
                )
            }
            Self::F64 { k, n, values } => {
                if values.len() != mul(k, n)? {
                    return Err(CpuError::Shape("weight F64 extent".into()));
                }
                (
                    k,
                    n,
                    WeightFormat::F64,
                    mul(values.len(), 8)?,
                    mul(mul(n.div_ceil(4), k)?, 32)?,
                )
            }
            Self::Compact { k, n, format, bits } => {
                if bits.len() != mul(k, n)? {
                    return Err(CpuError::Shape("weight compact extent".into()));
                }
                (
                    k,
                    n,
                    WeightFormat::Compact(format),
                    mul(bits.len(), 2)?,
                    mul(mul(n.div_ceil(8), k)?, 16)?,
                )
            }
            Self::Symmetric(w) => {
                if w.shape().len() != 2 {
                    return Err(CpuError::Shape("weight symmetric rank".into()));
                }
                let n = w.rows();
                let k = w.columns();
                let lanes = match w.format() {
                    QuantFormat::Q8 => 8,
                    QuantFormat::Q4 => 4,
                };
                let packed = add(
                    mul(mul(n.div_ceil(8), k)?, lanes)?,
                    mul(mul(n.div_ceil(8), w.blocks_per_row())?, 32)?,
                )?;
                (
                    k,
                    n,
                    WeightFormat::Symmetric(w.format()),
                    add(w.packed_bytes().len(), mul(w.scales().len(), 4)?)?,
                    packed,
                )
            }
            Self::Affine(w) => {
                let [n, k] = w.shape();
                let lanes = mul(n.div_ceil(8), 8)?;
                (
                    k,
                    n,
                    WeightFormat::AffineU8,
                    add(w.codes().len(), mul(n, 5)?)?,
                    add(mul(lanes, k)?, mul(lanes, 5)?)?,
                )
            }
        };
        Ok(([k, n], format, source, packed))
    }

    /// Encode descriptor and canonical bytes directly into digest. Source
    /// content is not retained as a second dense copy in the cache.
    fn digest(
        self,
        shape: [usize; 2],
        format: WeightFormat,
        policy: KernelPolicy,
    ) -> Result<[u8; 32]> {
        let mut h = Sha256::new();
        h.update(b"AIXR:resident-weight:v1");
        let f = match format {
            WeightFormat::F32 => 1,
            WeightFormat::F64 => 2,
            WeightFormat::Compact(FloatFormat::F16) => 3,
            WeightFormat::Compact(FloatFormat::Bf16) => 4,
            WeightFormat::Symmetric(QuantFormat::Q4) => 5,
            WeightFormat::Symmetric(QuantFormat::Q8) => 6,
            WeightFormat::AffineU8 => 7,
        };
        let p = match policy {
            KernelPolicy::Auto => 0,
            KernelPolicy::Scalar => 1,
            KernelPolicy::Avx2 => 2,
            KernelPolicy::Avx2Fma => 3,
        };
        h.update([f, p]);
        dim(&mut h, shape[0])?;
        dim(&mut h, shape[1])?;
        match self {
            Self::F32 { values, .. } => {
                for x in values {
                    h.update(x.to_bits().to_le_bytes());
                }
            }
            Self::F64 { values, .. } => {
                for x in values {
                    h.update(x.to_bits().to_le_bytes());
                }
            }
            Self::Compact { bits, .. } => {
                for x in bits {
                    h.update(x.to_le_bytes());
                }
            }
            Self::Symmetric(w) => {
                match w.granularity() {
                    Granularity::PerRow => h.update([0]),
                    Granularity::PerBlock { block_size } => {
                        h.update([1]);
                        dim(&mut h, block_size)?;
                    }
                }
                for x in w.scales() {
                    h.update(x.to_bits().to_le_bytes());
                }
                h.update(w.packed_bytes());
            }
            Self::Affine(w) => {
                for x in w.scales() {
                    h.update(x.to_bits().to_le_bytes());
                }
                h.update(w.zero_points());
                h.update(w.codes());
            }
        }
        Ok(h.finalize().into())
    }
    fn pack(self, cap: usize, policy: KernelPolicy) -> Result<Pack> {
        Ok(match self {
            Self::F32 { k, n, values } => Pack::Dense(ResidentRhs::new(
                DType::F32,
                k,
                n,
                values.iter().copied().map(f64::from),
                cap,
                policy,
            )?),
            Self::F64 { k, n, values } => Pack::Dense(ResidentRhs::new(
                DType::F64,
                k,
                n,
                values.iter().copied(),
                cap,
                policy,
            )?),
            Self::Compact { k, n, format, bits } => Pack::Compressed(
                ResidentCompressedRhs::from_compact(k, n, format, bits, cap, policy)?,
            ),
            Self::Symmetric(w) => {
                Pack::Compressed(ResidentCompressedRhs::from_quantized(w, cap, policy)?)
            }
            Self::Affine(w) => {
                Pack::Compressed(ResidentCompressedRhs::from_affine(w, cap, policy)?)
            }
        })
    }
}

#[derive(Debug)]
enum Pack {
    Dense(ResidentRhs),
    Compressed(ResidentCompressedRhs),
}
impl Pack {
    fn capacity_bytes(&self) -> usize {
        match self {
            Self::Dense(p) => p.capacity_bytes(),
            Self::Compressed(p) => p.capacity_bytes(),
        }
    }
    fn shape(&self) -> [usize; 2] {
        match self {
            Self::Dense(p) => p.shape(),
            Self::Compressed(p) => p.shape(),
        }
    }
    fn kernel(&self) -> ResolvedKernel {
        match self {
            Self::Dense(p) => p.kernel(),
            Self::Compressed(p) => p.kernel(),
        }
    }
    fn format(&self) -> WeightFormat {
        match self {
            Self::Dense(p) => match p.dtype() {
                DType::F32 => WeightFormat::F32,
                DType::F64 => WeightFormat::F64,
            },
            Self::Compressed(p) => match p.format() {
                CompressedFormat::Float(f) => WeightFormat::Compact(f),
                CompressedFormat::Symmetric(f) => WeightFormat::Symmetric(f),
                CompressedFormat::AffineU8 => WeightFormat::AffineU8,
            },
        }
    }
}

/// Opaque admitted weight handle. It does NOT retain payload. Acquire a
/// lease before a session uses it. Superseded versions and evicted generation
/// handles are invalid even if an old in-flight lease remains alive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightHandle {
    cache: u64,
    id: u64,
    version: u64,
    generation: u64,
}
impl WeightHandle {
    pub fn identity(self) -> u64 {
        self.id
    }
    pub fn version(self) -> u64 {
        self.version
    }
}
#[derive(Clone, Debug)]
pub struct WeightLease {
    handle: WeightHandle,
    pack: Arc<Pack>,
}
impl WeightLease {
    pub fn handle(&self) -> WeightHandle {
        self.handle
    }
    pub fn shape(&self) -> [usize; 2] {
        self.pack.shape()
    }
    pub fn format(&self) -> WeightFormat {
        self.pack.format()
    }
    pub fn capacity_bytes(&self) -> usize {
        self.pack.capacity_bytes()
    }
    pub fn kernel(&self) -> ResolvedKernel {
        self.pack.kernel()
    }
    pub fn output_dtype(&self) -> DType {
        if self.format() == WeightFormat::F64 {
            DType::F64
        } else {
            DType::F32
        }
    }
    /// Execute real native packed GEMM. The caller supplies exact output
    /// tile storage. F32/compact inputs are never converted to a full dense
    /// weight matrix. Compact LHS is supported by compressed RHS only.
    pub fn multiply_tile(
        &self,
        m: usize,
        left: WeightLeft<'_>,
        range: Range<usize>,
        out: &mut [u8],
        cancel: impl FnMut() -> bool,
    ) -> Result<WeightTileEvidence> {
        match (&*self.pack, left) {
            (Pack::Dense(p), WeightLeft::F32(bytes)) if p.dtype() == DType::F32 => {
                let s = p.multiply_tile(m, bytes, range, out, cancel)?;
                Ok(WeightTileEvidence {
                    simd_groups: s.simd_groups,
                    scalar_outputs: s.scalar_elements,
                    ..Default::default()
                })
            }
            (Pack::Dense(p), WeightLeft::F64(bytes)) if p.dtype() == DType::F64 => {
                let s = p.multiply_tile(m, bytes, range, out, cancel)?;
                Ok(WeightTileEvidence {
                    simd_groups: s.simd_groups,
                    scalar_outputs: s.scalar_elements,
                    ..Default::default()
                })
            }
            (Pack::Compressed(p), left) => {
                let a = match left {
                    WeightLeft::F32(bytes) => CompressedLeft::F32(bytes),
                    WeightLeft::Compact { format, bits } => CompressedLeft::Words { format, bits },
                    WeightLeft::CompactLe { format, bytes } => {
                        CompressedLeft::WordsLe { format, bytes }
                    }
                    _ => return Err(bad("compressed RHS requires F32 or compact LHS")),
                };
                let s = p.multiply_tile(m, a, range, out, cancel)?;
                Ok(WeightTileEvidence {
                    simd_groups: s.vector_groups,
                    scalar_outputs: s.scalar_outputs,
                    decoded_weights: s.decoded_weight_values,
                    compact_left_reads: s.compact_left_reads,
                    dense_conversion_bytes: s.dense_conversion_bytes,
                })
            }
            _ => Err(bad("dense RHS requires matching dense LHS dtype")),
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub enum WeightLeft<'a> {
    F32(&'a [u8]),
    F64(&'a [u8]),
    Compact {
        format: FloatFormat,
        bits: &'a [u16],
    },
    CompactLe {
        format: FloatFormat,
        bytes: &'a [u8],
    },
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WeightTileEvidence {
    pub simd_groups: usize,
    pub scalar_outputs: usize,
    pub decoded_weights: usize,
    pub compact_left_reads: usize,
    pub dense_conversion_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct WeightCacheLimits {
    pub payload_bytes: usize,
    pub max_source_bytes: usize,
    pub max_axis: usize,
    pub max_identities: usize,
    pub max_packs: usize,
}
impl Default for WeightCacheLimits {
    fn default() -> Self {
        Self {
            payload_bytes: 128 * 1024 * 1024,
            max_source_bytes: 128 * 1024 * 1024,
            max_axis: 1 << 20,
            max_identities: 4096,
            max_packs: 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WeightCacheStats {
    pub identities: usize,
    pub retained_packs: usize,
    pub retained_bytes: usize,
    pub leased_packs: usize,
    pub leased_bytes: usize,
    pub retired_packs: usize,
    pub hits: u64,
    pub repacks: u64,
    pub evictions: u64,
    pub stale_rejections: u64,
}
#[derive(Debug, Clone, Copy)]
struct Latest {
    version: u64,
    digest: [u8; 32],
    generation: u64,
}
#[derive(Debug)]
struct Slot {
    identity: u64,
    pack: Arc<Pack>,
    last_touch: u64,
}
#[derive(Debug, Default)]
struct State {
    latest: BTreeMap<u64, Latest>,
    slots: BTreeMap<u64, Slot>,
    bytes: usize,
    next_generation: u64,
    touch: u64,
    hits: u64,
    repacks: u64,
    evictions: u64,
    stale: u64,
}
impl State {
    fn tick(&mut self) -> Result<u64> {
        self.touch = self.touch.checked_add(1).ok_or(CpuError::Overflow)?;
        Ok(self.touch)
    }
    fn remove_slot(&mut self, g: u64) {
        let slot = self.slots.remove(&g).expect("known slot");
        debug_assert_eq!(Arc::strong_count(&slot.pack), 1);
        self.bytes -= slot.pack.capacity_bytes();
        self.evictions = self.evictions.saturating_add(1);
    }
    fn evict_one(&mut self) -> bool {
        let candidate = self
            .slots
            .iter()
            .filter(|(_, s)| Arc::strong_count(&s.pack) == 1)
            .min_by_key(|(g, s)| (s.last_touch, **g))
            .map(|(g, _)| *g);
        if let Some(g) = candidate {
            self.remove_slot(g);
            true
        } else {
            false
        }
    }
    fn reject_stale(&mut self) -> CpuError {
        self.stale = self.stale.saturating_add(1);
        bad("stale or foreign weight handle/version")
    }
}
pub struct WeightCache {
    identity: u64,
    limits: WeightCacheLimits,
    state: Mutex<State>,
}
impl WeightCache {
    pub fn new(limits: WeightCacheLimits) -> Result<Self> {
        if limits.max_identities == 0
            || limits.max_packs == 0
            || limits.max_packs > limits.max_identities
            || limits.max_source_bytes == 0
            || limits.max_axis == 0
        {
            return Err(bad("weight cache limits"));
        }
        let identity = CACHE_IDS
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| CpuError::Overflow)?;
        Ok(Self {
            identity,
            limits,
            state: Mutex::new(State::default()),
        })
    }
    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| bad("weight cache lock poisoned"))
    }
    /// Publish immutable id/version bytes. Same version with changed bytes
    /// and earlier versions fail; newer unchanged content shares resident
    /// bytes. Eviction never drops an active lease. Old version metadata
    /// remains bounded as a tombstone to prevent replay after eviction.
    /// A failed allocation may evict idle LRU packs; it never publishes a
    /// partially initialized new generation or changes latest version.
    pub fn publish(
        &self,
        id: u64,
        version: u64,
        source: WeightSource<'_>,
        policy: KernelPolicy,
    ) -> Result<WeightHandle> {
        if id == 0 || version == 0 || policy == KernelPolicy::Avx2Fma {
            return Err(bad("weight identity/version or strict policy"));
        }
        // Validate kernel support and source/shape before any eviction.
        crate::CpuCapabilities::detect().resolve(policy)?;
        let (shape, format, source_bytes, needed) = source.metadata()?;
        if source_bytes > self.limits.max_source_bytes
            || needed > self.limits.payload_bytes
            || shape.into_iter().any(|x| x > self.limits.max_axis)
        {
            return Err(bad("weight source or packed budget exceeded"));
        }
        if let WeightSource::Symmetric(w) = source {
            if w.blocks_per_row() > 0 {
                for row in 0..w.rows() {
                    for block in 0..w.blocks_per_row() {
                        let v = w.block(row, block).map_err(|e| bad(&e.to_string()))?;
                        for p in 0..v.len() {
                            let q = v.code(p).map_err(|e| bad(&e.to_string()))?;
                            if !(v.scale() * f32::from(q)).is_finite() {
                                return Err(bad("weight quantized F32 decode overflow"));
                            }
                        }
                    }
                }
            }
        }
        let digest = source.digest(shape, format, policy)?;
        let mut s = self.lock()?;
        if let Some(old) = s.latest.get(&id).copied() {
            if version < old.version || (version == old.version && digest != old.digest) {
                return Err(s.reject_stale());
            }
            if digest == old.digest && s.slots.contains_key(&old.generation) {
                let tick = s.tick()?;
                s.slots
                    .get_mut(&old.generation)
                    .expect("checked slot")
                    .last_touch = tick;
                s.latest.insert(
                    id,
                    Latest {
                        version,
                        digest,
                        generation: old.generation,
                    },
                );
                s.hits = s.hits.saturating_add(1);
                return Ok(WeightHandle {
                    cache: self.identity,
                    id,
                    version,
                    generation: old.generation,
                });
            }
        } else if s.latest.len() >= self.limits.max_identities {
            return Err(bad("weight identity cap"));
        }
        // Check whether *all* eligible idle LRU packs suffice before
        // mutating state, so live-pressure rejection doesn't evict others.
        let idle_count = s
            .slots
            .values()
            .filter(|x| Arc::strong_count(&x.pack) == 1)
            .count();
        let idle_bytes = s
            .slots
            .values()
            .filter(|x| Arc::strong_count(&x.pack) == 1)
            .try_fold(0, |a, x| add(a, x.pack.capacity_bytes()))?;
        if self.limits.payload_bytes - (s.bytes - idle_bytes) < needed
            || s.slots.len() - idle_count >= self.limits.max_packs
        {
            return Err(bad(
                "retained weight pressure: live leases prevent admission",
            ));
        }
        while s.bytes > self.limits.payload_bytes - needed || s.slots.len() >= self.limits.max_packs
        {
            if !s.evict_one() {
                return Err(bad("weight eviction failed"));
            }
        }
        let generation = s.next_generation.checked_add(1).ok_or(CpuError::Overflow)?;
        let tick = s.tick()?;
        let pack = source.pack(self.limits.payload_bytes - s.bytes, policy)?;
        let bytes = pack.capacity_bytes();
        s.bytes = add(s.bytes, bytes)?;
        s.next_generation = generation;
        s.slots.insert(
            generation,
            Slot {
                identity: id,
                pack: Arc::new(pack),
                last_touch: tick,
            },
        );
        s.latest.insert(
            id,
            Latest {
                version,
                digest,
                generation,
            },
        );
        s.repacks = s.repacks.saturating_add(1);
        Ok(WeightHandle {
            cache: self.identity,
            id,
            version,
            generation,
        })
    }
    pub fn acquire(&self, h: WeightHandle) -> Result<WeightLease> {
        let mut s = self.lock()?;
        let valid = h.cache == self.identity
            && s.latest
                .get(&h.id)
                .is_some_and(|x| x.version == h.version && x.generation == h.generation)
            && s.slots.contains_key(&h.generation);
        if !valid {
            return Err(s.reject_stale());
        }
        let tick = s.tick()?;
        let slot = s.slots.get_mut(&h.generation).expect("checked slot");
        slot.last_touch = tick;
        let pack = slot.pack.clone();
        s.hits = s.hits.saturating_add(1);
        Ok(WeightLease { handle: h, pack })
    }
    /// Explicit idle purge, preserving metadata and every in-use generation.
    pub fn purge_idle(&self) -> Result<usize> {
        let mut s = self.lock()?;
        let mut count = 0;
        while s.evict_one() {
            count += 1
        }
        Ok(count)
    }
    pub fn stats(&self) -> Result<WeightCacheStats> {
        let s = self.lock()?;
        let mut r = WeightCacheStats {
            identities: s.latest.len(),
            retained_packs: s.slots.len(),
            retained_bytes: s.bytes,
            hits: s.hits,
            repacks: s.repacks,
            evictions: s.evictions,
            stale_rejections: s.stale,
            ..Default::default()
        };
        for (&g, slot) in &s.slots {
            if Arc::strong_count(&slot.pack) > 1 {
                r.leased_packs += 1;
                r.leased_bytes = add(r.leased_bytes, slot.pack.capacity_bytes())?;
            }
            if s.latest
                .get(&slot.identity)
                .is_none_or(|x| x.generation != g)
            {
                r.retired_packs += 1;
            }
        }
        Ok(r)
    }
}

impl WeightLease {
    /// Explicit native direct-strided or caller-authorized materialization
    /// route. No implicit conversion or fallback. Native compressed direct
    /// applies signed stride reads inside the same retained kernel.
    pub fn multiply_view_tile(
        &self,
        view: crate::WeightByteView<'_>,
        route: crate::ViewRoute,
        range: Range<usize>,
        out: &mut [u8],
        mut cancel: impl FnMut() -> bool,
    ) -> Result<crate::WeightViewEvidence> {
        let [m, k] = view.shape();
        if self.shape()[0] != k {
            return Err(CpuError::Shape("resident byte view K mismatch".into()));
        }
        let (tile, materialized_capacity_bytes) = match route {
            crate::ViewRoute::Direct => {
                let e = match &*self.pack {
                    Pack::Dense(p) => p.multiply_byte_view(view, range, out, &mut cancel)?,
                    Pack::Compressed(p) => {
                        let s = p.multiply_tile(
                            m,
                            CompressedLeft::Strided(view),
                            range,
                            out,
                            &mut cancel,
                        )?;
                        WeightTileEvidence {
                            simd_groups: s.vector_groups,
                            scalar_outputs: s.scalar_outputs,
                            decoded_weights: s.decoded_weight_values,
                            compact_left_reads: s.compact_left_reads,
                            dense_conversion_bytes: s.dense_conversion_bytes,
                        }
                    }
                };
                (e, 0)
            }
            crate::ViewRoute::Materialize { max_capacity_bytes } => {
                let materialized = view.materialize(max_capacity_bytes, &mut cancel)?;
                let left = match view.element() {
                    crate::ViewElement::F32 => WeightLeft::F32(&materialized),
                    crate::ViewElement::F64 => WeightLeft::F64(&materialized),
                    crate::ViewElement::Compact(format) => WeightLeft::CompactLe {
                        format,
                        bytes: &materialized,
                    },
                };
                let e = self.multiply_tile(m, left, range, out, &mut cancel)?;
                (e, materialized.capacity())
            }
        };
        Ok(crate::WeightViewEvidence {
            route,
            source_backing_bytes: view.backing_bytes(),
            logical_input_bytes: view.logical_bytes(),
            source_contiguous: view.is_contiguous(),
            materialized_capacity_bytes,
            tile,
        })
    }
}

impl WeightLease {
    // Explicit borrowed input, output, scratch and cancellation arguments document ownership.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multiply_compiled_hierarchical(
        &self,
        m: usize,
        left: WeightLeft<'_>,
        range: Range<usize>,
        out: &mut [u8],
        config: crate::HierarchicalConfig,
        scratch: &mut crate::HierarchicalScratch,
        cancel: impl FnMut() -> bool,
    ) -> Result<(WeightTileEvidence, Option<crate::HierarchicalEvidence>)> {
        let dense = match (&*self.pack, left) {
            (Pack::Dense(p), WeightLeft::F32(bytes)) if p.dtype() == DType::F32 => Some((p, bytes)),
            (Pack::Dense(p), WeightLeft::F64(bytes)) if p.dtype() == DType::F64 => Some((p, bytes)),
            _ => None,
        };
        if let Some((p, bytes)) = dense {
            let e = p.multiply_hierarchical(m, bytes, range, out, config, scratch, cancel)?;
            Ok((
                WeightTileEvidence {
                    simd_groups: e.tile.simd_groups,
                    scalar_outputs: e.tile.scalar_elements,
                    ..Default::default()
                },
                Some(e),
            ))
        } else {
            // Compact RHS has its own exact native decoder and strict GEMM;
            // never pretend it ran through the dense hierarchical kernel.
            self.multiply_tile(m, left, range, out, cancel)
                .map(|e| (e, None))
        }
    }
}
