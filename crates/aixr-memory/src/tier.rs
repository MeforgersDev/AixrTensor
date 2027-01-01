//! Explicit CPU-only immutable tensor memory tiers. Resident payloads own
//! real Vec allocations. Disk spills use a bounded, process-private
//! directory and checked canonical serialization; recomputation executes
//! an explicitly admitted deterministic CPU recipe. No GPU fallback,
//! allocator/RSS or crash-recovery guarantee is inferred.
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

type Result<T> = std::result::Result<T, TierError>;
static IDS: AtomicU64 = AtomicU64::new(1);
const MAGIC: &[u8; 8] = b"AIXRTIR1";
const HEADER_FIXED: usize = 32;
const CHECKSUM: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TierError {
    Invalid(&'static str),
    Overflow,
    Allocation,
    Foreign,
    Stale,
    Busy,
    ResidentPressure { needed: usize, available: usize },
    DiskPressure { needed: usize, available: usize },
    Io(String),
    Corrupt(&'static str),
}
impl fmt::Display for TierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(x) => write!(f, "invalid tier request: {x}"),
            Self::Overflow => write!(f, "tier size overflow"),
            Self::Allocation => write!(f, "tier allocation failed"),
            Self::Foreign => write!(f, "foreign tier handle"),
            Self::Stale => write!(f, "stale tier handle"),
            Self::Busy => write!(f, "tier value has active ownership or references"),
            Self::ResidentPressure { needed, available } => {
                write!(f, "resident pressure: need {needed}, available {available}")
            }
            Self::DiskPressure { needed, available } => {
                write!(f, "disk pressure: need {needed}, available {available}")
            }
            Self::Io(x) => write!(f, "tier I/O: {x}"),
            Self::Corrupt(x) => write!(f, "corrupt tier spill: {x}"),
        }
    }
}
impl std::error::Error for TierError {}
impl From<std::io::Error> for TierError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(TierError::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(TierError::Overflow)
}
fn reserve(n: usize, budget: usize) -> Result<Vec<u8>> {
    if n > budget {
        return Err(TierError::ResidentPressure {
            needed: n,
            available: budget,
        });
    }
    let mut x = Vec::new();
    x.try_reserve_exact(n).map_err(|_| TierError::Allocation)?;
    if x.capacity() > budget {
        return Err(TierError::ResidentPressure {
            needed: x.capacity(),
            available: budget,
        });
    }
    x.resize(n, 0);
    Ok(x)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TierDType {
    F32,
    F64,
    I32,
    I64,
    U8,
    Bool8,
}
impl TierDType {
    pub fn element_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::U8 | Self::Bool8 => 1,
        }
    }
    fn tag(self) -> u8 {
        match self {
            Self::F32 => 1,
            Self::F64 => 2,
            Self::I32 => 3,
            Self::I64 => 4,
            Self::U8 => 5,
            Self::Bool8 => 6,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierSpec {
    pub dtype: TierDType,
    pub shape: Vec<usize>,
}
impl TierSpec {
    pub fn element_count(&self) -> Result<usize> {
        self.shape.iter().try_fold(1usize, |a, &b| mul(a, b))
    }
    pub fn payload_bytes(&self) -> Result<usize> {
        mul(self.element_count()?, self.dtype.element_bytes())
    }
    fn validate(&self, limits: &TierLimits) -> Result<usize> {
        if self.shape.len() > limits.max_rank
            || self.shape.len() > u8::MAX as usize
            || self.shape.iter().any(|&d| d > limits.max_axis)
        {
            return Err(TierError::Invalid("shape rank/axis cap"));
        }
        let n = self.element_count()?;
        if n > limits.max_elements {
            return Err(TierError::Invalid("tensor element cap"));
        }
        let size = self.payload_bytes()?;
        // A spilled or recomputable tensor must be loadable as a single
        // value; no hidden host paging or unbounded allocation.
        if size > limits.resident_bytes {
            return Err(TierError::ResidentPressure {
                needed: size,
                available: limits.resident_bytes,
            });
        }
        Ok(size)
    }
    fn validate_data(&self, data: &[u8]) -> Result<()> {
        if data.len() != self.payload_bytes()? {
            return Err(TierError::Invalid("tensor exact payload extent"));
        }
        if self.dtype == TierDType::Bool8 && data.iter().any(|&x| x > 1) {
            return Err(TierError::Invalid("canonical Bool8 data"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TierLimits {
    pub resident_bytes: usize,
    pub disk_encoded_bytes: usize,
    pub max_tensors: usize,
    pub max_rank: usize,
    pub max_axis: usize,
    pub max_elements: usize,
    pub max_recompute_depth: usize,
    pub max_recompute_terms: usize,
    pub max_pending_events: usize,
    pub max_event_inputs: usize,
}
impl Default for TierLimits {
    fn default() -> Self {
        Self {
            resident_bytes: 128 * 1024 * 1024,
            disk_encoded_bytes: 512 * 1024 * 1024,
            max_tensors: 4096,
            max_rank: 16,
            max_axis: 1 << 24,
            max_elements: 1 << 26,
            max_recompute_depth: 64,
            max_recompute_terms: 1 << 26,
            max_pending_events: 4096,
            max_event_inputs: 256,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TensorKey {
    store: u64,
    id: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PendingKey {
    store: u64,
    id: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorPolicy {
    Pinned,
    Spill,
}
/// Actual deterministic native recipe. The immutable dependencies must
/// already exist in this store and have exact equal F32 specifications.
/// A recipe has no externally supplied executable callback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Recompute {
    FillF32 { value: f32 },
    RangeF32 { start: f32, step: f32 },
    AddF32 { left: TensorKey, right: TensorKey },
    MulF32 { left: TensorKey, right: TensorKey },
    ReluF32 { input: TensorKey },
}
impl Recompute {
    fn dependencies(self) -> [Option<TensorKey>; 2] {
        match self {
            Self::FillF32 { .. } | Self::RangeF32 { .. } => [None, None],
            Self::AddF32 { left, right } | Self::MulF32 { left, right } => {
                [Some(left), Some(right)]
            }
            Self::ReluF32 { input } => [Some(input), None],
        }
    }
}
#[derive(Debug, Clone)]
pub struct TensorLease {
    key: TensorKey,
    spec: Arc<TierSpec>,
    bytes: Arc<Vec<u8>>,
}
impl TensorLease {
    pub fn key(&self) -> TensorKey {
        self.key
    }
    pub fn spec(&self) -> &TierSpec {
        &self.spec
    }
    pub fn data(&self) -> &[u8] {
        &self.bytes
    }
    pub fn capacity_bytes(&self) -> usize {
        self.bytes.capacity()
    }
    pub fn read_f32(&self, index: usize) -> Result<f32> {
        if self.spec.dtype != TierDType::F32 {
            return Err(TierError::Invalid("F32 lease required"));
        }
        let start = mul(index, 4)?;
        let end = add(start, 4)?;
        let x = self
            .bytes
            .get(start..end)
            .ok_or(TierError::Invalid("F32 element index"))?;
        Ok(f32::from_le_bytes(x.try_into().expect("exact length")))
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierStats {
    pub tensors: usize,
    pub resident_tensors: usize,
    pub resident_capacity_bytes: usize,
    pub resident_logical_bytes: usize,
    pub resident_free_bytes: usize,
    pub leased_capacity_bytes: usize,
    pub pending_events: usize,
    pub pending_capacity_bytes: usize,
    pub disk_enabled: bool,
    pub disk_files: usize,
    pub disk_encoded_bytes: usize,
    pub disk_payload_bytes: usize,
    pub disk_free_bytes: usize,
    pub failed_temp_reserved_bytes: usize,
    pub evictions: u64,
    pub disk_writes: u64,
    pub disk_reads: u64,
    pub recipe_executions: u64,
    pub peak_resident_capacity_bytes: usize,
    pub peak_disk_encoded_bytes: usize,
    pub peak_disk_reserved_bytes: usize,
}
#[derive(Debug)]
struct DiskBlob {
    path: PathBuf,
    encoded_bytes: usize,
    payload_bytes: usize,
    digest: [u8; 32],
}
#[derive(Debug, Clone, Copy)]
enum Eviction {
    Pinned,
    Spill,
    Recipe(Recompute),
}
struct Record {
    spec: Arc<TierSpec>,
    eviction: Eviction,
    resident: Option<Arc<Vec<u8>>>,
    disk: Option<DiskBlob>,
    referenced: usize,
    depth: usize,
    recipe_terms_bound: usize,
    last_touch: u64,
}
#[derive(Default)]
struct State {
    next: u64,
    next_pending: u64,
    tick: u64,
    records: BTreeMap<u64, Record>,
    pending: BTreeMap<u64, Vec<TensorLease>>,
    resident: usize,
    disk_bytes: usize,
    temp_reserved: usize,
    orphans: Vec<(PathBuf, usize)>,
    stats: TierStats,
}
impl State {
    fn tick(&mut self) -> Result<u64> {
        self.tick = self.tick.checked_add(1).ok_or(TierError::Overflow)?;
        Ok(self.tick)
    }
    fn count(&mut self, n: usize) -> Result<u64> {
        if self.records.len() >= n {
            return Err(TierError::Invalid("tensor record cap"));
        }
        self.next.checked_add(1).ok_or(TierError::Overflow)
    }
    fn insert_resident(&mut self, id: u64, bytes: Arc<Vec<u8>>) -> Result<()> {
        let n = bytes.capacity();
        self.resident = add(self.resident, n)?;
        self.stats.peak_resident_capacity_bytes =
            self.stats.peak_resident_capacity_bytes.max(self.resident);
        self.records.get_mut(&id).ok_or(TierError::Stale)?.resident = Some(bytes);
        Ok(())
    }
}

pub struct TensorTier {
    identity: u64,
    limits: TierLimits,
    dir: Option<PathBuf>,
    state: Mutex<State>,
}
impl TensorTier {
    /// Opt-in disk tier under a caller-provided existing directory. Create
    /// a private unique child; only known owned paths are removed on drop.
    /// Set disk_parent=None for deterministic recompute-only operation.
    pub fn new(limits: TierLimits, disk_parent: Option<&Path>) -> Result<Self> {
        if limits.max_tensors == 0
            || limits.max_pending_events == 0
            || limits.max_event_inputs == 0
            || limits.max_recompute_depth == 0
            || limits.max_recompute_terms == 0
            || limits.max_recompute_depth > 256
            || limits.max_tensors > 1_048_576
            || limits.max_pending_events > 1_048_576
            || limits.max_event_inputs > 4096
        {
            return Err(TierError::Invalid("zero metadata/work limit"));
        }
        if disk_parent.is_some() && limits.disk_encoded_bytes < HEADER_FIXED + CHECKSUM {
            return Err(TierError::Invalid("disk encoded byte cap"));
        }
        let identity = IDS
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| TierError::Overflow)?;
        let dir = if let Some(parent) = disk_parent {
            let path = fs::canonicalize(parent)?
                .join(format!("aixr-tier-{}-{identity:x}", std::process::id()));
            // create_dir never reuses a previous existing directory.
            let builder = fs::DirBuilder::new();
            #[cfg(unix)]
            let builder = {
                use std::os::unix::fs::DirBuilderExt;
                let mut builder = builder;
                builder.mode(0o700);
                builder
            };
            builder.create(&path)?;
            Some(path)
        } else {
            None
        };
        Ok(Self {
            identity,
            limits,
            dir,
            state: Mutex::new(State::default()),
        })
    }
    fn state(&self) -> Result<MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| TierError::Invalid("tier lock poisoned"))
    }
    fn same(&self, key: TensorKey) -> Result<u64> {
        if key.store == self.identity {
            Ok(key.id)
        } else {
            Err(TierError::Foreign)
        }
    }
    fn key(&self, id: u64) -> TensorKey {
        TensorKey {
            store: self.identity,
            id,
        }
    }
    fn room(&self, s: &mut State, needed: usize) -> Result<()> {
        if needed > self.limits.resident_bytes {
            return Err(TierError::ResidentPressure {
                needed,
                available: self.limits.resident_bytes,
            });
        }
        let mut attempted = BTreeSet::new();
        let mut error = None;
        while s.resident > self.limits.resident_bytes - needed {
            let candidate = s
                .records
                .iter()
                .filter(|(&id, r)| {
                    !attempted.contains(&id)
                        && !matches!(r.eviction, Eviction::Pinned)
                        && r.resident
                            .as_ref()
                            .is_some_and(|x| Arc::strong_count(x) == 1)
                })
                .min_by_key(|(&id, r)| (r.last_touch, id))
                .map(|(&id, _)| id);
            let Some(id) = candidate else {
                return Err(error.unwrap_or(TierError::ResidentPressure {
                    needed,
                    available: self.limits.resident_bytes - s.resident,
                }));
            };
            attempted.insert(id);
            if let Err(e) = self.evict_locked(s, id) {
                error = Some(e);
            }
        }
        Ok(())
    }
    fn evict_locked(&self, s: &mut State, id: u64) -> Result<()> {
        let r = s.records.get(&id).ok_or(TierError::Stale)?;
        let Some(resident) = r.resident.as_ref() else {
            return Ok(());
        };
        if Arc::strong_count(resident) != 1 {
            return Err(TierError::Busy);
        }
        match r.eviction {
            Eviction::Pinned => return Err(TierError::Invalid("pinned tensor cannot evict")),
            Eviction::Recipe(_) => {}
            Eviction::Spill if r.disk.is_some() => {
                verify_disk(id, &r.spec, r.disk.as_ref().expect("checked backup"))?;
            }
            Eviction::Spill => {
                // Borrowed data backed by the existing resident allocation;
                // do not allocate a second payload just to serialize.
                let spec = r.spec.clone();
                let data = resident.clone();
                let blob = self.spill_locked(s, id, &spec, &data)?;
                s.records.get_mut(&id).expect("record retained").disk = Some(blob);
                drop(data);
            }
        }
        let r = s.records.get_mut(&id).expect("record retained");
        let bytes = r.resident.take().expect("resident exists");
        s.resident -= bytes.capacity();
        s.stats.evictions = s.stats.evictions.saturating_add(1);
        Ok(())
    }
    /// Insert caller-provided immutable little-endian tensor. Store owns a
    /// copy and must have capacity before allocation. Explicit Spill policy
    /// requires configured disk tier, even if no pressure yet.
    pub fn insert(&self, spec: TierSpec, data: &[u8], policy: TensorPolicy) -> Result<TensorKey> {
        let bytes = spec.validate(&self.limits)?;
        spec.validate_data(data)?;
        if policy == TensorPolicy::Spill && self.dir.is_none() {
            return Err(TierError::Invalid("disk spill not configured"));
        }
        let mut s = self.state()?;
        let id = s.count(self.limits.max_tensors)?;
        self.room(&mut s, bytes)?;
        let mut storage = reserve(bytes, self.limits.resident_bytes - s.resident)?;
        storage.copy_from_slice(data);
        let tick = s.tick()?;
        let eviction = match policy {
            TensorPolicy::Pinned => Eviction::Pinned,
            TensorPolicy::Spill => Eviction::Spill,
        };
        s.records.insert(
            id,
            Record {
                spec: Arc::new(spec),
                eviction,
                resident: None,
                disk: None,
                referenced: 0,
                depth: 0,
                recipe_terms_bound: 0,
                last_touch: tick,
            },
        );
        s.next = id;
        s.insert_resident(id, Arc::new(storage))?;
        Ok(self.key(id))
    }
    /// Register a lazy bounded deterministic F32 recipe. Dependencies are
    /// earlier immutable records, with transitive work/depth bounds; no
    /// cyclic, foreign, incompatible or unbounded recomputation.
    pub fn register_recipe(&self, spec: TierSpec, recipe: Recompute) -> Result<TensorKey> {
        spec.validate(&self.limits)?;
        if spec.dtype != TierDType::F32 {
            return Err(TierError::Invalid("recipe requires F32 specification"));
        }
        let mut s = self.state()?;
        let id = s.count(self.limits.max_tensors)?;
        let mut unique = BTreeSet::new();
        let mut depth = 0;
        let terms = match recipe {
            Recompute::RangeF32 { .. } => mul(spec.element_count()?, 2)?,
            _ => spec.element_count()?,
        };
        let mut work = terms;
        for key in recipe.dependencies().into_iter().flatten() {
            let dep = self.same(key)?;
            let r = s.records.get(&dep).ok_or(TierError::Stale)?;
            if *r.spec != spec {
                return Err(TierError::Invalid("recipe exact dependency shape/dtype"));
            }
            depth = depth.max(r.depth);
            // Repeated dependency is counted conservatively twice.
            work = add(work, r.recipe_terms_bound)?;
            unique.insert(dep);
        }
        depth = add(depth, 1)?;
        if depth > self.limits.max_recompute_depth || work > self.limits.max_recompute_terms {
            return Err(TierError::Invalid("recompute depth/work cap"));
        }
        // Validate reference increments before any mutation.
        for dep in &unique {
            add(s.records[dep].referenced, 1)?;
        }
        let tick = s.tick()?;
        for dep in unique {
            s.records
                .get_mut(&dep)
                .expect("validated dependency")
                .referenced += 1;
        }
        s.records.insert(
            id,
            Record {
                spec: Arc::new(spec),
                eviction: Eviction::Recipe(recipe),
                resident: None,
                disk: None,
                referenced: 0,
                depth,
                recipe_terms_bound: work,
                last_touch: tick,
            },
        );
        s.next = id;
        Ok(self.key(id))
    }
    /// Explicit pressure eviction of an idle tensor. Leases, pending
    /// events and pinned policy block eviction; retain existing value on
    /// any disk write failure.
    pub fn evict(&self, key: TensorKey) -> Result<()> {
        let id = self.same(key)?;
        let mut s = self.state()?;
        self.evict_locked(&mut s, id)
    }
    /// Reclaim idle resident values to the requested logical capacity
    /// target. Pinned/leased values and failed disk writes remain live;
    /// explicit pressure is returned if the requested target cannot fit.
    pub fn trim_resident(&self, target_capacity_bytes: usize) -> Result<usize> {
        if target_capacity_bytes > self.limits.resident_bytes {
            return Err(TierError::Invalid("trim target exceeds resident cap"));
        }
        let mut s = self.state()?;
        let before = s.resident;
        self.room(&mut s, self.limits.resident_bytes - target_capacity_bytes)?;
        Ok(before - s.resident)
    }
    fn ensure(&self, s: &mut State, id: u64) -> Result<TensorLease> {
        let tick = s.tick()?;
        let r = s.records.get_mut(&id).ok_or(TierError::Stale)?;
        r.last_touch = tick;
        if let Some(bytes) = &r.resident {
            return Ok(TensorLease {
                key: self.key(id),
                spec: r.spec.clone(),
                bytes: bytes.clone(),
            });
        }
        let spec = r.spec.clone();
        let bytes = spec.payload_bytes()?;
        let recipe = match r.eviction {
            Eviction::Recipe(op) => Some(op),
            _ => None,
        };
        if let Some(op) = recipe {
            // Immutable dependency leases prevent pressure eviction of
            // input buffers during the native computation.
            let keys = op.dependencies();
            let lhs = keys[0].map(|k| self.ensure(s, k.id)).transpose()?;
            let rhs = keys[1].map(|k| self.ensure(s, k.id)).transpose()?;
            self.room(s, bytes)?;
            let mut data = reserve(bytes, self.limits.resident_bytes - s.resident)?;
            for (i, dst) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let value = match op {
                    Recompute::FillF32 { value } => value,
                    Recompute::RangeF32 { start, step } => start + (i as f32) * step,
                    Recompute::AddF32 { .. } => {
                        lhs.as_ref().expect("checked lhs").read_f32(i)?
                            + rhs.as_ref().expect("checked rhs").read_f32(i)?
                    }
                    Recompute::MulF32 { .. } => {
                        lhs.as_ref().expect("checked lhs").read_f32(i)?
                            * rhs.as_ref().expect("checked rhs").read_f32(i)?
                    }
                    Recompute::ReluF32 { .. } => {
                        let x = lhs.as_ref().expect("checked input").read_f32(i)?;
                        if x <= 0.0 {
                            0.0
                        } else {
                            x
                        }
                    }
                };
                *dst = value.to_le_bytes();
            }
            s.stats.recipe_executions = s.stats.recipe_executions.saturating_add(1);
            s.insert_resident(id, Arc::new(data))?;
        } else {
            // A disk-backed record retains its immutable disk copy after
            // load. This avoids rewriting unchanged tensor bytes at next
            // eviction; disk bytes remain fully charged until remove/drop.
            self.room(s, bytes)?;
            let r = s.records.get(&id).expect("record retained");
            let disk = r
                .disk
                .as_ref()
                .ok_or(TierError::Corrupt("missing disk backing"))?;
            let data = read_disk(id, &spec, disk, self.limits.resident_bytes - s.resident)?;
            s.stats.disk_reads = s.stats.disk_reads.saturating_add(1);
            s.insert_resident(id, Arc::new(data))?;
        }
        let resident = s.records[&id]
            .resident
            .as_ref()
            .expect("published resident")
            .clone();
        Ok(TensorLease {
            key: self.key(id),
            spec,
            bytes: resident,
        })
    }
    pub fn acquire(&self, key: TensorKey) -> Result<TensorLease> {
        let id = self.same(key)?;
        let mut s = self.state()?;
        self.ensure(&mut s, id)
    }
    /// Retain unique leases for a CPU operation until explicit confirmed
    /// completion. This is ownership metadata, not a native GPU fence.
    /// Failure to acquire every input publishes no pending event.
    pub fn begin_pending(&self, keys: &[TensorKey]) -> Result<PendingKey> {
        if keys.len() > self.limits.max_event_inputs {
            return Err(TierError::Invalid("pending input count"));
        }
        let mut s = self.state()?;
        if s.pending.len() >= self.limits.max_pending_events {
            return Err(TierError::Invalid("pending event count"));
        }
        let mut ids = BTreeSet::new();
        for &key in keys {
            let id = self.same(key)?;
            if !s.records.contains_key(&id) {
                return Err(TierError::Stale);
            }
            ids.insert(id);
        }
        // Reserve ID before acquisitions; no partial event on pressure.
        let id = s.next_pending.checked_add(1).ok_or(TierError::Overflow)?;
        let leases = ids
            .into_iter()
            .map(|value| self.ensure(&mut s, value))
            .collect::<Result<Vec<_>>>()?;
        s.pending.insert(id, leases);
        s.next_pending = id;
        Ok(PendingKey {
            store: self.identity,
            id,
        })
    }
    pub fn complete_pending(&self, event: PendingKey) -> Result<()> {
        if event.store != self.identity {
            return Err(TierError::Foreign);
        }
        self.state()?
            .pending
            .remove(&event.id)
            .ok_or(TierError::Stale)?;
        Ok(())
    }
    /// Explicit removal requires no external/pending lease or recipe
    /// reference. Delete owned disk metadata only after successful file
    /// removal, then release dependency references.
    pub fn remove(&self, key: TensorKey) -> Result<()> {
        let id = self.same(key)?;
        let mut s = self.state()?;
        self.clean_orphans(&mut s);
        if let Some(dir) = &self.dir {
            let tmp = dir.join(format!("{id:016x}.tmp"));
            if s.orphans.iter().any(|(p, _)| *p == tmp) {
                return Err(TierError::Io("spill temp link cleanup pending".into()));
            }
        }
        let r = s.records.get(&id).ok_or(TierError::Stale)?;
        if r.referenced > 0
            || r.resident
                .as_ref()
                .is_some_and(|x| Arc::strong_count(x) > 1)
        {
            return Err(TierError::Busy);
        }
        if let Some(d) = &r.disk {
            fs::remove_file(&d.path)?;
        }
        let r = s.records.remove(&id).expect("validated record");
        if let Some(d) = r.disk {
            s.disk_bytes -= d.encoded_bytes;
        }
        if let Some(bytes) = r.resident {
            s.resident -= bytes.capacity();
        }
        if let Eviction::Recipe(op) = r.eviction {
            let deps = op
                .dependencies()
                .into_iter()
                .flatten()
                .map(|key| key.id)
                .collect::<BTreeSet<_>>();
            for dep in deps {
                s.records
                    .get_mut(&dep)
                    .expect("referenced dependency")
                    .referenced -= 1;
            }
        }
        Ok(())
    }
    pub fn stats(&self) -> Result<TierStats> {
        let s = self.state()?;
        let mut out = s.stats;
        out.tensors = s.records.len();
        out.resident_capacity_bytes = s.resident;
        out.resident_free_bytes = self.limits.resident_bytes - s.resident;
        out.pending_events = s.pending.len();
        out.disk_encoded_bytes = s.disk_bytes;
        out.failed_temp_reserved_bytes = s.temp_reserved;
        out.disk_enabled = self.dir.is_some();
        out.disk_free_bytes = if out.disk_enabled {
            self.limits.disk_encoded_bytes - s.disk_bytes - s.temp_reserved
        } else {
            0
        };
        let mut pending = BTreeSet::new();
        for leases in s.pending.values() {
            for lease in leases {
                pending.insert(lease.key.id);
            }
        }
        for (&id, r) in &s.records {
            if let Some(bytes) = &r.resident {
                out.resident_tensors += 1;
                out.resident_logical_bytes = add(out.resident_logical_bytes, bytes.len())?;
                if Arc::strong_count(bytes) > 1 {
                    out.leased_capacity_bytes = add(out.leased_capacity_bytes, bytes.capacity())?
                }
                if pending.contains(&id) {
                    out.pending_capacity_bytes = add(out.pending_capacity_bytes, bytes.capacity())?
                }
            }
            if let Some(d) = &r.disk {
                out.disk_files += 1;
                out.disk_payload_bytes = add(out.disk_payload_bytes, d.payload_bytes)?;
            }
        }
        Ok(out)
    }
    fn clean_orphans(&self, s: &mut State) {
        s.orphans
            .retain(|(path, reservation)| match fs::remove_file(path) {
                Ok(()) => {
                    s.temp_reserved -= *reservation;
                    false
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    s.temp_reserved -= *reservation;
                    false
                }
                Err(_) => true,
            });
    }
    fn spill_locked(
        &self,
        s: &mut State,
        id: u64,
        spec: &TierSpec,
        data: &[u8],
    ) -> Result<DiskBlob> {
        let dir = self
            .dir
            .as_ref()
            .ok_or(TierError::Invalid("disk spill not configured"))?;
        self.clean_orphans(s);
        let header = header(id, spec)?;
        let encoded = add(add(header.len(), data.len())?, CHECKSUM)?;
        let available = self.limits.disk_encoded_bytes - s.disk_bytes - s.temp_reserved;
        if encoded > available {
            return Err(TierError::DiskPressure {
                needed: encoded,
                available,
            });
        }
        let tmp = dir.join(format!("{id:016x}.tmp"));
        let final_path = dir.join(format!("{id:016x}.tier"));
        if final_path.exists() {
            return Err(TierError::Io(
                "spill destination unexpectedly exists".into(),
            ));
        }
        let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        s.temp_reserved = add(s.temp_reserved, encoded)?;
        s.stats.peak_disk_reserved_bytes = s
            .stats
            .peak_disk_reserved_bytes
            .max(s.disk_bytes + s.temp_reserved);
        let mut h = Sha256::new();
        h.update(&header);
        h.update(data);
        let digest: [u8; 32] = h.finalize().into();
        let write_result = (|| -> std::io::Result<()> {
            file.write_all(&header)?;
            file.write_all(data)?;
            file.write_all(&digest)?;
            file.sync_all()?;
            if file.metadata()?.len()
                != u64::try_from(encoded)
                    .map_err(|_| std::io::Error::other("encoded file length overflow"))?
            {
                return Err(std::io::Error::other("encoded file length mismatch"));
            }
            // Drop the handle on all platforms before atomic publication.
            drop(file);
            // hard_link atomically creates final without replacing an
            // existing path; identical inode shares physical file bytes.
            fs::hard_link(&tmp, &final_path)?;
            Ok(())
        })();
        if let Err(e) = write_result {
            match fs::remove_file(&tmp) {
                Ok(()) => s.temp_reserved -= encoded,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => s.temp_reserved -= encoded,
                Err(_) => s.orphans.push((tmp, encoded)),
            }
            return Err(e.into());
        }
        // Insert committed immutable file even if removal of second hardlink
        // fails: account full file size and retain known orphan link for
        // future cleanup. Charging both links conservatively would exceed
        // cap even though they share exactly the same inode; keep one
        // encoded charge attached to the final path, zero for tmp link.
        s.temp_reserved -= encoded;
        if fs::remove_file(&tmp).is_err() {
            s.orphans.push((tmp, 0));
        }
        s.disk_bytes = add(s.disk_bytes, encoded)?;
        s.stats.peak_disk_encoded_bytes = s.stats.peak_disk_encoded_bytes.max(s.disk_bytes);
        s.stats.disk_writes = s.stats.disk_writes.saturating_add(1);
        Ok(DiskBlob {
            path: final_path,
            encoded_bytes: encoded,
            payload_bytes: data.len(),
            digest,
        })
    }
}
impl Drop for TensorTier {
    fn drop(&mut self) {
        if let Ok(s) = self.state.get_mut() {
            for r in s.records.values() {
                if let Some(d) = &r.disk {
                    let _ = fs::remove_file(&d.path);
                }
            }
            for (path, _) in &s.orphans {
                let _ = fs::remove_file(path);
            }
        }
        if let Some(dir) = &self.dir {
            let _ = fs::remove_dir(dir);
        }
    }
}

fn header(id: u64, spec: &TierSpec) -> Result<Vec<u8>> {
    let mut h = Vec::new();
    h.try_reserve_exact(add(HEADER_FIXED, mul(spec.shape.len(), 8)?)?)
        .map_err(|_| TierError::Allocation)?;
    h.extend_from_slice(MAGIC);
    h.push(spec.dtype.tag());
    h.push(u8::try_from(spec.shape.len()).map_err(|_| TierError::Overflow)?);
    h.extend_from_slice(&[0; 6]);
    h.extend_from_slice(&id.to_le_bytes());
    h.extend_from_slice(
        &u64::try_from(spec.payload_bytes()?)
            .map_err(|_| TierError::Overflow)?
            .to_le_bytes(),
    );
    for &d in &spec.shape {
        h.extend_from_slice(
            &u64::try_from(d)
                .map_err(|_| TierError::Overflow)?
                .to_le_bytes(),
        );
    }
    Ok(h)
}
fn read_disk(id: u64, spec: &TierSpec, blob: &DiskBlob, budget: usize) -> Result<Vec<u8>> {
    let expected = header(id, spec)?;
    let expected_len = add(add(expected.len(), spec.payload_bytes()?)?, CHECKSUM)?;
    if expected_len != blob.encoded_bytes || blob.payload_bytes != spec.payload_bytes()? {
        return Err(TierError::Corrupt("stored descriptor mismatch"));
    }
    if !fs::symlink_metadata(&blob.path)?.file_type().is_file() {
        return Err(TierError::Corrupt("backup path type"));
    }
    let mut f = File::open(&blob.path)?;
    if f.metadata()?.len() != u64::try_from(expected_len).map_err(|_| TierError::Overflow)? {
        return Err(TierError::Corrupt("file extent"));
    }
    let mut seen = vec![0; expected.len()];
    f.read_exact(&mut seen)?;
    if seen != expected {
        return Err(TierError::Corrupt("header dtype/shape/id or length"));
    }
    // Never trust any file declared count for allocation.
    let mut payload = reserve(blob.payload_bytes, budget)?;
    f.read_exact(&mut payload)?;
    let mut digest = [0; CHECKSUM];
    f.read_exact(&mut digest)?;
    let mut extra = [0; 1];
    if f.read(&mut extra)? != 0 {
        return Err(TierError::Corrupt("trailing bytes"));
    }
    let mut h = Sha256::new();
    h.update(&seen);
    h.update(&payload);
    let computed: [u8; 32] = h.finalize().into();
    if computed != digest || computed != blob.digest {
        return Err(TierError::Corrupt(
            "checksum or immutable identity mismatch",
        ));
    }
    spec.validate_data(&payload)?;
    Ok(payload)
}

// Re-check the immutable saved copy before re-evicting its resident alias.
// This streams a fixed-size stack block, not a second payload allocation.
fn verify_disk(id: u64, spec: &TierSpec, blob: &DiskBlob) -> Result<()> {
    let expected = header(id, spec)?;
    let expected_len = add(add(expected.len(), spec.payload_bytes()?)?, CHECKSUM)?;
    if expected_len != blob.encoded_bytes || blob.payload_bytes != spec.payload_bytes()? {
        return Err(TierError::Corrupt("stored descriptor mismatch"));
    }
    if !fs::symlink_metadata(&blob.path)?.file_type().is_file() {
        return Err(TierError::Corrupt("backup path type"));
    }
    let mut f = File::open(&blob.path)?;
    if f.metadata()?.len() != u64::try_from(expected_len).map_err(|_| TierError::Overflow)? {
        return Err(TierError::Corrupt("backup file extent"));
    }
    let mut seen = vec![0; expected.len()];
    f.read_exact(&mut seen)?;
    if seen != expected {
        return Err(TierError::Corrupt("backup header mismatch"));
    }
    let mut h = Sha256::new();
    h.update(&seen);
    let mut left = blob.payload_bytes;
    let mut scratch = [0u8; 4096];
    while left > 0 {
        let n = left.min(scratch.len());
        f.read_exact(&mut scratch[..n])?;
        h.update(&scratch[..n]);
        left -= n;
    }
    let mut digest = [0; CHECKSUM];
    f.read_exact(&mut digest)?;
    let mut extra = [0; 1];
    if f.read(&mut extra)? != 0 {
        return Err(TierError::Corrupt("backup trailing bytes"));
    }
    let computed: [u8; 32] = h.finalize().into();
    if computed != digest || computed != blob.digest {
        return Err(TierError::Corrupt(
            "backup checksum or immutable identity mismatch",
        ));
    }
    Ok(())
}
