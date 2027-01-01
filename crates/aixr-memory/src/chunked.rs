//! Native local chunked arrays. Immutable blobs and generation manifests are
//! published by atomic create-if-absent hard links. No mutable head pointer.
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

const MAGIC: &[u8; 8] = b"AIXRCH01";
const MAX_RANK: usize = 16;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub enum ChunkError {
    Io(std::io::Error),
    Invalid(&'static str),
    Limit(&'static str),
    Corrupt(&'static str),
    Conflict {
        expected: u64,
        actual: u64,
    },
    Cancelled,
    Injected,
    /// Manifest became visible; durability sync failed. Reopen to determine state.
    PublishedNotSynced(std::io::Error),
}
impl fmt::Display for ChunkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ChunkError {}
impl From<std::io::Error> for ChunkError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
pub type Result<T> = std::result::Result<T, ChunkError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Element {
    U8 = 1,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16Bits,
    BF16Bits,
    F32,
    F64,
    Bool8,
}
impl Element {
    pub const fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::Bool8 => 1,
            Self::U16 | Self::I16 | Self::F16Bits | Self::BF16Bits => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
    fn parse(v: u8) -> Result<Self> {
        Ok(match v {
            1 => Self::U8,
            2 => Self::I8,
            3 => Self::U16,
            4 => Self::I16,
            5 => Self::U32,
            6 => Self::I32,
            7 => Self::U64,
            8 => Self::I64,
            9 => Self::F16Bits,
            10 => Self::BF16Bits,
            11 => Self::F32,
            12 => Self::F64,
            13 => Self::Bool8,
            _ => return Err(ChunkError::Corrupt("element type")),
        })
    }
    fn validate(self, data: &[u8]) -> Result<()> {
        if !data.len().is_multiple_of(self.bytes())
            || (self == Self::Bool8 && data.iter().any(|x| *x > 1))
        {
            return Err(ChunkError::Invalid("typed payload"));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schema {
    pub shape: Vec<u64>,
    pub chunk_shape: Vec<u64>,
    pub element: Element,
    /// Exact little-endian bits, including floating NaN payloads.
    pub fill: Vec<u8>,
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_chunk_bytes: usize,
    pub max_chunks: usize,
    pub max_manifest_bytes: usize,
    pub max_generations: u64,
    pub max_operation_elements: usize,
    pub max_operation_bytes: usize,
    pub max_operation_chunks: usize,
    pub max_directory_entries: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_chunk_bytes: 4 << 20,
            max_chunks: 100_000,
            max_manifest_bytes: 32 << 20,
            max_generations: 100_000,
            max_operation_elements: 1 << 20,
            max_operation_bytes: 64 << 20,
            max_operation_chunks: 4096,
            max_directory_entries: 1_000_000,
        }
    }
}
fn checked_product(v: &[u64]) -> Result<usize> {
    if v.contains(&0) {
        return Ok(0);
    }
    v.iter().try_fold(1usize, |p, x| {
        p.checked_mul(usize::try_from(*x).map_err(|_| ChunkError::Limit("shape product"))?)
            .ok_or(ChunkError::Limit("shape product"))
    })
}
impl Schema {
    fn validate(&self, limits: Limits) -> Result<usize> {
        if self.shape.len() > MAX_RANK
            || self.shape.len() != self.chunk_shape.len()
            || self.chunk_shape.contains(&0)
            || self.fill.len() != self.element.bytes()
        {
            return Err(ChunkError::Invalid("schema"));
        }
        self.element.validate(&self.fill)?;
        let bytes = checked_product(&self.chunk_shape)?
            .checked_mul(self.element.bytes())
            .ok_or(ChunkError::Limit("chunk size"))?;
        if bytes > limits.max_chunk_bytes {
            return Err(ChunkError::Limit("chunk size"));
        }
        Ok(bytes)
    }
    fn key_valid(&self, k: &[u64]) -> bool {
        k.len() == self.shape.len()
            && k.iter()
                .zip(&self.chunk_shape)
                .zip(&self.shape)
                .all(|((&i, &c), &s)| i.checked_mul(c).is_some_and(|x| x < s))
    }
    fn address(&self, position: &[u64]) -> Result<(Vec<u64>, usize)> {
        if position.len() != self.shape.len() {
            return Err(ChunkError::Invalid("rank"));
        }
        let mut key = Vec::with_capacity(position.len());
        let mut offset = 0usize;
        for ((&p, &s), &c) in position.iter().zip(&self.shape).zip(&self.chunk_shape) {
            if p >= s {
                return Err(ChunkError::Invalid("position"));
            }
            key.push(p / c);
            offset = offset
                .checked_mul(c as usize)
                .and_then(|x| x.checked_add((p % c) as usize))
                .ok_or(ChunkError::Limit("chunk offset"))?;
        }
        Ok((key, offset * self.element.bytes()))
    }
    fn filled_chunk(&self, limits: Limits) -> Result<Vec<u8>> {
        Ok(self.fill.repeat(self.validate(limits)? / self.fill.len()))
    }
}

/// Output axis -> array axis affine map. Every array axis occurs once, so
/// permutation, signed stride, repeated read (step zero) and scalar rank work.
/// A write containing repeated addresses is rejected, not last-write-wins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Axis {
    pub array_axis: usize,
    pub start: u64,
    pub step: i64,
    pub len: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection(pub Vec<Axis>);
impl Selection {
    pub fn full(shape: &[u64]) -> Self {
        Self(
            shape
                .iter()
                .enumerate()
                .map(|(i, &len)| Axis {
                    array_axis: i,
                    start: 0,
                    step: 1,
                    len,
                })
                .collect(),
        )
    }
    fn validate(&self, schema: &Schema, limits: Limits, writing: bool) -> Result<(usize, usize)> {
        if self.0.len() != schema.shape.len() {
            return Err(ChunkError::Invalid("selection rank"));
        }
        let mut seen = BTreeSet::new();
        for a in &self.0 {
            if a.array_axis >= schema.shape.len() || !seen.insert(a.array_axis) {
                return Err(ChunkError::Invalid("axis permutation"));
            }
            let extent = schema.shape[a.array_axis];
            if a.len == 0 {
                if a.start > extent {
                    return Err(ChunkError::Invalid("empty start"));
                }
                continue;
            }
            if writing && a.step == 0 && a.len > 1 {
                return Err(ChunkError::Invalid("aliased write"));
            }
            let end = i128::from(a.start) + i128::from(a.step) * i128::from(a.len - 1);
            if a.start >= extent || end < 0 || end >= i128::from(extent) {
                return Err(ChunkError::Invalid("selection bounds"));
            }
        }
        let n = checked_product(&self.0.iter().map(|a| a.len).collect::<Vec<_>>())?;
        let bytes = n
            .checked_mul(schema.element.bytes())
            .ok_or(ChunkError::Limit("selection bytes"))?;
        if n > limits.max_operation_elements || bytes > limits.max_operation_bytes {
            return Err(ChunkError::Limit("selection size"));
        }
        Ok((n, bytes))
    }
    fn coordinates(&self, mut linear: usize, position: &mut [u64]) {
        for a in self.0.iter().rev() {
            let i = linear % (a.len as usize);
            linear /= a.len as usize;
            position[a.array_axis] =
                (i128::from(a.start) + i128::from(a.step) * (i as i128)) as u64;
        }
    }
    /// Compose another same-rank selection mapping its output axes onto this
    /// selection's output axes. Intermediate bounds are validated as well.
    pub fn compose(&self, outer: &Selection, limits: Limits) -> Result<Selection> {
        let shape = self.0.iter().map(|a| a.len).collect::<Vec<_>>();
        let dummy = Schema {
            shape,
            chunk_shape: vec![1; self.0.len()],
            element: Element::U8,
            fill: vec![0],
        };
        outer.validate(&dummy, limits, false)?;
        let mut result = Vec::with_capacity(self.0.len());
        for axis in &outer.0 {
            let inner = &self.0[axis.array_axis];
            let start = i128::from(inner.start) + i128::from(inner.step) * i128::from(axis.start);
            let step = inner
                .step
                .checked_mul(axis.step)
                .ok_or(ChunkError::Limit("composed step"))?;
            result.push(Axis {
                array_axis: inner.array_axis,
                start: u64::try_from(start).map_err(|_| ChunkError::Invalid("composed start"))?,
                step,
                len: axis.len,
            });
        }
        Ok(Selection(result))
    }
}
type Hash = [u8; 32];
type Index = BTreeMap<Vec<u64>, Hash>;
fn digest(b: &[u8]) -> Hash {
    Sha256::digest(b).into()
}
fn hex(hash: &Hash) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}
#[derive(Clone)]
struct Manifest {
    generation: u64,
    parent: Hash,
    schema: Schema,
    index: Index,
}
impl Manifest {
    fn encode(&self, limits: Limits) -> Result<Vec<u8>> {
        self.schema.validate(limits)?;
        if self.index.len() > limits.max_chunks {
            return Err(ChunkError::Limit("chunk records"));
        }
        let record = 32 + 8 * self.schema.shape.len();
        let bytes = 8 + 8 + 32 + 2 + 16 * self.schema.shape.len() + self.schema.fill.len() + 8 + 32;
        let total = record
            .checked_mul(self.index.len())
            .and_then(|x| x.checked_add(bytes))
            .ok_or(ChunkError::Limit("manifest size"))?;
        if total > limits.max_manifest_bytes {
            return Err(ChunkError::Limit("manifest size"));
        }
        let mut b = Vec::with_capacity(total);
        b.extend(MAGIC);
        b.extend(self.generation.to_le_bytes());
        b.extend(self.parent);
        b.push(self.schema.element as u8);
        b.push(self.schema.shape.len() as u8);
        for x in self.schema.shape.iter().chain(&self.schema.chunk_shape) {
            b.extend(x.to_le_bytes());
        }
        b.extend(&self.schema.fill);
        b.extend((self.index.len() as u64).to_le_bytes());
        for (k, h) in &self.index {
            if !self.schema.key_valid(k) {
                return Err(ChunkError::Invalid("chunk key"));
            }
            for p in k {
                b.extend(p.to_le_bytes());
            }
            b.extend(h);
        }
        b.extend(digest(&b));
        Ok(b)
    }
    fn decode(b: &[u8], limits: Limits) -> Result<Self> {
        if b.len() < 32 || b.len() > limits.max_manifest_bytes {
            return Err(ChunkError::Corrupt("manifest size"));
        }
        let (payload, checksum) = b.split_at(b.len() - 32);
        if digest(payload) != checksum {
            return Err(ChunkError::Corrupt("manifest checksum"));
        }
        let mut c = Cursor(payload);
        if c.take(8)? != MAGIC {
            return Err(ChunkError::Corrupt("manifest magic"));
        }
        let generation = c.u64()?;
        let parent = c.array()?;
        let element = Element::parse(c.take(1)?[0])?;
        let rank = c.take(1)?[0] as usize;
        if rank > MAX_RANK {
            return Err(ChunkError::Corrupt("manifest rank"));
        }
        let shape = (0..rank).map(|_| c.u64()).collect::<Result<_>>()?;
        let chunk_shape = (0..rank).map(|_| c.u64()).collect::<Result<_>>()?;
        let fill = c.take(element.bytes())?.to_vec();
        let schema = Schema {
            shape,
            chunk_shape,
            element,
            fill,
        };
        schema.validate(limits)?;
        let count = usize::try_from(c.u64()?).map_err(|_| ChunkError::Limit("chunk records"))?;
        if count > limits.max_chunks || count.checked_mul(32 + 8 * rank) != Some(c.0.len()) {
            return Err(ChunkError::Corrupt("manifest records"));
        }
        let mut index = Index::new();
        for _ in 0..count {
            let key = (0..rank).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
            let h = c.array()?;
            if !schema.key_valid(&key)
                || index.last_key_value().is_some_and(|(prev, _)| prev >= &key)
            {
                return Err(ChunkError::Corrupt("chunk key ordering or bounds"));
            }
            index.insert(key, h);
        }
        Ok(Self {
            generation,
            parent,
            schema,
            index,
        })
    }
}
struct Cursor<'a>(&'a [u8]);
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            return Err(ChunkError::Corrupt("truncated manifest"));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("exact slice"))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
}
fn read_bounded(path: &Path, cap: usize) -> Result<Vec<u8>> {
    let f = fs::File::open(path)?;
    if !f.metadata()?.is_file() {
        return Err(ChunkError::Corrupt("nonregular object"));
    }
    let n = f.metadata()?.len();
    if n > cap as u64 {
        return Err(ChunkError::Limit("file bytes"));
    }
    let mut data = Vec::with_capacity(n as usize);
    f.take((cap as u64).saturating_add(1))
        .read_to_end(&mut data)?;
    if data.len() > cap {
        return Err(ChunkError::Limit("file bytes"));
    }
    Ok(data)
}
#[cfg(unix)]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    fs::File::open(dir)?.sync_all()
}
#[cfg(not(unix))]
fn sync_dir(_dir: &Path) -> std::io::Result<()> {
    Ok(())
}
/// Observable boundaries of immutable manifest publication. Observers are
/// synchronous and must not mutate the store; useful for crash conformance
/// and tracing. A crash after LinkVisible may leave a committed generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicationStage {
    TemporaryCreated,
    PayloadWritten,
    FileSynced,
    LinkVisible,
    DirectorySynced,
    TemporaryRemoved,
}
fn publish(dir: &Path, name: &str, bytes: &[u8]) -> Result<bool> {
    publish_observed(dir, name, bytes, |_| {})
}
fn publish_observed(
    dir: &Path,
    name: &str,
    bytes: &[u8],
    mut observe: impl FnMut(PublicationStage),
) -> Result<bool> {
    let target = dir.join(name);
    let (tmp, mut file) = loop {
        let p = dir.join(format!(
            ".tmp-{}-{}",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::OpenOptions::new().create_new(true).write(true).open(&p) {
            Ok(f) => break (p, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    observe(PublicationStage::TemporaryCreated);
    let outcome = (|| {
        file.write_all(bytes)?;
        observe(PublicationStage::PayloadWritten);
        file.sync_all()?;
        observe(PublicationStage::FileSynced);
        drop(file);
        match fs::hard_link(&tmp, &target) {
            Ok(()) => {
                observe(PublicationStage::LinkVisible);
                sync_dir(dir).map_err(ChunkError::PublishedNotSynced)?;
                observe(PublicationStage::DirectorySynced);
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            Err(e) => Err(e.into()),
        }
    })();
    // The temporary link is never authoritative; cleanup failures are recoverable.
    if fs::remove_file(tmp).is_ok() {
        observe(PublicationStage::TemporaryRemoved);
    }
    outcome
}
fn cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(ChunkError::Cancelled)
    } else {
        Ok(())
    }
}
#[derive(Clone)]
pub struct ChunkStore {
    root: PathBuf,
    limits: Limits,
}
#[derive(Clone)]
pub struct Snapshot {
    store: ChunkStore,
    manifest: Manifest,
    hash: Hash,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoStats {
    pub chunks_loaded: u64,
    pub chunks_written: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageStats {
    pub logical_elements: u128,
    pub logical_bytes: u128,
    pub chunk_records: usize,
    pub unique_chunks: usize,
    pub referenced_bytes: u64,
    pub manifest_bytes: u64,
    pub all_blob_bytes: u64,
    pub all_manifest_bytes: u64,
    pub temporary_bytes: u64,
}
impl ChunkStore {
    fn manifests(&self) -> PathBuf {
        self.root.join("generations")
    }
    fn blobs(&self) -> PathBuf {
        self.root.join("chunks")
    }
    fn path(&self, g: u64) -> PathBuf {
        self.manifests().join(format!("{g:020}.manifest"))
    }
    pub fn create(root: impl AsRef<Path>, schema: Schema, limits: Limits) -> Result<Self> {
        schema.validate(limits)?;
        if limits.max_generations == 0 {
            return Err(ChunkError::Limit("generations"));
        }
        fs::create_dir_all(root.as_ref())?;
        let root = fs::canonicalize(root)?;
        let s = Self { root, limits };
        fs::create_dir_all(s.manifests())?;
        fs::create_dir_all(s.blobs())?;
        sync_dir(&s.root)?;
        let m = Manifest {
            generation: 0,
            parent: [0; 32],
            schema,
            index: Index::new(),
        };
        if !publish(
            &s.manifests(),
            "00000000000000000000.manifest",
            &m.encode(limits)?,
        )? {
            return Err(ChunkError::Invalid("store exists"));
        }
        Ok(s)
    }
    pub fn open(root: impl AsRef<Path>, limits: Limits) -> Result<Self> {
        let s = Self {
            root: fs::canonicalize(root)?,
            limits,
        };
        s.latest()?;
        Ok(s)
    }
    fn load(&self, g: u64) -> Result<Snapshot> {
        let b = read_bounded(&self.path(g), self.limits.max_manifest_bytes)?;
        let manifest = Manifest::decode(&b, self.limits)?;
        if manifest.generation != g || (g == 0 && manifest.parent != [0; 32]) {
            return Err(ChunkError::Corrupt("generation identity"));
        }
        Ok(Snapshot {
            store: self.clone(),
            manifest,
            hash: digest(&b),
        })
    }
    /// Verify immutable manifest ancestry. Missing/torn/corrupt generations
    /// fail closed; a published manifest is never silently rolled back.
    pub fn latest(&self) -> Result<Snapshot> {
        let mut max = None;
        let mut entries = 0usize;
        for e in fs::read_dir(self.manifests())? {
            entries += 1;
            if entries > self.limits.max_directory_entries {
                return Err(ChunkError::Limit("directory entries"));
            }
            let e = e?;
            let name = e.file_name();
            let name = name.to_str().ok_or(ChunkError::Corrupt("manifest name"))?;
            if name.starts_with(".tmp-") {
                continue;
            }
            let g = name
                .strip_suffix(".manifest")
                .filter(|s| s.len() == 20 && s.bytes().all(|x| x.is_ascii_digit()))
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or(ChunkError::Corrupt("manifest name"))?;
            if g >= self.limits.max_generations {
                return Err(ChunkError::Limit("generations"));
            }
            max = Some(max.map_or(g, |v: u64| v.max(g)));
        }
        let max = max.ok_or(ChunkError::Corrupt("no genesis"))?;
        let mut s = self.load(0)?;
        for g in 1..=max {
            let next = self.load(g)?;
            if next.manifest.parent != s.hash
                || next.manifest.schema.chunk_shape != s.manifest.schema.chunk_shape
                || next.manifest.schema.element != s.manifest.schema.element
                || next.manifest.schema.fill != s.manifest.schema.fill
            {
                return Err(ChunkError::Corrupt("manifest ancestry"));
            }
            s = next;
        }
        Ok(s)
    }
    pub fn snapshot(&self, g: u64) -> Result<Snapshot> {
        let current = self.latest()?;
        if g > current.generation() {
            return Err(ChunkError::Invalid("future generation"));
        }
        self.load(g)
    }
    fn read_chunk(
        &self,
        schema: &Schema,
        hash: Option<&Hash>,
        stats: &mut IoStats,
    ) -> Result<Vec<u8>> {
        let size = schema.validate(self.limits)?;
        if let Some(hash) = hash {
            let b = read_bounded(&self.blobs().join(hex(hash)), size)?;
            if b.len() != size || digest(&b) != *hash {
                return Err(ChunkError::Corrupt("chunk checksum/size"));
            }
            schema.element.validate(&b)?;
            stats.chunks_loaded += 1;
            stats.bytes_read += b.len() as u64;
            Ok(b)
        } else {
            schema.filled_chunk(self.limits)
        }
    }
    fn put_chunk(&self, schema: &Schema, b: &[u8], stats: &mut IoStats) -> Result<Option<Hash>> {
        if b.chunks_exact(schema.fill.len()).all(|e| e == schema.fill) {
            return Ok(None);
        }
        let h = digest(b);
        if publish(&self.blobs(), &hex(&h), b)? {
            stats.chunks_written += 1;
            stats.bytes_written += b.len() as u64;
        } else {
            // Do not trust preexisting filenames if an object was corrupted.
            let mut ignored = IoStats::default();
            self.read_chunk(schema, Some(&h), &mut ignored)?;
            stats.chunks_loaded += ignored.chunks_loaded;
            stats.bytes_read += ignored.bytes_read;
        }
        Ok(Some(h))
    }
    /// Offline only: requires exclusive ownership (no concurrent API readers
    /// or writers in any process). Retains every published generation and all
    /// their referenced blobs. Bounded cleanup, never deletes a live blob.
    pub fn recover_exclusive(&self, max_removals: usize) -> Result<usize> {
        let current = self.latest()?;
        let mut retained = BTreeSet::new();
        for g in 0..=current.generation() {
            for h in self.load(g)?.manifest.index.into_values() {
                retained.insert(hex(&h));
                if retained.len() > self.limits.max_directory_entries {
                    return Err(ChunkError::Limit("retained objects"));
                }
            }
        }
        let mut removed = 0;
        for (dir, is_blob) in [(self.manifests(), false), (self.blobs(), true)] {
            for (i, e) in fs::read_dir(&dir)?.enumerate() {
                if i >= self.limits.max_directory_entries {
                    return Err(ChunkError::Limit("directory entries"));
                }
                let e = e?;
                let name = e.file_name();
                let n = name.to_str().ok_or(ChunkError::Corrupt("object name"))?;
                let orphan = is_blob
                    && n.len() == 64
                    && n.bytes().all(|x| x.is_ascii_hexdigit())
                    && !retained.contains(n);
                if n.starts_with(".tmp-") || orphan {
                    if removed == max_removals {
                        sync_dir(&dir)?;
                        return Ok(removed);
                    }
                    if !e.file_type()?.is_file() {
                        return Err(ChunkError::Corrupt("nonregular orphan"));
                    }
                    fs::remove_file(e.path())?;
                    removed += 1;
                }
            }
            sync_dir(&dir)?;
        }
        Ok(removed)
    }
}
type ChunkPositions = BTreeMap<Vec<u64>, Vec<(usize, usize)>>;
fn gather(
    schema: &Schema,
    selection: &Selection,
    limits: Limits,
    write: bool,
    cancel: &AtomicBool,
) -> Result<(usize, usize, ChunkPositions)> {
    cancelled(cancel)?;
    let (n, bytes) = selection.validate(schema, limits, write)?;
    let chunk_size = schema.validate(limits)?;
    let mut map: BTreeMap<Vec<u64>, Vec<(usize, usize)>> = BTreeMap::new();
    let mut position = vec![0; schema.shape.len()];
    for i in 0..n {
        if i % 1024 == 0 {
            cancelled(cancel)?;
        }
        selection.coordinates(i, &mut position);
        let (key, offset) = schema.address(&position)?;
        if !map.contains_key(&key)
            && (map.len() >= limits.max_operation_chunks
                || (map.len() + 1)
                    .checked_mul(chunk_size)
                    .is_none_or(|x| x > limits.max_operation_bytes))
        {
            return Err(ChunkError::Limit("operation chunk I/O"));
        }
        map.entry(key)
            .or_default()
            .push((i * schema.element.bytes(), offset));
    }
    Ok((n, bytes, map))
}
impl Snapshot {
    pub fn generation(&self) -> u64 {
        self.manifest.generation
    }
    pub fn schema(&self) -> &Schema {
        &self.manifest.schema
    }
    pub fn read(&self, selection: &Selection, cancel: &AtomicBool) -> Result<(Vec<u8>, IoStats)> {
        read_index(&self.store, &self.manifest, selection, cancel)
    }
    pub fn begin(&self) -> Transaction {
        Transaction {
            base: self.clone(),
            working: self.manifest.clone(),
        }
    }
    pub fn stats(&self) -> Result<StorageStats> {
        let logical_elements = if self.schema().shape.contains(&0) {
            0
        } else {
            self.schema().shape.iter().try_fold(1u128, |p, &x| {
                p.checked_mul(u128::from(x))
                    .ok_or(ChunkError::Limit("logical elements"))
            })?
        };
        let logical_bytes = logical_elements
            .checked_mul(self.schema().element.bytes() as u128)
            .ok_or(ChunkError::Limit("logical bytes"))?;
        let unique = self.manifest.index.values().collect::<BTreeSet<_>>();
        let mut stats = StorageStats {
            logical_elements,
            logical_bytes,
            chunk_records: self.manifest.index.len(),
            unique_chunks: unique.len(),
            manifest_bytes: fs::metadata(self.store.path(self.generation()))?.len(),
            ..Default::default()
        };
        for hash in unique {
            let n = fs::metadata(self.store.blobs().join(hex(hash)))?.len();
            if n != self.schema().validate(self.store.limits)? as u64 {
                return Err(ChunkError::Corrupt("chunk length"));
            }
            stats.referenced_bytes = stats
                .referenced_bytes
                .checked_add(n)
                .ok_or(ChunkError::Limit("stats bytes"))?;
        }
        for (dir, blobs) in [(self.store.manifests(), false), (self.store.blobs(), true)] {
            for (i, e) in fs::read_dir(dir)?.enumerate() {
                if i >= self.store.limits.max_directory_entries {
                    return Err(ChunkError::Limit("directory entries"));
                }
                let e = e?;
                if !e.file_type()?.is_file() {
                    return Err(ChunkError::Corrupt("nonregular object"));
                }
                let count = if e.file_name().to_string_lossy().starts_with(".tmp-") {
                    &mut stats.temporary_bytes
                } else if blobs {
                    &mut stats.all_blob_bytes
                } else {
                    &mut stats.all_manifest_bytes
                };
                *count = count
                    .checked_add(e.metadata()?.len())
                    .ok_or(ChunkError::Limit("stats bytes"))?;
            }
        }
        Ok(stats)
    }
}
fn read_index(
    store: &ChunkStore,
    manifest: &Manifest,
    selection: &Selection,
    cancel: &AtomicBool,
) -> Result<(Vec<u8>, IoStats)> {
    let (_, bytes, map) = gather(&manifest.schema, selection, store.limits, false, cancel)?;
    let mut out = vec![0; bytes];
    let mut stats = IoStats::default();
    let width = manifest.schema.element.bytes();
    for (key, positions) in map {
        cancelled(cancel)?;
        let data = store.read_chunk(&manifest.schema, manifest.index.get(&key), &mut stats)?;
        for (dst, src) in positions {
            out[dst..dst + width].copy_from_slice(&data[src..src + width]);
        }
    }
    cancelled(cancel)?;
    Ok((out, stats))
}
pub struct Transaction {
    base: Snapshot,
    working: Manifest,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitFault {
    None,
    BeforePublication,
    AfterPublication,
}
impl Transaction {
    pub fn schema(&self) -> &Schema {
        &self.working.schema
    }
    pub fn read(&self, selection: &Selection, cancel: &AtomicBool) -> Result<(Vec<u8>, IoStats)> {
        read_index(&self.base.store, &self.working, selection, cancel)
    }
    pub fn write(
        &mut self,
        selection: &Selection,
        payload: &[u8],
        cancel: &AtomicBool,
    ) -> Result<IoStats> {
        let store = &self.base.store;
        let schema = &self.working.schema;
        let (_, bytes, map) = gather(schema, selection, store.limits, true, cancel)?;
        if payload.len() != bytes {
            return Err(ChunkError::Invalid("write length"));
        }
        schema.element.validate(payload)?;
        let width = schema.element.bytes();
        let mut index = self.working.index.clone();
        let mut stats = IoStats::default();
        for (key, positions) in map {
            cancelled(cancel)?;
            let mut data = store.read_chunk(schema, index.get(&key), &mut stats)?;
            for (src, dst) in positions {
                data[dst..dst + width].copy_from_slice(&payload[src..src + width]);
            }
            if let Some(h) = store.put_chunk(schema, &data, &mut stats)? {
                index.insert(key, h);
            } else {
                index.remove(&key);
            }
            if index.len() > store.limits.max_chunks {
                return Err(ChunkError::Limit("chunk records"));
            }
        }
        cancelled(cancel)?;
        self.working.index = index;
        Ok(stats)
    }
    /// Shrink discards excluded cells, including partial edge chunks. Growing
    /// later reveals fill, never previously removed values.
    pub fn resize(&mut self, new_shape: Vec<u64>, cancel: &AtomicBool) -> Result<IoStats> {
        cancelled(cancel)?;
        let store = &self.base.store;
        let previous = &self.working.schema;
        let mut schema = previous.clone();
        schema.shape = new_shape;
        let bytes = schema.validate(store.limits)?;
        let mut index = self.working.index.clone();
        let mut stats = IoStats::default();
        let mut affected = 0usize;
        for (key, hash) in &self.working.index {
            cancelled(cancel)?;
            if !schema.key_valid(key) {
                index.remove(key);
                continue;
            }
            let touches_edge = key
                .iter()
                .zip(&schema.chunk_shape)
                .zip(&schema.shape)
                .any(|((&k, &c), &s)| (s - k * c) < c);
            let shrinks = previous
                .shape
                .iter()
                .zip(&schema.shape)
                .any(|(old, new)| new < old);
            if !touches_edge || !shrinks {
                continue;
            }
            affected += 1;
            if affected > store.limits.max_operation_chunks
                || affected
                    .checked_mul(bytes)
                    .is_none_or(|x| x > store.limits.max_operation_bytes)
            {
                return Err(ChunkError::Limit("resize chunk I/O"));
            }
            let mut data = store.read_chunk(previous, Some(hash), &mut stats)?;
            let width = schema.element.bytes();
            for (i, cell) in data.chunks_exact_mut(width).enumerate() {
                if i % 1024 == 0 {
                    cancelled(cancel)?;
                }
                let mut local = i;
                let mut outside = false;
                for ((&k, &c), &s) in key.iter().zip(&schema.chunk_shape).zip(&schema.shape).rev() {
                    let p = local % (c as usize);
                    local /= c as usize;
                    outside |= p as u64 >= s - k * c;
                }
                if outside {
                    cell.copy_from_slice(&schema.fill);
                }
            }
            if let Some(h) = store.put_chunk(&schema, &data, &mut stats)? {
                index.insert(key.clone(), h);
            } else {
                index.remove(key);
            }
        }
        cancelled(cancel)?;
        self.working.schema = schema;
        self.working.index = index;
        Ok(stats)
    }
    pub fn abort(self) {}
    pub fn commit(self, cancel: &AtomicBool) -> Result<Snapshot> {
        self.commit_with_fault(cancel, CommitFault::None)
    }
    /// Deterministic failure boundaries for conformance tests. An after-publish
    /// error is deliberately ambiguous: reopen to observe the committed generation.
    pub fn commit_with_fault(self, cancel: &AtomicBool, fault: CommitFault) -> Result<Snapshot> {
        self.commit_impl(cancel, fault, |_| {})
    }
    /// Trace the actual publication boundaries. Observers cannot cancel after
    /// publication; the authoritative hard link is already visible.
    pub fn commit_observed(
        self,
        cancel: &AtomicBool,
        observer: impl FnMut(PublicationStage),
    ) -> Result<Snapshot> {
        self.commit_impl(cancel, CommitFault::None, observer)
    }
    fn commit_impl(
        mut self,
        cancel: &AtomicBool,
        fault: CommitFault,
        observer: impl FnMut(PublicationStage),
    ) -> Result<Snapshot> {
        cancelled(cancel)?;
        let store = &self.base.store;
        let current = store.latest()?;
        if current.generation() != self.base.generation() {
            return Err(ChunkError::Conflict {
                expected: self.base.generation(),
                actual: current.generation(),
            });
        }
        let next = self
            .base
            .generation()
            .checked_add(1)
            .ok_or(ChunkError::Limit("generations"))?;
        if next >= store.limits.max_generations {
            return Err(ChunkError::Limit("generations"));
        }
        self.working.generation = next;
        self.working.parent = self.base.hash;
        let data = self.working.encode(store.limits)?;
        // A competing blob publisher may have created the immutable link but not
        // yet synced its directory. Sync before publishing any referencing manifest.
        sync_dir(&store.blobs())?;
        cancelled(cancel)?;
        if fault == CommitFault::BeforePublication {
            return Err(ChunkError::Injected);
        }
        if !publish_observed(
            &store.manifests(),
            &format!("{next:020}.manifest"),
            &data,
            observer,
        )? {
            return Err(ChunkError::Conflict {
                expected: self.base.generation(),
                actual: store.latest()?.generation(),
            });
        }
        if fault == CommitFault::AfterPublication {
            return Err(ChunkError::Injected);
        }
        Ok(Snapshot {
            store: store.clone(),
            manifest: self.working,
            hash: digest(&data),
        })
    }
}

mod sealed {
    pub trait Sealed {}
}
/// Exact typed primitive codecs; floats retain all IEEE bits. The sealed
/// contract prevents external code from providing an inconsistent element size.
pub trait ChunkValue: sealed::Sealed + Sized {
    const ELEMENT: Element;
    fn encode(&self, output: &mut Vec<u8>);
    fn decode(bytes: &[u8]) -> Self;
}
macro_rules! primitive {
    ($t:ty,$e:ident) => {
        impl sealed::Sealed for $t {}
        impl ChunkValue for $t {
            const ELEMENT: Element = Element::$e;
            fn encode(&self, output: &mut Vec<u8>) {
                output.extend(self.to_le_bytes());
            }
            fn decode(bytes: &[u8]) -> Self {
                Self::from_le_bytes(bytes.try_into().expect("element width"))
            }
        }
    };
}
primitive!(u8, U8);
primitive!(i8, I8);
primitive!(u16, U16);
primitive!(i16, I16);
primitive!(u32, U32);
primitive!(i32, I32);
primitive!(u64, U64);
primitive!(i64, I64);
primitive!(f32, F32);
primitive!(f64, F64);
impl sealed::Sealed for bool {}
impl ChunkValue for bool {
    const ELEMENT: Element = Element::Bool8;
    fn encode(&self, output: &mut Vec<u8>) {
        output.push(u8::from(*self));
    }
    fn decode(bytes: &[u8]) -> Self {
        bytes[0] == 1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16Bits(pub u16);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BF16Bits(pub u16);
macro_rules! half_bits {
    ($t:ty,$e:ident) => {
        impl sealed::Sealed for $t {}
        impl ChunkValue for $t {
            const ELEMENT: Element = Element::$e;
            fn encode(&self, output: &mut Vec<u8>) {
                output.extend(self.0.to_le_bytes());
            }
            fn decode(bytes: &[u8]) -> Self {
                Self(u16::from_le_bytes(bytes.try_into().expect("half width")))
            }
        }
    };
}
half_bits!(F16Bits, F16Bits);
half_bits!(BF16Bits, BF16Bits);

fn decode_values<T: ChunkValue>(bytes: Vec<u8>) -> Vec<T> {
    bytes
        .chunks_exact(T::ELEMENT.bytes())
        .map(T::decode)
        .collect()
}
impl Schema {
    pub fn typed<T: ChunkValue>(shape: Vec<u64>, chunk_shape: Vec<u64>, fill: T) -> Self {
        let mut bytes = Vec::new();
        fill.encode(&mut bytes);
        Self {
            shape,
            chunk_shape,
            element: T::ELEMENT,
            fill: bytes,
        }
    }
}
impl Snapshot {
    pub fn read_values<T: ChunkValue>(
        &self,
        selection: &Selection,
        cancel: &AtomicBool,
    ) -> Result<(Vec<T>, IoStats)> {
        if self.schema().element != T::ELEMENT {
            return Err(ChunkError::Invalid("dtype mismatch"));
        }
        let (bytes, stats) = self.read(selection, cancel)?;
        Ok((decode_values(bytes), stats))
    }
}
impl Transaction {
    pub fn read_values<T: ChunkValue>(
        &self,
        selection: &Selection,
        cancel: &AtomicBool,
    ) -> Result<(Vec<T>, IoStats)> {
        if self.schema().element != T::ELEMENT {
            return Err(ChunkError::Invalid("dtype mismatch"));
        }
        let (bytes, stats) = self.read(selection, cancel)?;
        Ok((decode_values(bytes), stats))
    }
    pub fn write_values<T: ChunkValue>(
        &mut self,
        selection: &Selection,
        values: &[T],
        cancel: &AtomicBool,
    ) -> Result<IoStats> {
        cancelled(cancel)?;
        if self.schema().element != T::ELEMENT {
            return Err(ChunkError::Invalid("dtype mismatch"));
        }
        let (n, bytes) = selection.validate(self.schema(), self.base.store.limits, true)?;
        if n != values.len() {
            return Err(ChunkError::Invalid("write length"));
        }
        let mut payload = Vec::with_capacity(bytes);
        for (i, value) in values.iter().enumerate() {
            if i % 1024 == 0 {
                cancelled(cancel)?;
            }
            value.encode(&mut payload);
        }
        self.write(selection, &payload, cancel)
    }
}

/// Explicit integrity audit limits distinct from per-request I/O limits.
#[derive(Clone, Copy, Debug)]
pub struct AuditLimits {
    pub max_records: usize,
    pub max_unique_blobs: usize,
    pub max_bytes_read: u64,
    pub max_scalar_checks: u64,
}
impl Default for AuditLimits {
    fn default() -> Self {
        Self {
            max_records: 1_000_000,
            max_unique_blobs: 100_000,
            max_bytes_read: 1 << 30,
            max_scalar_checks: 1 << 28,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuditStats {
    pub generations: u64,
    pub chunk_records: usize,
    pub distinct_blobs: usize,
    pub bytes_read: u64,
    pub scalar_checks: u64,
}
impl ChunkStore {
    /// Check all published snapshots, not just the active index. Historical
    /// references are protected even after shrink. Every referenced chunk
    /// checksum, type and shape-dependent edge fill is verified. Memory stays
    /// bounded to one chunk plus unique-hash metadata; repeated blob references
    /// are reread because edge padding depends on their coordinate and shape.
    pub fn audit(&self, limits: AuditLimits, cancel: &AtomicBool) -> Result<AuditStats> {
        cancelled(cancel)?;
        let current = self.latest()?;
        let mut unique = BTreeSet::new();
        let mut stats = AuditStats::default();
        for g in 0..=current.generation() {
            cancelled(cancel)?;
            let snapshot = self.load(g)?;
            stats.generations += 1;
            let schema = snapshot.schema();
            let bytes = schema.validate(self.limits)? as u64;
            for (key, h) in &snapshot.manifest.index {
                cancelled(cancel)?;
                if stats.chunk_records >= limits.max_records
                    || stats
                        .bytes_read
                        .checked_add(bytes)
                        .is_none_or(|x| x > limits.max_bytes_read)
                    || stats
                        .scalar_checks
                        .checked_add(bytes / schema.element.bytes() as u64)
                        .is_none_or(|x| x > limits.max_scalar_checks)
                {
                    return Err(ChunkError::Limit("integrity audit budget"));
                }
                if !unique.contains(h) && unique.len() >= limits.max_unique_blobs {
                    return Err(ChunkError::Limit("integrity unique blob budget"));
                }
                unique.insert(*h);
                let mut io = IoStats::default();
                let data = self.read_chunk(schema, Some(h), &mut io)?;
                let mut nonfill = false;
                for (i, cell) in data.chunks_exact(schema.element.bytes()).enumerate() {
                    if i % 1024 == 0 {
                        cancelled(cancel)?;
                    }
                    let mut local = i;
                    let mut outside = false;
                    for ((&k, &c), &s) in
                        key.iter().zip(&schema.chunk_shape).zip(&schema.shape).rev()
                    {
                        let p = local % (c as usize);
                        local /= c as usize;
                        outside |= p as u64 >= s - k * c;
                    }
                    if cell != schema.fill {
                        if outside {
                            return Err(ChunkError::Corrupt("non-fill outside edge chunk"));
                        }
                        nonfill = true;
                    }
                }
                if !nonfill {
                    return Err(ChunkError::Corrupt("materialized fill-only chunk"));
                }
                stats.chunk_records += 1;
                stats.bytes_read += io.bytes_read;
                stats.scalar_checks += bytes / schema.element.bytes() as u64;
            }
        }
        stats.distinct_blobs = unique.len();
        Ok(stats)
    }
}

pub mod cache;
