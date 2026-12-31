//! Exact model-scoped CPU prefix reuse. Cache entries are created only by
//! executing the supplied token IDs, so caller-supplied logits or guessed
//! KV identities can never populate the store. Optional bounded disk spill
//! retains native snapshots; checksums detect corruption, not hostile edits.
use crate::{add, mul, Error, Model, Result, Session};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Debug, Clone, Copy)]
pub struct PrefixLimits {
    pub max_ram_entries: usize,
    /// Conservative sum of actual per-entry page backing, token and logit
    /// capacities. Shared physical pages may be charged more than once.
    /// Excludes caller-owned returned sessions/temporary compute.
    pub max_ram_bytes: usize,
    pub max_disk_entries: usize,
    pub max_disk_bytes: usize,
    pub max_prefix_tokens: usize,
}
impl Default for PrefixLimits {
    fn default() -> Self {
        Self {
            max_ram_entries: 64,
            max_ram_bytes: 64 * 1024 * 1024,
            max_disk_entries: 0,
            max_disk_bytes: 0,
            max_prefix_tokens: 4096,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixStats {
    pub ram_hits: u64,
    pub disk_hits: u64,
    pub misses: u64,
    pub reused_tokens: u64,
    pub decoded_tokens: u64,
    pub ram_evictions: u64,
    pub disk_evictions: u64,
    pub refused_entries: u64,
    pub ram_entries: usize,
    pub ram_bytes: usize,
    pub disk_entries: usize,
    pub disk_bytes: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixSource {
    Miss,
    Ram,
    Disk,
}
pub struct Prefill<'m, 'd> {
    pub session: Session<'m, 'd>,
    pub next_logits: Vec<f32>,
    pub reused_tokens: usize,
    pub source: PrefixSource,
}
struct Entry<'m, 'd> {
    tokens: Vec<usize>,
    session: Session<'m, 'd>,
    logits: Vec<f32>,
    bytes: usize,
}
struct DiskEntry {
    tokens: Vec<usize>,
    path: PathBuf,
    bytes: usize,
}
struct Disk {
    dir: PathBuf,
    entries: Vec<DiskEntry>,
    next: u64,
    bytes: usize,
}
static DIR_ID: AtomicU64 = AtomicU64::new(0);
impl Disk {
    fn create(parent: &Path) -> Result<Self> {
        let id = DIR_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| Error::Overflow)?;
        let dir = parent.join(format!("aixr-prefix-{}-{id}", std::process::id()));
        fs::create_dir(&dir)?;
        Ok(Self {
            dir,
            entries: Vec::new(),
            next: 0,
            bytes: 0,
        })
    }
    fn remove(&mut self, index: usize) -> Result<DiskEntry> {
        let entry = &self.entries[index];
        fs::remove_file(&entry.path)?;
        let entry = self.entries.remove(index);
        self.bytes -= entry.bytes;
        Ok(entry)
    }
}
impl Drop for Disk {
    fn drop(&mut self) {
        // No recursive deletion or removal of arbitrary user files.
        for e in &self.entries {
            let _ = fs::remove_file(&e.path);
        }
        let _ = fs::remove_dir(&self.dir);
    }
}
pub struct PrefixStore<'m, 'd> {
    model: &'m Model<'d>,
    limits: PrefixLimits,
    ram: Vec<Entry<'m, 'd>>,
    ram_bytes: usize,
    disk: Option<Disk>,
    stats: PrefixStats,
}
fn copy<T: Copy>(v: &[T]) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(v.len())
        .map_err(|_| Error::Allocation)?;
    out.extend_from_slice(v);
    Ok(out)
}
fn increment(x: &mut u64, n: usize) -> Result<()> {
    *x = x
        .checked_add(u64::try_from(n).map_err(|_| Error::Overflow)?)
        .ok_or(Error::Overflow)?;
    Ok(())
}
impl<'m, 'd> PrefixStore<'m, 'd> {
    pub fn new(model: &'m Model<'d>, limits: PrefixLimits) -> Result<Self> {
        if limits.max_ram_entries > 1024
            || limits.max_disk_entries > 1024
            || limits.max_prefix_tokens == 0
        {
            return Err(Error::Limit("prefix cache configuration"));
        }
        if limits.max_disk_entries > 0 || limits.max_disk_bytes > 0 {
            return Err(Error::Metadata("disk directory required"));
        }
        Ok(Self {
            model,
            limits,
            ram: Vec::new(),
            ram_bytes: 0,
            disk: None,
            stats: PrefixStats::default(),
        })
    }
    /// Opt-in scratch directory beneath a caller-owned parent. Entries are
    /// isolated in a new private store directory, and only files this object
    /// created are removed. Not intended for shared mutable directories.
    pub fn with_disk(model: &'m Model<'d>, limits: PrefixLimits, parent: &Path) -> Result<Self> {
        if limits.max_disk_entries == 0
            || limits.max_disk_bytes == 0
            || limits.max_disk_entries > 1024
        {
            return Err(Error::Limit("disk prefix configuration"));
        }
        let mut store = Self::new(
            model,
            PrefixLimits {
                max_disk_entries: 0,
                max_disk_bytes: 0,
                ..limits
            },
        )?;
        store.limits = limits;
        store.disk = Some(Disk::create(parent)?);
        Ok(store)
    }
    pub fn stats(&self) -> PrefixStats {
        let mut s = self.stats;
        s.ram_entries = self.ram.len();
        s.ram_bytes = self.ram_bytes;
        if let Some(d) = &self.disk {
            s.disk_entries = d.entries.len();
            s.disk_bytes = d.bytes;
        }
        s
    }
    pub fn prefill(&mut self, prompt: &[usize]) -> Result<Prefill<'m, 'd>> {
        if prompt.is_empty()
            || prompt.len() > self.limits.max_prefix_tokens
            || prompt.len() > self.model.config().max_sequence
        {
            return Err(Error::Limit("prefix tokens"));
        }
        for &id in prompt {
            if id >= self.model.config().vocab {
                return Err(Error::InvalidToken(id));
            }
        }
        let ram = self
            .ram
            .iter()
            .enumerate()
            .filter(|(_, e)| prompt.starts_with(&e.tokens))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, e)| (i, e.tokens.len()));
        let disk = self.disk.as_ref().and_then(|d| {
            d.entries
                .iter()
                .enumerate()
                .filter(|(_, e)| prompt.starts_with(&e.tokens))
                .max_by_key(|(_, e)| e.tokens.len())
                .map(|(i, e)| (i, e.tokens.len()))
        });
        let source = match (ram, disk) {
            (Some((_, a)), Some((_, b))) if b > a => PrefixSource::Disk,
            (Some(_), _) => PrefixSource::Ram,
            (_, Some(_)) => PrefixSource::Disk,
            _ => PrefixSource::Miss,
        };
        let (mut session, mut logits, reused) = match source {
            PrefixSource::Ram => {
                let (i, n) = ram.expect("matched RAM entry");
                let e = self.ram.remove(i);
                let fork = e.session.fork();
                let output = copy(&e.logits);
                self.ram.push(e);
                (fork?, output?, n)
            }
            PrefixSource::Disk => {
                let (i, n) = disk.expect("matched disk entry");
                let d = self.disk.as_mut().expect("disk configured");
                let e = d.entries.remove(i);
                let restored = read_entry(self.model, &e, self.limits.max_disk_bytes);
                d.entries.push(e);
                let (s, l) = restored?;
                (s, l, n)
            }
            PrefixSource::Miss => (self.model.session()?, Vec::new(), 0),
        };
        if reused < prompt.len() {
            logits = session
                .append(&prompt[reused..])?
                .pop()
                .ok_or(Error::Snapshot("prefill output"))?;
        }
        if logits.len() != self.model.config().vocab || session.position() != prompt.len() {
            return Err(Error::Snapshot("prefix state geometry"));
        }
        crate::finite(&logits)?;
        // Cache insertion is derived only from this actual verified execution.
        self.insert(prompt, &session, &logits)?;
        match source {
            PrefixSource::Miss => increment(&mut self.stats.misses, 1)?,
            PrefixSource::Ram => increment(&mut self.stats.ram_hits, 1)?,
            PrefixSource::Disk => increment(&mut self.stats.disk_hits, 1)?,
        }
        increment(&mut self.stats.reused_tokens, reused)?;
        increment(&mut self.stats.decoded_tokens, prompt.len() - reused)?;
        Ok(Prefill {
            session,
            next_logits: logits,
            reused_tokens: reused,
            source,
        })
    }
    fn insert(
        &mut self,
        tokens: &[usize],
        session: &Session<'m, 'd>,
        logits: &[f32],
    ) -> Result<()> {
        // Already cached exact entry stays MRU. No allocation/duplicate file.
        if self.ram.iter().any(|e| e.tokens == tokens) {
            return Ok(());
        }
        let mut e = Entry {
            tokens: copy(tokens)?,
            session: session.fork()?,
            logits: copy(logits)?,
            bytes: 0,
        };
        e.bytes = add(
            add(
                e.session.page_report()?.backing_bytes,
                mul(e.tokens.capacity(), size_of::<usize>())?,
            )?,
            mul(e.logits.capacity(), 4)?,
        )?;
        if e.bytes > self.limits.max_ram_bytes || self.limits.max_ram_entries == 0 {
            if !self.spill(&e)? {
                increment(&mut self.stats.refused_entries, 1)?;
            }
            return Ok(());
        }
        // Remove a disk copy after a successful exact RAM promotion.
        if let Some(d) = &mut self.disk {
            if let Some(i) = d.entries.iter().position(|x| x.tokens == tokens) {
                d.remove(i)?;
            }
        }
        while self.ram.len() >= self.limits.max_ram_entries
            || add(self.ram_bytes, e.bytes)? > self.limits.max_ram_bytes
        {
            let evicted = self.ram.remove(0);
            self.ram_bytes -= evicted.bytes;
            increment(&mut self.stats.ram_evictions, 1)?;
            let _ = self.spill(&evicted)?;
        }
        self.ram.try_reserve(1).map_err(|_| Error::Allocation)?;
        self.ram_bytes = add(self.ram_bytes, e.bytes)?;
        self.ram.push(e);
        Ok(())
    }
    /// Spill every cached RAM prefix to bounded disk (or discard if disabled).
    pub fn release_ram(&mut self) -> Result<()> {
        while !self.ram.is_empty() {
            let e = self.ram.remove(0);
            self.ram_bytes -= e.bytes;
            increment(&mut self.stats.ram_evictions, 1)?;
            let _ = self.spill(&e)?;
        }
        Ok(())
    }
    fn spill(&mut self, e: &Entry<'m, 'd>) -> Result<bool> {
        let Some(d) = self.disk.as_mut() else {
            return Ok(false);
        };
        if d.entries.iter().any(|existing| existing.tokens == e.tokens) {
            return Ok(true);
        }
        let snapshot_bytes = add(add(e.session.cache_bytes()?, 64)?, 32)?;
        let expected = add(
            add(
                add(
                    add(HEADER, mul(e.tokens.len(), 8)?)?,
                    mul(e.logits.len(), 4)?,
                )?,
                snapshot_bytes,
            )?,
            HASH,
        )?;
        if expected > self.limits.max_disk_bytes {
            return Ok(false);
        }
        let payload = encode_entry(e, self.limits.max_disk_bytes)?;
        debug_assert_eq!(payload.len(), expected);
        while d.entries.len() >= self.limits.max_disk_entries
            || add(d.bytes, payload.len())? > self.limits.max_disk_bytes
        {
            d.remove(0)?;
            increment(&mut self.stats.disk_evictions, 1)?;
        }
        let id = d.next;
        d.next = d.next.checked_add(1).ok_or(Error::Overflow)?;
        let path = d.dir.join(format!("prefix-{id}.bin"));
        let tmp = d.dir.join(format!("prefix-{id}.tmp"));
        let tokens = copy(&e.tokens)?;
        d.entries.try_reserve(1).map_err(|_| Error::Allocation)?;
        let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        let result = (|| -> std::io::Result<()> {
            file.write_all(&payload)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp, &path)
        })();
        if let Err(err) = result {
            let _ = fs::remove_file(&tmp);
            return Err(err.into());
        }
        d.bytes = add(d.bytes, payload.len())?;
        d.entries.push(DiskEntry {
            tokens,
            path,
            bytes: payload.len(),
        });
        Ok(true)
    }
}

const MAGIC: &[u8; 8] = b"AXPREF01";
const HEADER: usize = 8 + 32 + 8 * 3;
const HASH: usize = 32;
fn append_size(bytes: &mut Vec<u8>, n: usize) -> Result<()> {
    bytes.extend(u64::try_from(n).map_err(|_| Error::Overflow)?.to_le_bytes());
    Ok(())
}
fn encode_entry(e: &Entry<'_, '_>, cap: usize) -> Result<Vec<u8>> {
    let snapshot = e.session.snapshot(cap)?;
    let n = add(
        add(
            add(
                add(HEADER, mul(e.tokens.len(), 8)?)?,
                mul(e.logits.len(), 4)?,
            )?,
            snapshot.len(),
        )?,
        HASH,
    )?;
    if n > cap {
        return Err(Error::Limit("prefix spill bytes"));
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    bytes.extend(MAGIC);
    bytes.extend(e.session.model.identity());
    append_size(&mut bytes, e.tokens.len())?;
    append_size(&mut bytes, e.logits.len())?;
    append_size(&mut bytes, snapshot.len())?;
    for &t in &e.tokens {
        append_size(&mut bytes, t)?;
    }
    for &v in &e.logits {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend(snapshot);
    let digest = Sha256::digest(&bytes);
    bytes.extend(digest);
    Ok(bytes)
}
fn size_at(bytes: &[u8], pos: usize) -> Result<usize> {
    let end = add(pos, 8)?;
    let word = bytes
        .get(pos..end)
        .ok_or(Error::Snapshot("prefix header"))?
        .try_into()
        .expect("checked size");
    usize::try_from(u64::from_le_bytes(word)).map_err(|_| Error::Overflow)
}
fn read_entry<'m, 'd>(
    model: &'m Model<'d>,
    entry: &DiskEntry,
    cap: usize,
) -> Result<(Session<'m, 'd>, Vec<f32>)> {
    if entry.bytes > cap {
        return Err(Error::Limit("prefix disk read"));
    }
    let max = u64::try_from(entry.bytes)
        .map_err(|_| Error::Overflow)?
        .checked_add(1)
        .ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(entry.bytes)
        .map_err(|_| Error::Allocation)?;
    File::open(&entry.path)?.take(max).read_to_end(&mut bytes)?;
    if bytes.len() != entry.bytes
        || bytes.len() < HEADER + HASH
        || &bytes[..8] != MAGIC
        || bytes[8..40] != model.identity()
    {
        return Err(Error::Snapshot("prefix file identity/size"));
    }
    let token_count = size_at(&bytes, 40)?;
    let logit_count = size_at(&bytes, 48)?;
    let snapshot_len = size_at(&bytes, 56)?;
    if token_count != entry.tokens.len() || logit_count != model.config().vocab {
        return Err(Error::Snapshot("prefix file geometry"));
    }
    let key_end = add(HEADER, mul(token_count, 8)?)?;
    let logit_end = add(key_end, mul(logit_count, 4)?)?;
    let snapshot_end = add(logit_end, snapshot_len)?;
    if add(snapshot_end, HASH)? != bytes.len() {
        return Err(Error::Snapshot("prefix file bounds"));
    }
    if Sha256::digest(&bytes[..snapshot_end])[..] != bytes[snapshot_end..] {
        return Err(Error::Snapshot("prefix file checksum"));
    }
    for (i, &id) in entry.tokens.iter().enumerate() {
        if size_at(&bytes, HEADER + i * 8)? != id {
            return Err(Error::Snapshot("prefix token key"));
        }
    }
    let mut logits = Vec::new();
    logits
        .try_reserve_exact(logit_count)
        .map_err(|_| Error::Allocation)?;
    for word in bytes[key_end..logit_end].as_chunks::<4>().0 {
        logits.push(f32::from_le_bytes(*word));
    }
    crate::finite(&logits)?;
    let session = model.restore_snapshot(&bytes[logit_end..snapshot_end], cap)?;
    if session.position() != token_count {
        return Err(Error::Snapshot("prefix native position"));
    }
    Ok((session, logits))
}
