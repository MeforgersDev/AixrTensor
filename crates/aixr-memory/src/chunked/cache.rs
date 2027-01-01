//! Generation-aware, bounded asynchronous local chunk cache.
//!
//! Immutable snapshot manifests choose each content digest. A clean hit is
//! therefore valid across generations only when the *referenced content* is
//! unchanged. No cache operation follows "latest" implicitly. External
//! corruption after a verified read is outside the cache consistency
//! contract; use direct Snapshot::read or invalidate to reverify disk.
//! Dirty transactions remain private until successful manifest publication.
use super::*;
use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::Duration,
};

#[derive(Clone, Copy, Debug)]
pub struct CacheConfig {
    pub workers: usize,
    pub max_entries: usize,
    pub max_inflight_reads: usize,
    pub max_resident_bytes: usize,
    pub max_write_jobs: usize,
    /// Bounded total queued/running staged write payload (not RSS).
    pub max_write_bytes: usize,
    pub max_patches_per_write: usize,
}
impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            workers: 4,
            max_entries: 128,
            max_inflight_reads: 16,
            max_resident_bytes: 64 << 20,
            max_write_jobs: 4,
            max_write_bytes: 64 << 20,
            max_patches_per_write: 32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub resident_bytes: usize,
    pub inflight_read_bytes: usize,
    pub entries: usize,
    pub inflight_reads: usize,
    pub inflight_writes: usize,
    pub staged_write_bytes: usize,
    pub peak_read_charge: usize,
    pub peak_write_charge: usize,
    pub hits: u64,
    pub coalesced: u64,
    pub admitted_reads: u64,
    pub evictions: u64,
    pub rejected_reads: u64,
    pub failed_reads: u64,
    /// Successful verified backend chunk reads, never multiplied by waiters.
    pub physical_reads: u64,
    pub physical_read_bytes: u64,
    pub admitted_writes: u64,
    pub committed_writes: u64,
    pub failed_writes: u64,
    pub rejected_writes: u64,
    /// Actual completed calls to the underlying transaction write operations.
    pub write_io: IoStats,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CachedReadStats {
    pub admitted: usize,
    pub hits: usize,
    pub coalesced: usize,
    pub fill_chunks: usize,
    pub logical_output_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadDisposition {
    Admitted,
    Hit,
    Coalesced,
    Fill,
}
impl CachedReadStats {
    fn record(&mut self, disposition: ReadDisposition) {
        match disposition {
            ReadDisposition::Admitted => self.admitted += 1,
            ReadDisposition::Hit => self.hits += 1,
            ReadDisposition::Coalesced => self.coalesced += 1,
            ReadDisposition::Fill => self.fill_chunks += 1,
        }
    }
}

/// Key includes canonical store path, content digest, exact byte count and
/// element type. A generation number alone is insufficient across stores
/// or for fill/chunk reuse after resize.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    root: PathBuf,
    digest: Hash,
    bytes: usize,
    element: u8,
}
#[derive(Clone, Debug)]
enum SharedError {
    Io(std::io::ErrorKind, String),
    Invalid(&'static str),
    Limit(&'static str),
    Corrupt(&'static str),
    Other(String),
}
impl SharedError {
    fn from_error(e: ChunkError) -> Self {
        match e {
            ChunkError::Io(e) => Self::Io(e.kind(), e.to_string()),
            ChunkError::Invalid(s) => Self::Invalid(s),
            ChunkError::Limit(s) => Self::Limit(s),
            ChunkError::Corrupt(s) => Self::Corrupt(s),
            e => Self::Other(e.to_string()),
        }
    }
    fn into_error(self) -> ChunkError {
        match self {
            Self::Io(kind, msg) => ChunkError::Io(std::io::Error::new(kind, msg)),
            Self::Invalid(s) => ChunkError::Invalid(s),
            Self::Limit(s) => ChunkError::Limit(s),
            Self::Corrupt(s) => ChunkError::Corrupt(s),
            Self::Other(s) => ChunkError::Io(std::io::Error::other(s)),
        }
    }
}
type SharedResult = std::result::Result<Arc<[u8]>, SharedError>;
#[derive(Default)]
struct Flight {
    result: Mutex<Option<SharedResult>>,
    ready: Condvar,
}
impl Flight {
    fn finish(&self, result: SharedResult) {
        *self.result.lock().unwrap_or_else(|p| p.into_inner()) = Some(result);
        self.ready.notify_all();
    }
    fn wait(&self, cancel: &AtomicBool) -> Result<Arc<[u8]>> {
        let mut result = self
            .result
            .lock()
            .map_err(|_| ChunkError::Invalid("cache flight poisoned"))?;
        loop {
            cancelled(cancel)?;
            if let Some(result) = result.as_ref() {
                return result.clone().map_err(SharedError::into_error);
            }
            let (next, _) = self
                .ready
                .wait_timeout(result, Duration::from_millis(10))
                .map_err(|_| ChunkError::Invalid("cache flight poisoned"))?;
            result = next;
        }
    }
}
enum Entry {
    Loading(Arc<Flight>),
    Ready { value: Arc<[u8]>, tick: u64 },
}
struct ReadJob {
    key: Key,
    store: ChunkStore,
    schema: Schema,
    flight: Arc<Flight>,
}
struct WriteJob {
    staged: StagedTransaction,
    charge: usize,
    flight: Arc<WriteFlight>,
}
enum Job {
    Read(ReadJob),
    Write(WriteJob),
}
#[derive(Default)]
struct CacheState {
    closed: bool,
    tick: u64,
    entries: BTreeMap<Key, Entry>,
    queue: VecDeque<Job>,
    stats: CacheStats,
}
struct Inner {
    cfg: CacheConfig,
    state: Mutex<CacheState>,
    queued: Condvar,
}
struct Owner {
    inner: Arc<Inner>,
    workers: Vec<JoinHandle<()>>,
}
impl Drop for Owner {
    fn drop(&mut self) {
        // Drain admitted work; no detached thread or in-flight reservation is
        // abandoned. Individual write tickets also have an explicit cancel.
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
            state.closed = true;
        }
        self.inner.queued.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
#[derive(Clone)]
pub struct AsyncChunkCache(Arc<Owner>);

fn lock_state(inner: &Inner) -> Result<std::sync::MutexGuard<'_, CacheState>> {
    inner
        .state
        .lock()
        .map_err(|_| ChunkError::Invalid("cache poisoned"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or(ChunkError::Limit("cache charge overflow"))
}
fn tick(state: &mut CacheState) -> Result<u64> {
    state.tick = state
        .tick
        .checked_add(1)
        .ok_or(ChunkError::Limit("cache clock"))?;
    Ok(state.tick)
}

/// Private read data may be retained by the caller. Its immutable entry
/// remains pinned against LRU eviction until all outstanding leases/tickets
/// are dropped; this prevents uncharged evicted buffers.
pub struct ChunkLease {
    data: Arc<[u8]>,
}
impl ChunkLease {
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
}
enum TicketValue {
    Ready(Arc<[u8]>),
    Flight(Arc<Flight>),
}
pub struct ReadTicket {
    value: TicketValue,
    disposition: ReadDisposition,
}
impl ReadTicket {
    pub fn disposition(&self) -> ReadDisposition {
        self.disposition
    }
    /// Cancels only this wait, never another reader sharing the native read.
    pub fn wait(&self, cancel: &AtomicBool) -> Result<ChunkLease> {
        cancelled(cancel)?;
        let data = match &self.value {
            TicketValue::Ready(value) => value.clone(),
            TicketValue::Flight(flight) => flight.wait(cancel)?,
        };
        cancelled(cancel)?;
        Ok(ChunkLease { data })
    }
}

impl AsyncChunkCache {
    pub fn new(cfg: CacheConfig) -> Result<Self> {
        if cfg.workers == 0
            || cfg.workers > 64
            || cfg.max_entries == 0
            || cfg.max_inflight_reads == 0
            || cfg.max_inflight_reads > cfg.max_entries
            || cfg.max_resident_bytes == 0
            || cfg.max_write_jobs == 0
            || cfg.max_write_bytes == 0
            || cfg.max_patches_per_write == 0
            || cfg.max_patches_per_write > 256
        {
            return Err(ChunkError::Invalid("cache configuration"));
        }
        let inner = Arc::new(Inner {
            cfg,
            state: Mutex::new(CacheState::default()),
            queued: Condvar::new(),
        });
        let mut owner = Owner {
            inner,
            workers: vec![],
        };
        for index in 0..cfg.workers {
            let inner = owner.inner.clone();
            owner.workers.push(
                thread::Builder::new()
                    .name(format!("aixr-chunk-{index}"))
                    .spawn(move || worker(inner))?,
            );
        }
        Ok(Self(Arc::new(owner)))
    }
    pub fn stats(&self) -> Result<CacheStats> {
        Ok(lock_state(&self.0.inner)?.stats)
    }
    fn request(&self, snapshot: &Snapshot, coordinate: &[u64]) -> Result<ReadTicket> {
        let schema = &snapshot.manifest.schema;
        if !schema.key_valid(coordinate) {
            return Err(ChunkError::Invalid("chunk coordinate"));
        }
        let bytes = schema.validate(snapshot.store.limits)?;
        if bytes > self.0.inner.cfg.max_resident_bytes {
            return Err(ChunkError::Limit("chunk exceeds cache payload cap"));
        }
        let Some(digest) = snapshot.manifest.index.get(coordinate) else {
            // Fill chunks never perform file I/O and need not occupy a slot.
            // Return one independently owned bounded fill buffer.
            return Ok(ReadTicket {
                value: TicketValue::Ready(schema.filled_chunk(snapshot.store.limits)?.into()),
                disposition: ReadDisposition::Fill,
            });
        };
        let key = Key {
            root: snapshot.store.root.clone(),
            digest: *digest,
            bytes,
            element: schema.element as u8,
        };
        let inner = &self.0.inner;
        let mut state = lock_state(inner)?;
        if state.closed {
            return Err(ChunkError::Invalid("cache closed"));
        }
        let now = tick(&mut state)?;
        if let Some(entry) = state.entries.get_mut(&key) {
            let ticket = match entry {
                Entry::Loading(flight) => ReadTicket {
                    value: TicketValue::Flight(flight.clone()),
                    disposition: ReadDisposition::Coalesced,
                },
                Entry::Ready { value, tick } => {
                    *tick = now;
                    ReadTicket {
                        value: TicketValue::Ready(value.clone()),
                        disposition: ReadDisposition::Hit,
                    }
                }
            };
            match ticket.disposition {
                ReadDisposition::Coalesced => {
                    state.stats.coalesced = state.stats.coalesced.saturating_add(1)
                }
                ReadDisposition::Hit => state.stats.hits = state.stats.hits.saturating_add(1),
                _ => unreachable!(),
            }
            return Ok(ticket);
        }
        if state.stats.inflight_reads >= inner.cfg.max_inflight_reads
            || bytes > inner.cfg.max_resident_bytes
        {
            state.stats.rejected_reads = state.stats.rejected_reads.saturating_add(1);
            return Err(ChunkError::Limit("cache read admission"));
        }
        let mut count = state.entries.len();
        let mut charge = add(state.stats.resident_bytes, state.stats.inflight_read_bytes)?;
        let mut eligible = state
            .entries
            .iter()
            .filter_map(|(key, entry)| match entry {
                Entry::Ready { value, tick } if Arc::strong_count(value) == 1 => {
                    Some((key.clone(), *tick))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        eligible.sort_by_key(|(_, tick)| *tick);
        let mut victims = vec![];
        for (victim, _) in eligible {
            if count < inner.cfg.max_entries && charge <= inner.cfg.max_resident_bytes - bytes {
                break;
            }
            charge -= victim.bytes;
            count -= 1;
            victims.push(victim);
        }
        if count >= inner.cfg.max_entries || charge > inner.cfg.max_resident_bytes - bytes {
            state.stats.rejected_reads = state.stats.rejected_reads.saturating_add(1);
            return Err(ChunkError::Limit("cache entries/bytes pinned"));
        }
        for victim in victims {
            state.entries.remove(&victim);
            state.stats.resident_bytes -= victim.bytes;
            state.stats.evictions = state.stats.evictions.saturating_add(1);
        }
        let flight = Arc::new(Flight::default());
        state
            .entries
            .insert(key.clone(), Entry::Loading(flight.clone()));
        state.queue.push_back(Job::Read(ReadJob {
            key,
            store: snapshot.store.clone(),
            schema: schema.clone(),
            flight: flight.clone(),
        }));
        state.stats.entries = state.entries.len();
        state.stats.inflight_reads += 1;
        state.stats.inflight_read_bytes += bytes;
        state.stats.admitted_reads = state.stats.admitted_reads.saturating_add(1);
        state.stats.peak_read_charge = state.stats.peak_read_charge.max(charge + bytes);
        inner.queued.notify_one();
        Ok(ReadTicket {
            value: TicketValue::Flight(flight),
            disposition: ReadDisposition::Admitted,
        })
    }
    /// Explicit nonblocking load of one chunk. Coordinates index chunks, not
    /// scalar elements. No hidden "latest" lookup.
    pub fn request_chunk(&self, snapshot: &Snapshot, coordinate: &[u64]) -> Result<ReadTicket> {
        self.request(snapshot, coordinate)
    }
    /// Opportunistic prefetch. On capacity pressure stop rather than evicting
    /// pinned data. Tickets are dropped; admitted shared loads still finish.
    pub fn prefetch(
        &self,
        snapshot: &Snapshot,
        selection: &Selection,
        cancel: &AtomicBool,
    ) -> Result<PrefetchReport> {
        let (_, _, map) = gather(
            &snapshot.manifest.schema,
            selection,
            snapshot.store.limits,
            false,
            cancel,
        )?;
        let mut report = PrefetchReport::default();
        for key in map.keys() {
            cancelled(cancel)?;
            if !snapshot.manifest.index.contains_key(key) {
                report.fill_skipped += 1;
                continue;
            }
            match self.request(snapshot, key) {
                Ok(ticket) => {
                    report.requested += 1;
                    match ticket.disposition() {
                        ReadDisposition::Admitted => report.admitted += 1,
                        ReadDisposition::Hit => report.hits += 1,
                        ReadDisposition::Coalesced => report.coalesced += 1,
                        ReadDisposition::Fill => unreachable!(),
                    }
                }
                Err(ChunkError::Limit(_)) => {
                    report.pressure_skipped = map.len() - report.requested - report.fill_skipped;
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(report)
    }
    /// Remove only unpinned ready entries belonging to the selected store.
    /// In-flight reads and leases retain their verified bytes.
    pub fn invalidate_store(&self, snapshot: &Snapshot) -> Result<usize> {
        let mut state = lock_state(&self.0.inner)?;
        let victims = state
            .entries
            .iter()
            .filter_map(|(k, e)| {
                if k.root != snapshot.store.root {
                    return None;
                }
                match e {
                    Entry::Ready { value, .. } if Arc::strong_count(value) == 1 => Some(k.clone()),
                    _ => None,
                }
            })
            .collect::<Vec<_>>();
        for key in &victims {
            state.entries.remove(key);
            state.stats.resident_bytes -= key.bytes;
            state.stats.evictions = state.stats.evictions.saturating_add(1);
        }
        state.stats.entries = state.entries.len();
        Ok(victims.len())
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchReport {
    pub requested: usize,
    pub admitted: usize,
    pub hits: usize,
    pub coalesced: usize,
    pub fill_skipped: usize,
    pub pressure_skipped: usize,
}

impl Snapshot {
    pub fn read_cached(
        &self,
        cache: &AsyncChunkCache,
        selection: &Selection,
        cancel: &AtomicBool,
    ) -> Result<(Vec<u8>, CachedReadStats)> {
        let (_, bytes, map) = gather(
            &self.manifest.schema,
            selection,
            self.store.limits,
            false,
            cancel,
        )?;
        let width = self.manifest.schema.element.bytes();
        let mut stats = CachedReadStats {
            logical_output_bytes: bytes,
            ..CachedReadStats::default()
        };
        let mut out = vec![0; bytes];
        for (key, positions) in map {
            cancelled(cancel)?;
            let ticket = cache.request(self, &key)?;
            stats.record(ticket.disposition());
            let value = ticket.wait(cancel)?;
            for (dst, src) in positions {
                out[dst..dst + width].copy_from_slice(&value.bytes()[src..src + width]);
            }
        }
        cancelled(cancel)?;
        Ok((out, stats))
    }
}

fn worker(inner: Arc<Inner>) {
    loop {
        let job = {
            let mut state = inner.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break job;
                }
                if state.closed {
                    return;
                }
                state = inner.queued.wait(state).unwrap_or_else(|p| p.into_inner());
            }
        };
        match job {
            Job::Read(job) => {
                let mut io = IoStats::default();
                let result: SharedResult = job
                    .store
                    .read_chunk(&job.schema, Some(&job.key.digest), &mut io)
                    .map(|v| v.into())
                    .map_err(SharedError::from_error);
                let mut state = inner.state.lock().unwrap_or_else(|p| p.into_inner());
                state.stats.inflight_reads -= 1;
                state.stats.inflight_read_bytes -= job.key.bytes;
                match &result {
                    Ok(value) => {
                        let tick = state.tick;
                        state.entries.insert(
                            job.key.clone(),
                            Entry::Ready {
                                value: value.clone(),
                                tick,
                            },
                        );
                        state.stats.resident_bytes += job.key.bytes;
                        state.stats.physical_reads =
                            state.stats.physical_reads.saturating_add(io.chunks_loaded);
                        state.stats.physical_read_bytes = state
                            .stats
                            .physical_read_bytes
                            .saturating_add(io.bytes_read);
                    }
                    Err(_) => {
                        state.entries.remove(&job.key);
                        state.stats.failed_reads = state.stats.failed_reads.saturating_add(1);
                    }
                }
                state.stats.entries = state.entries.len();
                // Keep the state lock while setting completion: no intervening
                // eviction can discard a ready entry before a waiter pins it.
                job.flight.finish(result);
                // Release the worker's result owner before unlocking cache state.
                // Otherwise a woken waiter can drop its last ticket and lease
                // then still see a spurious pinned-entry rejection from our
                // transient Arc, even though all caller ownership has ended.
                drop(job.flight);
            }
            Job::Write(job) => run_write(&inner, job),
        }
    }
}

struct Patch {
    selection: Selection,
    // Exact retained payload; a caller's oversized Vec capacity cannot
    // silently multiply the queued write budget.
    payload: Box<[u8]>,
}
/// Bounded dirty write buffer associated with one immutable base generation.
/// It offers read-your-writes without altering the shared clean cache or any
/// durable chunk. Submission moves ownership into the native worker queue.
pub struct StagedTransaction {
    base: Snapshot,
    patches: Vec<Patch>,
    bytes: usize,
    max_bytes: usize,
    max_patches: usize,
}
impl StagedTransaction {
    pub fn generation(&self) -> u64 {
        self.base.generation()
    }
    pub fn staged_bytes(&self) -> usize {
        self.bytes
    }
    pub fn stage(
        &mut self,
        selection: Selection,
        payload: Vec<u8>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        cancelled(cancel)?;
        if self.patches.len() >= self.max_patches
            || add(self.bytes, payload.len())? > self.max_bytes
        {
            return Err(ChunkError::Limit("dirty write buffer"));
        }
        let (_, expected, _) = gather(
            &self.base.manifest.schema,
            &selection,
            self.base.store.limits,
            true,
            cancel,
        )?;
        if payload.len() != expected {
            return Err(ChunkError::Invalid("staged write size"));
        }
        self.base.manifest.schema.element.validate(&payload)?;
        cancelled(cancel)?;
        self.bytes += payload.len();
        self.patches.push(Patch {
            selection,
            payload: payload.into_boxed_slice(),
        });
        Ok(())
    }
    /// Overlay only requested cells, in stage order. The shared clean cache
    /// sees base-generation reads only, never uncommitted dirty bytes.
    pub fn read(
        &self,
        cache: &AsyncChunkCache,
        selection: &Selection,
        cancel: &AtomicBool,
    ) -> Result<(Vec<u8>, CachedReadStats)> {
        let schema = &self.base.manifest.schema;
        let (_, _, requested) = gather(schema, selection, self.base.store.limits, false, cancel)?;
        let (mut output, stats) = self.base.read_cached(cache, selection, cancel)?;
        let width = schema.element.bytes();
        for patch in &self.patches {
            cancelled(cancel)?;
            let (_, _, dirty) = gather(
                schema,
                &patch.selection,
                self.base.store.limits,
                true,
                cancel,
            )?;
            for (key, locations) in dirty {
                cancelled(cancel)?;
                let Some(destinations) = requested.get(&key) else {
                    continue;
                };
                // Staging disallows aliased writes. Multiple requested
                // positions may still read the same updated scalar.
                let mapped = locations
                    .into_iter()
                    .map(|(source, offset)| (offset, source))
                    .collect::<BTreeMap<_, _>>();
                for (destination, offset) in destinations {
                    if let Some(source) = mapped.get(offset) {
                        output[*destination..*destination + width]
                            .copy_from_slice(&patch.payload[*source..*source + width]);
                    }
                }
            }
        }
        cancelled(cancel)?;
        Ok((output, stats))
    }
}

#[derive(Default)]
struct WriteFlight {
    cancel: AtomicBool,
    result: Mutex<Option<Result<Writeback>>>,
    ready: Condvar,
}
pub struct WriteTicket {
    flight: Arc<WriteFlight>,
}
pub struct Writeback {
    pub snapshot: Snapshot,
    pub io: IoStats,
    pub patches: usize,
    pub logical_payload_bytes: usize,
}
impl WriteTicket {
    /// Requests cancellation before manifest publication. Publication already
    /// linearized by the underlying transaction is never silently undone.
    pub fn cancel(&self) {
        self.flight.cancel.store(true, Ordering::Release);
    }
    pub fn wait(self) -> Result<Writeback> {
        let mut slot = self
            .flight
            .result
            .lock()
            .map_err(|_| ChunkError::Invalid("write ticket poisoned"))?;
        while slot.is_none() {
            slot = self
                .flight
                .ready
                .wait(slot)
                .map_err(|_| ChunkError::Invalid("write ticket poisoned"))?;
        }
        slot.take().expect("write result present")
    }
}

impl AsyncChunkCache {
    pub fn begin_write(&self, base: &Snapshot) -> StagedTransaction {
        let cfg = self.0.inner.cfg;
        StagedTransaction {
            base: base.clone(),
            patches: vec![],
            bytes: 0,
            max_bytes: cfg.max_write_bytes,
            max_patches: cfg.max_patches_per_write,
        }
    }
    /// Nonblocking bounded writeback admission. Each transaction preserves
    /// patch order and optimistic generation CAS. Concurrent writers from
    /// the same base can never publish conflicting generations successfully.
    pub fn commit_async(&self, staged: StagedTransaction) -> Result<WriteTicket> {
        let inner = &self.0.inner;
        let mut state = lock_state(inner)?;
        if state.closed {
            return Err(ChunkError::Invalid("cache closed"));
        }
        if staged.patches.is_empty() || staged.patches.len() > inner.cfg.max_patches_per_write {
            return Err(ChunkError::Invalid("empty or oversized staged write"));
        }
        let charge = staged.bytes;
        let next = add(state.stats.staged_write_bytes, charge)?;
        if state.stats.inflight_writes >= inner.cfg.max_write_jobs
            || next > inner.cfg.max_write_bytes
        {
            state.stats.rejected_writes = state.stats.rejected_writes.saturating_add(1);
            return Err(ChunkError::Limit("async write admission"));
        }
        let flight = Arc::new(WriteFlight::default());
        state.stats.inflight_writes += 1;
        state.stats.staged_write_bytes = next;
        state.stats.peak_write_charge = state.stats.peak_write_charge.max(next);
        state.stats.admitted_writes = state.stats.admitted_writes.saturating_add(1);
        state.queue.push_back(Job::Write(WriteJob {
            staged,
            charge,
            flight: flight.clone(),
        }));
        inner.queued.notify_one();
        Ok(WriteTicket { flight })
    }
}

fn accumulate(to: &mut IoStats, from: IoStats) {
    to.chunks_loaded = to.chunks_loaded.saturating_add(from.chunks_loaded);
    to.chunks_written = to.chunks_written.saturating_add(from.chunks_written);
    to.bytes_read = to.bytes_read.saturating_add(from.bytes_read);
    to.bytes_written = to.bytes_written.saturating_add(from.bytes_written);
}
fn run_write(inner: &Inner, job: WriteJob) {
    let WriteJob {
        staged,
        charge,
        flight,
    } = job;
    let mut io = IoStats::default();
    let result = (|| {
        cancelled(&flight.cancel)?;
        // Reject stale base before physical patch writes when already stale.
        // A concurrent commit after this check is independently rejected at
        // actual manifest publication by Transaction::commit.
        let latest = staged.base.store.latest()?;
        if latest.generation() != staged.base.generation() || latest.hash != staged.base.hash {
            return Err(ChunkError::Conflict {
                expected: staged.base.generation(),
                actual: latest.generation(),
            });
        }
        let mut tx = staged.base.begin();
        let patches = staged.patches.len();
        for patch in staged.patches {
            cancelled(&flight.cancel)?;
            accumulate(
                &mut io,
                tx.write(&patch.selection, &patch.payload, &flight.cancel)?,
            );
        }
        let snapshot = tx.commit(&flight.cancel)?;
        Ok(Writeback {
            snapshot,
            io,
            patches,
            logical_payload_bytes: charge,
        })
    })();
    let mut state = inner.state.lock().unwrap_or_else(|p| p.into_inner());
    state.stats.inflight_writes -= 1;
    state.stats.staged_write_bytes -= charge;
    accumulate(&mut state.stats.write_io, io);
    if result.is_ok() {
        state.stats.committed_writes = state.stats.committed_writes.saturating_add(1);
    } else {
        state.stats.failed_writes = state.stats.failed_writes.saturating_add(1);
    }
    *flight.result.lock().unwrap_or_else(|p| p.into_inner()) = Some(result);
    flight.ready.notify_all();
}
