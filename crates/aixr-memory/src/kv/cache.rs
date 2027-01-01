//! Native generation-keyed cache with independent waiter cancellation and
//! bounded background reads. Writes are synchronous write-through; no hidden
//! writeback or unbounded speculative prefetch.
use super::*;
use std::{
    collections::HashMap,
    sync::{Condvar, Mutex},
    thread,
};
#[derive(Clone, Copy, Debug)]
pub struct CacheLimits {
    pub max_bytes: usize,
    pub max_entries: usize,
    pub max_inflight: usize,
    pub backend_timeout: Duration,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheStats {
    pub bytes: usize,
    pub entries: usize,
    pub inflight: usize,
    pub peak_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub coalesced: u64,
    pub evictions: u64,
    pub backend_reads: u64,
    pub backend_read_bytes: u64,
}
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct Key {
    object: String,
    generation: Generation,
    offset: u64,
    len: usize,
}
struct Flight {
    result: Mutex<Option<Result<Arc<ObjectRead>>>>,
    ready: Condvar,
}
enum Entry {
    Pending(Arc<Flight>),
    Ready { value: Arc<ObjectRead>, age: u64 },
}
struct State {
    entries: HashMap<Key, Entry>,
    stats: CacheStats,
    clock: u64,
}
struct Core {
    backend: Arc<dyn KvStore>,
    limits: CacheLimits,
    state: Mutex<State>,
}
#[derive(Clone)]
pub struct CachedStore {
    core: Arc<Core>,
}
fn clone_error(e: &KvError) -> KvError {
    match e {
        KvError::Io(e) => KvError::Io(io::Error::new(e.kind(), e.to_string())),
        KvError::Invalid(s) => KvError::Invalid(s),
        KvError::Limit(s) => KvError::Limit(s),
        KvError::Corrupt(s) => KvError::Corrupt(s),
        KvError::Missing => KvError::Missing,
        KvError::Conflict { actual } => KvError::Conflict { actual: *actual },
        KvError::Range => KvError::Range,
        KvError::Cancelled => KvError::Cancelled,
        KvError::Timeout => KvError::Timeout,
        KvError::Busy => KvError::Busy,
        KvError::Closed => KvError::Closed,
        KvError::OutcomeUnknown => KvError::OutcomeUnknown,
    }
}
impl CachedStore {
    pub fn new(backend: Arc<dyn KvStore>, limits: CacheLimits) -> Result<Self> {
        backend.limits().validate()?;
        if limits.max_bytes == 0
            || limits.max_entries == 0
            || limits.max_entries > 65536
            || limits.max_inflight == 0
            || limits.max_inflight > 64
            || limits.max_inflight > limits.max_entries
            || limits.backend_timeout.is_zero()
            || limits.backend_timeout > Duration::from_secs(300)
        {
            return Err(KvError::Limit("cache limits"));
        }
        Ok(Self {
            core: Arc::new(Core {
                backend,
                limits,
                state: Mutex::new(State {
                    entries: HashMap::new(),
                    stats: CacheStats::default(),
                    clock: 0,
                }),
            }),
        })
    }
    pub fn stats(&self) -> Result<CacheStats> {
        Ok(self.core.state.lock().map_err(|_| KvError::Closed)?.stats)
    }
    /// Clear only completed entries. In-flight records retain reservations and
    /// complete normally; this does not cancel other clients' shared I/O.
    pub fn evict_ready(&self) -> Result<usize> {
        let mut state = self.core.state.lock().map_err(|_| KvError::Closed)?;
        let keys = state
            .entries
            .iter()
            .filter(|(_, e)| matches!(e, Entry::Ready { .. }))
            .map(|(k, _)| k.clone())
            .collect::<Vec<_>>();
        for k in &keys {
            remove_ready(&mut state, k);
        }
        Ok(keys.len())
    }
    fn fetch(&self, key: Key, meta: ObjectMeta, ctx: &RequestContext) -> Result<ObjectRead> {
        let flight;
        let launch;
        {
            let mut s = self.core.state.lock().map_err(|_| KvError::Closed)?;
            s.clock = s
                .clock
                .checked_add(1)
                .ok_or(KvError::Limit("cache clock"))?;
            let age = s.clock;
            match s.entries.get_mut(&key) {
                Some(Entry::Ready {
                    value,
                    age: previous,
                }) => {
                    *previous = age;
                    let result = value.as_ref().clone();
                    s.stats.hits = s.stats.hits.saturating_add(1);
                    return Ok(result);
                }
                Some(Entry::Pending(existing)) => {
                    flight = existing.clone();
                    s.stats.coalesced = s.stats.coalesced.saturating_add(1);
                    launch = false;
                }
                None => {
                    if key.len > self.core.limits.max_bytes {
                        return Err(KvError::Limit("cache object range"));
                    }
                    if s.stats.inflight >= self.core.limits.max_inflight {
                        return Err(KvError::Busy);
                    }
                    while s.stats.entries >= self.core.limits.max_entries
                        || s.stats.bytes > self.core.limits.max_bytes - key.len
                    {
                        let victim = s
                            .entries
                            .iter()
                            .filter_map(|(k, e)| match e {
                                Entry::Ready { age, .. } => Some((k, *age)),
                                _ => None,
                            })
                            .min_by_key(|(_, age)| *age)
                            .map(|(k, _)| k.clone())
                            .ok_or(KvError::Busy)?;
                        remove_ready(&mut s, &victim);
                    }
                    flight = Arc::new(Flight {
                        result: Mutex::new(None),
                        ready: Condvar::new(),
                    });
                    s.stats.entries += 1;
                    s.stats.inflight += 1;
                    s.stats.bytes += key.len;
                    s.stats.peak_bytes = s.stats.peak_bytes.max(s.stats.bytes);
                    s.stats.misses = s.stats.misses.saturating_add(1);
                    s.entries
                        .insert(key.clone(), Entry::Pending(flight.clone()));
                    launch = true;
                }
            }
        }
        if launch {
            let core = self.core.clone();
            let worker_flight = flight.clone();
            let worker_key = key.clone();
            if thread::Builder::new()
                .name("aixr-kv-cache".into())
                .spawn(move || {
                    // Shared request timeout, independent of any one waiter.
                    let result = RequestContext::new(core.limits.backend_timeout).and_then(|ctx| {
                        let r = core.backend.read(
                            &worker_key.object,
                            ByteRange::Exact {
                                offset: worker_key.offset,
                                len: worker_key.len,
                            },
                            Condition::Match(worker_key.generation),
                            &ctx,
                        )?;
                        if r.meta != meta || r.bytes.len() != worker_key.len {
                            return Err(KvError::Corrupt("cache backend length/generation"));
                        }
                        Ok(Arc::new(r))
                    });
                    complete(&core, &worker_key, &worker_flight, result);
                })
                .is_err()
            {
                complete(&self.core, &key, &flight, Err(KvError::Closed));
            }
        }
        let mut result = flight.result.lock().map_err(|_| KvError::Closed)?;
        loop {
            ctx.check()?;
            if let Some(r) = result.as_ref() {
                return match r {
                    Ok(v) => Ok(v.as_ref().clone()),
                    Err(e) => Err(clone_error(e)),
                };
            }
            result = flight
                .ready
                .wait_timeout(result, Duration::from_millis(25).min(ctx.remaining()?))
                .map_err(|_| KvError::Closed)?
                .0;
        }
    }
}
fn remove_ready(s: &mut State, k: &Key) {
    if matches!(s.entries.get(k), Some(Entry::Ready { .. })) {
        s.entries.remove(k);
        s.stats.entries -= 1;
        s.stats.bytes -= k.len;
        s.stats.evictions = s.stats.evictions.saturating_add(1);
    }
}
fn complete(core: &Core, key: &Key, flight: &Flight, result: Result<Arc<ObjectRead>>) {
    if let Ok(mut state) = core.state.lock() {
        state.stats.inflight -= 1;
        state.stats.backend_reads = state.stats.backend_reads.saturating_add(1);
        if let Ok(value) = &result {
            state.stats.backend_read_bytes = state
                .stats
                .backend_read_bytes
                .saturating_add(value.bytes.len() as u64);
            let age = state.clock;
            state.entries.insert(
                key.clone(),
                Entry::Ready {
                    value: value.clone(),
                    age,
                },
            );
        } else {
            state.entries.remove(key);
            state.stats.entries -= 1;
            state.stats.bytes -= key.len;
        }
    }
    if let Ok(mut slot) = flight.result.lock() {
        *slot = Some(result);
        flight.ready.notify_all();
    }
}
impl KvStore for CachedStore {
    fn limits(&self) -> KvLimits {
        self.core.backend.limits()
    }
    fn stat(&self, key: &str, ctx: &RequestContext) -> Result<ObjectMeta> {
        self.core.backend.stat(key, ctx)
    }
    fn read(
        &self,
        key: &str,
        range: ByteRange,
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectRead> {
        // Always resolve current generation; stale cache entries cannot bypass
        // externally committed mutation or a conditional read.
        let actual = match self.core.backend.stat(key, ctx) {
            Ok(m) => m,
            Err(KvError::Missing) => {
                condition_check(condition, None)?;
                return Err(KvError::Missing);
            }
            Err(e) => return Err(e),
        };
        condition_check(condition, Some(actual.generation))?;
        let (offset, len) = range_checked(range, actual.size, self.limits().max_read_bytes)?;
        if len == 0 {
            return Ok(ObjectRead {
                meta: actual,
                bytes: vec![],
            });
        }
        self.fetch(
            Key {
                object: key.to_owned(),
                generation: actual.generation,
                offset,
                len,
            },
            actual,
            ctx,
        )
    }
    fn put(
        &self,
        key: &str,
        data: &[u8],
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectMeta> {
        self.core.backend.put(key, data, condition, ctx)
    }
    fn delete(&self, key: &str, condition: Condition, ctx: &RequestContext) -> Result<Generation> {
        self.core.backend.delete(key, condition, ctx)
    }
    fn list(&self, prefix: &str, ctx: &RequestContext) -> Result<Vec<ListedObject>> {
        self.core.backend.list(prefix, ctx)
    }
}
