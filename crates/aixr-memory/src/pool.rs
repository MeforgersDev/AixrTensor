use crate::buffer::{Buffer, BufferInner};
use crate::event::{EventId, EventRecord};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocationId(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    pub bytes: usize,
    pub alignment: usize,
}
impl Request {
    pub const fn new(bytes: usize, alignment: usize) -> Self {
        Self { bytes, alignment }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolConfig {
    pub budget_bytes: usize,
    pub max_cached_bytes: usize,
    pub min_cached_class: usize,
    pub max_cached_block: usize,
    pub max_alignment: usize,
}
impl PoolConfig {
    pub fn bounded(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            max_cached_bytes: budget_bytes / 2,
            min_cached_class: 1,
            max_cached_block: budget_bytes / 2,
            max_alignment: 4096,
        }
    }
    fn validate(&self) -> Result<()> {
        if self.max_cached_bytes > self.budget_bytes
            || self.max_cached_block > self.budget_bytes
            || self.min_cached_class == 0
            || !self.min_cached_class.is_power_of_two()
            || self.max_alignment == 0
            || !self.max_alignment.is_power_of_two()
        {
            return Err(Error::InvalidConfig(
                "bad cache cap, size class or alignment",
            ));
        }
        Ok(())
    }
    fn class(&self, r: Request) -> Result<(usize, usize)> {
        if r.alignment == 0 || !r.alignment.is_power_of_two() || r.alignment > self.max_alignment {
            return Err(Error::InvalidAlignment {
                alignment: r.alignment,
                max: self.max_alignment,
            });
        }
        if r.bytes == 0 {
            return Ok((0, 0));
        }
        let raw = r
            .bytes
            .checked_add(r.alignment - 1)
            .ok_or(Error::ArithmeticOverflow)?;
        if raw > self.budget_bytes {
            return Ok((raw, raw));
        }
        let min = raw.max(self.min_cached_class);
        Ok((
            raw,
            min.checked_next_power_of_two()
                .filter(|&v| v <= self.max_cached_block && v <= self.budget_bytes)
                .unwrap_or(raw),
        ))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolLimits {
    pub max_buffer_records: usize,
    pub max_events: usize,
    pub max_event_holds: usize,
}
impl Default for PoolLimits {
    fn default() -> Self {
        Self {
            max_buffer_records: 65536,
            max_events: 65536,
            max_event_holds: 262144,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Logical bytes accessible through live Buffer handles, counted per allocation.
    pub live_requested_bytes: usize,
    pub live_capacity_bytes: usize,
    pub pending_capacity_bytes: usize,
    pub cached_capacity_bytes: usize,
    /// Includes reservations not yet backed by allocation.
    pub reserved_charge_bytes: usize,
    /// Actual physical Vec capacity held by cache-derived reservations.
    pub reserved_physical_bytes: usize,
    pub peak_charged_bytes: usize,
    pub peak_physical_capacity_bytes: usize,
    pub live_allocations: usize,
    pub pending_allocations: usize,
    pub cached_blocks: usize,
    pub reservations: usize,
    pub outstanding_events: usize,
    pub outstanding_event_holds: usize,
    pub new_allocations: u64,
    pub cache_hits: u64,
    pub rejected_requests: u64,
    pub purged_blocks: u64,
}
impl PoolStats {
    pub fn charged_bytes(&self) -> usize {
        self.live_capacity_bytes
            + self.pending_capacity_bytes
            + self.cached_capacity_bytes
            + self.reserved_charge_bytes
    }
    pub fn physical_capacity_bytes(&self) -> usize {
        self.live_capacity_bytes
            + self.pending_capacity_bytes
            + self.cached_capacity_bytes
            + self.reserved_physical_bytes
    }
    /// Class rounding, actual allocation capacity and address padding for live allocations.
    pub fn live_internal_fragmentation_bytes(&self) -> usize {
        self.live_capacity_bytes - self.live_requested_bytes
    }
}
#[derive(Debug)]
pub(crate) struct LiveRecord {
    pub capacity: usize,
    pub logical: usize,
    pub handles: usize,
    pub events: usize,
}
#[derive(Debug, Default)]
pub(crate) struct State {
    pub stats: PoolStats,
    pub live: BTreeMap<AllocationId, LiveRecord>,
    pub cache: BTreeMap<usize, Vec<Vec<u8>>>,
    pub events: BTreeMap<EventId, EventRecord>,
    pub next_buffer: u64,
    pub next_event: u64,
}
impl State {
    pub fn available(&self, config: &PoolConfig) -> usize {
        config.budget_bytes - self.stats.charged_bytes()
    }
    pub fn update_peaks(&mut self) {
        self.stats.peak_charged_bytes = self
            .stats
            .peak_charged_bytes
            .max(self.stats.charged_bytes());
        self.stats.peak_physical_capacity_bytes = self
            .stats
            .peak_physical_capacity_bytes
            .max(self.stats.physical_capacity_bytes());
    }
    fn check(&self, config: &PoolConfig) {
        debug_assert!(self.stats.charged_bytes() <= config.budget_bytes);
        debug_assert!(self.stats.reserved_physical_bytes <= self.stats.reserved_charge_bytes);
        debug_assert!(self.stats.cached_capacity_bytes <= config.max_cached_bytes);
    }
    fn reject(&mut self) {
        self.stats.rejected_requests = self.stats.rejected_requests.saturating_add(1);
    }
    fn pop_cache(&mut self, capacity: usize) -> Option<Vec<u8>> {
        let bin = self.cache.get_mut(&capacity)?;
        let value = bin.pop()?;
        if bin.is_empty() {
            self.cache.remove(&capacity);
        }
        self.stats.cached_capacity_bytes -= capacity;
        self.stats.cached_blocks -= 1;
        Some(value)
    }
    fn discard_largest(&mut self) -> Option<usize> {
        let capacity = *self.cache.keys().next_back()?;
        self.pop_cache(capacity)?;
        self.stats.purged_blocks = self.stats.purged_blocks.saturating_add(1);
        Some(capacity)
    }
    fn cache_or_drop(&mut self, config: &PoolConfig, mut buffer: Vec<u8>) {
        let capacity = buffer.capacity();
        // Zero-sized buffers need no cache entry. Scrub all initialized bytes to
        // eliminate stale data both on recycle and checkout.
        buffer.fill(0);
        if capacity == 0
            || capacity > config.max_cached_block
            || capacity > config.max_cached_bytes - self.stats.cached_capacity_bytes
        {
            return;
        }
        debug_assert_eq!(capacity, buffer.len());
        self.cache.entry(capacity).or_default().push(buffer);
        self.stats.cached_capacity_bytes += capacity;
        self.stats.cached_blocks += 1;
    }
}
#[derive(Debug)]
pub(crate) struct PoolInner {
    pub id: u64,
    pub config: PoolConfig,
    pub limits: PoolLimits,
    pub state: Mutex<State>,
}
impl PoolInner {
    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn add_handle(&self, id: AllocationId) {
        let mut s = self.lock();
        let record = s.live.get_mut(&id).expect("active allocated buffer");
        debug_assert!(record.handles > 0);
        record.handles = record.handles.checked_add(1).expect("handle count");
    }
    pub fn drop_handle(&self, id: AllocationId) {
        let mut s = self.lock();
        let (capacity, logical, last) = {
            let r = s.live.get_mut(&id).expect("active allocated buffer");
            r.handles -= 1;
            (r.capacity, r.logical, r.handles == 0)
        };
        if last {
            s.stats.live_capacity_bytes -= capacity;
            s.stats.live_requested_bytes -= logical;
            s.stats.live_allocations -= 1;
            s.stats.pending_capacity_bytes += capacity;
            s.stats.pending_allocations += 1;
        }
        s.check(&self.config);
    }
    pub fn reclaim(&self, id: AllocationId, bytes: Vec<u8>) {
        let mut s = self.lock();
        let Some(r) = s.live.remove(&id) else {
            debug_assert!(false, "unregistered buffer");
            return;
        };
        debug_assert_eq!(r.capacity, bytes.capacity());
        debug_assert_eq!(r.handles, 0);
        debug_assert_eq!(r.events, 0);
        s.stats.pending_capacity_bytes -= r.capacity;
        s.stats.pending_allocations -= 1;
        s.cache_or_drop(&self.config, bytes);
        s.check(&self.config);
    }
}
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);
#[derive(Debug, Clone)]
pub struct BufferPool {
    pub(crate) inner: Arc<PoolInner>,
}
impl BufferPool {
    pub fn new(config: PoolConfig) -> Result<Self> {
        Self::new_with_limits(config, PoolLimits::default())
    }
    pub fn new_with_limits(config: PoolConfig, limits: PoolLimits) -> Result<Self> {
        config.validate()?;
        if limits.max_buffer_records == 0 || limits.max_events == 0 || limits.max_event_holds == 0 {
            return Err(Error::InvalidConfig("zero descriptor limit"));
        }
        let id = loop {
            let current = NEXT_POOL_ID.load(Ordering::Relaxed);
            let next = current.checked_add(1).ok_or(Error::ArithmeticOverflow)?;
            if NEXT_POOL_ID
                .compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break current;
            }
        };
        Ok(Self {
            inner: Arc::new(PoolInner {
                id,
                config,
                limits,
                state: Mutex::new(State::default()),
            }),
        })
    }
    pub fn limits(&self) -> PoolLimits {
        self.inner.limits
    }
    pub fn config(&self) -> &PoolConfig {
        &self.inner.config
    }
    pub fn stats(&self) -> PoolStats {
        self.inner.lock().stats
    }
    pub fn id(&self) -> u64 {
        self.inner.id
    }
    /// Reserve charge before new allocation. Best-fit cache blocks are removed
    /// from free bins and held strongly by the reservation.
    pub fn reserve(&self, request: Request) -> Result<Reservation> {
        let (raw, class) = self.inner.config.class(request)?;
        let mut s = self.inner.lock();
        let reusable = if class == 0 {
            None
        } else {
            s.cache
                .range(raw..)
                .next()
                .map(|(&c, _)| c)
                .filter(|&c| c <= class.saturating_mul(2))
        };
        let records = |s: &State| s.live.len() + s.stats.reservations + s.stats.cached_blocks;
        if reusable.is_none() {
            while records(&s) >= self.inner.limits.max_buffer_records {
                if s.discard_largest().is_none() {
                    break;
                }
            }
            if records(&s) >= self.inner.limits.max_buffer_records {
                s.reject();
                return Err(Error::RecordLimit {
                    kind: "buffer",
                    limit: self.inner.limits.max_buffer_records,
                });
            }
        }
        let (charge, backing) = if let Some(c) = reusable {
            let b = s.pop_cache(c).expect("cache bin");
            (c, Some(b))
        } else {
            // Prefer exact backing instead of rejecting solely due to size-class rounding.
            let class = if class > s.available(&self.inner.config) {
                raw
            } else {
                class
            };
            // Cache pressure is reversible: purge free buffers until admission fits.
            if class > self.inner.config.budget_bytes {
                s.reject();
                return Err(Error::OutOfBudget {
                    needed: class,
                    available: s.available(&self.inner.config),
                    budget: self.inner.config.budget_bytes,
                });
            }
            while class > s.available(&self.inner.config) {
                if s.discard_largest().is_none() {
                    break;
                }
            }
            if class > s.available(&self.inner.config) {
                s.reject();
                return Err(Error::OutOfBudget {
                    needed: class,
                    available: s.available(&self.inner.config),
                    budget: self.inner.config.budget_bytes,
                });
            }
            (class, None)
        };
        let physical = backing.as_ref().map_or(0, Vec::capacity);
        s.stats.reserved_charge_bytes += charge;
        s.stats.reserved_physical_bytes += physical;
        s.stats.reservations += 1;
        s.update_peaks();
        s.check(&self.inner.config);
        Ok(Reservation {
            pool: self.inner.clone(),
            request,
            charge,
            physical,
            backing,
            active: true,
        })
    }
    pub fn allocate(&self, request: Request) -> Result<Buffer> {
        self.reserve(request)?.commit()
    }
    pub fn from_bytes(&self, bytes: &[u8], alignment: usize) -> Result<Buffer> {
        let mut b = self.allocate(Request::new(bytes.len(), alignment))?;
        b.try_make_mut()?.copy_from_slice(bytes);
        Ok(b)
    }
    /// Free only idle cached blocks. Live or pending event allocations are untouched.
    pub fn purge(&self) -> usize {
        let mut s = self.inner.lock();
        let before = s.stats.cached_capacity_bytes;
        while s.discard_largest().is_some() {}
        before
    }
    /// Shrink idle cache to at most target bytes, returning capacity released.
    pub fn trim_cache(&self, target: usize) -> usize {
        let mut s = self.inner.lock();
        let before = s.stats.cached_capacity_bytes;
        while s.stats.cached_capacity_bytes > target {
            if s.discard_largest().is_none() {
                break;
            }
        }
        before - s.stats.cached_capacity_bytes
    }
    /// Validate byte-accounting with an independent walk of the materialized allocation registry.
    /// Unbacked reservations are aggregated; their lifetime records are owned by RAII handles.
    pub fn validate_accounting(&self) -> Result<()> {
        let s = self.inner.lock();
        let mut live = 0usize;
        let mut pending = 0usize;
        let mut logical = 0usize;
        let mut live_count = 0usize;
        let mut pending_count = 0usize;
        let mut cached = 0usize;
        let mut blocks = 0usize;
        for r in s.live.values() {
            if r.logical > r.capacity {
                return Err(Error::InternalInvariant("logical exceeds backing capacity"));
            }
            if r.handles == 0 {
                pending += r.capacity;
                pending_count += 1;
            } else {
                live += r.capacity;
                logical += r.logical;
                live_count += 1;
            }
        }
        for (&cap, bin) in &s.cache {
            for v in bin {
                if v.capacity() != cap || v.len() != cap {
                    return Err(Error::InternalInvariant("cache bin capacity mismatch"));
                }
                cached += cap;
                blocks += 1;
            }
        }
        for (id, r) in &s.live {
            let event_count = s
                .events
                .values()
                .filter(|event| event.holds.contains_key(id))
                .count();
            if event_count != r.events {
                return Err(Error::InternalInvariant("event ownership mismatch"));
            }
        }
        let st = s.stats;
        if live != st.live_capacity_bytes
            || pending != st.pending_capacity_bytes
            || logical != st.live_requested_bytes
            || live_count != st.live_allocations
            || pending_count != st.pending_allocations
            || cached != st.cached_capacity_bytes
            || blocks != st.cached_blocks
            || s.events.len() != st.outstanding_events
            || s.events.values().map(|r| r.holds.len()).sum::<usize>() != st.outstanding_event_holds
            || s.live.len() + st.cached_blocks + st.reservations
                > self.inner.limits.max_buffer_records
            || st.outstanding_events > self.inner.limits.max_events
            || st.outstanding_event_holds > self.inner.limits.max_event_holds
            || st.reserved_physical_bytes > st.reserved_charge_bytes
            || st.charged_bytes() > self.inner.config.budget_bytes
        {
            return Err(Error::InternalInvariant("byte/account count mismatch"));
        }
        Ok(())
    }
}
/// A reservation that can be cancelled explicitly or by dropping it.
/// It owns a charge until commit/cancel, including actual held cached capacity.
#[derive(Debug)]
pub struct Reservation {
    pool: Arc<PoolInner>,
    request: Request,
    charge: usize,
    physical: usize,
    backing: Option<Vec<u8>>,
    active: bool,
}
impl Reservation {
    pub fn request(&self) -> Request {
        self.request
    }
    pub fn charge_bytes(&self) -> usize {
        self.charge
    }
    pub fn cancel(self) {} // Drop performs rollback.
    /// Initialize storage and publish only if actual Vec capacity still fits budget.
    pub fn commit(mut self) -> Result<Buffer> {
        let mut s = self.pool.lock();
        let reused = self.backing.is_some();
        let mut bytes = if let Some(bytes) = self.backing.take() {
            bytes
        } else {
            let mut bytes = Vec::new();
            if bytes.try_reserve_exact(self.charge).is_err() {
                s.reject();
                return Err(Error::AllocationFailed {
                    requested: self.charge,
                });
            }
            bytes
        };
        let capacity = bytes.capacity();
        let available = s.available(&self.pool.config) + self.charge;
        if capacity > available {
            s.reject();
            return Err(Error::OutOfBudget {
                needed: capacity,
                available,
                budget: self.pool.config.budget_bytes,
            });
        }
        // Reserve_exact may expose a capacity greater than the requested class.
        // All accessible and padding bytes are initialized before any handle escapes.
        bytes.resize(capacity, 0);
        bytes.fill(0);
        let start = if self.request.bytes == 0 {
            0
        } else {
            let address = bytes.as_ptr() as usize;
            let rem = address % self.request.alignment;
            if rem == 0 {
                0
            } else {
                self.request.alignment - rem
            }
        };
        let end = start
            .checked_add(self.request.bytes)
            .ok_or(Error::ArithmeticOverflow)?;
        if end > capacity {
            return Err(Error::InternalInvariant(
                "allocation does not fit aligned slice",
            ));
        }
        let id = AllocationId(s.next_buffer);
        s.next_buffer = s
            .next_buffer
            .checked_add(1)
            .ok_or(Error::ArithmeticOverflow)?;
        s.stats.reserved_charge_bytes -= self.charge;
        s.stats.reserved_physical_bytes -= self.physical;
        s.stats.reservations -= 1;
        s.stats.live_capacity_bytes += capacity;
        s.stats.live_requested_bytes += self.request.bytes;
        s.stats.live_allocations += 1;
        if reused {
            s.stats.cache_hits = s.stats.cache_hits.saturating_add(1);
        } else if capacity != 0 {
            s.stats.new_allocations = s.stats.new_allocations.saturating_add(1);
        }
        s.live.insert(
            id,
            LiveRecord {
                capacity,
                logical: self.request.bytes,
                handles: 1,
                events: 0,
            },
        );
        s.update_peaks();
        s.check(&self.pool.config);
        self.active = false;
        let inner = Arc::new(BufferInner {
            id,
            pool_id: self.pool.id,
            pool: Arc::downgrade(&self.pool),
            bytes,
            start,
            len: self.request.bytes,
            alignment: self.request.alignment,
        });
        Ok(Buffer { inner })
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut s = self.pool.lock();
        s.stats.reserved_charge_bytes -= self.charge;
        s.stats.reserved_physical_bytes -= self.physical;
        s.stats.reservations -= 1;
        if let Some(bytes) = self.backing.take() {
            s.cache_or_drop(&self.pool.config, bytes);
        }
        s.check(&self.pool.config);
    }
}
