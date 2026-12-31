//! Reservation admission and event-gated retirement. This ledger tracks budget, not physical memory.
use crate::{checked_add, DeviceId, Error, Result};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LeaseId(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct EventId(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryClass {
    Resident,
    Scratch,
    Staging,
    Cached,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeaseState {
    Reserved,
    Active,
    Retiring,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lease {
    pub id: LeaseId,
    pub class: MemoryClass,
    pub requested_bytes: u64,
    pub charged_bytes: u64,
    pub alignment: u64,
    pub state: LeaseState,
    pub outstanding: BTreeSet<EventId>,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    pub reserved: u64,
    pub resident: u64,
    pub scratch: u64,
    pub staging: u64,
    pub cached: u64,
    pub retiring: u64,
    pub total: u64,
    pub peak: u64,
}

/// Effective capacity is min(user limit, driver-reported budget) minus headroom.
/// A driver budget remains an estimate; an execution backend must handle real allocation failures.
pub fn effective_budget(driver: u64, user: Option<u64>, headroom: u64) -> Result<u64> {
    driver
        .min(user.unwrap_or(u64::MAX))
        .checked_sub(headroom)
        .ok_or_else(|| Error::Invalid("headroom exceeds budget".into()))
}
pub fn aligned_bytes(bytes: u64, alignment: u64) -> Result<u64> {
    if !alignment.is_power_of_two() {
        return Err(Error::Invalid(
            "alignment must be a nonzero power of two".into(),
        ));
    }
    if bytes == 0 {
        return Ok(0);
    }
    let remainder = bytes % alignment;
    if remainder == 0 {
        Ok(bytes)
    } else {
        checked_add(bytes, alignment - remainder)
    }
}

#[derive(Debug, Clone)]
pub struct MemoryLedger {
    device: DeviceId,
    budget: u64,
    staging_limit: u64,
    next: u64,
    usage: Usage,
    live: BTreeMap<LeaseId, Lease>,
    completed: BTreeSet<EventId>,
}
impl MemoryLedger {
    pub fn new(device: DeviceId, budget: u64, staging_limit: u64) -> Self {
        Self {
            device,
            budget,
            staging_limit: staging_limit.min(budget),
            next: 0,
            usage: Usage::default(),
            live: BTreeMap::new(),
            completed: BTreeSet::new(),
        }
    }
    pub fn budget(&self) -> u64 {
        self.budget
    }
    pub fn usage(&self) -> Usage {
        self.usage
    }
    pub fn available(&self) -> u64 {
        self.budget - self.usage.total
    }
    pub fn lease(&self, id: LeaseId) -> Option<&Lease> {
        self.live.get(&id)
    }
    fn used_staging(&self) -> u64 {
        self.live
            .values()
            .filter(|l| l.class == MemoryClass::Staging)
            .map(|l| l.charged_bytes)
            .sum()
    }
    fn recalc(&mut self) {
        let mut u = Usage {
            peak: self.usage.peak,
            ..Usage::default()
        };
        for l in self.live.values() {
            u.total += l.charged_bytes;
            match l.state {
                LeaseState::Reserved => u.reserved += l.charged_bytes,
                LeaseState::Retiring => u.retiring += l.charged_bytes,
                LeaseState::Active => match l.class {
                    MemoryClass::Resident => u.resident += l.charged_bytes,
                    MemoryClass::Scratch => u.scratch += l.charged_bytes,
                    MemoryClass::Staging => u.staging += l.charged_bytes,
                    MemoryClass::Cached => u.cached += l.charged_bytes,
                },
            }
        }
        u.peak = u.peak.max(u.total);
        self.usage = u;
        debug_assert!(u.total <= self.budget);
    }
    /// Reservations count immediately, even before actual backing allocation.
    pub fn reserve(&mut self, class: MemoryClass, bytes: u64, alignment: u64) -> Result<LeaseId> {
        let charged_bytes = aligned_bytes(bytes, alignment)?;
        let available = if class == MemoryClass::Staging {
            self.available()
                .min(self.staging_limit - self.used_staging())
        } else {
            self.available()
        };
        if charged_bytes > available {
            return Err(Error::OutOfBudget {
                device: self.device,
                requested: charged_bytes,
                available,
            });
        }
        let id = LeaseId(self.next);
        self.next = self.next.checked_add(1).ok_or(Error::Overflow)?;
        self.live.insert(
            id,
            Lease {
                id,
                class,
                requested_bytes: bytes,
                charged_bytes,
                alignment,
                state: LeaseState::Reserved,
                outstanding: BTreeSet::new(),
            },
        );
        self.recalc();
        Ok(id)
    }
    pub fn activate(&mut self, id: LeaseId) -> Result<()> {
        let l = self
            .live
            .get_mut(&id)
            .ok_or_else(|| Error::Invalid("unknown lease".into()))?;
        if l.state != LeaseState::Reserved {
            return Err(Error::Invalid("lease is not reserved".into()));
        }
        l.state = LeaseState::Active;
        self.recalc();
        Ok(())
    }
    /// Cancels a not-yet-activated allocation, e.g. if backing allocation failed.
    pub fn cancel(&mut self, id: LeaseId) -> Result<()> {
        if self
            .live
            .get(&id)
            .is_none_or(|l| l.state != LeaseState::Reserved)
        {
            return Err(Error::Invalid("cannot cancel non-reserved lease".into()));
        }
        self.live.remove(&id);
        self.recalc();
        Ok(())
    }
    pub fn depend_on(&mut self, id: LeaseId, event: EventId) -> Result<()> {
        let l = self
            .live
            .get_mut(&id)
            .ok_or_else(|| Error::Invalid("unknown lease".into()))?;
        if l.state != LeaseState::Active {
            return Err(Error::Invalid("lease not active".into()));
        }
        if !self.completed.contains(&event) {
            l.outstanding.insert(event);
        }
        Ok(())
    }
    /// A retired lease with outstanding readers/writers remains fully charged.
    pub fn retire(&mut self, id: LeaseId) -> Result<()> {
        let l = self
            .live
            .get_mut(&id)
            .ok_or_else(|| Error::Invalid("unknown lease".into()))?;
        if l.state != LeaseState::Active {
            return Err(Error::Invalid("lease not active".into()));
        }
        l.state = LeaseState::Retiring;
        if l.outstanding.is_empty() {
            self.live.remove(&id);
        }
        self.recalc();
        Ok(())
    }
    pub fn complete(&mut self, event: EventId) {
        self.completed.insert(event);
        self.live.retain(|_, l| {
            l.outstanding.remove(&event);
            l.state != LeaseState::Retiring || !l.outstanding.is_empty()
        });
        self.recalc();
    }
    /// Only idle cached blocks can be reclaimed; never evicts resident authoritative data.
    pub fn purge_idle_cache(&mut self) -> u64 {
        let old = self.usage.total;
        self.live.retain(|_, l| {
            !(l.class == MemoryClass::Cached
                && l.state == LeaseState::Active
                && l.outstanding.is_empty())
        });
        self.recalc();
        old - self.usage.total
    }
}

/// Planning intervals use a half-open timeline. None is retained, not zero duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub start: u64,
    pub end: Option<u64>,
    pub bytes: u64,
    pub class: MemoryClass,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntervalPeak {
    pub total: u64,
    pub staging: u64,
}

/// Exact maximum of overlapping reservations, with frees ordered before allocations at equal times.
pub fn interval_peak(intervals: &[Interval]) -> Result<IntervalPeak> {
    let mut points: BTreeMap<u64, (i128, i128)> = BTreeMap::new();
    for i in intervals {
        if i.end.is_some_and(|e| e < i.start) {
            return Err(Error::Invalid("negative lifetime".into()));
        }
        if i.end == Some(i.start) || i.bytes == 0 {
            continue;
        }
        let b = i128::from(i.bytes);
        let s = if i.class == MemoryClass::Staging {
            b
        } else {
            0
        };
        let p = points.entry(i.start).or_default();
        p.0 = p.0.checked_add(b).ok_or(Error::Overflow)?;
        p.1 = p.1.checked_add(s).ok_or(Error::Overflow)?;
        if let Some(e) = i.end {
            let p = points.entry(e).or_default();
            p.0 = p.0.checked_sub(b).ok_or(Error::Overflow)?;
            p.1 = p.1.checked_sub(s).ok_or(Error::Overflow)?;
        }
    }
    let (mut t, mut s, mut pt, mut ps) = (0i128, 0i128, 0i128, 0i128);
    for (_, (dt, ds)) in points {
        t = t.checked_add(dt).ok_or(Error::Overflow)?;
        s = s.checked_add(ds).ok_or(Error::Overflow)?;
        if t < 0 || s < 0 {
            return Err(Error::Invalid("invalid interval accounting".into()));
        }
        pt = pt.max(t);
        ps = ps.max(s);
    }
    Ok(IntervalPeak {
        total: u64::try_from(pt).map_err(|_| Error::Overflow)?,
        staging: u64::try_from(ps).map_err(|_| Error::Overflow)?,
    })
}

/// A logical suballocation within a single arena, not a backend pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct BlockId(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpan {
    pub offset: u64,
    pub bytes: u64,
}

/// Deterministic first-fit interval allocator with checked alignment and coalescing.
/// Backing storage and device flush/invalidate are responsibilities of the backend.
#[derive(Debug, Clone)]
pub struct RangeArena {
    capacity: u64,
    next: u64,
    free: BTreeMap<u64, u64>,
    allocations: BTreeMap<BlockId, BlockSpan>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaStats {
    pub capacity: u64,
    pub free_bytes: u64,
    pub max_free_span: u64,
    pub allocated_bytes: u64,
    pub spans: usize,
}
impl RangeArena {
    pub fn new(capacity: u64) -> Self {
        let free = if capacity == 0 {
            BTreeMap::new()
        } else {
            BTreeMap::from([(0, capacity)])
        };
        Self {
            capacity,
            next: 0,
            free,
            allocations: BTreeMap::new(),
        }
    }
    pub fn stats(&self) -> ArenaStats {
        let free_bytes = self.free.values().sum();
        ArenaStats {
            capacity: self.capacity,
            free_bytes,
            max_free_span: self.free.values().copied().max().unwrap_or(0),
            allocated_bytes: self.capacity - free_bytes,
            spans: self.allocations.len(),
        }
    }
    pub fn span(&self, id: BlockId) -> Option<BlockSpan> {
        self.allocations.get(&id).copied()
    }
    pub fn allocate(&mut self, bytes: u64, alignment: u64) -> Result<Option<(BlockId, BlockSpan)>> {
        let bytes = aligned_bytes(bytes, alignment)?;
        if bytes == 0 {
            let id = BlockId(self.next);
            self.next = checked_add(self.next, 1)?;
            let span = BlockSpan {
                offset: 0,
                bytes: 0,
            };
            self.allocations.insert(id, span);
            return Ok(Some((id, span)));
        }
        let mut selected = None;
        for (&start, &len) in &self.free {
            let Some(end) = start.checked_add(len) else {
                return Err(Error::Overflow);
            };
            let offset = match aligned_bytes(start, alignment) {
                Ok(v) => v,
                Err(Error::Overflow) => continue,
                Err(e) => return Err(e),
            };
            if let Some(alloc_end) = offset.checked_add(bytes) {
                if alloc_end <= end {
                    selected = Some((start, end, offset, alloc_end));
                    break;
                }
            }
        }
        let Some((start, end, offset, alloc_end)) = selected else {
            return Ok(None);
        };
        let id = BlockId(self.next);
        self.next = checked_add(self.next, 1)?;
        self.free.remove(&start);
        if start < offset {
            self.free.insert(start, offset - start);
        }
        if alloc_end < end {
            self.free.insert(alloc_end, end - alloc_end);
        }
        let span = BlockSpan { offset, bytes };
        self.allocations.insert(id, span);
        Ok(Some((id, span)))
    }
    pub fn release(&mut self, id: BlockId) -> Result<()> {
        let span = self
            .allocations
            .remove(&id)
            .ok_or_else(|| Error::Invalid("unknown arena allocation".into()))?;
        if span.bytes == 0 {
            return Ok(());
        }
        let (mut start, mut end) = (span.offset, checked_add(span.offset, span.bytes)?);
        if let Some((&prev, &len)) = self.free.range(..start).next_back() {
            if checked_add(prev, len)? == start {
                start = prev;
                self.free.remove(&prev);
            }
        }
        if let Some((&n, &len)) = self.free.range(end..).next() {
            if end == n {
                end = checked_add(n, len)?;
                self.free.remove(&n);
            }
        }
        self.free.insert(start, end - start);
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolAllocation {
    pub lease: LeaseId,
    pub span: BlockSpan,
}
#[derive(Debug, Clone)]
struct PoolRecord {
    block: BlockId,
    references: u64,
}
/// A single budgeted arena. Aliases share one lease and one charged span.
/// Last-reference release is event-gated, so aliases cannot cause premature reuse.
#[derive(Debug, Clone)]
pub struct BudgetPool {
    ledger: MemoryLedger,
    arena: RangeArena,
    records: BTreeMap<LeaseId, PoolRecord>,
}
impl BudgetPool {
    pub fn new(device: DeviceId, budget: u64, staging_limit: u64) -> Self {
        Self {
            ledger: MemoryLedger::new(device, budget, staging_limit),
            arena: RangeArena::new(budget),
            records: BTreeMap::new(),
        }
    }
    pub fn usage(&self) -> Usage {
        self.ledger.usage()
    }
    pub fn arena_stats(&self) -> ArenaStats {
        self.arena.stats()
    }
    pub fn reserve(
        &mut self,
        class: MemoryClass,
        bytes: u64,
        alignment: u64,
    ) -> Result<PoolAllocation> {
        let lease = self.ledger.reserve(class, bytes, alignment)?;
        match self.arena.allocate(bytes, alignment) {
            Ok(Some((block, span))) => {
                self.records.insert(
                    lease,
                    PoolRecord {
                        block,
                        references: 1,
                    },
                );
                Ok(PoolAllocation { lease, span })
            }
            Ok(None) => {
                self.ledger.cancel(lease)?;
                Err(Error::Unsupported(format!(
                    "fragmentation: no aligned span for {bytes} bytes; max free span {}",
                    self.arena.stats().max_free_span
                )))
            }
            Err(e) => {
                self.ledger.cancel(lease)?;
                Err(e)
            }
        }
    }
    pub fn activate(&mut self, id: LeaseId) -> Result<()> {
        self.ledger.activate(id)
    }
    pub fn cancel(&mut self, id: LeaseId) -> Result<()> {
        self.ledger.cancel(id)?;
        self.collect_reclaimed()
    }
    pub fn add_alias(&mut self, id: LeaseId) -> Result<PoolAllocation> {
        if self
            .ledger
            .lease(id)
            .is_none_or(|l| l.state != LeaseState::Active)
        {
            return Err(Error::Invalid("cannot alias non-active lease".into()));
        }
        let r = self
            .records
            .get_mut(&id)
            .ok_or_else(|| Error::Invalid("unknown pool record".into()))?;
        r.references = checked_add(r.references, 1)?;
        Ok(PoolAllocation {
            lease: id,
            span: self.arena.span(r.block).expect("pool invariant"),
        })
    }
    pub fn depend_on(&mut self, id: LeaseId, event: EventId) -> Result<()> {
        self.ledger.depend_on(id, event)
    }
    pub fn release_ref(&mut self, id: LeaseId) -> Result<()> {
        if self
            .ledger
            .lease(id)
            .is_none_or(|l| l.state != LeaseState::Active)
        {
            return Err(Error::Invalid("cannot release non-active lease".into()));
        }
        let r = self
            .records
            .get_mut(&id)
            .ok_or_else(|| Error::Invalid("unknown pool record".into()))?;
        r.references = r
            .references
            .checked_sub(1)
            .ok_or_else(|| Error::Invalid("no alias references remain".into()))?;
        if r.references == 0 {
            self.ledger.retire(id)?;
        }
        self.collect_reclaimed()
    }
    pub fn complete(&mut self, event: EventId) -> Result<()> {
        self.ledger.complete(event);
        self.collect_reclaimed()
    }
    fn collect_reclaimed(&mut self) -> Result<()> {
        let reclaimed: Vec<_> = self
            .records
            .keys()
            .filter(|id| self.ledger.lease(**id).is_none())
            .copied()
            .collect();
        for id in reclaimed {
            let r = self.records.remove(&id).expect("pool invariant");
            self.arena.release(r.block)?;
        }
        Ok(())
    }
}
