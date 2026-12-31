use crate::buffer::{Buffer, BufferInner};
use crate::pool::{AllocationId, BufferPool};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Pool-scoped event identity. Explicit completion is required before held
/// allocations may be recycled. Dropping the identity is not completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventId {
    pool: u64,
    sequence: u64,
}
impl EventId {
    pub fn pool_id(self) -> u64 {
        self.pool
    }
    pub fn sequence(self) -> u64 {
        self.sequence
    }
}
#[derive(Debug, Default)]
pub(crate) struct EventRecord {
    pub holds: BTreeMap<AllocationId, Arc<BufferInner>>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventInfo {
    pub allocations: usize,
    pub capacity_bytes: usize,
}
impl BufferPool {
    pub fn begin_event(&self) -> Result<EventId> {
        let mut s = self.inner.lock();
        if s.stats.outstanding_events >= self.inner.limits.max_events {
            return Err(Error::RecordLimit {
                kind: "event",
                limit: self.inner.limits.max_events,
            });
        }
        let id = EventId {
            pool: self.id(),
            sequence: s.next_event,
        };
        s.next_event = s
            .next_event
            .checked_add(1)
            .ok_or(Error::ArithmeticOverflow)?;
        s.events.insert(id, EventRecord::default());
        s.stats.outstanding_events += 1;
        Ok(id)
    }
    pub fn event_info(&self, event: EventId) -> Result<EventInfo> {
        if event.pool != self.id() {
            return Err(Error::ForeignPool);
        }
        let s = self.inner.lock();
        let r = s.events.get(&event).ok_or_else(|| {
            if event.sequence < s.next_event {
                Error::EventAlreadyCompleted
            } else {
                Error::UnknownEvent
            }
        })?;
        Ok(EventInfo {
            allocations: r.holds.len(),
            capacity_bytes: r.holds.values().map(|b| b.bytes.capacity()).sum(),
        })
    }
    /// Retain the exact currently-owned allocation, not a future COW replacement.
    /// Repeatedly holding the same allocation for the same event is idempotent.
    pub fn hold_for_event(&self, event: EventId, buffer: &Buffer) -> Result<()> {
        if event.pool != self.id() || buffer.pool_id() != self.id() {
            return Err(Error::ForeignPool);
        }
        let mut s = self.inner.lock();
        let id = buffer.id();
        let r = s.events.get(&event).ok_or_else(|| {
            if event.sequence < s.next_event {
                Error::EventAlreadyCompleted
            } else {
                Error::UnknownEvent
            }
        })?;
        if r.holds.contains_key(&id) {
            return Ok(());
        }
        if s.stats.outstanding_event_holds >= self.inner.limits.max_event_holds {
            return Err(Error::RecordLimit {
                kind: "event hold",
                limit: self.inner.limits.max_event_holds,
            });
        }
        let allocation = s
            .live
            .get_mut(&id)
            .ok_or(Error::InternalInvariant("event buffer absent"))?;
        allocation.events = allocation
            .events
            .checked_add(1)
            .ok_or(Error::ArithmeticOverflow)?;
        s.events
            .get_mut(&event)
            .unwrap()
            .holds
            .insert(id, buffer.inner.clone());
        s.stats.outstanding_event_holds += 1;
        Ok(())
    }
    /// A backend must call this only after the real read/copy/write completed or was
    /// demonstrably cancelled. This operation is not a hardware synchronization primitive.
    pub fn complete_event(&self, event: EventId) -> Result<()> {
        if event.pool != self.id() {
            return Err(Error::ForeignPool);
        }
        let record = {
            let mut s = self.inner.lock();
            let r = s.events.remove(&event).ok_or_else(|| {
                if event.sequence < s.next_event {
                    Error::EventAlreadyCompleted
                } else {
                    Error::UnknownEvent
                }
            })?;
            for id in r.holds.keys() {
                let a = s
                    .live
                    .get_mut(id)
                    .expect("event holds registered allocation");
                a.events -= 1;
            }
            s.stats.outstanding_events -= 1;
            s.stats.outstanding_event_holds -= r.holds.len();
            r
        };
        // Dropping these strong references may recycle buffers. Never do that while
        // holding the pool mutex, since BufferInner::drop reacquires the same lock.
        drop(record);
        Ok(())
    }
}

/// Immutable reader for the exact event-owned backing allocation. The lease can
/// outlive event completion; storage remains charged until the last such reader
/// drops. Seeking/copying into other buffers is ordinary checked host access.
#[derive(Debug)]
pub struct EventReadLease {
    inner: Arc<BufferInner>,
}
impl EventReadLease {
    pub fn allocation_id(&self) -> AllocationId {
        self.inner.id
    }
    pub fn as_slice(&self) -> &[u8] {
        self.inner.slice()
    }
    pub fn read(&self, offset: usize, len: usize) -> Result<&[u8]> {
        Ok(&self.as_slice()[crate::range(offset, len, self.inner.len)?])
    }
}
impl BufferPool {
    pub fn event_read(&self, event: EventId, allocation: AllocationId) -> Result<EventReadLease> {
        if event.pool != self.id() {
            return Err(Error::ForeignPool);
        }
        let s = self.inner.lock();
        let r = s.events.get(&event).ok_or_else(|| {
            if event.sequence < s.next_event {
                Error::EventAlreadyCompleted
            } else {
                Error::UnknownEvent
            }
        })?;
        let buffer = r.holds.get(&allocation).ok_or(Error::UnknownEvent)?;
        Ok(EventReadLease {
            inner: buffer.clone(),
        })
    }
    /// Roll back an unused event token. An event that holds any allocation cannot
    /// be cancelled blindly; the owner must confirm completion or safe cancellation.
    pub fn cancel_empty_event(&self, event: EventId) -> Result<()> {
        if event.pool != self.id() {
            return Err(Error::ForeignPool);
        }
        let mut s = self.inner.lock();
        let r = s.events.get(&event).ok_or_else(|| {
            if event.sequence < s.next_event {
                Error::EventAlreadyCompleted
            } else {
                Error::UnknownEvent
            }
        })?;
        if !r.holds.is_empty() {
            return Err(Error::EventHasHolds);
        }
        s.events.remove(&event);
        s.stats.outstanding_events -= 1;
        Ok(())
    }
}
