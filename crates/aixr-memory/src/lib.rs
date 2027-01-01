#![forbid(unsafe_code)]
//! Real initialized host byte storage with checked ranges, alignment, reservation,
//! immutable aliases, copy-on-write and event-gated cache reuse.
//!
//! Budget charges actual retained Vec capacity and unallocated reservation estimates.
//! It excludes allocator metadata, OS page residency, and any allocator-internal
//! transient over-allocation. An unexpectedly oversized allocation is discarded
//! before publication. Host address alignment is verified at checkout; these
//! buffers are not GPU allocations, pinned memory, or hardware DMA guarantees.
mod buffer;
pub mod chunked;
mod event;
pub mod kv;
mod pool;
pub mod tier;
pub mod virtual_block;
pub mod zarr3;
pub use buffer::{Buffer, ReadView};
pub use event::{EventId, EventInfo, EventReadLease};
pub use pool::{AllocationId, BufferPool, PoolConfig, PoolLimits, PoolStats, Request, Reservation};
use std::fmt;
pub use virtual_block::{
    VirtualBlock, VirtualConfig, VirtualError, VirtualFit, VirtualHandle, VirtualPlacement,
    VirtualResult, VirtualStats,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidConfig(&'static str),
    InvalidAlignment {
        alignment: usize,
        max: usize,
    },
    ArithmeticOverflow,
    OutOfBudget {
        needed: usize,
        available: usize,
        budget: usize,
    },
    AllocationFailed {
        requested: usize,
    },
    Bounds {
        offset: usize,
        len: usize,
        buffer_len: usize,
    },
    RecordLimit {
        kind: &'static str,
        limit: usize,
    },
    EventHasHolds,
    PoolClosed,
    ForeignPool,
    UnknownEvent,
    EventAlreadyCompleted,
    InternalInvariant(&'static str),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid pool config: {s}"),
            Self::InvalidAlignment { alignment, max } => {
                write!(f, "alignment {alignment} must be power of two <= {max}")
            }
            Self::ArithmeticOverflow => write!(f, "host pool arithmetic overflow"),
            Self::OutOfBudget {
                needed,
                available,
                budget,
            } => write!(
                f,
                "need {needed} bytes, {available} available under {budget} byte cap"
            ),
            Self::AllocationFailed { requested } => {
                write!(f, "allocation of {requested} bytes failed")
            }
            Self::Bounds {
                offset,
                len,
                buffer_len,
            } => write!(f, "range {offset}+{len} outside buffer length {buffer_len}"),
            Self::RecordLimit { kind, limit } => write!(f, "{kind} record limit {limit} reached"),
            Self::EventHasHolds => write!(
                f,
                "event holds storage; explicit confirmed completion required"
            ),
            Self::PoolClosed => write!(f, "backing pool no longer exists"),
            Self::ForeignPool => write!(f, "buffer or event belongs to another pool"),
            Self::UnknownEvent => write!(f, "unknown event"),
            Self::EventAlreadyCompleted => write!(f, "event already completed"),
            Self::InternalInvariant(s) => write!(f, "memory pool invariant: {s}"),
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
pub(crate) fn range(
    offset: usize,
    len: usize,
    buffer_len: usize,
) -> Result<std::ops::Range<usize>> {
    let end = offset.checked_add(len).ok_or(Error::ArithmeticOverflow)?;
    if end > buffer_len {
        return Err(Error::Bounds {
            offset,
            len,
            buffer_len,
        });
    }
    Ok(offset..end)
}
