//! Bounded native byte-addressed object storage. Keys are single safe ASCII
//! components; generations are monotonically increasing per key, including
//! tombstones. Neither a missing object nor a generation value is a credential.
mod array;
mod atomic_bundle;
pub use atomic_bundle::{
    AtomicBundle, BundleLimits, BundleReconciliation, BundleSnapshot, BundleWrite, PreparedBundle,
};
mod cache;
mod virtual_array;
mod virtual_write;
pub use cache::{CacheLimits, CacheStats, CachedStore};
pub use virtual_array::{Layer, VirtualArray, VirtualLimits};
pub use virtual_write::{
    SourceOutcome, SourceWriteReport, VirtualWriteLimits, VirtualWriteReport, WritableVirtualArray,
};
mod executor;
mod http;
mod local;
pub use array::{ArraySnapshot, KvArray};
pub use executor::{AsyncStore, Job, Operation, Output};
pub use http::HttpStore;
pub use local::LocalStore;

use std::{
    fmt, io,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Generation(pub u64);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Condition {
    Any,
    Missing,
    Match(Generation),
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteRange {
    All,
    Exact { offset: u64, len: usize },
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectMeta {
    pub generation: Generation,
    pub size: u64,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObjectRead {
    pub meta: ObjectMeta,
    pub bytes: Vec<u8>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ListedObject {
    pub key: String,
    pub meta: ObjectMeta,
}

#[derive(Clone, Copy, Debug)]
pub struct KvLimits {
    pub max_object_bytes: usize,
    pub max_read_bytes: usize,
    pub max_keys: usize,
    pub max_generations_per_key: u64,
    pub max_header_bytes: usize,
    pub max_list_bytes: usize,
}
impl Default for KvLimits {
    fn default() -> Self {
        Self {
            max_object_bytes: 16 << 20,
            max_read_bytes: 16 << 20,
            max_keys: 1024,
            max_generations_per_key: 1024,
            max_header_bytes: 8192,
            max_list_bytes: 1 << 20,
        }
    }
}
impl KvLimits {
    pub fn validate(self) -> Result<Self> {
        if self.max_object_bytes == 0
            || self.max_object_bytes > isize::MAX as usize
            || self.max_read_bytes == 0
            || self.max_read_bytes > self.max_object_bytes
            || self.max_keys == 0
            || self.max_keys > 1_000_000
            || self.max_generations_per_key == 0
            || self.max_generations_per_key > 1_000_000
            || !(256..=65536).contains(&self.max_header_bytes)
            || !(1..=64 << 20).contains(&self.max_list_bytes)
        {
            return Err(KvError::Limit("invalid limits"));
        }
        Ok(self)
    }
}

#[derive(Debug)]
pub enum KvError {
    Io(io::Error),
    Invalid(&'static str),
    Limit(&'static str),
    Corrupt(&'static str),
    Missing,
    Conflict { actual: Option<Generation> },
    Range,
    Cancelled,
    Timeout,
    Busy,
    Closed,
    // A mutation may have committed despite an interrupted response. Re-read
    // the generation and apply application-level reconciliation; don't retry blindly.
    OutcomeUnknown,
}
impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for KvError {}
impl From<io::Error> for KvError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}
pub type Result<T> = std::result::Result<T, KvError>;

#[derive(Clone, Debug, Default)]
pub struct Cancellation(Arc<AtomicBool>);
impl Cancellation {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}
#[derive(Clone, Debug)]
pub struct RequestContext {
    pub cancellation: Cancellation,
    deadline: Instant,
    shutdown: Option<Cancellation>,
}
impl RequestContext {
    pub fn new(timeout: Duration) -> Result<Self> {
        if timeout.is_zero() {
            return Err(KvError::Timeout);
        }
        Ok(Self {
            cancellation: Cancellation::default(),
            shutdown: None,
            deadline: Instant::now()
                .checked_add(timeout)
                .ok_or(KvError::Limit("deadline"))?,
        })
    }
    pub fn check(&self) -> Result<()> {
        if self.cancellation.cancelled()
            || self.shutdown.as_ref().is_some_and(Cancellation::cancelled)
        {
            return Err(KvError::Cancelled);
        }
        if Instant::now() >= self.deadline {
            return Err(KvError::Timeout);
        }
        Ok(())
    }
    pub fn remaining(&self) -> Result<Duration> {
        self.check()?;
        Ok(self
            .deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_nanos(1)))
    }
}
pub(crate) fn key_valid(key: &str, allow_empty: bool) -> Result<()> {
    if (!allow_empty && key.is_empty())
        || key.len() > 128
        || !key
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
    {
        return Err(KvError::Invalid("key"));
    }
    Ok(())
}
pub(crate) fn range_checked(range: ByteRange, size: u64, limit: usize) -> Result<(u64, usize)> {
    let (offset, len) = match range {
        ByteRange::All => (
            0,
            usize::try_from(size).map_err(|_| KvError::Limit("read size"))?,
        ),
        ByteRange::Exact { offset, len } => (offset, len),
    };
    if len > limit {
        return Err(KvError::Limit("read size"));
    }
    if offset.checked_add(len as u64).ok_or(KvError::Range)? > size {
        return Err(KvError::Range);
    }
    Ok((offset, len))
}
pub(crate) fn condition_check(condition: Condition, actual: Option<Generation>) -> Result<()> {
    if match condition {
        Condition::Any => true,
        Condition::Missing => actual.is_none(),
        Condition::Match(g) => Some(g) == actual,
    } {
        Ok(())
    } else {
        Err(KvError::Conflict { actual })
    }
}
/// Object-safe backend interface. Context is checked during bounded native I/O.
/// Read matches protect against mixing object generations across range calls.
pub trait KvStore: Send + Sync + 'static {
    fn limits(&self) -> KvLimits;
    fn stat(&self, key: &str, ctx: &RequestContext) -> Result<ObjectMeta>;
    fn read(
        &self,
        key: &str,
        range: ByteRange,
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectRead>;
    fn put(
        &self,
        key: &str,
        data: &[u8],
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectMeta>;
    fn delete(&self, key: &str, condition: Condition, ctx: &RequestContext) -> Result<Generation>;
    fn list(&self, prefix: &str, ctx: &RequestContext) -> Result<Vec<ListedObject>>;
}
