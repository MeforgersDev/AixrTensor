//! AixrTensor topology-aware planning foundations. Estimates are not executions.
//! All planner time units are integer nanoseconds, memory units are bytes.
pub mod memory;
pub mod oracle;
pub mod replicas;
pub mod schedule;
pub mod topology;

use std::fmt;

/// Distinct from an execution-backend handle: identifiers in this plan's topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Invalid(String),
    Overflow,
    MissingDevice(DeviceId),
    Unsupported(String),
    OutOfBudget {
        device: DeviceId,
        requested: u64,
        available: u64,
    },
    NoRoute {
        from: DeviceId,
        to: DeviceId,
    },
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(s) => write!(f, "invalid plan: {s}"),
            Self::Overflow => write!(f, "planner arithmetic overflow"),
            Self::MissingDevice(id) => write!(f, "unknown device {id:?}"),
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
            Self::OutOfBudget {
                device,
                requested,
                available,
            } => write!(
                f,
                "device {device:?}: requested {requested} bytes, {available} available"
            ),
            Self::NoRoute { from, to } => write!(f, "no eligible route {from:?} -> {to:?}"),
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
pub(crate) fn checked_add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or(Error::Overflow)
}
pub(crate) fn ceil_ratio(n: u128, d: u128) -> Result<u64> {
    if d == 0 {
        return Err(Error::Invalid("zero divisor".into()));
    }
    let q = n / d + u128::from(!n.is_multiple_of(d));
    u64::try_from(q).map_err(|_| Error::Overflow)
}
