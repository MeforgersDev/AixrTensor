use std::fmt;

/// Errors returned when creating, indexing or computing tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Shape, rank or broadcasting constraints were not satisfied.
    Shape(String),
    /// A requested dtype or dtype combination is invalid.
    DType(String),
    /// An index, slice or storage view exceeds its bounds.
    Bounds(String),
    /// A requested operation or layout is unsupported.
    Unsupported(String),
    /// Checked integer arithmetic could not represent the requested value.
    Overflow,
    /// Invalid operation-specific argument.
    InvalidArgument(String),
    /// The allocator rejected a requested reservation.
    Allocation(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(s) => write!(f, "shape error: {s}"),
            Self::DType(s) => write!(f, "dtype error: {s}"),
            Self::Bounds(s) => write!(f, "bounds error: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
            Self::Overflow => f.write_str("tensor size or index arithmetic overflow"),
            Self::InvalidArgument(s) => write!(f, "invalid argument: {s}"),
            Self::Allocation(s) => write!(f, "allocation failed: {s}"),
        }
    }
}

impl std::error::Error for Error {}
