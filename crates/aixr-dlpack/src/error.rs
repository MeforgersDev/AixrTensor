use std::fmt;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ErrorKind {
    Null = 1,
    Alignment = 2,
    InvalidRank = 3,
    InvalidShape = 4,
    UnsupportedDevice = 5,
    UnsupportedDType = 6,
    UnsupportedVersion = 7,
    UnsupportedFlags = 8,
    InvalidStride = 9,
    Bounds = 10,
    Overflow = 11,
    Limit = 12,
    Allocation = 13,
    InvalidHandle = 14,
    BufferTooSmall = 15,
    Native = 16,
    Panic = 17,
    InvalidData = 18,
    CopyRequired = 19,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub detail: String,
}
impl Error {
    pub fn new(kind: ErrorKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.detail)
    }
}
impl std::error::Error for Error {}
impl From<aixr_core::Error> for Error {
    fn from(e: aixr_core::Error) -> Self {
        use aixr_core::Error as E;
        let kind = match e {
            E::Overflow => ErrorKind::Overflow,
            E::Allocation(_) => ErrorKind::Allocation,
            E::Shape(_) => ErrorKind::InvalidShape,
            E::Bounds(_) => ErrorKind::Bounds,
            _ => ErrorKind::Native,
        };
        Self::new(kind, e.to_string())
    }
}
impl From<aixr_precision::PrecisionError> for Error {
    fn from(e: aixr_precision::PrecisionError) -> Self {
        Self::new(ErrorKind::Native, e.to_string())
    }
}
pub type Result<T> = std::result::Result<T, Error>;
pub(crate) fn err(k: ErrorKind, s: &str) -> Error {
    Error::new(k, s)
}
