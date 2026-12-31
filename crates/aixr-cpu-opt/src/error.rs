use std::fmt;
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuError {
    Core(aixr_core::Error),
    Shape(String),
    InvalidConfig(String),
    UnsupportedKernel(String),
    Overflow,
    Allocation { elements: usize },
    WorkerSpawn(String),
    WorkerPanic,
    Cancelled,
    InternalShape(String),
}
pub type Result<T> = std::result::Result<T, CpuError>;
impl From<aixr_core::Error> for CpuError {
    fn from(e: aixr_core::Error) -> Self {
        Self::Core(e)
    }
}
impl fmt::Display for CpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(e) => write!(f, "tensor error: {e}"),
            Self::Shape(s) => write!(f, "shape error: {s}"),
            Self::InvalidConfig(s) => write!(f, "invalid configuration: {s}"),
            Self::UnsupportedKernel(s) => write!(f, "unsupported CPU kernel: {s}"),
            Self::Overflow => f.write_str("matrix shape/index arithmetic overflow"),
            Self::Allocation { elements } => {
                write!(f, "could not reserve {elements} output elements")
            }
            Self::WorkerSpawn(e) => write!(f, "could not spawn matrix worker: {e}"),
            Self::WorkerPanic => f.write_str("matrix worker panicked"),
            Self::Cancelled => f.write_str("resident GEMM cancelled"),
            Self::InternalShape(s) => write!(f, "invalid internal matrix slice: {s}"),
        }
    }
}
impl std::error::Error for CpuError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(e) => Some(e),
            _ => None,
        }
    }
}
