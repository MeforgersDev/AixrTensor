use std::fmt;

#[derive(Debug)]
pub enum PrecisionError {
    Shape(String),
    DType(String),
    Bounds(String),
    InvalidArgument(String),
    Overflow(&'static str),
    Allocation(String),
    Core(aixr_core::Error),
}

pub type Result<T> = std::result::Result<T, PrecisionError>;

impl fmt::Display for PrecisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(message) => write!(f, "compact shape: {message}"),
            Self::DType(message) => write!(f, "compact dtype: {message}"),
            Self::Bounds(message) => write!(f, "compact bounds: {message}"),
            Self::InvalidArgument(message) => write!(f, "precision argument: {message}"),
            Self::Overflow(context) => write!(f, "precision arithmetic overflow: {context}"),
            Self::Allocation(message) => write!(f, "precision allocation: {message}"),
            Self::Core(error) => write!(f, "tensor core: {error}"),
        }
    }
}

impl std::error::Error for PrecisionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(error) => Some(error),
            _ => None,
        }
    }
}

impl From<aixr_core::Error> for PrecisionError {
    fn from(error: aixr_core::Error) -> Self {
        Self::Core(error)
    }
}

pub(crate) fn mul(a: usize, b: usize, context: &'static str) -> Result<usize> {
    a.checked_mul(b).ok_or(PrecisionError::Overflow(context))
}

pub(crate) fn add(a: usize, b: usize, context: &'static str) -> Result<usize> {
    a.checked_add(b).ok_or(PrecisionError::Overflow(context))
}

pub(crate) fn reserve<T>(elements: usize) -> Result<Vec<T>> {
    let bytes = mul(elements, std::mem::size_of::<T>(), "allocation byte count")?;
    if bytes > isize::MAX as usize {
        return Err(PrecisionError::Overflow("allocation exceeds isize::MAX"));
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(elements)
        .map_err(|e| PrecisionError::Allocation(e.to_string()))?;
    Ok(result)
}
