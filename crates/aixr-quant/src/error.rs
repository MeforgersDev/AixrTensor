use std::fmt;

/// Quantization errors are distinct from shape, I/O and arithmetic failures
/// in the underlying dense tensor runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    Core(aixr_core::Error),
    InvalidShape(String),
    InvalidGranularity,
    Overflow,
    Allocation {
        elements: usize,
    },
    NonFiniteInput {
        index: usize,
    },
    ScaleOutOfRange {
        row: usize,
        block: usize,
    },
    InvalidScale {
        row: usize,
        block: usize,
    },
    InvalidCode {
        row: usize,
        column: usize,
        code: i8,
    },
    NonzeroPadding {
        row: usize,
        block: usize,
    },
    NonzeroCodeInZeroBlock {
        row: usize,
        column: usize,
    },
    CountMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    IndexOutOfBounds,
    UnsupportedPrecision(String),
    ArithmeticOverflow {
        row: usize,
        output: usize,
    },
    InvalidEncoding(String),
}

pub type Result<T> = std::result::Result<T, QuantError>;

impl From<aixr_core::Error> for QuantError {
    fn from(error: aixr_core::Error) -> Self {
        Self::Core(error)
    }
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(e) => write!(f, "tensor error: {e}"),
            Self::InvalidShape(s) => write!(f, "shape error: {s}"),
            Self::InvalidGranularity => f.write_str("quantization block size must be positive"),
            Self::Overflow => f.write_str("quantized tensor size/index overflow"),
            Self::Allocation { elements } => write!(f, "unable to reserve {elements} elements"),
            Self::NonFiniteInput { index } => write!(f, "nonfinite input at logical index {index}"),
            Self::ScaleOutOfRange { row, block } => {
                write!(f, "scale outside F32 range at row {row}, block {block}")
            }
            Self::InvalidScale { row, block } => {
                write!(f, "invalid scale at row {row}, block {block}")
            }
            Self::InvalidCode { row, column, code } => {
                write!(f, "invalid code {code} at row {row}, column {column}")
            }
            Self::NonzeroPadding { row, block } => write!(
                f,
                "nonzero Q4 high padding nibble at row {row}, block {block}"
            ),
            Self::NonzeroCodeInZeroBlock { row, column } => write!(
                f,
                "nonzero code in zero-scale block at row {row}, column {column}"
            ),
            Self::CountMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field} count {actual} differs from required {expected}"),
            Self::IndexOutOfBounds => f.write_str("quantized index out of bounds"),
            Self::UnsupportedPrecision(s) => write!(f, "unsupported precision: {s}"),
            Self::ArithmeticOverflow { row, output } => write!(
                f,
                "nonfinite accumulation at input row {row}, output {output}"
            ),
            Self::InvalidEncoding(s) => write!(f, "invalid quantized encoding: {s}"),
        }
    }
}
impl std::error::Error for QuantError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(e) => Some(e),
            _ => None,
        }
    }
}
