use ash::vk;
use std::{error, fmt};

pub type Result<T> = std::result::Result<T, Error>;

/// Explicit backend errors. No error triggers an implicit CPU fallback.
#[derive(Debug, Clone)]
pub enum Error {
    Loader(String),
    Unsupported(String),
    DeviceNotFound {
        requested: usize,
        available: usize,
    },
    DeviceKindMismatch(String),
    InvalidAdapterUuid,
    AdapterUuidNotFound([u8; vk::UUID_SIZE]),
    AmbiguousAdapterUuid([u8; vk::UUID_SIZE]),
    AdapterUuidMismatch {
        index: usize,
        expected: [u8; vk::UUID_SIZE],
        actual: [u8; vk::UUID_SIZE],
    },
    InvalidShape(String),
    ForeignBuffer,
    ForeignEvent,
    UnknownEvent,
    AsyncPending,
    AsyncCancelled,
    AsyncEventKindMismatch,
    TransferPathMismatch,
    IndexOutOfBounds {
        extent: usize,
    },
    NonFinite {
        operation: &'static str,
    },
    Overflow,
    /// Native checked integer arithmetic could not be represented.
    TypedIntegerOverflow,
    /// Native typed division or remainder has a zero divisor.
    TypedZeroDivisor,
    Limit {
        name: &'static str,
        requested: u64,
        maximum: u64,
    },
    NoMemoryType {
        required: vk::MemoryPropertyFlags,
        type_bits: u32,
    },
    Vulkan {
        operation: &'static str,
        code: vk::Result,
    },
    InvalidShader(String),
    UnusableDevice,
    Internal(String),
}

impl Error {
    pub(crate) fn vk(operation: &'static str, code: vk::Result) -> Self {
        Self::Vulkan { operation, code }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loader(message) => write!(f,"Vulkan loader unavailable: {message}"),
            Self::Unsupported(message) => write!(f,"unsupported Vulkan capability: {message}"),
            Self::DeviceNotFound{requested, available} => write!(f,"Vulkan adapter {requested} not found ({available} available)"),
            Self::DeviceKindMismatch(message) => write!(f,"Vulkan adapter policy rejected: {message}"),
            Self::InvalidAdapterUuid => write!(f,"zero adapter UUID cannot establish device identity"),
            Self::AdapterUuidNotFound(uuid) => write!(f,"Vulkan adapter UUID {uuid:02x?} not found"),
            Self::AmbiguousAdapterUuid(uuid) => write!(f,"Vulkan adapter UUID {uuid:02x?} matches multiple native devices"),
            Self::AdapterUuidMismatch { index, expected, actual } => write!(f,"Vulkan adapter {index} UUID mismatch: expected {expected:02x?}, actual {actual:02x?}"),
            Self::InvalidShape(message) => write!(f,"invalid Vulkan operation shape: {message}"),
            Self::ForeignBuffer => write!(f,"buffer belongs to another Vulkan device context"),
            Self::ForeignEvent => write!(f,"event belongs to another native async execution"),
            Self::UnknownEvent => write!(f,"native async event released or unknown"),
            Self::AsyncPending => write!(f,"native async event is still in flight"),
            Self::AsyncCancelled => write!(f,"native async result discarded by cancellation"),
            Self::AsyncEventKindMismatch => write!(f,"native async event has a different result type"),
            Self::TransferPathMismatch => write!(f,"explicit transfer path cannot be used for this session relationship"),
            Self::IndexOutOfBounds { extent } => write!(f,"Vulkan index exceeds axis extent {extent}"),
            Self::NonFinite { operation } => write!(f,"non-finite Vulkan value in {operation}"),
            Self::Overflow => write!(f,"Vulkan size or index arithmetic overflow"),
            Self::TypedIntegerOverflow => write!(f,"checked Vulkan integer arithmetic overflow"),
            Self::TypedZeroDivisor => write!(f,"Vulkan integer division or remainder by zero"),
            Self::Limit{name,requested,maximum} => write!(f,"Vulkan {name} limit exceeded: requested {requested}, maximum {maximum}"),
            Self::NoMemoryType{required,type_bits} => write!(f,"no compatible Vulkan memory type (required {required:?}, allowed mask {type_bits:#x})"),
            Self::Vulkan{operation,code} => write!(f,"{operation}: {code:?}"),
            Self::InvalidShader(message) => write!(f,"invalid bundled SPIR-V: {message}"),
            Self::UnusableDevice => write!(f,"Vulkan device is no longer usable"),
            Self::Internal(message) => write!(f,"Vulkan backend internal error: {message}"),
        }
    }
}
impl error::Error for Error {}
