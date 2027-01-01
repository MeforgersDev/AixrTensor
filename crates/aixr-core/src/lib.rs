//! Native CPU tensor primitives.
//!
//! Tensors are immutable, typed handles to shared host storage. Layouts describe
//! logical indexing independently of storage. All public view constructors
//! check shape, stride, offset and storage bounds before creating a handle.
//! Numerical operations are implemented in [ops].
mod dtype;
mod error;
mod layout;
mod tensor;

pub mod eager_capture;
pub mod functionalize;
pub mod ops;

pub use dtype::{DType, DeviceId};
pub use error::{Error, Result};
pub use layout::{Layout, LogicalOffsets, MAX_RANK};
pub use tensor::Tensor;
