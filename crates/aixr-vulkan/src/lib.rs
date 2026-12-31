//! Native Vulkan compute for AixrTensor. No external tensor engine or CPU
//! fallback is used. This initial backend provides synchronous, contiguous
//! F32 device buffers, elementwise arithmetic, tiled rank-2 matmul and fused
//! row bias/ReLU. Device capabilities are enumerated from the Vulkan driver.

mod backend;
mod context;
mod error;
mod instance;
mod memory;
mod pipeline;

pub use backend::{BinaryOp, ExecutionStats, UnaryOp, VulkanBackend};
pub use error::{Error, Result};
pub use instance::{enumerate_devices, AdapterKind, AdapterPolicy, DeviceInfo, MemoryHeap};
pub use memory::GpuBuffer;
