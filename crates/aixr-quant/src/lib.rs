//! Native symmetric weight quantization and fused matrix products.
//!
//! Q8 encodes [-127, 127] in signed bytes; Q4 encodes [-7, 7] in
//! two's-complement nibbles, low nibble first. Every row/block is byte
//! aligned, and unused high nibbles are zero. Scales are finite nonnegative
//! F32, rounded upward during quantization to avoid endpoint saturation.
//! The zero block has scale +0 and zero codes.
//!
//! Fused matrix multiplication decodes individual weights during native
//! F32/F64 accumulation. It never materializes a dense dequantized weight
//! matrix. Weight rows represent output features, so an input [...,K]
//! times weights [N,K] produces [...,N]. No offload or external runtime.

mod error;
mod format;
mod fused;
mod layout;
mod packed;
mod report;
mod wire;

pub use error::{QuantError, Result};
pub use format::{Granularity, QuantFormat};
pub use fused::Accumulation;
pub use packed::{BlockView, PackedWeights};
pub use report::{ErrorReport, StorageReport};
pub use wire::WireLimits;

fn reserved<T>(len: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|_| QuantError::Allocation { elements: len })?;
    Ok(result)
}

fn filled<T: Copy>(len: usize, value: T) -> Result<Vec<T>> {
    let mut result = reserved(len)?;
    result.resize(len, value);
    Ok(result)
}
