//! Native GGML wire matrix, checked byte storage and exact F32 projection.
//! Separate from aixr-quant symmetric format: preserves GGML's signed endpoint
//! codes, signed scales, K per-group coefficients and cached Q8K sums.
use super::{add_counter, check_dispatch, checked_count, groups_for, VulkanBackend};
use crate::{
    device_pool::{DeviceKind, DeviceLease},
    memory,
    pipeline::Kernel,
    Error, GpuBuffer, Result,
};
use aixr_gguf::{KBlock, Type};
use aixr_precision::F16;
use ash::vk;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct GgmlWorkLimit {
    pub max_encoded_bytes: usize,
    pub max_logical_elements: usize,
    pub max_dot_terms: usize,
}
impl Default for GgmlWorkLimit {
    fn default() -> Self {
        Self {
            max_encoded_bytes: 1 << 29,
            max_logical_elements: 100_000_000,
            max_dot_terms: 2_000_000_000,
        }
    }
}
#[derive(Clone)]
pub struct GpuGgmlMatrix {
    allocation: Arc<DeviceLease>,
    dtype: Type,
    rows: u32,
    cols: u32,
    row_bytes: u32,
    block: u32,
    block_bytes: u32,
    kind: u32,
    payload: usize,
}
impl GpuGgmlMatrix {
    pub fn dtype(&self) -> Type {
        self.dtype
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.rows as usize, self.cols as usize]
    }
    pub fn encoded_payload_bytes(&self) -> usize {
        self.payload
    }
    pub fn packed_word_bytes(&self) -> usize {
        self.payload.div_ceil(4) * 4
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation.allocation_bytes
    }
}
impl std::fmt::Debug for GpuGgmlMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuGgmlMatrix")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape())
            .field("payload", &self.payload)
            .finish_non_exhaustive()
    }
}
fn kind(dtype: Type) -> Result<u32> {
    Ok(match dtype {
        Type::Q4_0 => 2,
        Type::Q8_0 => 8,
        Type::Q2K => 10,
        Type::Q3K => 11,
        Type::Q4K => 12,
        Type::Q5K => 13,
        Type::Q6K => 14,
        Type::Q8K => 15,
        _ => return Err(Error::Unsupported("GGML packed GPU dtype".into())),
    })
}
impl VulkanBackend {
    /// Retain exact original GGML block bytes, including negative scales,
    /// signed extreme codes and row tails. Padding only at the final word.
    pub fn upload_ggml_matrix(
        &self,
        dtype: Type,
        rows: usize,
        cols: usize,
        bytes: &[u8],
        limits: GgmlWorkLimit,
    ) -> Result<GpuGgmlMatrix> {
        self.check_health()?;
        let kind = kind(dtype)?;
        let (block, block_bytes) = dtype.block();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(block) {
            return Err(Error::InvalidShape("GGML row/block geometry".into()));
        }
        let elements = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        let row_bytes = (cols / block)
            .checked_mul(block_bytes)
            .ok_or(Error::Overflow)?;
        let expected = rows.checked_mul(row_bytes).ok_or(Error::Overflow)?;
        if elements > limits.max_logical_elements || expected > limits.max_encoded_bytes {
            return Err(Error::Limit {
                name: "GGML matrix logical/encoded work",
                requested: expected as u64,
                maximum: limits.max_encoded_bytes as u64,
            });
        }
        if bytes.len() != expected {
            return Err(Error::InvalidShape("GGML encoded payload length".into()));
        }
        let rows = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let cols = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let row_bytes = u32::try_from(row_bytes).map_err(|_| Error::Overflow)?;
        u32::try_from(expected).map_err(|_| Error::Overflow)?;
        let block = u32::try_from(block).map_err(|_| Error::Overflow)?;
        let block_u32 = u32::try_from(block_bytes).map_err(|_| Error::Overflow)?;
        let allocation_size =
            memory::f32_buffer_bytes(expected.div_ceil(4), self.info().max_storage_buffer_range)?;
        if dtype.is_k_quantized() {
            for row in bytes.chunks_exact(block_bytes) {
                let v = KBlock::new(dtype, row)
                    .map_err(|_| Error::InvalidShape("invalid GGML K metadata".into()))?;
                if !v.has_finite_scales() {
                    return Err(Error::NonFinite {
                        operation: "GGML K matrix scales",
                    });
                }
            }
        } else {
            for row in bytes.chunks_exact(block_bytes) {
                if !F16::from_bits(u16::from_le_bytes([row[0], row[1]]))
                    .to_f32()
                    .is_finite()
                {
                    return Err(Error::NonFinite {
                        operation: "GGML matrix scale",
                    });
                }
            }
        }
        Kernel::GgmlPacked.check_descriptor_limits(&self.ctx)?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(expected.div_ceil(4))
            .map_err(|e| Error::Internal(format!("GGML host staging: {e}")))?;
        for tail in bytes.chunks(4) {
            let mut w = [0u8; 4];
            w[..tail.len()].copy_from_slice(tail);
            words.push(u32::from_le_bytes(w));
        }
        let allocation = Arc::new(self.acquire_device(allocation_size, DeviceKind::Tensor)?);
        let mut staging =
            self.acquire_staging(allocation_size, vk::BufferUsageFlags::TRANSFER_SRC)?;
        staging.write_u32(&words)?;
        self.copy_upload(&staging, &allocation, allocation_size)?;
        staging.finish();
        add_counter(&self.stats.tensor_upload_bytes, allocation_size);
        Ok(GpuGgmlMatrix {
            allocation,
            dtype,
            rows,
            cols,
            row_bytes,
            block,
            block_bytes: block_u32,
            kind,
            payload: expected,
        })
    }

    /// Native F32 activation [M,K] × GGML W[N,K]^T. Ordered tiled scalar
    /// accumulators consume code/scales directly from resident byte words.
    pub fn ggml_matmul_buffers(
        &self,
        input: &GpuBuffer,
        matrix: &GpuGgmlMatrix,
        rows: usize,
        limits: GgmlWorkLimit,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        if !Arc::ptr_eq(&matrix.allocation.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        self.check_health()?;
        let m = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let expected = checked_count(m, matrix.cols)?;
        let count = checked_count(m, matrix.rows)?;
        let terms = expected
            .checked_mul(matrix.rows as usize)
            .ok_or(Error::Overflow)?;
        if terms > limits.max_dot_terms
            || count > limits.max_logical_elements
            || expected > limits.max_logical_elements
        {
            return Err(Error::Limit {
                name: "GGML matmul work",
                requested: terms as u64,
                maximum: limits.max_dot_terms as u64,
            });
        }
        if input.len() != expected {
            return Err(Error::InvalidShape("GGML activation len".into()));
        }
        memory::f32_buffer_bytes(count, self.info().max_storage_buffer_range)?;
        let groups = [groups_for(matrix.rows, 8), groups_for(m, 8), 1];
        if count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        self.require_finite(input, "GGML activation")?;
        let output = self.empty_or_output(count)?;
        self.dispatch_allocations(
            Kernel::GgmlPacked,
            &[&input.allocation, &matrix.allocation],
            &output,
            &[
                m,
                matrix.cols,
                matrix.rows,
                matrix.kind,
                matrix.block,
                matrix.block_bytes,
                matrix.row_bytes,
                0,
            ],
            groups,
        )?;
        self.require_finite(&output, "GGML accumulation")?;
        Ok(output)
    }
    /// Native selected-row decode; token embedding never expands the full
    /// resident packed matrix or uploads one-hot activation.
    pub fn ggml_row_buffer(&self, matrix: &GpuGgmlMatrix, row: usize) -> Result<GpuBuffer> {
        self.check_health()?;
        if !Arc::ptr_eq(&matrix.allocation.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        let id = u32::try_from(row).map_err(|_| Error::Overflow)?;
        if id >= matrix.rows {
            return Err(Error::InvalidShape("GGML row index".into()));
        }
        let groups = [groups_for(matrix.cols, 8), 1, 1];
        check_dispatch(groups, self.info().max_compute_work_group_count)?;
        let output = self.empty_or_output(matrix.cols as usize)?;
        // The input binding is unused for the uniform row-select branch.
        self.dispatch_allocations(
            Kernel::GgmlPacked,
            &[&matrix.allocation, &matrix.allocation],
            &output,
            &[
                id,
                matrix.cols,
                matrix.rows,
                matrix.kind,
                matrix.block,
                matrix.block_bytes,
                matrix.row_bytes,
                1,
            ],
            groups,
        )?;
        self.require_finite(&output, "GGML row decode")?;
        Ok(output)
    }
}
