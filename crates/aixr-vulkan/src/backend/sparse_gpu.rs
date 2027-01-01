//! Native immutable sparse matrix storage. CSR and rectangular divisible
//! BSR use canonical sorted per-row block metadata; optional I8 payload
//! retains native packed bytes plus one F32 scale per stored block.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseFormat {
    CsrF32,
    BsrF32,
    BsrI8,
}

#[derive(Debug, Clone, Copy)]
pub enum SparsePayload<'a> {
    F32(&'a [f32]),
    I8PerBlock { codes: &'a [i8], scales: &'a [f32] },
}

#[derive(Debug, Clone, Copy)]
pub struct SparseMatrixSpec<'a> {
    pub shape: [usize; 2],
    pub block_shape: [usize; 2],
    pub row_offsets: &'a [usize],
    pub column_indices: &'a [usize],
    pub payload: SparsePayload<'a>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseWorkLimits {
    /// Each stored scalar is visited once per output column. Explicit zero
    /// blocks are counted too; no branch may evade this work bound.
    pub max_products: u64,
    pub max_output_elements: usize,
}
impl Default for SparseWorkLimits {
    fn default() -> Self {
        Self {
            max_products: 16_777_216,
            max_output_elements: 16_777_216,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SparseLayout {
    shape: [u32; 2],
    block_shape: [u32; 2],
    column_offset: u32,
    blocks: u32,
    value_count: u32,
    format: SparseFormat,
}
impl SparseLayout {
    fn validate(spec: &SparseMatrixSpec<'_>) -> Result<Self> {
        let [rows, columns] = spec.shape;
        let [br, bc] = spec.block_shape;
        if br == 0 || bc == 0 || !rows.is_multiple_of(br) || !columns.is_multiple_of(bc) {
            return Err(Error::InvalidShape(
                "sparse block dimensions must be positive and divide matrix shape".into(),
            ));
        }
        let block_rows = rows / br;
        let block_columns = columns / bc;
        let row_len = block_rows.checked_add(1).ok_or(Error::Overflow)?;
        if spec.row_offsets.len() != row_len
            || spec.row_offsets.first() != Some(&0)
            || spec.row_offsets.last() != Some(&spec.column_indices.len())
        {
            return Err(Error::InvalidShape("sparse block row offsets".into()));
        }
        // Check total addressing before indexing any metadata, including the
        // full dense shape (although it is never allocated in sparse path).
        for extent in [rows, columns, br, bc, row_len, spec.column_indices.len()] {
            u32::try_from(extent).map_err(|_| Error::Overflow)?;
        }
        let meta_len = row_len
            .checked_add(spec.column_indices.len())
            .ok_or(Error::Overflow)?;
        u32::try_from(meta_len).map_err(|_| Error::Overflow)?;
        let block_elements = br.checked_mul(bc).ok_or(Error::Overflow)?;
        let value_count = spec
            .column_indices
            .len()
            .checked_mul(block_elements)
            .ok_or(Error::Overflow)?;
        let value_count = u32::try_from(value_count).map_err(|_| Error::Overflow)?;
        for pair in spec.row_offsets.windows(2) {
            if pair[0] > pair[1] || pair[1] > spec.column_indices.len() {
                return Err(Error::InvalidShape(
                    "nonmonotonic sparse row offsets".into(),
                ));
            }
            let row = &spec.column_indices[pair[0]..pair[1]];
            if row.iter().any(|&col| col >= block_columns) || row.windows(2).any(|v| v[0] >= v[1]) {
                return Err(Error::InvalidShape(
                    "sparse columns must be unique, sorted and within block extent".into(),
                ));
            }
        }
        let format = match spec.payload {
            SparsePayload::F32(values) => {
                if values.len() != value_count as usize {
                    return Err(Error::InvalidShape("sparse F32 payload length".into()));
                }
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(Error::NonFinite {
                        operation: "sparse F32 payload",
                    });
                }
                if br == 1 && bc == 1 {
                    SparseFormat::CsrF32
                } else {
                    SparseFormat::BsrF32
                }
            }
            SparsePayload::I8PerBlock { codes, scales } => {
                if codes.len() != value_count as usize || scales.len() != spec.column_indices.len()
                {
                    return Err(Error::InvalidShape("sparse I8 payload/scale length".into()));
                }
                for (block, &scale) in codes.chunks_exact(block_elements).zip(scales) {
                    if scale.is_sign_negative()
                        || !scale.is_finite()
                        || (scale != 0.0 && !scale.is_normal())
                        || (scale == 0.0 && block.iter().any(|&c| c != 0))
                    {
                        return Err(Error::InvalidShape(
                            "unsupported sparse I8 scale or noncanonical zero block".into(),
                        ));
                    }
                    if block.iter().any(|&c| !(f32::from(c) * scale).is_finite()) {
                        return Err(Error::NonFinite {
                            operation: "sparse I8 decode",
                        });
                    }
                }
                SparseFormat::BsrI8
            }
        };
        Ok(Self {
            shape: [rows as u32, columns as u32],
            block_shape: [br as u32, bc as u32],
            column_offset: row_len as u32,
            blocks: spec.column_indices.len() as u32,
            value_count,
            format,
        })
    }
    fn metadata_words(self) -> usize {
        self.column_offset as usize + self.blocks as usize
    }
    fn payload_words(self) -> usize {
        match self.format {
            SparseFormat::CsrF32 | SparseFormat::BsrF32 => self.value_count as usize,
            SparseFormat::BsrI8 => (self.value_count as usize).div_ceil(4),
        }
    }
    fn scale_words(self) -> usize {
        if self.format == SparseFormat::BsrI8 {
            self.blocks as usize
        } else {
            0
        }
    }
    fn work(self, rhs_len: usize, rhs_columns: usize, limits: SparseWorkLimits) -> Result<usize> {
        let n = u32::try_from(rhs_columns).map_err(|_| Error::Overflow)?;
        let expected = checked_count(self.shape[1], n)?;
        if rhs_len != expected {
            return Err(Error::InvalidShape(format!(
                "sparse RHS length {rhs_len}, expected {expected}"
            )));
        }
        let output = checked_count(self.shape[0], n)?;
        let products = u64::from(self.value_count) * u64::from(n);
        if products > limits.max_products {
            return Err(Error::Limit {
                name: "sparse inner products",
                requested: products,
                maximum: limits.max_products,
            });
        }
        if output > limits.max_output_elements {
            return Err(Error::Limit {
                name: "sparse output elements",
                requested: output as u64,
                maximum: limits.max_output_elements as u64,
            });
        }
        Ok(output)
    }
}

/// Native allocations are immutable, context-scoped, and reference counted.
/// Host metadata is not retained and the compact payload is never expanded.
#[derive(Clone)]
pub struct GpuSparseMatrix {
    layout: SparseLayout,
    metadata: GpuBuffer,
    payload: GpuBuffer,
    scales: GpuBuffer,
}
impl GpuSparseMatrix {
    pub fn shape(&self) -> [usize; 2] {
        self.layout.shape.map(|d| d as usize)
    }
    pub fn block_shape(&self) -> [usize; 2] {
        self.layout.block_shape.map(|d| d as usize)
    }
    pub fn format(&self) -> SparseFormat {
        self.layout.format
    }
    pub fn blocks(&self) -> usize {
        self.layout.blocks as usize
    }
    pub fn stored_scalars(&self) -> usize {
        self.layout.value_count as usize
    }
    pub fn storage_bytes(&self) -> u64 {
        self.metadata.logical_bytes() + self.payload.logical_bytes() + self.scales.logical_bytes()
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.metadata.allocation_bytes()
            + self.payload.allocation_bytes()
            + self.scales.allocation_bytes()
    }
}

impl VulkanBackend {
    fn upload_sparse_words(&self, words: &[u32]) -> Result<GpuBuffer> {
        let output = self.empty_or_output(words.len())?;
        if !words.is_empty() {
            let bytes = output.logical_bytes();
            let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(words)?;
            self.copy_upload(&staging, &output.allocation, bytes)?;
            staging.finish();
            add_counter(&self.stats.tensor_upload_bytes, bytes);
        }
        Ok(output)
    }

    /// Validate metadata/payload allocations before any device work. Strict
    /// canonical format only: duplicate or unordered coordinates, partial
    /// edge blocks, nonfinite values and unsupported formats are not inferred
    /// or normalized by the backend.
    pub fn upload_sparse_matrix(&self, spec: SparseMatrixSpec<'_>) -> Result<GpuSparseMatrix> {
        let layout = SparseLayout::validate(&spec)?;
        Kernel::SparseMatmul.check_descriptor_limits(&self.ctx)?;
        for count in [
            layout.metadata_words(),
            layout.payload_words(),
            layout.scale_words(),
        ] {
            memory::f32_buffer_bytes(count, self.info().max_storage_buffer_range)?;
        }
        let mut metadata = Vec::new();
        metadata
            .try_reserve_exact(layout.metadata_words())
            .map_err(|e| Error::Internal(format!("sparse metadata: {e}")))?;
        metadata.extend(spec.row_offsets.iter().map(|&v| v as u32));
        metadata.extend(spec.column_indices.iter().map(|&v| v as u32));
        let metadata = self.upload_sparse_words(&metadata)?;
        let (payload, scales) = match spec.payload {
            SparsePayload::F32(values) => (self.upload(values)?, self.empty_or_output(0)?),
            SparsePayload::I8PerBlock { codes, scales } => {
                let mut words = Vec::new();
                words
                    .try_reserve_exact(layout.payload_words())
                    .map_err(|e| Error::Internal(format!("sparse packed payload: {e}")))?;
                for chunk in codes.chunks(4) {
                    let mut bytes = [0u8; 4];
                    for (dst, &src) in bytes.iter_mut().zip(chunk) {
                        *dst = src as u8;
                    }
                    words.push(u32::from_le_bytes(bytes));
                }
                (self.upload_sparse_words(&words)?, self.upload(scales)?)
            }
        };
        Ok(GpuSparseMatrix {
            layout,
            metadata,
            payload,
            scales,
        })
    }

    /// Execute A[M,K] sparse x B[K,N] contiguous F32. Ascending block and
    /// in-block column order, separate multiply/add, no dense temporary.
    /// Explicit native finite checks reject invalid input or accumulation.
    pub fn sparse_matmul_buffers(
        &self,
        lhs: &GpuSparseMatrix,
        rhs: &GpuBuffer,
        rhs_columns: usize,
        limits: SparseWorkLimits,
    ) -> Result<GpuBuffer> {
        for buffer in [&lhs.metadata, &lhs.payload, &lhs.scales, rhs] {
            self.check(buffer)?;
        }
        let layout = lhs.layout;
        let count = layout.work(rhs.len(), rhs_columns, limits)?;
        let groups = [groups_for(count as u32, 64), 1, 1];
        memory::f32_buffer_bytes(count, self.info().max_storage_buffer_range)?;
        if count != 0 {
            Kernel::SparseMatmul.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        self.require_finite(rhs, "sparse RHS")?;
        let result = self.empty_or_output(count)?;
        self.dispatch_allocations(
            Kernel::SparseMatmul,
            &[
                &lhs.metadata.allocation,
                &lhs.payload.allocation,
                &lhs.scales.allocation,
                &rhs.allocation,
            ],
            &result,
            &[
                count as u32,
                rhs_columns as u32,
                layout.block_shape[0],
                layout.block_shape[1],
                layout.column_offset,
                u32::from(layout.format == SparseFormat::BsrI8),
            ],
            groups,
        )?;
        self.require_finite(&result, "sparse accumulation")?;
        Ok(result)
    }
}

/// Explicit chain bounds. Peak activations include the caller-owned input
/// (which remains live), preceding intermediate and next output during a
/// synchronous layer. Backend/device ledger also charges metadata, parameters,
/// staging, and finite-check flag buffers separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseSequenceLimits {
    pub max_layers: usize,
    pub max_total_products: u64,
    pub max_peak_activation_elements: usize,
    pub per_layer: SparseWorkLimits,
}
impl Default for SparseSequenceLimits {
    fn default() -> Self {
        Self {
            max_layers: 128,
            max_total_products: 67_108_864,
            max_peak_activation_elements: 16_777_216,
            per_layer: SparseWorkLimits::default(),
        }
    }
}

/// Native immutable resident contraction chain. No per-run weight upload or
/// dense expansion. Each layer's output row extent must equal the next
/// layer's input row extent. Cancelling a command is not supported by this
/// synchronous API; no partial result is returned after native failure.
#[derive(Clone)]
pub struct GpuSparseSequence {
    owner: u64,
    matrices: Vec<GpuSparseMatrix>,
    limits: SparseSequenceLimits,
    resident_payload_bytes: u64,
}
impl GpuSparseSequence {
    pub fn layers(&self) -> usize {
        self.matrices.len()
    }
    pub fn input_rows(&self) -> usize {
        self.matrices[0].shape()[1]
    }
    pub fn output_rows(&self) -> usize {
        self.matrices[self.matrices.len() - 1].shape()[0]
    }
    /// Sum of logical sparse metadata/payload/scale bytes per occurrence.
    /// Aliased repeated matrices may own fewer distinct physical bytes.
    pub fn logical_payload_bytes(&self) -> u64 {
        self.resident_payload_bytes
    }
    pub fn limits(&self) -> SparseSequenceLimits {
        self.limits
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseSequencePreflight {
    pub output_shape: [usize; 2],
    pub logical_products: u64,
    pub peak_activation_elements: usize,
}
impl VulkanBackend {
    /// Prepare distinct or shared native matrices as a validated contraction
    /// chain. All matrices must be owned by this exact logical Vulkan context.
    pub fn prepare_sparse_sequence(
        &self,
        matrices: &[GpuSparseMatrix],
        limits: SparseSequenceLimits,
    ) -> Result<GpuSparseSequence> {
        if matrices.is_empty() {
            return Err(Error::InvalidShape(
                "sparse sequence must have at least one matrix".into(),
            ));
        }
        if limits.max_layers == 0 || limits.max_layers > 4096 {
            return Err(Error::InvalidShape(
                "invalid sparse sequence layer bound".into(),
            ));
        }
        if matrices.len() > limits.max_layers {
            return Err(Error::Limit {
                name: "sparse sequence layer count",
                requested: matrices.len() as u64,
                maximum: limits.max_layers.min(4096) as u64,
            });
        }
        let mut resident_payload_bytes = 0u64;
        for (i, matrix) in matrices.iter().enumerate() {
            for buffer in [&matrix.metadata, &matrix.payload, &matrix.scales] {
                self.check(buffer)?;
            }
            if i > 0 && matrices[i - 1].shape()[0] != matrix.shape()[1] {
                return Err(Error::InvalidShape(format!(
                    "sparse sequence contraction mismatch at layer {i}"
                )));
            }
            resident_payload_bytes = resident_payload_bytes
                .checked_add(matrix.storage_bytes())
                .ok_or(Error::Overflow)?;
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(matrices.len())
            .map_err(|e| Error::Internal(format!("sparse sequence: {e}")))?;
        owned.extend_from_slice(matrices);
        Ok(GpuSparseSequence {
            owner: self.session_id(),
            matrices: owned,
            limits,
            resident_payload_bytes,
        })
    }

    /// Whole-chain shape/work/activation admission before any finite scan,
    /// output allocation or compute dispatch. Physical ledger checks happen
    /// separately at the native allocation boundary.
    pub fn validate_sparse_sequence(
        &self,
        plan: &GpuSparseSequence,
        rhs: &GpuBuffer,
        rhs_columns: usize,
    ) -> Result<SparseSequencePreflight> {
        if plan.owner != self.session_id() {
            return Err(Error::ForeignBuffer);
        }
        self.check(rhs)?;
        let input = rhs.len();
        let mut logical_products = 0u64;
        let mut peak = input;
        let mut prior = input;
        for (i, matrix) in plan.matrices.iter().enumerate() {
            let l = matrix.layout;
            let next = l.work(prior, rhs_columns, plan.limits.per_layer)?;
            memory::f32_buffer_bytes(next, self.info().max_storage_buffer_range)?;
            if next != 0 {
                Kernel::SparseMatmul.check_descriptor_limits(&self.ctx)?;
                check_dispatch(
                    [groups_for(next as u32, 64), 1, 1],
                    self.info().max_compute_work_group_count,
                )?;
            }
            let products = u64::from(l.value_count)
                .checked_mul(rhs_columns as u64)
                .ok_or(Error::Overflow)?;
            logical_products = logical_products
                .checked_add(products)
                .ok_or(Error::Overflow)?;
            let activations = input
                .checked_add(if i == 0 { 0 } else { prior })
                .and_then(|v| v.checked_add(next))
                .ok_or(Error::Overflow)?;
            peak = peak.max(activations);
            prior = next;
        }
        if logical_products > plan.limits.max_total_products {
            return Err(Error::Limit {
                name: "sparse sequence total products",
                requested: logical_products,
                maximum: plan.limits.max_total_products,
            });
        }
        if peak > plan.limits.max_peak_activation_elements {
            return Err(Error::Limit {
                name: "sparse sequence peak activation elements",
                requested: peak as u64,
                maximum: plan.limits.max_peak_activation_elements as u64,
            });
        }
        Ok(SparseSequencePreflight {
            output_shape: [plan.output_rows(), rhs_columns],
            logical_products,
            peak_activation_elements: peak,
        })
    }

    /// Execute all native layers without host materialization. Once a layer's
    /// fence has completed successfully, the previous intermediate is
    /// dropped before allocating the next. Only the final handle is returned.
    pub fn execute_sparse_sequence(
        &self,
        plan: &GpuSparseSequence,
        rhs: &GpuBuffer,
        rhs_columns: usize,
    ) -> Result<(GpuBuffer, SparseSequencePreflight)> {
        let preflight = self.validate_sparse_sequence(plan, rhs, rhs_columns)?;
        let mut prior = None;
        for matrix in &plan.matrices {
            let output = self.sparse_matmul_buffers(
                matrix,
                prior.as_ref().unwrap_or(rhs),
                rhs_columns,
                plan.limits.per_layer,
            )?;
            prior = Some(output);
        }
        Ok((
            prior
                .ok_or_else(|| Error::Internal("validated sparse sequence has no layer".into()))?,
            preflight,
        ))
    }
}
