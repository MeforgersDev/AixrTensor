//! Resident F32 typed graph bridge. A typed lease owns the same Vulkan
//! word-addressed backing as raw native floating kernels; only F32 can enter
//! these kernels. Broadcast/permutation use native remap dispatches.
use super::*;
fn f32_only(a: &GpuTypedTensor) -> Result<()> {
    if a.dtype != TypedDType::F32 {
        return Err(Error::Unsupported(
            "native typed float bridge requires F32".into(),
        ));
    }
    Ok(())
}
struct FloatRows {
    shape: Vec<usize>,
    order: Vec<usize>,
    rows: usize,
    cols: usize,
}
fn rows(shape: &[usize], axes: &[usize], keepdim: bool) -> Result<FloatRows> {
    strides(shape)?;
    let mut selected = vec![false; shape.len()];
    for &a in axes {
        if a >= shape.len() || selected[a] {
            return Err(Error::InvalidShape(
                "invalid or duplicate F32 reduction axis".into(),
            ));
        }
        selected[a] = true;
    }
    let left = (0..shape.len())
        .filter(|&a| !selected[a])
        .collect::<Vec<_>>();
    let right = (0..shape.len())
        .filter(|&a| selected[a])
        .collect::<Vec<_>>();
    let product = |d: &[usize]| -> Result<usize> {
        if d.iter().any(|&i| shape[i] == 0) {
            return Ok(0);
        }
        d.iter().try_fold(1usize, |n, &i| {
            n.checked_mul(shape[i]).ok_or(Error::Overflow)
        })
    };
    let r = product(&left)?;
    let c = product(&right)?;
    let out = shape
        .iter()
        .zip(&selected)
        .filter_map(|(&n, &sel)| {
            if !sel {
                Some(n)
            } else if keepdim {
                Some(1)
            } else {
                None
            }
        })
        .collect();
    Ok(FloatRows {
        shape: out,
        order: left.into_iter().chain(right).collect(),
        rows: r,
        cols: c,
    })
}
impl VulkanBackend {
    /// Checked immutable alias of resident F32 storage. No allocation,
    /// numerical conversion, transfer, or dispatch is performed.
    pub fn typed_f32_buffer(&self, input: &GpuTypedTensor) -> Result<GpuBuffer> {
        self.typed_check(input)?;
        f32_only(input)?;
        Ok(input.storage.clone())
    }

    /// Checked shape metadata for existing same-context F32 storage.
    /// Retains the original device lease without copying its payload.
    pub fn typed_f32_from_buffer(
        &self,
        input: &GpuBuffer,
        shape: &[usize],
    ) -> Result<GpuTypedTensor> {
        self.check(input)?;
        let (elements, _) = strides(shape)?;
        if input.len() != elements {
            return Err(Error::InvalidShape("typed F32 alias shape mismatch".into()));
        }
        Ok(GpuTypedTensor {
            storage: input.clone(),
            shape: shape.to_vec(),
            dtype: TypedDType::F32,
        })
    }

    pub fn validate_typed_f32_binary(
        &self,
        a: &[usize],
        b: &[usize],
        op: BinaryOp,
    ) -> Result<Vec<usize>> {
        if matches!(op, BinaryOp::Equal | BinaryOp::Greater) {
            return Err(Error::Unsupported(
                "typed F32 comparison requires Bool result".into(),
            ));
        }
        self.validate_typed_shape_dtype(a, TypedDType::F32)?;
        self.validate_typed_shape_dtype(b, TypedDType::F32)?;
        let shape = broadcast_shape(a, b)?;
        self.validate_typed_shape_dtype(&shape, TypedDType::F32)?;
        Kernel::Binary.check_descriptor_limits(&self.ctx)?;
        Ok(shape)
    }
    /// No payload copy across host or device domains. Equal-size operands
    /// alias their existing native backing; broadcast uses explicit native
    /// materialization before the existing resident arithmetic kernel.
    pub fn typed_f32_binary(
        &self,
        op: BinaryOp,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        self.typed_check(b)?;
        f32_only(a)?;
        f32_only(b)?;
        let shape = self.validate_typed_f32_binary(a.shape(), b.shape(), op)?;
        let left = if a.shape() == shape {
            a.clone()
        } else {
            self.typed_broadcast(a, &shape)?
        };
        let right = if b.shape() == shape {
            b.clone()
        } else {
            self.typed_broadcast(b, &shape)?
        };
        let storage = self.binary_buffers(op, &left.storage, &right.storage)?;
        Ok(GpuTypedTensor {
            storage,
            shape,
            dtype: TypedDType::F32,
        })
    }
    pub fn validate_typed_f32_unary(&self, shape: &[usize]) -> Result<()> {
        self.validate_typed_shape_dtype(shape, TypedDType::F32)?;
        Kernel::Unary.check_descriptor_limits(&self.ctx)
    }
    pub fn typed_f32_unary(&self, op: UnaryOp, a: &GpuTypedTensor) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        f32_only(a)?;
        self.validate_typed_f32_unary(a.shape())?;
        let storage = self.unary_buffer(op, &a.storage)?;
        Ok(GpuTypedTensor {
            storage,
            shape: a.shape.clone(),
            dtype: TypedDType::F32,
        })
    }
    pub fn validate_typed_f32_reduction(
        &self,
        shape: &[usize],
        axes: &[usize],
        keepdim: bool,
        op: RowReduction,
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        let input = self.validate_typed_shape_dtype(shape, TypedDType::F32)?;
        let r = rows(shape, axes, keepdim)?;
        let output = self.validate_typed_shape_dtype(&r.shape, TypedDType::F32)?;
        if r.rows != output || r.rows.checked_mul(r.cols) != Some(input) {
            return Err(Error::InvalidShape("typed F32 reduction geometry".into()));
        }
        if axes.is_empty() {
            return Ok(r.shape);
        }
        if r.rows != 0 && r.cols == 0 && matches!(op, RowReduction::Min | RowReduction::Max) {
            return Err(Error::InvalidShape("typed F32 empty extrema".into()));
        }
        if r.rows != 0 {
            for (name, requested, maximum) in [
                (
                    "typed F32 reduction terms per lane",
                    r.cols as u64,
                    limits.max_terms_per_lane,
                ),
                (
                    "typed F32 reduction total terms",
                    input as u64,
                    limits.max_total_terms,
                ),
            ] {
                if requested > maximum {
                    return Err(Error::Limit {
                        name,
                        requested,
                        maximum,
                    });
                }
            }
            check_dispatch(
                [u32::try_from(r.rows).map_err(|_| Error::Overflow)?, 1, 1],
                self.info().max_compute_work_group_count,
            )?;
        }
        Kernel::ReduceRows.check_descriptor_limits(&self.ctx)?;
        if !r.order.iter().copied().eq(0..shape.len()) {
            self.validate_typed_permute(shape, &r.order, TypedDType::F32)?;
        }
        Ok(r.shape)
    }
    /// Arbitrary selected axes are moved to the contiguous tail with a
    /// native word permutation. The existing fixed GPU row reduction
    /// executes in that storage. Empty-axis identity is a metadata alias.
    pub fn typed_f32_reduce(
        &self,
        a: &GpuTypedTensor,
        axes: &[usize],
        keepdim: bool,
        op: RowReduction,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        f32_only(a)?;
        let shape = self.validate_typed_f32_reduction(a.shape(), axes, keepdim, op, limits)?;
        if axes.is_empty() {
            return self.typed_reshape(a, &shape);
        }
        let r = rows(a.shape(), axes, keepdim)?;
        let view = if r.order.iter().copied().eq(0..a.shape().len()) {
            a.clone()
        } else {
            self.typed_permute(a, &r.order)?
        };
        let storage = self.reduce_rows_buffer(&view.storage, r.rows, r.cols, op)?;
        Ok(GpuTypedTensor {
            storage,
            shape,
            dtype: TypedDType::F32,
        })
    }
}
