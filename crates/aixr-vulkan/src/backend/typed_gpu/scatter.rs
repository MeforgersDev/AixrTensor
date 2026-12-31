//! Immutable deterministic native integer/Bool scatter. Duplicate updates
//! observe original logical order. Native work is explicit O(outputs*indices)
//! rather than an unchecked atomics algorithm. An empty output still executes
//! native index validation when index tuples were supplied.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedScatter {
    Set,
    Add(TypedOverflow),
}
#[derive(Debug, Clone, Copy)]
enum ScatterKind {
    SameRank(usize),
    Nd(usize),
}
struct ScatterPlan {
    word: WordPlan,
    validate_only: bool,
    shape: Vec<usize>,
}
impl ScatterPlan {
    #[allow(clippy::too_many_arguments)]
    fn new(
        gpu: &VulkanBackend,
        base: &[usize],
        ids: &[usize],
        updates: &[usize],
        dtype: TypedDType,
        kind: ScatterKind,
        op: TypedScatter,
        limits: TypedReductionLimits,
    ) -> Result<Self> {
        if dtype.is_float() || matches!(op, TypedScatter::Add(_)) && !dtype.is_integer() {
            return Err(Error::Unsupported(
                "typed scatter supports integer add and integer/Bool set".into(),
            ));
        }
        let (count, ds) = strides(base)?;
        let (index_count, _) = strides(ids)?;
        let (update_count, _) = strides(updates)?;
        let mut params = vec![
            0,
            dtype as u32,
            u32::from(op == TypedScatter::Set),
            match op {
                TypedScatter::Set => TypedOverflow::Wrapping,
                TypedScatter::Add(p) => p,
            } as u32,
            0,
            0,
            0,
            0,
            0,
        ];
        let (expected, queries, terms) = match kind {
            ScatterKind::SameRank(axis) => {
                let shape = gpu.validate_typed_gather(base, ids, axis, dtype, limits)?;
                params[4] = 0;
                params[7] = base.len() as u32;
                params[8] = axis as u32;
                for i in (0..base.len()).rev() {
                    params.extend([ids[i] as u32, ds[i], base[i] as u32]);
                }
                (shape, index_count, base.len() as u64)
            }
            ScatterKind::Nd(batch) => {
                let shape = gpu.validate_typed_gather_nd(base, ids, batch, dtype, limits)?;
                let tuple = ids[ids.len() - 1];
                let queries = &ids[..ids.len() - 1];
                let (query_count, qs) = strides(queries)?;
                let block = if update_count == 0 {
                    0
                } else {
                    strides(&base[batch + tuple..])?.0
                };
                params[4] = 1;
                params[7] = tuple as u32;
                params[8] = batch as u32;
                for i in batch..batch + tuple {
                    params.extend([base[i] as u32, ds[i]]);
                }
                for i in 0..batch {
                    params.extend([base[i] as u32, qs[i], ds[i]]);
                }
                params.push(block as u32);
                (shape, query_count, (tuple + batch + 1) as u64)
            }
        };
        if expected != updates {
            return Err(Error::InvalidShape(
                "typed scatter update shape mismatch".into(),
            ));
        }
        gpu.validate_typed_shape_dtype(updates, dtype)?;
        Kernel::TypedScatter.check_descriptor_limits(&gpu.ctx)?;
        memory::f32_buffer_bytes(params.len(), gpu.info().max_storage_buffer_range)?;
        let validation_only = count == 0 && queries != 0;
        // Native shader scans every query for each destination lane, in
        // row-major order. Limits include each coordinate-addressing step,
        // even if repeated coordinates would permit an unsafe shortcut.
        let lanes = if validation_only { queries } else { count };
        let per_lane = if lanes == 0 {
            0
        } else if validation_only {
            terms
        } else {
            (queries as u64).checked_mul(terms).ok_or(Error::Overflow)?
        };
        let work = (lanes as u64)
            .checked_mul(per_lane)
            .ok_or(Error::Overflow)?;
        for (name, requested, maximum) in [
            (
                "typed scatter terms per lane",
                per_lane,
                limits.max_terms_per_lane,
            ),
            ("typed scatter total terms", work, limits.max_total_terms),
        ] {
            if requested > maximum {
                return Err(Error::Limit {
                    name,
                    requested,
                    maximum,
                });
            }
        }
        params[0] = lanes as u32;
        params[5] = u32::from(validation_only);
        params[6] = queries as u32;
        let shape = if validation_only {
            vec![lanes]
        } else {
            base.to_vec()
        };
        gpu.validate_typed_shape_dtype(
            &shape,
            if validation_only {
                TypedDType::Bool
            } else {
                dtype
            },
        )?;
        Ok(Self {
            word: WordPlan {
                kernel: Kernel::TypedScatter,
                shape,
                elements: lanes,
                params,
                groups: [groups_for(lanes as u32, 64), 1, 1],
            },
            validate_only: validation_only,
            shape: base.to_vec(),
        })
    }
}
impl VulkanBackend {
    #[allow(clippy::too_many_arguments)]
    pub fn validate_typed_scatter(
        &self,
        base: &[usize],
        ids: &[usize],
        updates: &[usize],
        axis: usize,
        dtype: TypedDType,
        op: TypedScatter,
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        Ok(ScatterPlan::new(
            self,
            base,
            ids,
            updates,
            dtype,
            ScatterKind::SameRank(axis),
            op,
            limits,
        )?
        .shape)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn validate_typed_scatter_nd(
        &self,
        base: &[usize],
        ids: &[usize],
        updates: &[usize],
        batch_dims: usize,
        dtype: TypedDType,
        op: TypedScatter,
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        Ok(ScatterPlan::new(
            self,
            base,
            ids,
            updates,
            dtype,
            ScatterKind::Nd(batch_dims),
            op,
            limits,
        )?
        .shape)
    }
    fn execute_scatter(
        &self,
        base: &GpuTypedTensor,
        ids: &GpuTypedTensor,
        updates: &GpuTypedTensor,
        kind: ScatterKind,
        op: TypedScatter,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.binary_types(base, updates)?;
        self.typed_check(ids)?;
        if ids.dtype != TypedDType::I64 {
            return Err(Error::Unsupported(
                "typed scatter requires I64 indices".into(),
            ));
        }
        let plan = ScatterPlan::new(
            self,
            base.shape(),
            ids.shape(),
            updates.shape(),
            base.dtype,
            kind,
            op,
            limits,
        )?;
        if plan.validate_only {
            drop(self.dispatch_typed_extra(
                base,
                ids,
                Some(updates),
                TypedDType::Bool,
                plan.word,
                true,
            )?);
            return Ok(GpuTypedTensor {
                storage: self.empty_or_output(0)?,
                shape: plan.shape,
                dtype: base.dtype,
            });
        }
        // The status word proves all index bounds, plus any checked overflow.
        self.dispatch_typed_extra(base, ids, Some(updates), base.dtype, plan.word, true)
    }
    /// Same-rank scatter. Last logical update wins for Set; Add applies the
    /// explicit overflow policy at every intermediate addition.
    pub fn typed_scatter(
        &self,
        base: &GpuTypedTensor,
        ids: &GpuTypedTensor,
        updates: &GpuTypedTensor,
        axis: usize,
        op: TypedScatter,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.execute_scatter(base, ids, updates, ScatterKind::SameRank(axis), op, limits)
    }
    /// Coordinate scatter with batch prefix and contiguous suffix blocks.
    pub fn typed_scatter_nd(
        &self,
        base: &GpuTypedTensor,
        ids: &GpuTypedTensor,
        updates: &GpuTypedTensor,
        batch_dims: usize,
        op: TypedScatter,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.execute_scatter(base, ids, updates, ScatterKind::Nd(batch_dims), op, limits)
    }
}
