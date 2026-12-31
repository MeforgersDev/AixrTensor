//! Independent native same-width integer matrix/vector contraction. The
//! checked/saturating/wrapping policy applies to each product and each
//! ascending-K accumulation; no float, widened dot, or reassociation.
use super::*;

struct MatmulPlan {
    word: WordPlan,
    total_terms: u64,
}
impl MatmulPlan {
    fn new(
        a: &[usize],
        b: &[usize],
        dtype: TypedDType,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
    ) -> Result<Self> {
        if dtype == TypedDType::Bool {
            return Err(Error::Unsupported(
                "typed matmul requires integer dtype".into(),
            ));
        }
        let (_, ast) = strides(a)?;
        let (_, bst) = strides(b)?;
        if a.is_empty() || b.is_empty() {
            return Err(Error::InvalidShape(
                "typed matmul requires rank >= 1".into(),
            ));
        }
        let av = a.len() == 1;
        let bv = b.len() == 1;
        let (m, k, ab) = if av {
            (1, a[0], &a[..0])
        } else {
            (a[a.len() - 2], a[a.len() - 1], &a[..a.len() - 2])
        };
        let (bk, n, bb) = if bv {
            (b[0], 1, &b[..0])
        } else {
            (b[b.len() - 2], b[b.len() - 1], &b[..b.len() - 2])
        };
        if k != bk {
            return Err(Error::InvalidShape(
                "typed matmul contraction mismatch".into(),
            ));
        }
        let batch = broadcast_shape(ab, bb)?;
        let mut shape = batch.clone();
        if !av {
            shape.push(m);
        }
        if !bv {
            shape.push(n);
        }
        let (elements, _) = strides(&shape)?;
        // No shader work for empty output. A nonempty output with K=0
        // dispatches native zero accumulation without reading empty inputs.
        let lane_terms = if elements == 0 { 0 } else { k as u64 };
        let total_terms = lane_terms
            .checked_mul(elements as u64)
            .ok_or(Error::Overflow)?;
        for (name, requested, maximum) in [
            (
                "typed matmul terms per lane",
                lane_terms,
                limits.max_terms_per_lane,
            ),
            (
                "typed matmul total terms",
                total_terms,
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
        // Physical row-major batch strides, not per-batch indexes. Align
        // leading axes on the right; singleton axes use zero strides.
        let mut params = vec![
            elements as u32,
            20,
            policy as u32,
            dtype as u32,
            batch.len() as u32,
            m as u32,
            n as u32,
            k as u32,
        ];
        for axis in (0..batch.len()).rev() {
            let ai = axis.checked_sub(batch.len() - ab.len()).map_or(0, |i| {
                if ab[i] == 1 {
                    0
                } else {
                    ast[i]
                }
            });
            let bi = axis.checked_sub(batch.len() - bb.len()).map_or(0, |i| {
                if bb[i] == 1 {
                    0
                } else {
                    bst[i]
                }
            });
            params.extend([batch[axis] as u32, ai, bi]);
        }
        Ok(Self {
            word: WordPlan {
                kernel: dtype.word_kernel(),
                shape,
                elements,
                params,
                groups: [groups_for(elements as u32, 64), 1, 1],
            },
            total_terms,
        })
    }
    fn device_check(
        &mut self,
        gpu: &VulkanBackend,
        a: &[usize],
        b: &[usize],
        dtype: TypedDType,
    ) -> Result<()> {
        gpu.validate_typed_shape_dtype(a, dtype)?;
        gpu.validate_typed_shape_dtype(b, dtype)?;
        gpu.validate_typed_shape_dtype(&self.word.shape, dtype)?;
        if self.word.elements != 0 {
            memory::f32_buffer_bytes(self.word.params.len(), gpu.info().max_storage_buffer_range)?;
            let m = self.word.params[5];
            let n = self.word.params[6];
            let k = self.word.params[7];
            let batches = self.word.elements as u32 / m / n;
            let tiled = [groups_for(n, 8), groups_for(m, 8), batches];
            if dtype != TypedDType::I64
                && m >= 8
                && n >= 8
                && k >= 8
                && gpu.info().max_compute_shared_memory_size >= 512
                && check_dispatch(tiled, gpu.info().max_compute_work_group_count).is_ok()
            {
                self.word.params[1] = 24;
                self.word.groups = tiled;
            }
            check_dispatch(self.word.groups, gpu.info().max_compute_work_group_count)?;
        }
        Ok(())
    }
}
impl VulkanBackend {
    /// Preflight actual shader representation and bounded logical term visits
    /// without allocating any native buffers.
    pub fn validate_typed_matmul(
        &self,
        a: &[usize],
        b: &[usize],
        dtype: TypedDType,
        limits: TypedReductionLimits,
    ) -> Result<(Vec<usize>, u64)> {
        let mut plan = MatmulPlan::new(a, b, dtype, TypedOverflow::Checked, limits)?;
        plan.device_check(self, a, b, dtype)?;
        Ok((plan.word.shape, plan.total_terms))
    }
    /// Native integer vector/matrix and N-D batch-broadcast matmul. Each
    /// invocation owns exactly one output, while K-order is strictly serial.
    /// A capability-gated shared 8x8 tile is selected for nontrivial I32/U8 matrices;
    /// smaller shapes use a scalar lane kernel. No matrix-core speed claim.
    pub fn typed_matmul(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.binary_types(a, b)?;
        let mut plan = MatmulPlan::new(a.shape(), b.shape(), a.dtype, policy, limits)?;
        plan.device_check(self, a.shape(), b.shape(), a.dtype)?;
        self.dispatch_typed(
            a,
            b,
            a.dtype,
            plan.word,
            policy == TypedOverflow::Checked && plan.total_terms != 0,
        )
    }
}
