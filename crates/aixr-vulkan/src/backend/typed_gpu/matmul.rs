//! Independent native integer matrix/vector contraction. The
//! checked/saturating/wrapping policy applies to each product and each
//! ascending-K accumulation. Explicit widened output uses native I64/U64
//! target arithmetic, with every <=32-bit input product exact before addition.
use super::*;

struct MatmulPlan {
    word: WordPlan,
    total_terms: u64,
}

/// Physical output/accumulator width is never an implicit promotion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedMatmulAccumulator {
    SameWidth,
    WidenTo64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedMatmulAlgorithm {
    EmptyOutput,
    ScalarLane,
    Tile8x8,
}

fn accumulator_dtype(input: TypedDType, mode: TypedMatmulAccumulator) -> Result<TypedDType> {
    if !input.is_integer() {
        return Err(Error::Unsupported(
            "typed matmul requires integer dtype".into(),
        ));
    }
    match mode {
        TypedMatmulAccumulator::SameWidth => Ok(input),
        TypedMatmulAccumulator::WidenTo64 => match input {
            TypedDType::I8 | TypedDType::I16 | TypedDType::I32 => Ok(TypedDType::I64),
            TypedDType::U8 | TypedDType::U16 | TypedDType::U32 => Ok(TypedDType::U64),
            _ => Err(Error::Unsupported(
                "widened matmul requires <=32-bit integer input".into(),
            )),
        },
    }
}

impl MatmulPlan {
    fn new(
        a: &[usize],
        b: &[usize],
        dtype: TypedDType,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
    ) -> Result<Self> {
        if !dtype.is_integer() {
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
        output: TypedDType,
        force_scalar: bool,
    ) -> Result<TypedMatmulAlgorithm> {
        gpu.validate_typed_shape_dtype(a, dtype)?;
        gpu.validate_typed_shape_dtype(b, dtype)?;
        gpu.validate_typed_shape_dtype(&self.word.shape, output)?;
        if output.is_wide() {
            self.word.kernel = Kernel::TypedTiledMatmul64;
            self.word.params.insert(8, output as u32);
        }
        if self.word.elements != 0 {
            memory::f32_buffer_bytes(self.word.params.len(), gpu.info().max_storage_buffer_range)?;
            let m = self.word.params[5];
            let n = self.word.params[6];
            let k = self.word.params[7];
            let batches = self.word.elements as u32 / m / n;
            let tiled = [groups_for(n, 8), groups_for(m, 8), batches];
            if !force_scalar
                && m >= 8
                && n >= 8
                && k >= 8
                && gpu.info().max_compute_shared_memory_size
                    >= if output.is_wide() { 1024 } else { 512 }
                && gpu.info().max_compute_work_group_size[0] >= 8
                && gpu.info().max_compute_work_group_size[1] >= 8
                && gpu.info().max_compute_work_group_invocations >= 64
                && check_dispatch(tiled, gpu.info().max_compute_work_group_count).is_ok()
            {
                self.word.params[1] = 24;
                self.word.groups = tiled;
            }
            check_dispatch(self.word.groups, gpu.info().max_compute_work_group_count)?;
            self.word.kernel.check_descriptor_limits(&gpu.ctx)?;
            return Ok(if self.word.params[1] == 24 {
                TypedMatmulAlgorithm::Tile8x8
            } else {
                TypedMatmulAlgorithm::ScalarLane
            });
        }
        Ok(TypedMatmulAlgorithm::EmptyOutput)
    }
}
impl VulkanBackend {
    // Share the selected same-width algorithm and parameter encoding with
    // the signed native-fence executor, rather than reconstructing shaders
    // with a divergent capability or tile rule.
    pub(in crate::backend) fn typed_fence_matmul_plan(
        &self,
        a: &[usize],
        b: &[usize],
        dtype: TypedDType,
        policy: TypedOverflow,
    ) -> Result<(WordPlan, bool)> {
        let mut plan = MatmulPlan::new(a, b, dtype, policy, TypedReductionLimits::default())?;
        plan.device_check(self, a, b, dtype, dtype, false)?;
        let validate = policy == TypedOverflow::Checked && plan.total_terms != 0;
        Ok((plan.word, validate))
    }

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
        plan.device_check(self, a, b, dtype, dtype, false)?;
        Ok((plan.word.shape, plan.total_terms))
    }
    /// Native integer vector/matrix and N-D batch-broadcast matmul. Each
    /// invocation owns exactly one output, while K-order is strictly serial.
    /// A capability-gated shared 8x8 tile is selected for nontrivial integer matrices;
    /// smaller shapes use a scalar lane kernel. No matrix-core speed claim.
    pub fn typed_matmul(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.typed_matmul_with_accumulator(
            a,
            b,
            policy,
            limits,
            TypedMatmulAccumulator::SameWidth,
            false,
        )
        .map(|(value, _)| value)
    }

    /// Preflight explicit widened result metadata without allocating native
    /// buffers. The input dtype must be an integer, and widening is only
    /// available where an exact 64-bit product exists.
    pub fn validate_typed_matmul_accumulator(
        &self,
        a: &[usize],
        b: &[usize],
        dtype: TypedDType,
        limits: TypedReductionLimits,
        accumulator: TypedMatmulAccumulator,
    ) -> Result<(Vec<usize>, TypedDType, u64)> {
        let output = accumulator_dtype(dtype, accumulator)?;
        let mut plan = MatmulPlan::new(a, b, dtype, TypedOverflow::Checked, limits)?;
        plan.device_check(self, a, b, dtype, output, false)?;
        Ok((plan.word.shape, output, plan.total_terms))
    }

    /// Explicit same-width or widened (I64/U64) result and accumulation.
    /// Each product and addition is evaluated in the requested target
    /// integer domain, with exactly the original K order for every output.
    /// force_scalar is for same-input diagnostics and comparison.
    pub fn typed_matmul_with_accumulator(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
        accumulator: TypedMatmulAccumulator,
        force_scalar: bool,
    ) -> Result<(GpuTypedTensor, TypedMatmulAlgorithm)> {
        self.binary_types(a, b)?;
        let output = accumulator_dtype(a.dtype, accumulator)?;
        let mut plan = MatmulPlan::new(a.shape(), b.shape(), a.dtype, policy, limits)?;
        let algorithm =
            plan.device_check(self, a.shape(), b.shape(), a.dtype, output, force_scalar)?;
        Ok((
            self.dispatch_typed(
                a,
                b,
                output,
                plan.word,
                policy == TypedOverflow::Checked && plan.total_terms != 0,
            )?,
            algorithm,
        ))
    }
}
