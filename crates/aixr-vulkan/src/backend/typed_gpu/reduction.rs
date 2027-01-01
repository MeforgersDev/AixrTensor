//! Policy-aware native typed reductions. The ordered algorithm observes
//! selected terms in canonical logical row-major order. A workgroup tree
//! is permitted only where regrouping is exactly equivalent.
use super::*;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedReduction {
    Sum = 0,
    Product = 1,
    Min = 2,
    Max = 3,
    All = 4,
    Any = 5,
}
impl TypedReduction {
    fn allowed(self, dtype: TypedDType) -> bool {
        !dtype.is_float() && matches!(self, Self::All | Self::Any) == (dtype == TypedDType::Bool)
    }
    fn may_overflow(self) -> bool {
        matches!(self, Self::Sum | Self::Product)
    }
}

/// Explicit bound on native serial work in a single shader invocation and
/// total scalar term visits. Unlike dispatch shape, lane width alone can
/// produce a very long-running shader; do not silently reassociate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypedReductionLimits {
    pub max_terms_per_lane: u64,
    pub max_total_terms: u64,
}

/// An explicit comparison/control point: require a parallel tree rather
/// than silently execute an order-dependent reduction through one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedReductionPreference {
    Auto,
    Ordered,
    RequireParallel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedReductionAlgorithm {
    IdentityAlias,
    EmptyOutput,
    Ordered,
    ParallelTree,
}

/// Reassociation is proven only for the listed algebraic domains. Checked
/// arithmetic observes intermediate overflow, so arbitrary cancellation or
/// zero factors cannot erase an earlier failure. Signed saturation is
/// generally non-associative. Unsigned saturation is exact: a cap at UMAX
/// commutes with subsequent nonnegative sums and products (including
/// multiplication by zero). Modulo 2^w addition and multiplication form
/// associative operations, and extrema/logical folds are associative.
fn tree_equivalent(dtype: TypedDType, op: TypedReduction, policy: TypedOverflow) -> bool {
    if !op.allowed(dtype) {
        return false;
    }
    if !op.may_overflow() || policy == TypedOverflow::Wrapping {
        return true;
    }
    policy == TypedOverflow::Saturating
        && matches!(
            dtype,
            TypedDType::U8 | TypedDType::U16 | TypedDType::U32 | TypedDType::U64
        )
}
impl Default for TypedReductionLimits {
    fn default() -> Self {
        Self {
            max_terms_per_lane: 65_536,
            max_total_terms: 16_777_216,
        }
    }
}

struct ReductionPlan {
    word: WordPlan,
    terms_per_lane: u32,
    total_terms: u64,
    identity_alias: bool,
}
impl ReductionPlan {
    fn new(
        shape: &[usize],
        dtype: TypedDType,
        axes: &[usize],
        keepdim: bool,
        op: TypedReduction,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
    ) -> Result<Self> {
        if !op.allowed(dtype) {
            return Err(Error::Unsupported(
                "typed reduction operation/dtype combination".into(),
            ));
        }
        let (input_count, input_strides) = strides(shape)?;
        let mut selected = vec![false; shape.len()];
        for &axis in axes {
            if axis >= shape.len() || selected[axis] {
                return Err(Error::InvalidShape(
                    "invalid or duplicate typed reduction axis".into(),
                ));
            }
            selected[axis] = true;
        }
        let out_shape: Vec<_> = shape
            .iter()
            .zip(&selected)
            .filter_map(|(&d, &r)| {
                if r {
                    if keepdim {
                        Some(1)
                    } else {
                        None
                    }
                } else {
                    Some(d)
                }
            })
            .collect();
        let (output_count, _) = strides(&out_shape)?;
        let identity_alias = axes.is_empty();
        let empty_lane = shape.iter().zip(&selected).any(|(&d, &r)| r && d == 0);
        if !identity_alias
            && empty_lane
            && output_count != 0
            && matches!(op, TypedReduction::Min | TypedReduction::Max)
        {
            return Err(Error::InvalidShape(
                "empty integer extrema have no identity".into(),
            ));
        }
        // Unused lanes (empty output) and identity aliases require no term
        // visits. An empty selected dimension has a zero-term identity.
        let terms_per_lane = if identity_alias || output_count == 0 || empty_lane {
            0u32
        } else {
            shape
                .iter()
                .zip(&selected)
                .filter(|(_, r)| **r)
                .try_fold(1u32, |n, (&d, _)| {
                    n.checked_mul(u32::try_from(d).map_err(|_| Error::Overflow)?)
                        .ok_or(Error::Overflow)
                })?
        };
        let total_terms = u64::from(terms_per_lane)
            .checked_mul(output_count as u64)
            .ok_or(Error::Overflow)?;
        if !identity_alias && total_terms != input_count as u64 {
            return Err(Error::Internal(
                "typed reduction term count differs from input".into(),
            ));
        }
        for (name, requested, maximum) in [
            (
                "typed reduction terms per lane",
                u64::from(terms_per_lane),
                limits.max_terms_per_lane,
            ),
            (
                "typed reduction total terms",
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
        let count = u32::try_from(output_count).map_err(|_| Error::Overflow)?;
        let mut params = vec![
            count,
            terms_per_lane,
            op as u32,
            policy as u32,
            dtype as u32,
            shape.len() as u32,
        ];
        if dtype.is_wide() {
            params = vec![
                count,
                if dtype == TypedDType::U64 { 42 } else { 26 },
                terms_per_lane,
                op as u32,
                policy as u32,
                shape.len() as u32,
            ];
        }
        for axis in (0..shape.len()).rev() {
            params.extend([
                shape[axis] as u32,
                input_strides[axis],
                u32::from(selected[axis]),
            ]);
        }
        Ok(Self {
            word: WordPlan {
                kernel: if dtype.is_wide() {
                    Kernel::TypedI64
                } else {
                    Kernel::TypedReduce
                },
                shape: out_shape,
                elements: output_count,
                params,
                groups: [groups_for(count, 64), 1, 1],
            },
            terms_per_lane,
            total_terms,
            identity_alias,
        })
    }
    fn device_check(
        &self,
        gpu: &VulkanBackend,
        input_shape: &[usize],
        dtype: TypedDType,
    ) -> Result<()> {
        gpu.validate_typed_shape_dtype(input_shape, dtype)?;
        gpu.validate_typed_shape_dtype(&self.word.shape, dtype)?;
        if !self.identity_alias && self.word.elements != 0 {
            memory::f32_buffer_bytes(self.word.params.len(), gpu.info().max_storage_buffer_range)?;
            self.word.kernel.check_descriptor_limits(&gpu.ctx)?;
        }
        Ok(())
    }

    fn select_algorithm(
        &mut self,
        gpu: &VulkanBackend,
        dtype: TypedDType,
        op: TypedReduction,
        policy: TypedOverflow,
        preference: TypedReductionPreference,
    ) -> Result<TypedReductionAlgorithm> {
        if self.identity_alias {
            return Ok(TypedReductionAlgorithm::IdentityAlias);
        }
        if self.word.elements == 0 {
            return Ok(TypedReductionAlgorithm::EmptyOutput);
        }
        let equivalent = tree_equivalent(dtype, op, policy);
        let groups = [self.word.elements as u32, 1, 1];
        let kernel = if dtype.is_wide() {
            Kernel::TypedParallelReduce64
        } else {
            Kernel::TypedParallelReduce
        };
        let capable = gpu.info().max_compute_shared_memory_size
            >= if dtype.is_wide() { 512 } else { 256 }
            && gpu.info().max_compute_work_group_invocations >= 64
            && gpu.info().max_compute_work_group_size[0] >= 64
            && check_dispatch(groups, gpu.info().max_compute_work_group_count).is_ok()
            && kernel.check_descriptor_limits(&gpu.ctx).is_ok();
        let parallel = equivalent
            && capable
            && (preference == TypedReductionPreference::RequireParallel
                || (preference == TypedReductionPreference::Auto && self.terms_per_lane >= 128));
        if parallel {
            self.word.kernel = kernel;
            self.word.groups = groups;
            // Both workgroup modules share the same six-word header even
            // when the ordered I64 module uses its special op selector.
            let rank = self.word.params[5];
            self.word.params[..6].copy_from_slice(&[
                self.word.elements as u32,
                self.terms_per_lane,
                op as u32,
                policy as u32,
                dtype as u32,
                rank,
            ]);
            Ok(TypedReductionAlgorithm::ParallelTree)
        } else if preference == TypedReductionPreference::RequireParallel {
            Err(Error::Unsupported(
                if equivalent {
                    "typed reduction workgroup tree unavailable on this adapter"
                } else {
                    "typed reduction policy does not permit reassociation"
                }
                .into(),
            ))
        } else {
            Ok(TypedReductionAlgorithm::Ordered)
        }
    }
}

impl VulkanBackend {
    // Same validated shader path used by synchronous and native-fence DAGs.
    pub(in crate::backend) fn typed_fence_reduce_plan(
        &self,
        shape: &[usize],
        dtype: TypedDType,
        axes: &[usize],
        keepdim: bool,
        op: TypedReduction,
        policy: TypedOverflow,
    ) -> Result<(WordPlan, bool)> {
        let mut plan = ReductionPlan::new(
            shape,
            dtype,
            axes,
            keepdim,
            op,
            policy,
            TypedReductionLimits::default(),
        )?;
        plan.device_check(self, shape, dtype)?;
        plan.select_algorithm(self, dtype, op, policy, TypedReductionPreference::Auto)?;
        let validate =
            plan.terms_per_lane != 0 && op.may_overflow() && policy == TypedOverflow::Checked;
        Ok((plan.word, validate))
    }

    /// Preflight reduction metadata and explicitly limited scalar term visits
    /// without allocating, uploading, or executing any input. Returns the
    /// checked output shape and exact planned logical term visit count.
    pub fn validate_typed_reduction(
        &self,
        shape: &[usize],
        dtype: TypedDType,
        axes: &[usize],
        keepdim: bool,
        op: TypedReduction,
        limits: TypedReductionLimits,
    ) -> Result<(Vec<usize>, u64)> {
        let plan = ReductionPlan::new(
            shape,
            dtype,
            axes,
            keepdim,
            op,
            TypedOverflow::Checked,
            limits,
        )?;
        plan.device_check(self, shape, dtype)?;
        Ok((plan.word.shape, plan.total_terms))
    }

    /// Native integer Sum/Product/Min/Max and Bool All/Any over a checked
    /// set of axes. The default auto selector uses workgroup trees only
    /// where exact policy equivalence is proven. Other cases retain serial
    /// per-lane order.
    /// Empty axes are an immutable alias. Empty reduced lanes have sum/any
    /// identity zero, product/all identity one, and no min/max identity.
    pub fn typed_reduce_axes(
        &self,
        input: &GpuTypedTensor,
        axes: &[usize],
        keepdim: bool,
        op: TypedReduction,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.typed_reduce_axes_with_preference(
            input,
            axes,
            keepdim,
            op,
            policy,
            limits,
            TypedReductionPreference::Auto,
        )
        .map(|(value, _)| value)
    }

    /// Returns the algorithm actually selected, with ordered and required
    /// parallel paths available for same-input correctness/performance tests.
    #[allow(clippy::too_many_arguments)]
    pub fn typed_reduce_axes_with_preference(
        &self,
        input: &GpuTypedTensor,
        axes: &[usize],
        keepdim: bool,
        op: TypedReduction,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
        preference: TypedReductionPreference,
    ) -> Result<(GpuTypedTensor, TypedReductionAlgorithm)> {
        self.typed_check(input)?;
        let mut plan = ReductionPlan::new(
            input.shape(),
            input.dtype,
            axes,
            keepdim,
            op,
            policy,
            limits,
        )?;
        plan.device_check(self, input.shape(), input.dtype)?;
        let algorithm = plan.select_algorithm(self, input.dtype, op, policy, preference)?;
        if plan.identity_alias {
            return Ok((input.clone(), algorithm));
        }
        let check_status =
            plan.terms_per_lane != 0 && op.may_overflow() && policy == TypedOverflow::Checked;
        Ok((
            self.dispatch_typed(input, input, input.dtype, plan.word, check_status)?,
            algorithm,
        ))
    }

    /// Reduce a single axis or all axes (None) using the same deterministic
    /// native execution as typed_reduce_axes. The selected dimensions are
    /// removed; rank-zero tensors remain scalars.
    pub fn typed_reduce(
        &self,
        input: &GpuTypedTensor,
        axis: Option<usize>,
        op: TypedReduction,
        policy: TypedOverflow,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        let axes: Vec<_> = match axis {
            Some(a) => vec![a],
            None => (0..input.shape().len()).collect(),
        };
        self.typed_reduce_axes(input, &axes, false, op, policy, limits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metadata_reduction_bounds_and_empty_identity() {
        let limits = TypedReductionLimits::default();
        let plan = ReductionPlan::new(
            &[2, 3, 4],
            TypedDType::I32,
            &[2, 0],
            true,
            TypedReduction::Sum,
            TypedOverflow::Checked,
            limits,
        )
        .unwrap();
        assert_eq!(plan.word.shape, [1, 3, 1]);
        assert_eq!(plan.terms_per_lane, 8);
        assert_eq!(plan.total_terms, 24);
        assert_eq!(&plan.word.params[6..], [4, 1, 1, 3, 4, 0, 2, 12, 1]);
        let empty = ReductionPlan::new(
            &[2, 0, 3],
            TypedDType::U8,
            &[1],
            false,
            TypedReduction::Product,
            TypedOverflow::Saturating,
            limits,
        )
        .unwrap();
        assert_eq!(empty.word.shape, [2, 3]);
        assert_eq!(empty.terms_per_lane, 0);
        let empty_out = ReductionPlan::new(
            &[2, 0, 3],
            TypedDType::U8,
            &[0],
            false,
            TypedReduction::Max,
            TypedOverflow::Saturating,
            limits,
        )
        .unwrap();
        assert_eq!(empty_out.word.shape, [0, 3]);
        assert_eq!(empty_out.total_terms, 0);
        assert!(ReductionPlan::new(
            &[2, 0, 3],
            TypedDType::U8,
            &[1],
            false,
            TypedReduction::Max,
            TypedOverflow::Checked,
            limits
        )
        .is_err());
        assert!(ReductionPlan::new(
            &[2, 3],
            TypedDType::U8,
            &[1, 1],
            false,
            TypedReduction::Sum,
            TypedOverflow::Checked,
            limits
        )
        .is_err());
        assert!(ReductionPlan::new(
            &[2, 3],
            TypedDType::U8,
            &[2],
            false,
            TypedReduction::Sum,
            TypedOverflow::Checked,
            limits
        )
        .is_err());
        let zero_budget = TypedReductionLimits {
            max_terms_per_lane: 0,
            max_total_terms: 0,
        };
        let identity = ReductionPlan::new(
            &[2, 3],
            TypedDType::Bool,
            &[],
            false,
            TypedReduction::Any,
            TypedOverflow::Wrapping,
            zero_budget,
        )
        .unwrap();
        assert!(identity.identity_alias);
        assert!(ReductionPlan::new(
            &[2, 3],
            TypedDType::Bool,
            &[0],
            false,
            TypedReduction::Any,
            TypedOverflow::Wrapping,
            zero_budget
        )
        .is_err());
        assert!(ReductionPlan::new(
            &[3, 4],
            TypedDType::I32,
            &[0],
            false,
            TypedReduction::Sum,
            TypedOverflow::Checked,
            TypedReductionLimits {
                max_terms_per_lane: 3,
                max_total_terms: 11
            }
        )
        .is_err());
    }
}
