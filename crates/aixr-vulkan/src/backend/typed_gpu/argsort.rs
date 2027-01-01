//! Stable arbitrary-axis native F32 argsort. Ping-pong merge planes store
//! U32 indices, not copied/sorted data. NaNs are last in both directions,
//! signed zeros are ordered -0 before +0 ascending and reversed descending,
//! equal keys retain original axis order.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArgsortPlan {
    pub axis: usize,
    pub axis_length: usize,
    pub inner_stride: usize,
    pub merge_passes: u32,
    pub scratch_bytes: u64,
    pub output_bytes: u64,
}
#[derive(Debug)]
pub struct ArgsortResult {
    pub indices: GpuTypedTensor,
    pub plan: ArgsortPlan,
}

impl VulkanBackend {
    pub fn plan_f32_argsort(
        &self,
        input: &GpuTypedTensor,
        axis: usize,
        max_scratch_bytes: u64,
    ) -> Result<ArgsortPlan> {
        if input.dtype != TypedDType::F32 {
            return Err(Error::InvalidShape("argsort needs contiguous F32".into()));
        }
        self.plan_numeric_argsort(input, axis, max_scratch_bytes)
    }

    fn plan_numeric_argsort(
        &self,
        input: &GpuTypedTensor,
        axis: usize,
        max_scratch_bytes: u64,
    ) -> Result<ArgsortPlan> {
        self.typed_check(input)?;
        self.plan_sort_shape(input.shape(), input.dtype, axis, max_scratch_bytes)
    }

    fn plan_sort_shape(
        &self,
        shape: &[usize],
        dtype: TypedDType,
        axis: usize,
        max_scratch_bytes: u64,
    ) -> Result<ArgsortPlan> {
        if dtype == TypedDType::Bool || axis >= shape.len() {
            return Err(Error::InvalidShape(
                "numeric argsort needs numeric input and valid axis".into(),
            ));
        }
        let elements = self.validate_typed_shape_dtype(shape, dtype)?;
        u32::try_from(dtype.resident_words(elements)?).map_err(|_| Error::Overflow)?;
        let axis_length = shape[axis];
        let inner_stride = shape[axis + 1..]
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or(Error::Overflow)?;
        let merge_passes = if axis_length <= 1 {
            0
        } else {
            usize::BITS - (axis_length - 1).leading_zeros()
        };
        memory::f32_buffer_bytes(elements, self.info().max_storage_buffer_range)?;
        let output_bytes = (elements as u64).checked_mul(4).ok_or(Error::Overflow)?;
        let scratch_bytes = if elements == 0 || merge_passes == 0 {
            0
        } else {
            output_bytes
        };
        if scratch_bytes > max_scratch_bytes {
            return Err(Error::Limit {
                name: "argsort scratch bytes",
                requested: scratch_bytes,
                maximum: max_scratch_bytes,
            });
        }
        if elements != 0 {
            u32::try_from(axis_length).map_err(|_| Error::Overflow)?;
            u32::try_from(inner_stride).map_err(|_| Error::Overflow)?;
            Kernel::ArgsortInit.check_descriptor_limits(&self.ctx)?;
            Kernel::ArgsortMerge.check_descriptor_limits(&self.ctx)?;
            check_dispatch(
                [
                    groups_for(u32::try_from(elements).map_err(|_| Error::Overflow)?, 64),
                    1,
                    1,
                ],
                self.info().max_compute_work_group_count,
            )?;
        }
        Ok(ArgsortPlan {
            axis,
            axis_length,
            inner_stride,
            merge_passes,
            scratch_bytes,
            output_bytes,
        })
    }

    /// Native full-axis stable sort, ascending or descending. Actual device
    /// merge passes use one scratch plane plus output and no host count
    /// readback. Work is O(N log²(axis)) with O(N) resident index scratch.
    pub fn f32_argsort(
        &self,
        input: &GpuTypedTensor,
        axis: usize,
        descending: bool,
        max_scratch_bytes: u64,
    ) -> Result<ArgsortResult> {
        let plan = self.plan_f32_argsort(input, axis, max_scratch_bytes)?;
        self.sort_indices(input, plan, descending, false)
    }

    fn sort_indices(
        &self,
        input: &GpuTypedTensor,
        plan: ArgsortPlan,
        descending: bool,
        equal_zero: bool,
    ) -> Result<ArgsortResult> {
        let mut current = self.empty_or_output(input.len())?;
        if !input.is_empty() {
            let count = u32::try_from(input.len()).map_err(|_| Error::Overflow)?;
            let groups = [groups_for(count, 64), 1, 1];
            let mut params = [
                count,
                plan.axis_length as u32,
                plan.inner_stride as u32,
                1,
                u32::from(descending),
                input.dtype as u32,
                u32::from(equal_zero),
            ];
            self.dispatch_allocations(
                Kernel::ArgsortInit,
                &[&input.storage.allocation, &input.storage.allocation],
                &current,
                &params,
                groups,
            )?;
            if plan.merge_passes > 0 {
                let mut scratch = self.empty_or_output(input.len())?;
                for pass in 0..plan.merge_passes {
                    params[3] = 1u32.checked_shl(pass).ok_or(Error::Overflow)?;
                    self.dispatch_allocations(
                        Kernel::ArgsortMerge,
                        &[&input.storage.allocation, &current.allocation],
                        &scratch,
                        &params,
                        groups,
                    )?;
                    std::mem::swap(&mut current, &mut scratch);
                }
            }
        }
        Ok(ArgsortResult {
            indices: GpuTypedTensor {
                storage: current,
                shape: input.shape.clone(),
                dtype: TypedDType::U32,
            },
            plan,
        })
    }
}

/// A complete paired native TopK output, with I64 indices and unchanged
/// numeric dtype. Sort planes are transient; the returned buffers retain
/// only their K-axis logical payloads.
#[derive(Debug)]
pub struct TopKResult {
    pub values: GpuTypedTensor,
    pub indices: GpuTypedTensor,
    pub plan: TopKPlan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKPlan {
    pub sort: ArgsortPlan,
    pub output_shape: Vec<usize>,
    pub scratch_bytes: u64,
    pub value_bytes: u64,
    pub index_bytes: u64,
}

impl VulkanBackend {
    pub fn plan_typed_topk(
        &self,
        input: &GpuTypedTensor,
        axis: usize,
        k: usize,
        max_scratch_bytes: u64,
    ) -> Result<TopKPlan> {
        self.typed_check(input)?;
        self.validate_typed_topk(input.shape(), input.dtype, axis, k, max_scratch_bytes)
    }

    /// Metadata-only admission for callers that must reject before upload.
    pub fn validate_typed_topk(
        &self,
        shape: &[usize],
        dtype: TypedDType,
        axis: usize,
        k: usize,
        max_scratch_bytes: u64,
    ) -> Result<TopKPlan> {
        let sort = self.plan_sort_shape(shape, dtype, axis, max_scratch_bytes)?;
        if k == 0 || k > sort.axis_length {
            return Err(Error::InvalidShape("TopK K outside axis".into()));
        }
        let mut output_shape = shape.to_vec();
        output_shape[axis] = k;
        let n = self.validate_typed_shape_dtype(&output_shape, dtype)?;
        self.validate_typed_shape_dtype(&output_shape, TypedDType::I64)?;
        u32::try_from(dtype.resident_words(n)?).map_err(|_| Error::Overflow)?;
        u32::try_from(TypedDType::I64.resident_words(n)?).map_err(|_| Error::Overflow)?;
        let scratch_bytes = sort
            .scratch_bytes
            .checked_add(sort.output_bytes)
            .ok_or(Error::Overflow)?;
        if scratch_bytes > max_scratch_bytes {
            return Err(Error::Limit {
                name: "TopK resident permutation scratch",
                requested: scratch_bytes,
                maximum: max_scratch_bytes,
            });
        }
        if n != 0 {
            Kernel::TopKSelect.check_descriptor_limits(&self.ctx)?;
            memory::f32_buffer_bytes(7, self.info().max_storage_buffer_range)?;
        }
        Ok(TopKPlan {
            sort,
            output_shape,
            scratch_bytes,
            value_bytes: dtype.resident_bytes_for(n)?,
            index_bytes: TypedDType::I64.resident_bytes_for(n)?,
        })
    }

    /// Deterministic native TopK for numeric typed tensors, ascending or
    /// descending. Always sorted; this is also a legal ONNX sorted=false
    /// result. Equal numeric signed zeros share the original-index tie;
    /// NaN payloads are preserved and NaNs rank after ordered values.
    /// No host materialization, index readback or CPU arithmetic.
    pub fn typed_topk(
        &self,
        input: &GpuTypedTensor,
        axis: usize,
        k: usize,
        largest: bool,
        max_scratch_bytes: u64,
    ) -> Result<TopKResult> {
        let plan = self.plan_typed_topk(input, axis, k, max_scratch_bytes)?;
        let n = strides(&plan.output_shape)?.0;
        // Allocate both outputs before starting device work. Exact output
        // and merge caps above are checked even if device allocation fails.
        let values = self.empty_or_output(input.dtype.resident_words(n)?)?;
        let indices = self.empty_or_output(TypedDType::I64.resident_words(n)?)?;
        if n != 0 {
            let sorted = self.sort_indices(input, plan.sort, largest, true)?;
            let width = input.dtype.logical_element_bytes() as u32;
            let mut params = [
                n as u32,
                plan.sort.axis_length as u32,
                k as u32,
                plan.sort.inner_stride as u32,
                width,
                0,
            ];
            let value_lanes = if width < 4 {
                n.div_ceil((4 / width) as usize)
            } else {
                n
            };
            self.dispatch_allocations(
                Kernel::TopKSelect,
                &[
                    &input.storage.allocation,
                    &sorted.indices.storage.allocation,
                ],
                &values,
                &params,
                [groups_for(value_lanes as u32, 64), 1, 1],
            )?;
            params[5] = 1;
            self.dispatch_allocations(
                Kernel::TopKSelect,
                &[
                    &input.storage.allocation,
                    &sorted.indices.storage.allocation,
                ],
                &indices,
                &params,
                [groups_for(n as u32, 64), 1, 1],
            )?;
        }
        Ok(TopKResult {
            values: GpuTypedTensor {
                storage: values,
                shape: plan.output_shape.clone(),
                dtype: input.dtype,
            },
            indices: GpuTypedTensor {
                storage: indices,
                shape: plan.output_shape.clone(),
                dtype: TypedDType::I64,
            },
            plan,
        })
    }
}
