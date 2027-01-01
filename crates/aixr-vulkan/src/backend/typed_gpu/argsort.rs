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
        self.check(&input.storage)?;
        if input.dtype != TypedDType::F32 || axis >= input.shape.len() {
            return Err(Error::InvalidShape(
                "argsort needs contiguous F32 and valid axis".into(),
            ));
        }
        let axis_length = input.shape[axis];
        let inner_stride = input.shape[axis + 1..]
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or(Error::Overflow)?;
        let merge_passes = if axis_length <= 1 {
            0
        } else {
            usize::BITS - (axis_length - 1).leading_zeros()
        };
        let output_bytes =
            memory::f32_buffer_bytes(input.len(), self.info().max_storage_buffer_range)?;
        let scratch_bytes = if input.is_empty() || merge_passes == 0 {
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
        if !input.is_empty() {
            u32::try_from(axis_length).map_err(|_| Error::Overflow)?;
            u32::try_from(inner_stride).map_err(|_| Error::Overflow)?;
            Kernel::ArgsortInit.check_descriptor_limits(&self.ctx)?;
            Kernel::ArgsortMerge.check_descriptor_limits(&self.ctx)?;
            check_dispatch(
                [
                    groups_for(u32::try_from(input.len()).map_err(|_| Error::Overflow)?, 64),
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
            output_bytes: input.logical_bytes(),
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
