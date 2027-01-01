//! Opt-in reassociated native GEMM. The existing strict ascending-K path
//! remains unchanged. Partial planes are device-local and never read by host.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitKPlan {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
    pub partitions: u32,
    pub scratch_elements: usize,
    pub scratch_bytes: u64,
    pub partial_groups: [u32; 3],
    pub reduction_groups: [u32; 3],
}

#[derive(Debug)]
pub struct SplitKResult {
    pub output: GpuBuffer,
    pub plan: SplitKPlan,
}

impl VulkanBackend {
    /// Check shape, scratch cap, device storage range and both dispatch grids
    /// before allocation. Partition K in balanced disjoint contiguous ranges;
    /// for K=0 one empty partition yields zeros. No silent reassociation
    /// occurs unless caller explicitly chooses this API.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_split_k_matmul(
        &self,
        a: &GpuBuffer,
        b: &GpuBuffer,
        rows: usize,
        inner: usize,
        cols: usize,
        partitions: u32,
        max_scratch_bytes: u64,
    ) -> Result<SplitKPlan> {
        self.check(a)?;
        self.check(b)?;
        let shape = MatmulShape::new(a.len(), b.len(), rows, inner, cols)?;
        if partitions == 0 || partitions > shape.inner.max(1) {
            return Err(Error::InvalidShape(
                "split-K partitions must be within 1..=max(1,K)".into(),
            ));
        }
        let scratch_elements = shape
            .output_count
            .checked_mul(partitions as usize)
            .ok_or(Error::Overflow)?;
        // Shader indices are 32-bit, and both descriptors must fit.
        let scratch_bytes =
            memory::f32_buffer_bytes(scratch_elements, self.info().max_storage_buffer_range)?;
        memory::f32_buffer_bytes(shape.output_count, self.info().max_storage_buffer_range)?;
        if shape.output_count != 0 && scratch_bytes > max_scratch_bytes {
            return Err(Error::Limit {
                name: "split-K scratch bytes",
                requested: scratch_bytes,
                maximum: max_scratch_bytes,
            });
        }
        let partial_groups = [
            groups_for(shape.cols, 8),
            groups_for(shape.rows, 8),
            partitions,
        ];
        let reduction_groups = [
            groups_for(
                u32::try_from(shape.output_count).map_err(|_| Error::Overflow)?,
                64,
            ),
            1,
            1,
        ];
        if shape.output_count != 0 {
            Kernel::SplitKPartial.check_descriptor_limits(&self.ctx)?;
            Kernel::SplitKReduce.check_descriptor_limits(&self.ctx)?;
            check_dispatch(partial_groups, self.info().max_compute_work_group_count)?;
            check_dispatch(reduction_groups, self.info().max_compute_work_group_count)?;
        }
        Ok(SplitKPlan {
            rows,
            inner,
            cols,
            partitions,
            scratch_elements,
            scratch_bytes: if shape.output_count == 0 {
                0
            } else {
                scratch_bytes
            },
            partial_groups,
            reduction_groups,
        })
    }

    /// Real two-stage Vulkan GEMM: tiled partials with Z=partitions, followed
    /// by ordered reduction. Different partition counts may have different
    /// floating point rounding; do not substitute for strict matmul.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_split_k_buffers(
        &self,
        a: &GpuBuffer,
        b: &GpuBuffer,
        rows: usize,
        inner: usize,
        cols: usize,
        partitions: u32,
        max_scratch_bytes: u64,
    ) -> Result<SplitKResult> {
        let plan =
            self.plan_split_k_matmul(a, b, rows, inner, cols, partitions, max_scratch_bytes)?;
        let count = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        let output = self.empty_or_output(count)?;
        if count == 0 {
            return Ok(SplitKResult { output, plan });
        }
        let scratch = self.empty_or_output(plan.scratch_elements)?;
        self.dispatch(
            Kernel::SplitKPartial,
            a,
            b,
            &scratch,
            [rows as u32, inner as u32, cols as u32, partitions],
            plan.partial_groups,
        )?;
        self.dispatch(
            Kernel::SplitKReduce,
            &scratch,
            &scratch,
            &output,
            [count as u32, partitions, 0, 0],
            plan.reduction_groups,
        )?;
        Ok(SplitKResult { output, plan })
    }
}

#[derive(Debug)]
pub struct StreamKResult {
    pub output: GpuBuffer,
    pub plan: SplitKPlan,
    pub persistent_groups: u32,
    pub tile_tasks: u32,
    pub scratch_bytes: u64,
}

impl VulkanBackend {
    /// Persistent native workgroups claim output-tile/K-panel tasks using a
    /// device-local atomic counter. Partial planes are reduced in fixed K
    /// panel order, irrespective of which group claims a task.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_stream_k_buffers(
        &self,
        a: &GpuBuffer,
        b: &GpuBuffer,
        rows: usize,
        inner: usize,
        cols: usize,
        partitions: u32,
        persistent_groups: u32,
        max_scratch_bytes: u64,
    ) -> Result<StreamKResult> {
        if persistent_groups == 0 {
            return Err(Error::InvalidShape(
                "zero Stream-K persistent groups".into(),
            ));
        }
        let plan =
            self.plan_split_k_matmul(a, b, rows, inner, cols, partitions, max_scratch_bytes)?;
        let count = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        let tasks = plan.partial_groups[0]
            .checked_mul(plan.partial_groups[1])
            .and_then(|x| x.checked_mul(partitions))
            .ok_or(Error::Overflow)?;
        let workers = persistent_groups.min(tasks);
        let scratch_bytes = if count == 0 {
            0
        } else {
            plan.scratch_bytes.checked_add(4).ok_or(Error::Overflow)?
        };
        if scratch_bytes > max_scratch_bytes {
            return Err(Error::Limit {
                name: "Stream-K scratch bytes",
                requested: scratch_bytes,
                maximum: max_scratch_bytes,
            });
        }
        // Every workgroup takes at most one final ticket beyond the task
        // count before retiring. Reject counter wrap conservatively.
        tasks.checked_add(workers).ok_or(Error::Overflow)?;
        if count != 0 {
            Kernel::StreamKPartial.check_descriptor_limits(&self.ctx)?;
            check_dispatch([workers, 1, 1], self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(count)?;
        if count != 0 {
            let scratch = self.empty_or_output(plan.scratch_elements)?;
            let counter = self.upload(&[0.])?;
            self.dispatch_allocations(
                Kernel::StreamKPartial,
                &[&a.allocation, &b.allocation, &counter.allocation],
                &scratch,
                &[
                    rows as u32,
                    inner as u32,
                    cols as u32,
                    partitions,
                    plan.partial_groups[0],
                    plan.partial_groups[1],
                    tasks,
                ],
                [workers, 1, 1],
            )?;
            self.dispatch(
                Kernel::SplitKReduce,
                &scratch,
                &scratch,
                &output,
                [count as u32, partitions, 0, 0],
                plan.reduction_groups,
            )?;
        }
        Ok(StreamKResult {
            output,
            plan,
            persistent_groups: workers,
            tile_tasks: tasks,
            scratch_bytes,
        })
    }
}
