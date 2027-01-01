//! Device-produced dispatch count. The only host-known quantity is capacity;
//! count and validity remain resident, including the fail-closed overflow case.
use super::*;
use crate::ledger::Category;

/// Values outside the admitted prefix are zero. Status is a resident U32
/// tensor [accepted_count, rejected_flag]; the caller explicitly downloads
/// it if it needs host visibility. A rejected count has a zero X workgroup
/// count and never touches input/output beyond the bounded prefix.
#[derive(Debug)]
pub struct IndirectPrefixResult {
    pub values: GpuTypedTensor,
    pub status: GpuTypedTensor,
}

impl VulkanBackend {
    /// Native Vulkan two-stage indirect prefix XOR on contiguous U32 words.
    /// Both kernels execute in one command buffer with a compute-write to
    /// DRAW_INDIRECT/INDIRECT_COMMAND_READ barrier. No host count or status
    /// download, no CPU fallback, and no indirect arguments supplied by
    /// untrusted host bytes.
    pub fn indirect_prefix_xor(
        &self,
        input: &GpuTypedTensor,
        count: &GpuTypedTensor,
        mask: u32,
    ) -> Result<IndirectPrefixResult> {
        self.check(&input.storage)?;
        self.check(&count.storage)?;
        if input.dtype != TypedDType::U32 || count.dtype != TypedDType::U32 || count.len() != 1 {
            return Err(Error::InvalidShape(
                "indirect prefix expects U32 input and exactly one U32 count".into(),
            ));
        }
        let capacity = u32::try_from(input.len()).map_err(|_| Error::Overflow)?;
        // The shader computes ceil(count / 64) only after validating capacity.
        // Check the maximal possible native invocation before allocating.
        check_dispatch(
            [groups_for(capacity, 64).max(1), 1, 1],
            self.info().max_compute_work_group_count,
        )?;
        check_dispatch([1, 1, 1], self.info().max_compute_work_group_count)?;
        let output = self.empty_or_output(input.len())?;
        let status = self.empty_or_output(2)?;
        let args = memory::Allocation::new(
            self.ctx.clone(),
            12,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
            Category::Parameter,
        )?;
        let params = self.upload_params(&[capacity, mask])?;
        let prepare = self.pipeline(Kernel::IndirectPrepare)?;
        let apply = self.pipeline(Kernel::IndirectApply)?;
        let prepare_desc = prepare.descriptors(&[
            &count.storage.allocation,
            &args,
            &status.allocation,
            &params,
        ])?;
        let apply_desc = apply.descriptors(&[
            &input.storage.allocation,
            &status.allocation,
            &output.allocation,
            &params,
        ])?;
        let ctx = &self.ctx;
        let duration = ctx.submit(|cmd| unsafe {
            let device = &ctx.device;
            // Unwritten suffix is deterministic even when the shader rejects
            // count, or the logical input is empty (physical storage min 4).
            device.cmd_fill_buffer(cmd, output.allocation.buffer, 0, vk::WHOLE_SIZE, 0);
            barrier(
                ctx,
                cmd,
                output.allocation.buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, prepare.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                prepare.layout,
                0,
                &[prepare_desc.set],
                &[],
            );
            device.cmd_dispatch(cmd, 1, 1, 1);
            barrier(
                ctx,
                cmd,
                args.buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::AccessFlags::INDIRECT_COMMAND_READ,
            );
            barrier(
                ctx,
                cmd,
                status.allocation.buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, apply.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                apply.layout,
                0,
                &[apply_desc.set],
                &[],
            );
            device.cmd_dispatch_indirect(cmd, args.buffer, 0);
            // Include TRANSFER_WRITE for a zero-group dispatch and untouched suffix.
            barrier(
                ctx,
                cmd,
                output.allocation.buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            );
        })?;
        self.stats.completed(duration);
        add_counter(&self.stats.dispatches, 2);
        Ok(IndirectPrefixResult {
            values: GpuTypedTensor {
                storage: output,
                shape: input.shape.clone(),
                dtype: TypedDType::U32,
            },
            status: GpuTypedTensor {
                storage: status,
                shape: vec![2],
                dtype: TypedDType::U32,
            },
        })
    }
}
