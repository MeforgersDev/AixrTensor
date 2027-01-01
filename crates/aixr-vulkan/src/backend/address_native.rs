//! Native physical-storage-buffer address dispatch. The input is deliberately
//! not a descriptor; SPV_KHR_physical_storage_buffer loads the checked,
//! owner-retained address. The output uses one ordinary storage descriptor.
use super::{
    add_counter, barrier, check_dispatch, external_native::AddressableBuffer, groups_for,
    VulkanBackend,
};
use crate::{context::Context, Error, GpuBuffer, Result};
use ash::vk;
use std::{ops::Range, sync::Arc};

/// Reusable native compute pipeline bound to one device session.
pub struct AddressXorKernel {
    ctx: Arc<Context>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    pipeline: vk::Pipeline,
}
impl Drop for AddressXorKernel {
    fn drop(&mut self) {
        if !self.ctx.may_destroy() {
            return;
        }
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                self.ctx.device.destroy_pipeline(self.pipeline, None);
            }
            if self.shader != vk::ShaderModule::null() {
                self.ctx.device.destroy_shader_module(self.shader, None);
            }
            if self.layout != vk::PipelineLayout::null() {
                self.ctx.device.destroy_pipeline_layout(self.layout, None);
            }
            if self.set_layout != vk::DescriptorSetLayout::null() {
                self.ctx
                    .device
                    .destroy_descriptor_set_layout(self.set_layout, None);
            }
        }
    }
}
struct DispatchDescriptors<'a> {
    ctx: &'a Context,
    pool: vk::DescriptorPool,
}
impl Drop for DispatchDescriptors<'_> {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe { self.ctx.device.destroy_descriptor_pool(self.pool, None) }
        }
    }
}

impl VulkanBackend {
    pub fn prepare_address_xor(&self) -> Result<AddressXorKernel> {
        self.check_health()?;
        if !self.ctx.buffer_address_extension {
            return Err(Error::Unsupported(
                "native buffer-device-address feature unavailable".into(),
            ));
        }
        let ctx = self.ctx.clone();
        if ctx.info.max_per_stage_descriptor_storage_buffers == 0
            || ctx.info.max_descriptor_set_storage_buffers == 0
        {
            return Err(Error::Unsupported(
                "native address output storage descriptors unavailable".into(),
            ));
        }
        let mut owner = AddressXorKernel {
            ctx: ctx.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            shader: vk::ShaderModule::null(),
            pipeline: vk::Pipeline::null(),
        };
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        owner.set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateDescriptorSetLayout address", e))?;
        let set_layouts = [owner.set_layout];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(16)];
        owner.layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreatePipelineLayout address", e))?;
        let bytes = include_bytes!("../../shaders/spv/address_xor.comp.spv");
        let (chunks, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(Error::InvalidShader(
                "address shader unaligned word count".into(),
            ));
        }
        let words = chunks
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>();
        if words.len() < 5 || words[0] != 0x0723_0203 || words[1] > 0x0001_0300 {
            return Err(Error::InvalidShader(
                "invalid or too new address shader".into(),
            ));
        }
        owner.shader = unsafe {
            ctx.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(|e| Error::vk("vkCreateShaderModule address", e))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(owner.shader)
            .name(c"main");
        let pipeline_infos = [vk::ComputePipelineCreateInfo::default()
            .layout(owner.layout)
            .stage(stage)];
        let cache = ctx
            .native_cache
            .lock()
            .map_err(|_| Error::Internal("native cache mutex poisoned".into()))?;
        let handle = cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), |c| c.handle);
        let pipelines = unsafe {
            ctx.device
                .create_compute_pipelines(handle, &pipeline_infos, None)
        };
        drop(cache);
        match pipelines {
            Ok(p) => {
                owner.pipeline = *p
                    .first()
                    .ok_or_else(|| Error::Internal("missing address pipeline".into()))?;
            }
            Err((partial, e)) => {
                if ctx.may_destroy() {
                    unsafe {
                        for p in partial {
                            if p != vk::Pipeline::null() {
                                ctx.device.destroy_pipeline(p, None);
                            }
                        }
                    }
                }
                return Err(Error::vk("vkCreateComputePipelines address", e));
            }
        }
        Ok(owner)
    }

    /// Exact F32 bitwise XOR over an address-relative range, returning a
    /// normal resident output. The address cannot come from a caller;
    /// checked byte extent is inside the retained addressable allocation.
    /// Both input and output owner references survive the completion fence.
    pub fn address_xor(
        &self,
        kernel: &AddressXorKernel,
        input: &AddressableBuffer,
        range: Range<usize>,
        mask: u32,
    ) -> Result<GpuBuffer> {
        self.check(&input.buffer)?;
        if !Arc::ptr_eq(&kernel.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        let region = crate::transfer::TransferRegion::new(
            input.len(),
            range,
            crate::TransferBudget::UNLIMITED,
        )?;
        let count = u32::try_from(region.elements).map_err(|_| Error::Overflow)?;
        if count != 0 {
            check_dispatch(
                [groups_for(count, 64), 1, 1],
                self.info().max_compute_work_group_count,
            )?;
        }
        let output = self.empty_or_output(region.elements)?;
        if region.bytes == 0 {
            return Ok(output);
        }
        let address = input
            .address
            .checked_add(region.offset)
            .ok_or(Error::Overflow)?;
        let mut push = [0u8; 16];
        push[..8].copy_from_slice(&address.to_ne_bytes());
        push[8..12].copy_from_slice(&count.to_ne_bytes());
        push[12..].copy_from_slice(&mask.to_ne_bytes());
        let ctx = &self.ctx;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateDescriptorPool address", e))?;
        let descriptors = DispatchDescriptors { ctx, pool };
        let layouts = [kernel.set_layout];
        let sets = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptors.pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| Error::vk("vkAllocateDescriptorSets address", e))?;
        let set = *sets
            .first()
            .ok_or_else(|| Error::Internal("missing address descriptor".into()))?;
        let output_info = [vk::DescriptorBufferInfo::default()
            .buffer(output.allocation.buffer)
            .offset(0)
            .range(output.logical_bytes())];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&output_info)];
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        let probe = self.dispatch_probe("AddressXor", [groups_for(count, 64), 1, 1])?;
        let duration = ctx.submit(|cmd| unsafe {
            probe.start(cmd);
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                kernel.layout,
                0,
                &[set],
                &[],
            );
            ctx.device.cmd_push_constants(
                cmd,
                kernel.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push,
            );
            ctx.device.cmd_dispatch(cmd, groups_for(count, 64), 1, 1);
            barrier(
                ctx,
                cmd,
                output.allocation.buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ,
            );
            probe.end(cmd);
        })?;
        self.stats.completed(duration);
        add_counter(&self.stats.dispatches, 1);
        probe.complete(duration)?;
        Ok(output)
    }
}
