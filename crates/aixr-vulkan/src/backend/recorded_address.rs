//! One recording, mutable address table, genuinely late-bound native input
//! and output buffers. This bounded XOR plan is a capture primitive, not a
//! general native graph or decoder command replay.
use super::*;
use crate::{context::NativeRecording, pipeline::Descriptors};
use std::ops::Range;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordedAddressStats {
    pub recordings: u64,
    pub replays: u64,
    pub address_table_bytes: u64,
    pub payload_copy_bytes: u64,
    pub logical_words: u64,
}
pub struct RecordedAddressXor {
    // Recording dies before descriptor/pipeline/backing fields.
    native: NativeRecording,
    _desc: Descriptors,
    _pipeline: Arc<Pipeline>,
    table: GpuBuffer,
    backend: VulkanBackend,
    maximum: usize,
    stats: RecordedAddressStats,
}
impl VulkanBackend {
    pub fn prepare_recorded_address_xor(&self, maximum: usize) -> Result<RecordedAddressXor> {
        self.check_health()?;
        if !self.ctx.buffer_address_extension {
            return Err(Error::Unsupported(
                "buffer device address feature unavailable".into(),
            ));
        }
        if maximum == 0 {
            return Err(Error::InvalidShape(
                "zero recorded dispatch capacity".into(),
            ));
        }
        let count = u32::try_from(maximum).map_err(|_| Error::Overflow)?;
        let groups = [groups_for(count, 64), 1, 1];
        check_dispatch(groups, self.info().max_compute_work_group_count)?;
        memory::f32_buffer_bytes(maximum, self.info().max_storage_buffer_range)?;
        let table = self.empty_or_output(6)?;
        let pipeline = self.pipeline(Kernel::AddressReplay)?;
        let desc = pipeline.descriptors(&[
            &table.allocation,
            &table.allocation,
            &table.allocation,
            &table.allocation,
        ])?;
        let ctx = &self.ctx;
        let native = ctx.record_reusable(|cmd| unsafe {
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &before,
                &[],
                &[],
            );
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[desc.set],
                &[],
            );
            ctx.device
                .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)];
            ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &after,
                &[],
                &[],
            );
        })?;
        Ok(RecordedAddressXor {
            native,
            _desc: desc,
            _pipeline: pipeline,
            table,
            backend: self.clone(),
            maximum,
            stats: RecordedAddressStats {
                recordings: 1,
                replays: 0,
                address_table_bytes: 0,
                payload_copy_bytes: 0,
                logical_words: 0,
            },
        })
    }
}
impl RecordedAddressXor {
    pub fn stats(&self) -> RecordedAddressStats {
        self.stats
    }
    pub fn execute(
        &mut self,
        input: &AddressableBuffer,
        range: Range<usize>,
        mask: u32,
    ) -> Result<AddressableBuffer> {
        let b = &self.backend;
        b.check(&input.buffer)?;
        let region = crate::transfer::TransferRegion::new(
            input.len(),
            range,
            crate::TransferBudget::UNLIMITED,
        )?;
        if region.elements == 0 || region.elements > self.maximum {
            return Err(Error::InvalidShape(
                "late-bound range outside recorded capacity".into(),
            ));
        }
        let source = input
            .address
            .checked_add(region.offset)
            .ok_or(Error::Overflow)?;
        let count = u32::try_from(region.elements).map_err(|_| Error::Overflow)?;
        let output = b.empty_addressable(region.elements)?;
        // Explicit table upload only. Convert words by bit pattern (not float
        // arithmetic); native device addresses remain private.
        let s = source.to_ne_bytes();
        let d = output.address.to_ne_bytes();
        let words = [
            u32::from_ne_bytes(s[..4].try_into().unwrap()),
            u32::from_ne_bytes(s[4..].try_into().unwrap()),
            u32::from_ne_bytes(d[..4].try_into().unwrap()),
            u32::from_ne_bytes(d[4..].try_into().unwrap()),
            count,
            mask,
        ];
        b.upload_values(&self.table, &words.map(f32::from_bits))?;
        let duration = self.native.replay()?;
        b.stats.completed(duration);
        add_counter(&b.stats.dispatches, 1);
        self.stats.replays = self.stats.replays.saturating_add(1);
        self.stats.address_table_bytes = self.stats.address_table_bytes.saturating_add(24);
        self.stats.logical_words = self
            .stats
            .logical_words
            .saturating_add(region.elements as u64);
        Ok(output)
    }
}
