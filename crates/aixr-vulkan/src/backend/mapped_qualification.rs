//! Explicit native host-visible memory-type qualification. The chosen memory
//! type is never silently replaced by a coherent or host-staged fallback.
//! Two atom-isolated buffers share one real mapped VkDeviceMemory allocation.
use super::VulkanBackend;
use crate::{
    context::Context,
    ledger::{Category, Reservation},
    Error, Result,
};
use ash::vk;
use std::{ptr::NonNull, sync::Arc};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostMemoryTypeInfo {
    pub memory_type_index: u32,
    pub heap_index: u32,
    pub property_bits: u32,
    pub heap_bytes: u64,
    pub compatible: bool,
    pub host_visible: bool,
    pub host_coherent: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeMappedRequirements {
    pub requested_bytes: u64,
    pub requirement_bytes: u64,
    pub alignment: u64,
    pub atom_size: u64,
    pub driver_requires_dedicated: bool,
    pub driver_prefers_dedicated: bool,
    pub memory_types: Vec<HostMemoryTypeInfo>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeMappedQualification {
    pub requirement: NativeMappedRequirements,
    pub memory_type_index: u32,
    pub host_coherent: bool,
    pub allocation_bytes: u64,
    pub destination_offset: u64,
    pub compared_bytes: u64,
    pub native_copy_submissions: u64,
    pub flush_calls: u64,
    pub invalidate_calls: u64,
    pub native_maps: u64,
}
struct ProbeBuffer {
    ctx: Arc<Context>,
    buffer: vk::Buffer,
}
impl ProbeBuffer {
    fn new(ctx: Arc<Context>, bytes: u64) -> Result<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&info, None) }
            .map_err(|e| Error::vk("mapped probe create buffer", e))?;
        Ok(Self { ctx, buffer })
    }
    fn requirements(&self) -> (vk::MemoryRequirements, bool, bool) {
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut result = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        unsafe {
            self.ctx.device.get_buffer_memory_requirements2(
                &vk::BufferMemoryRequirementsInfo2::default().buffer(self.buffer),
                &mut result,
            )
        };
        (
            result.memory_requirements,
            dedicated.requires_dedicated_allocation != 0,
            dedicated.prefers_dedicated_allocation != 0,
        )
    }
}
impl Drop for ProbeBuffer {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe { self.ctx.device.destroy_buffer(self.buffer, None) }
        }
    }
}
struct ProbeAllocation {
    ctx: Arc<Context>,
    memory: vk::DeviceMemory,
    mapped: Option<NonNull<u8>>,
    reservation: Reservation,
}
impl Drop for ProbeAllocation {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe {
                if self.mapped.is_some() {
                    self.ctx.device.unmap_memory(self.memory);
                }
                self.ctx.device.free_memory(self.memory, None);
            }
        } else {
            self.reservation.retain();
        }
    }
}
fn align(value: u64, a: u64) -> Result<u64> {
    if !a.is_power_of_two() {
        return Err(Error::Internal("invalid mapped alignment".into()));
    }
    value
        .checked_add(a - 1)
        .map(|x| x & !(a - 1))
        .ok_or(Error::Overflow)
}
fn describe(
    ctx: &Context,
    bytes: u64,
    req: vk::MemoryRequirements,
    required: bool,
    preferred: bool,
) -> NativeMappedRequirements {
    let memory_types = ctx.memory.memory_types[..ctx.memory.memory_type_count as usize]
        .iter()
        .enumerate()
        .map(|(index, t)| HostMemoryTypeInfo {
            memory_type_index: index as u32,
            heap_index: t.heap_index,
            property_bits: t.property_flags.as_raw(),
            heap_bytes: ctx.memory.memory_heaps[t.heap_index as usize].size,
            compatible: req.memory_type_bits & (1u32 << index) != 0,
            host_visible: t
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
            host_coherent: t
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
        })
        .collect();
    NativeMappedRequirements {
        requested_bytes: bytes,
        requirement_bytes: req.size,
        alignment: req.alignment,
        atom_size: ctx.non_coherent_atom_size,
        driver_requires_dedicated: required,
        driver_prefers_dedicated: preferred,
        memory_types,
    }
}
const MAX_PROBE_PAYLOAD: u64 = 4 * 1024 * 1024;
fn validate_bytes(bytes: u64) -> Result<()> {
    if bytes == 0 || bytes > MAX_PROBE_PAYLOAD || !bytes.is_multiple_of(4) {
        return Err(Error::InvalidShape(
            "mapped qualification requires 4..4MiB, multiple of 4".into(),
        ));
    }
    Ok(())
}
impl VulkanBackend {
    /// Actual driver requirements and all memory types, no device memory allocation.
    pub fn mapped_qualification_requirements(
        &self,
        bytes: u64,
    ) -> Result<NativeMappedRequirements> {
        self.check_health()?;
        validate_bytes(bytes)?;
        let b = ProbeBuffer::new(self.ctx.clone(), bytes)?;
        let (req, required, preferred) = b.requirements();
        Ok(describe(&self.ctx, bytes, req, required, preferred))
    }
    /// Force exactly one compatible host-visible memory type and verify a
    /// genuine two-range mapped copy with atom-aligned cache operations.
    /// Refuses both driver required/preferred dedicated allocations, and
    /// refuses coherent memory when require_noncoherent is set.
    pub fn qualify_mapped_memory_type(
        &self,
        bytes: u64,
        memory_type_index: u32,
        require_noncoherent: bool,
        seed: u32,
    ) -> Result<NativeMappedQualification> {
        self.check_health()?;
        validate_bytes(bytes)?;
        let source = ProbeBuffer::new(self.ctx.clone(), bytes)?;
        let destination = ProbeBuffer::new(self.ctx.clone(), bytes)?;
        let (req, required, preferred) = source.requirements();
        let (dst, req2, pref2) = destination.requirements();
        if req.size != dst.size
            || req.alignment != dst.alignment
            || req.memory_type_bits != dst.memory_type_bits
            || required
            || preferred
            || req2
            || pref2
        {
            return Err(Error::Unsupported(
                "driver dedicated or incompatible mapped range requirements".into(),
            ));
        }
        let requirement = describe(&self.ctx, bytes, req, required, preferred);
        let selected = requirement
            .memory_types
            .get(memory_type_index as usize)
            .ok_or(Error::ForeignBuffer)?;
        if !selected.compatible
            || !selected.host_visible
            || (require_noncoherent && selected.host_coherent)
        {
            return Err(Error::Unsupported(
                "selected host-visible native type not admissible".into(),
            ));
        }
        let atom = requirement.atom_size;
        let offset = align(req.size, req.alignment.max(atom))?;
        let total = offset.checked_mul(2).ok_or(Error::Overflow)?;
        if total > selected.heap_bytes || total > MAX_PROBE_PAYLOAD * 4 {
            return Err(Error::Limit {
                name: "mapped probe physical bytes",
                requested: total,
                maximum: (MAX_PROBE_PAYLOAD * 4).min(selected.heap_bytes),
            });
        }
        let mut reservation = self.ctx.ledger.reserve_at(
            Category::Staging,
            total,
            "mapped-qualification",
            memory_type_index,
            selected.heap_index,
        )?;
        let memory = unsafe {
            self.ctx.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(total)
                    .memory_type_index(memory_type_index),
                None,
            )
        }
        .map_err(|e| Error::vk("mapped probe allocate", e))?;
        reservation.commit();
        let mut allocation = ProbeAllocation {
            ctx: self.ctx.clone(),
            memory,
            mapped: None,
            reservation,
        };
        // Explicitly destroy bound buffers before memory regardless of
        // error: locals created after allocation drop in reverse order.
        let buffers = (source, destination);
        let (source, destination) = (&buffers.0, &buffers.1);
        unsafe { self.ctx.device.bind_buffer_memory(source.buffer, memory, 0) }
            .map_err(|e| Error::vk("mapped probe bind src", e))?;
        unsafe {
            self.ctx
                .device
                .bind_buffer_memory(destination.buffer, memory, offset)
        }
        .map_err(|e| Error::vk("mapped probe bind dst", e))?;
        let ptr = unsafe {
            self.ctx
                .device
                .map_memory(memory, 0, total, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| Error::vk("mapped probe map", e))?;
        let mapped = NonNull::new(ptr.cast::<u8>())
            .ok_or_else(|| Error::Internal("null successful Vulkan map".into()))?;
        allocation.mapped = Some(mapped);
        let bytes_usize = usize::try_from(bytes).map_err(|_| Error::Overflow)?;
        let offset_usize = usize::try_from(offset).map_err(|_| Error::Overflow)?;
        let expected = (0..bytes_usize)
            .map(|i| {
                seed.wrapping_add((i as u32).wrapping_mul(0x9e3779b9))
                    .rotate_left((i % 31) as u32) as u8
            })
            .collect::<Vec<_>>();
        // Initialize destination atom region, source and destination never overlap.
        unsafe {
            std::ptr::write_bytes(mapped.as_ptr(), 0, total as usize);
            std::ptr::copy_nonoverlapping(expected.as_ptr(), mapped.as_ptr(), bytes_usize);
        }
        let coherent = selected.host_coherent;
        let flush_calls = if coherent {
            0
        } else {
            let ranges = [
                vk::MappedMemoryRange::default()
                    .memory(memory)
                    .offset(0)
                    .size(offset),
                vk::MappedMemoryRange::default()
                    .memory(memory)
                    .offset(offset)
                    .size(offset),
            ];
            unsafe { self.ctx.device.flush_mapped_memory_ranges(&ranges) }
                .map_err(|e| Error::vk("mapped qualification flush", e))?;
            1
        };
        let duration = self.ctx.submit(|cmd| unsafe {
            let start = [
                vk::BufferMemoryBarrier::default()
                    .buffer(source.buffer)
                    .size(vk::WHOLE_SIZE)
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED),
                vk::BufferMemoryBarrier::default()
                    .buffer(destination.buffer)
                    .size(vk::WHOLE_SIZE)
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED),
            ];
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &start,
                &[],
            );
            self.ctx.device.cmd_copy_buffer(
                cmd,
                source.buffer,
                destination.buffer,
                &[vk::BufferCopy::default().size(bytes)],
            );
            let end = [vk::BufferMemoryBarrier::default()
                .buffer(destination.buffer)
                .size(vk::WHOLE_SIZE)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &end,
                &[],
            );
        })?;
        self.stats.completed(duration);
        let invalidate_calls = if coherent {
            0
        } else {
            let range = [vk::MappedMemoryRange::default()
                .memory(memory)
                .offset(offset)
                .size(offset)];
            unsafe { self.ctx.device.invalidate_mapped_memory_ranges(&range) }
                .map_err(|e| Error::vk("mapped qualification invalidate", e))?;
            1
        };
        let actual =
            unsafe { std::slice::from_raw_parts(mapped.as_ptr().add(offset_usize), bytes_usize) };
        if actual != expected.as_slice() {
            return Err(Error::Internal(
                "native mapped copy differs from exact source".into(),
            ));
        }
        drop(buffers);
        drop(allocation);
        Ok(NativeMappedQualification {
            requirement,
            memory_type_index,
            host_coherent: coherent,
            allocation_bytes: total,
            destination_offset: offset,
            compared_bytes: bytes,
            native_copy_submissions: 1,
            flush_calls,
            invalidate_calls,
            native_maps: 1,
        })
    }
}
