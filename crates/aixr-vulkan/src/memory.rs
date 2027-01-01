use crate::{context::Context, Error, Result};
use ash::vk;
use std::sync::Arc;
mod ranked;
mod special;
pub use ranked::{
    MemoryCandidateStatus, NativeAttemptStatus, NativeMemoryAttempt, RankedAllocationReport,
    RankedMemoryCandidate, RankedMemoryPlan, RankedMemoryPolicy,
};
pub(crate) use special::{SpecialMemory, SPECIAL_USAGE};

pub(crate) struct Allocation {
    pub(crate) ctx: Arc<Context>,
    pub(crate) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// Descriptor range and buffer size, not the allocator's padded size.
    pub(crate) bytes: vk::DeviceSize,
    pub(crate) allocation_bytes: vk::DeviceSize,
    flags: vk::MemoryPropertyFlags,
    backing: Backing,
    attribution: Option<crate::ledger::ResourceToken>,
}

enum Backing {
    Dedicated(crate::ledger::Reservation),
    Shared(crate::suballocation::RangeLease),
}
impl Allocation {
    pub(crate) fn new(
        ctx: Arc<Context>,
        bytes: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
        category: crate::ledger::Category,
    ) -> Result<Self> {
        Self::new_with_suballocator(ctx, bytes, usage, required, preferred, category, None)
    }

    pub(crate) fn new_with_suballocator(
        ctx: Arc<Context>,
        bytes: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
        category: crate::ledger::Category,
        allocator: Option<&Arc<crate::suballocation::Suballocator>>,
    ) -> Result<Self> {
        ctx.check_health()?;
        if bytes == 0 {
            return Err(Error::Internal("zero physical buffer size".into()));
        }
        let create_info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&create_info, None) }
            .map_err(|e| Error::vk("vkCreateBuffer", e))?;
        // Vulkan 1.1 is mandatory for Context. Query dedicated requirements
        // before any memory choice; such a buffer must not share backing.
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        unsafe {
            ctx.device.get_buffer_memory_requirements2(
                &vk::BufferMemoryRequirementsInfo2::default().buffer(buffer),
                &mut requirements2,
            );
        }
        let requirements = requirements2.memory_requirements;
        let requires_dedicated = dedicated.requires_dedicated_allocation != 0;
        let prefers_dedicated = dedicated.prefers_dedicated_allocation != 0;
        let create_backing = (|| {
            let (memory_type_index, flags) = choose_memory_type(
                &ctx.memory,
                requirements.memory_type_bits,
                required,
                preferred,
            )
            .ok_or(Error::NoMemoryType {
                required,
                type_bits: requirements.memory_type_bits,
            })?;
            if let Some(allocator) = allocator {
                if let Some(lease) = allocator.acquire(
                    requirements,
                    memory_type_index,
                    category,
                    requires_dedicated,
                    prefers_dedicated,
                )? {
                    let memory = lease.memory();
                    let offset = lease.offset();
                    return Ok((memory, offset, flags, Backing::Shared(lease)));
                }
            }
            let allocate_dedicated = || {
                let reservation = ctx.ledger.reserve_at(
                    category,
                    requirements.size,
                    "dedicated-buffer",
                    memory_type_index,
                    ctx.memory.memory_types[memory_type_index as usize].heap_index,
                )?;
                let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
                let mut allocate_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type_index);
                if requires_dedicated || prefers_dedicated {
                    allocate_info = allocate_info.push_next(&mut dedicated_info);
                }
                let memory = unsafe { ctx.allocate_memory(&allocate_info, category) }
                    .map_err(|e| Error::vk("vkAllocateMemory", e))?;
                Ok((memory, reservation))
            };
            let mut result = allocate_dedicated();
            // Oversized/driver-dedicated requests may reclaim idle shared
            // backing on a native admission failure; live/staging memory
            // never evicted, exactly one retry with the same budget.
            if result
                .as_ref()
                .is_err_and(crate::suballocation::pressure_error)
                && allocator.is_some_and(|pool| pool.evict_idle_for_pressure())
            {
                result = allocate_dedicated();
            }
            let (memory, reservation) = result?;
            // Commit after successful native bind, matching the original
            // direct-allocation accounting contract.
            Ok((memory, 0, flags, Backing::Dedicated(reservation)))
        })();
        let (memory, offset, flags, mut backing) = match create_backing {
            Ok(result) => result,
            Err(err) => {
                if ctx.may_destroy() {
                    unsafe { ctx.device.destroy_buffer(buffer, None) };
                }
                return Err(err);
            }
        };
        let bind = match &backing {
            Backing::Dedicated(_) => unsafe {
                ctx.device.bind_buffer_memory(buffer, memory, offset)
            },
            Backing::Shared(lease) => lease.bind(buffer),
        };
        if let Err(e) = bind {
            if ctx.may_destroy() {
                match &backing {
                    Backing::Dedicated(_) => unsafe {
                        ctx.device.destroy_buffer(buffer, None);
                        ctx.device.free_memory(memory, None);
                    },
                    Backing::Shared(lease) => lease.destroy_buffer(buffer),
                }
            } else if let Backing::Dedicated(reservation) = &mut backing {
                reservation.retain();
            }
            // Shared range's sole lease returns it only after destroying the
            // unbound buffer, or retires the block when completion is unknown.
            return Err(Error::vk("vkBindBufferMemory", e));
        }
        if let Backing::Dedicated(reservation) = &mut backing {
            reservation.commit();
        }
        let allocation_bytes = match &backing {
            Backing::Dedicated(_) => requirements.size,
            Backing::Shared(lease) => lease.reserved_bytes(),
        };
        Self {
            ctx,
            buffer,
            memory,
            bytes,
            allocation_bytes,
            flags,
            backing,
            attribution: None,
        }
        .register_resource("native-buffer")
    }

    fn register_resource(mut self, name: &'static str) -> Result<Self> {
        let (id, offset) = match &self.backing {
            Backing::Dedicated(r) => (r.id(), 0),
            Backing::Shared(r) => (r.backing_id(), r.offset()),
        };
        self.attribution = Some(self.ctx.ledger.register_resource(
            id,
            offset,
            self.bytes,
            self.allocation_bytes,
            name,
        )?);
        Ok(self)
    }
    pub(crate) fn mark_checkout(&self, name: &'static str) {
        if let Some(r) = &self.attribution {
            r.checkout(name)
        }
    }
    pub(crate) fn mark_cached(&self) {
        if let Some(r) = &self.attribution {
            r.cache()
        }
    }
    #[cfg(test)]
    pub(crate) fn memory_binding(&self) -> (vk::DeviceMemory, vk::DeviceSize) {
        match &self.backing {
            Backing::Dedicated(_) => (self.memory, 0),
            Backing::Shared(lease) => (self.memory, lease.offset()),
        }
    }

    pub(crate) fn device_storage(ctx: Arc<Context>, bytes: u64) -> Result<Self> {
        Self::new(
            ctx,
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
            crate::ledger::Category::Tensor,
        )
    }

    pub(crate) fn parameter_storage(ctx: Arc<Context>, bytes: u64) -> Result<Self> {
        Self::new(
            ctx,
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
            crate::ledger::Category::Parameter,
        )
    }
    pub(crate) fn staging(
        ctx: Arc<Context>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::new(
            ctx,
            bytes,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            crate::ledger::Category::Staging,
        )
    }

    pub(crate) fn mapped_staging(
        ctx: Arc<Context>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        allocator: &Arc<crate::suballocation::Suballocator>,
    ) -> Result<Self> {
        Self::new_with_suballocator(
            ctx,
            bytes,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            crate::ledger::Category::Staging,
            Some(allocator),
        )
    }

    /// Map a uniquely borrowed staging allocation and copy native-endian words.
    /// The memory is unmapped after the operation; the descriptor holds no host
    /// pointer and asynchronous work never references the caller slice.
    pub(crate) fn write_f32(&mut self, values: &[f32]) -> Result<()> {
        self.write_bytes_from_slice(values)
    }
    pub(crate) fn write_u32(&mut self, values: &[u32]) -> Result<()> {
        self.write_bytes_from_slice(values)
    }
    fn write_bytes_from_slice<T: Copy>(&mut self, values: &[T]) -> Result<()> {
        self.ctx.check_health()?;
        let byte_count = values
            .len()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(Error::Overflow)?;
        if u64::try_from(byte_count).map_err(|_| Error::Overflow)? > self.bytes {
            return Err(Error::InvalidShape(
                "staging write exceeds buffer size".into(),
            ));
        }
        if byte_count == 0 {
            return Ok(());
        }
        if !self.flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            return Err(Error::Internal(
                "attempt to map non-host-visible allocation".into(),
            ));
        }
        if let Backing::Shared(lease) = &self.backing {
            // SAFETY: the staging lease is uniquely borrowed before submitting
            // DMA, the source slice has exactly the checked byte count, and
            // mapped shared blocks are not exposed to callers.
            return unsafe { lease.write_raw(values.as_ptr().cast::<u8>(), byte_count) };
        }
        let map = Mapping::new(self)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                map.ptr.cast::<u8>(),
                byte_count,
            );
        }
        if !map
            .allocation
            .flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            let range = [vk::MappedMemoryRange::default()
                .memory(map.allocation.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe { map.allocation.ctx.device.flush_mapped_memory_ranges(&range) }
                .map_err(|e| Error::vk("vkFlushMappedMemoryRanges", e))?;
        }
        Ok(())
    }
    pub(crate) fn read_f32(&mut self, count: usize) -> Result<Vec<f32>> {
        self.read_words(count)
    }
    /// Native integer readback, not reinterpretation through floating values.
    pub(crate) fn read_u32(&mut self, count: usize) -> Result<Vec<u32>> {
        self.read_words(count)
    }
    fn read_words<T: ReadbackWord>(&mut self, count: usize) -> Result<Vec<T>> {
        self.ctx.check_health()?;
        let byte_count = count.checked_mul(4).ok_or(Error::Overflow)?;
        if u64::try_from(byte_count).map_err(|_| Error::Overflow)? > self.bytes {
            return Err(Error::InvalidShape(
                "staging read exceeds buffer size".into(),
            ));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|e| Error::Internal(format!("host output allocation: {e}")))?;
        result.resize(count, T::default());
        if byte_count == 0 {
            return Ok(result);
        }
        if !self.flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            return Err(Error::Internal(
                "attempt to map non-host-visible allocation".into(),
            ));
        }
        if let Backing::Shared(lease) = &self.backing {
            // SAFETY: every staging read occurs after a completion fence;
            // result owns initialized writable storage disjoint from mapping.
            unsafe { lease.read_raw(result.as_mut_ptr().cast::<u8>(), byte_count)? };
            return Ok(result);
        }
        let map = Mapping::new(self)?;
        if !map
            .allocation
            .flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            let range = [vk::MappedMemoryRange::default()
                .memory(map.allocation.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe {
                map.allocation
                    .ctx
                    .device
                    .invalidate_mapped_memory_ranges(&range)
            }
            .map_err(|e| Error::vk("vkInvalidateMappedMemoryRanges", e))?;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                map.ptr.cast::<u8>(),
                result.as_mut_ptr().cast::<u8>(),
                byte_count,
            );
        }
        Ok(result)
    }
}
// Private implementations only: exactly four bytes, initialized storage, and
// all possible bit patterns valid for the raw device-memory copy.
trait ReadbackWord: Copy + Default {}
impl ReadbackWord for f32 {}
impl ReadbackWord for u32 {}

struct Mapping<'a> {
    allocation: &'a Allocation,
    ptr: *mut std::ffi::c_void,
}
impl<'a> Mapping<'a> {
    fn new(allocation: &'a mut Allocation) -> Result<Self> {
        if !matches!(allocation.backing, Backing::Dedicated(_)) {
            return Err(Error::Internal(
                "shared device-local allocations cannot be mapped".into(),
            ));
        }
        let ptr = unsafe {
            allocation.ctx.device.map_memory(
                allocation.memory,
                0,
                allocation.allocation_bytes,
                vk::MemoryMapFlags::empty(),
            )
        }
        .map_err(|e| Error::vk("vkMapMemory", e))?;
        if ptr.is_null() {
            unsafe { allocation.ctx.device.unmap_memory(allocation.memory) };
            return Err(Error::Internal(
                "vkMapMemory returned a null pointer".into(),
            ));
        }
        Ok(Self { allocation, ptr })
    }
}
impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        unsafe {
            self.allocation
                .ctx
                .device
                .unmap_memory(self.allocation.memory);
        }
    }
}
impl Drop for Allocation {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            match &self.backing {
                Backing::Dedicated(_) => unsafe {
                    self.ctx.device.destroy_buffer(self.buffer, None);
                    self.ctx.device.free_memory(self.memory, None);
                },
                Backing::Shared(lease) => lease.destroy_buffer(self.buffer),
            }
        } else if let Backing::Dedicated(reservation) = &mut self.backing {
            reservation.retain();
        }
        if let Some(mut r) = self.attribution.take() {
            if !self.ctx.may_destroy() {
                r.retain();
            }
        }
        // Backing::Shared drops the unique range lease after VkBuffer
        // destruction. The block remains alive while any other lease does.
    }
}
fn choose_memory_type(
    properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
    preferred: vk::MemoryPropertyFlags,
) -> Option<(u32, vk::MemoryPropertyFlags)> {
    properties.memory_types[..properties.memory_type_count as usize]
        .iter()
        .enumerate()
        .filter(|(i, t)| (type_bits & (1u32 << i)) != 0 && t.property_flags.contains(required))
        .max_by_key(|(_, t)| (t.property_flags & preferred).as_raw().count_ones())
        .map(|(i, t)| (i as u32, t.property_flags))
}

/// Device-resident immutable contiguous F32 storage. The allocation is not a
/// view of host memory. A buffer can be reused as input to later Vulkan ops;
/// readback is an explicit transfer, and operations return independent logical
/// outputs (optionally backed by an idle native buffer from this session).
pub struct GpuBuffer {
    pub(crate) allocation: Arc<crate::device_pool::DeviceLease>,
    pub(crate) elements: usize,
}
impl GpuBuffer {
    pub fn len(&self) -> usize {
        self.elements
    }
    pub fn is_empty(&self) -> bool {
        self.elements == 0
    }
    pub fn logical_bytes(&self) -> u64 {
        (self.elements as u64) * 4
    }
    /// Vulkan memory requirement size including driver padding. For shared
    /// suballocation this is the range size, not the backing block size.
    pub fn allocation_attribution(&self) -> crate::ResourceAttribution {
        self.allocation
            .attribution
            .as_ref()
            .expect("registered native resource")
            .info()
    }
    /// Rename current native checkout metadata, shared by aliases. Recycled
    /// backing clears this label and advances its checkout generation.
    pub fn name_allocation(&self, name: &str) -> Result<()> {
        self.allocation
            .attribution
            .as_ref()
            .expect("registered native resource")
            .rename(name)
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation.allocation_bytes
    }
}
impl Clone for GpuBuffer {
    fn clone(&self) -> Self {
        Self {
            allocation: self.allocation.clone(),
            elements: self.elements,
        }
    }
}
impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("elements", &self.elements)
            .field("device", &self.allocation.ctx.info.name)
            .finish_non_exhaustive()
    }
}

/// Immutable device-resident attention allow-mask. Each logical boolean is
/// encoded as one u32 word (0 or 1). The type cannot be confused with an F32
/// tensor. An explicitly supplied dense mask occupies its own storage; causal
/// attention without a mask does not allocate a query×key tensor.
#[derive(Clone)]
pub struct GpuMask {
    pub(crate) allocation: Arc<crate::device_pool::DeviceLease>,
    pub(crate) elements: usize,
}
impl GpuMask {
    pub fn len(&self) -> usize {
        self.elements
    }
    pub fn is_empty(&self) -> bool {
        self.elements == 0
    }
    pub fn logical_bytes(&self) -> u64 {
        self.elements as u64 * 4
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation.allocation_bytes
    }
}
impl std::fmt::Debug for GpuMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMask")
            .field("elements", &self.elements)
            .field("device", &self.allocation.ctx.info.name)
            .finish_non_exhaustive()
    }
}
pub(crate) fn f32_buffer_bytes(elements: usize, maximum: u32) -> Result<u64> {
    if elements > u32::MAX as usize {
        return Err(Error::Overflow);
    }
    let bytes = u64::try_from(elements)
        .map_err(|_| Error::Overflow)?
        .checked_mul(4)
        .ok_or(Error::Overflow)?;
    // Vulkan forbids zero-sized buffers. Empty logical tensors use a private
    // 4-byte sentinel, and no shader invocation accesses the sentinel.
    let physical = bytes.max(4);
    if physical > u64::from(maximum) {
        return Err(Error::Limit {
            name: "maxStorageBufferRange",
            requested: physical,
            maximum: u64::from(maximum),
        });
    }
    Ok(physical)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_counts_and_limits() {
        assert_eq!(f32_buffer_bytes(0, 32).unwrap(), 4);
        assert_eq!(f32_buffer_bytes(5, 32).unwrap(), 20);
        assert!(matches!(f32_buffer_bytes(9, 32), Err(Error::Limit { .. })));
        assert!(matches!(
            f32_buffer_bytes(usize::MAX, u32::MAX),
            Err(Error::Overflow)
        ));
    }
    #[test]
    fn memory_type_prefers_eligible_flags() {
        let mut properties = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 3,
            ..Default::default()
        };
        properties.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        properties.memory_types[1].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        properties.memory_types[2].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        assert_eq!(
            choose_memory_type(
                &properties,
                0b111,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::HOST_COHERENT
            )
            .unwrap()
            .0,
            2
        );
        assert_eq!(
            choose_memory_type(
                &properties,
                0b011,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::HOST_COHERENT
            )
            .unwrap()
            .0,
            1
        );
        assert!(choose_memory_type(
            &properties,
            0b001,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            vk::MemoryPropertyFlags::HOST_COHERENT
        )
        .is_none());
    }
}
