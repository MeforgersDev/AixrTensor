//! Native mixed-resource bindings. Linear buffers and optimal tiled images
//! occupy separate bufferImageGranularity pages in a shared allocation.
use super::{add_counter, barrier, VulkanBackend};
use crate::{
    context::Context,
    ledger::{Category, Reservation},
    memory::Allocation,
    Error, Result,
};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageWords {
    Unsigned32,
    Float32,
}
impl ImageWords {
    fn format(self) -> vk::Format {
        match self {
            Self::Unsigned32 => vk::Format::R32_UINT,
            Self::Float32 => vk::Format::R32_SFLOAT,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceRange {
    pub offset: u64,
    pub requirement_bytes: u64,
    pub alignment: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageArenaInfo {
    pub width: u32,
    pub height: u32,
    pub format: ImageWords,
    pub granularity: u64,
    pub memory_type_index: u32,
    pub heap_index: u32,
    pub allocation_bytes: u64,
    pub source: ResourceRange,
    pub image: ResourceRange,
    pub destination: ResourceRange,
}

fn align(value: u64, alignment: u64) -> Result<u64> {
    if !alignment.is_power_of_two() {
        return Err(Error::Internal("non-power-of-two native alignment".into()));
    }
    value
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
        .ok_or(Error::Overflow)
}

fn plan_mixed(
    source: vk::MemoryRequirements,
    image: vk::MemoryRequirements,
    destination: vk::MemoryRequirements,
    granularity: u64,
) -> Result<([ResourceRange; 3], u64)> {
    let mut ranges = [ResourceRange {
        offset: 0,
        requirement_bytes: 0,
        alignment: 1,
    }; 3];
    let mut end = 0u64;
    for (idx, req) in [source, image, destination].into_iter().enumerate() {
        if req.size == 0 {
            return Err(Error::Internal("zero physical resource requirement".into()));
        }
        // Different adjacent resource classes must not even occupy the
        // same granularity page. Alignment and nonoverlap are checked on
        // the driver-returned size, not the logical image bit count.
        let alignment = if idx == 0 {
            req.alignment
        } else {
            req.alignment.max(granularity)
        };
        if !req.alignment.is_power_of_two() || !granularity.is_power_of_two() {
            return Err(Error::Internal("invalid resource requirements".into()));
        }
        let offset = align(end, alignment)?;
        end = offset.checked_add(req.size).ok_or(Error::Overflow)?;
        ranges[idx] = ResourceRange {
            offset,
            requirement_bytes: req.size,
            alignment: req.alignment,
        };
    }
    Ok((ranges, end))
}

/// RAII for three distinct native resources bound to one native allocation.
/// An error while creating or binding any resource destroys only those
/// successfully created. Terminal unknown queue completion keeps all
/// referenced native resources and their ledger charge alive.
struct Bindings {
    ctx: Arc<Context>,
    source: vk::Buffer,
    destination: vk::Buffer,
    image: vk::Image,
    memory: vk::DeviceMemory,
    reservation: Option<Reservation>,
    attribution: Vec<crate::ledger::ResourceToken>,
}
impl Bindings {
    fn new(ctx: Arc<Context>) -> Self {
        Self {
            ctx,
            source: vk::Buffer::null(),
            destination: vk::Buffer::null(),
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            reservation: None,
            attribution: Vec::new(),
        }
    }
}
impl Drop for Bindings {
    fn drop(&mut self) {
        if !self.ctx.may_destroy() {
            if let Some(reservation) = self.reservation.as_mut() {
                reservation.retain();
            }
            for r in &mut self.attribution {
                r.retain();
            }
            return;
        }
        unsafe {
            if self.source != vk::Buffer::null() {
                self.ctx.device.destroy_buffer(self.source, None);
            }
            if self.destination != vk::Buffer::null() {
                self.ctx.device.destroy_buffer(self.destination, None);
            }
            if self.image != vk::Image::null() {
                self.ctx.device.destroy_image(self.image, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                self.ctx.device.free_memory(self.memory, None);
            }
        }
        self.attribution.clear();
    }
}

fn buffer_requirements(ctx: &Context, buffer: vk::Buffer) -> Result<vk::MemoryRequirements> {
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut request = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    unsafe {
        ctx.device.get_buffer_memory_requirements2(
            &vk::BufferMemoryRequirementsInfo2::default().buffer(buffer),
            &mut request,
        )
    };
    let requirement = request.memory_requirements;
    if dedicated.requires_dedicated_allocation != 0 || dedicated.prefers_dedicated_allocation != 0 {
        return Err(Error::Unsupported(
            "mixed arena buffer requested dedicated memory".into(),
        ));
    }
    Ok(requirement)
}
fn image_requirements(ctx: &Context, image: vk::Image) -> Result<vk::MemoryRequirements> {
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut request = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    unsafe {
        ctx.device.get_image_memory_requirements2(
            &vk::ImageMemoryRequirementsInfo2::default().image(image),
            &mut request,
        )
    };
    let requirement = request.memory_requirements;
    if dedicated.requires_dedicated_allocation != 0 || dedicated.prefers_dedicated_allocation != 0 {
        return Err(Error::Unsupported(
            "mixed arena image requested dedicated memory".into(),
        ));
    }
    Ok(requirement)
}

pub struct NativeImageArena {
    backend: VulkanBackend,
    bindings: Bindings,
    info: ImageArenaInfo,
    elements: usize,
    payload_bytes: u64,
    initialized: bool,
    poisoned: bool,
}
impl VulkanBackend {
    /// Construct a shared actual VkDeviceMemory arena with native linear
    /// buffers around an optimal-tiled R32 image. No fallback to CPU or
    /// separate resource allocations when the common memory type is absent.
    pub fn image_arena(
        &self,
        width: u32,
        height: u32,
        format: ImageWords,
    ) -> Result<NativeImageArena> {
        self.check_health()?;
        if width == 0 || height == 0 {
            return Err(Error::InvalidShape(
                "image arena requires positive 2D extents".into(),
            ));
        }
        let elements = (width as usize)
            .checked_mul(height as usize)
            .ok_or(Error::Overflow)?;
        let bytes = u64::try_from(elements)
            .map_err(|_| Error::Overflow)?
            .checked_mul(4)
            .ok_or(Error::Overflow)?;
        let ctx = self.ctx.clone();
        let instance = ctx
            .instance
            .as_ref()
            .ok_or_else(|| Error::Internal("missing Vulkan instance".into()))?;
        let limits = unsafe {
            instance
                .instance
                .get_physical_device_properties(ctx.physical)
        }
        .limits;
        if width.max(height) > limits.max_image_dimension2_d {
            return Err(Error::Limit {
                name: "maxImageDimension2D",
                requested: u64::from(width.max(height)),
                maximum: u64::from(limits.max_image_dimension2_d),
            });
        }
        let format_properties = unsafe {
            instance
                .instance
                .get_physical_device_format_properties(ctx.physical, format.format())
        };
        let needed = vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        if !format_properties.optimal_tiling_features.contains(needed) {
            return Err(Error::Unsupported(
                "optimal image transfer format unavailable".into(),
            ));
        }
        let buffer_info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format.format())
            .extent(extent)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let mut bindings = Bindings::new(ctx.clone());
        bindings.source = unsafe { ctx.device.create_buffer(&buffer_info, None) }
            .map_err(|e| Error::vk("vkCreateBuffer", e))?;
        bindings.image = unsafe { ctx.device.create_image(&image_info, None) }
            .map_err(|e| Error::vk("vkCreateImage", e))?;
        bindings.destination = unsafe { ctx.device.create_buffer(&buffer_info, None) }
            .map_err(|e| Error::vk("vkCreateBuffer", e))?;
        let source = buffer_requirements(&ctx, bindings.source)?;
        let image = image_requirements(&ctx, bindings.image)?;
        let destination = buffer_requirements(&ctx, bindings.destination)?;
        let type_bits =
            source.memory_type_bits & image.memory_type_bits & destination.memory_type_bits;
        let required = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let (memory_index, memory_type) = ctx.memory.memory_types
            [..ctx.memory.memory_type_count as usize]
            .iter()
            .enumerate()
            .find(|(idx, t)| {
                (type_bits & (1u32 << idx)) != 0 && t.property_flags.contains(required)
            })
            .ok_or(Error::NoMemoryType {
                required,
                type_bits,
            })?;
        let (ranges, allocation_bytes) =
            plan_mixed(source, image, destination, limits.buffer_image_granularity)?;
        let actual_heap = ctx.memory.memory_heaps[memory_type.heap_index as usize].size;
        if allocation_bytes > actual_heap {
            return Err(Error::Limit {
                name: "mixed resource heap",
                requested: allocation_bytes,
                maximum: actual_heap,
            });
        }
        bindings.reservation = Some(ctx.ledger.reserve_at(
            Category::Tensor,
            allocation_bytes,
            "mixed-image-buffer",
            memory_index as u32,
            memory_type.heap_index,
        )?);
        bindings.memory = unsafe {
            ctx.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(allocation_bytes)
                    .memory_type_index(memory_index as u32),
                Category::Tensor,
            )
        }
        .map_err(|e| Error::vk("vkAllocateMemory mixed resource", e))?;
        unsafe {
            ctx.device
                .bind_buffer_memory(bindings.source, bindings.memory, ranges[0].offset)
                .map_err(|e| Error::vk("vkBindBufferMemory source", e))?;
            ctx.device
                .bind_image_memory(bindings.image, bindings.memory, ranges[1].offset)
                .map_err(|e| Error::vk("vkBindImageMemory", e))?;
            ctx.device
                .bind_buffer_memory(bindings.destination, bindings.memory, ranges[2].offset)
                .map_err(|e| Error::vk("vkBindBufferMemory destination", e))?;
        }
        bindings
            .reservation
            .as_mut()
            .expect("reservation established")
            .commit();
        let backing_id = bindings
            .reservation
            .as_ref()
            .expect("reservation established")
            .id();
        for (idx, name) in ["mixed-source", "mixed-image", "mixed-destination"]
            .into_iter()
            .enumerate()
        {
            let r = ranges[idx];
            bindings.attribution.push(ctx.ledger.register_resource(
                backing_id,
                r.offset,
                r.requirement_bytes,
                r.requirement_bytes,
                name,
            )?);
        }
        let info = ImageArenaInfo {
            width,
            height,
            format,
            granularity: limits.buffer_image_granularity,
            memory_type_index: memory_index as u32,
            heap_index: memory_type.heap_index,
            allocation_bytes,
            source: ranges[0],
            image: ranges[1],
            destination: ranges[2],
        };
        Ok(NativeImageArena {
            backend: self.clone(),
            bindings,
            info,
            elements,
            payload_bytes: bytes,
            initialized: false,
            poisoned: false,
        })
    }
}

impl NativeImageArena {
    pub fn info(&self) -> ImageArenaInfo {
        self.info
    }
    /// Transfer host words -> native linear buffer -> actual optimal image ->
    /// native linear buffer -> host. The image is preserved/reused between
    /// calls. Synchronization and image layout transitions are explicit.
    pub fn roundtrip(&mut self, values: &[u32]) -> Result<Vec<u32>> {
        if values.len() != self.elements {
            return Err(Error::InvalidShape(
                "image arena payload extent mismatch".into(),
            ));
        }
        self.backend.check_health()?;
        if self.poisoned {
            return Err(Error::UnusableDevice);
        }
        let ctx = &self.bindings.ctx;
        let bytes = self.payload_bytes;
        let mut upload =
            Allocation::staging(ctx.clone(), bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let mut download =
            Allocation::staging(ctx.clone(), bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
        upload.write_u32(values)?;
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let copy = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: self.info.width,
                height: self.info.height,
                depth: 1,
            });
        let old_layout = if self.initialized {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        let submitted = ctx.submit(|cmd| unsafe {
            // A previous round is fence-complete; this barrier also provides
            // the necessary transfer dependency for reuse of both buffers.
            let reuse = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
            ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[reuse],
                &[],
                &[],
            );
            barrier(
                ctx,
                cmd,
                upload.buffer,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            ctx.device.cmd_copy_buffer(
                cmd,
                upload.buffer,
                self.bindings.source,
                &[vk::BufferCopy::default().size(bytes)],
            );
            barrier(
                ctx,
                cmd,
                self.bindings.source,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            let to_write = vk::ImageMemoryBarrier::default()
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(self.bindings.image)
                .src_access_mask(if self.initialized {
                    vk::AccessFlags::TRANSFER_READ
                } else {
                    vk::AccessFlags::empty()
                })
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(subresource);
            ctx.device.cmd_pipeline_barrier(
                cmd,
                if self.initialized {
                    vk::PipelineStageFlags::TRANSFER
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_write],
            );
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                self.bindings.source,
                self.bindings.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            let to_read = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .image(self.bindings.image)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(subresource);
            ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_read],
            );
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                self.bindings.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.bindings.destination,
                &[copy],
            );
            barrier(
                ctx,
                cmd,
                self.bindings.destination,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            ctx.device.cmd_copy_buffer(
                cmd,
                self.bindings.destination,
                download.buffer,
                &[vk::BufferCopy::default().size(bytes)],
            );
            barrier(
                ctx,
                cmd,
                download.buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ,
            );
        });
        // If submission failed after commands may have run, the image's
        // current layout is not known even if the context recovered idle.
        // Reject future arena operations instead of using stale layout.
        let duration = match submitted {
            Ok(duration) => duration,
            Err(error) => {
                self.poisoned = true;
                return Err(error);
            }
        };
        self.initialized = true;
        self.backend.stats.completed(duration);
        add_counter(&self.backend.stats.tensor_upload_bytes, bytes);
        add_counter(
            &self.backend.stats.device_copy_bytes,
            bytes.saturating_mul(2),
        );
        let values = download.read_u32(self.elements)?;
        add_counter(&self.backend.stats.download_bytes, bytes);
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_resource_planning_matches_independent_page_oracle() {
        let mut seed = 0x31_7828_u64;
        for _ in 0..4096 {
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                seed >> 32
            };
            let granularity = 1 << (next() % 9);
            let reqs = [(); 3].map(|_| vk::MemoryRequirements {
                size: 1 + next() % 4096,
                alignment: 1 << (next() % 9),
                memory_type_bits: 1,
            });
            let (ranges, total) = plan_mixed(reqs[0], reqs[1], reqs[2], granularity).unwrap();
            for (i, r) in ranges.iter().enumerate() {
                assert_eq!(r.offset % reqs[i].alignment, 0);
                assert_eq!(r.requirement_bytes, reqs[i].size);
                if i != 0 {
                    let last = ranges[i - 1].offset + ranges[i - 1].requirement_bytes - 1;
                    assert!(last / granularity < r.offset / granularity);
                    let start = (last + 1..=r.offset)
                        .find(|p| p % granularity == 0 && p % reqs[i].alignment == 0)
                        .unwrap();
                    assert_eq!(start, r.offset);
                }
            }
            assert_eq!(total, ranges[2].offset + ranges[2].requirement_bytes);
        }
        let huge = vk::MemoryRequirements {
            size: u64::MAX,
            alignment: 1,
            memory_type_bits: 1,
        };
        assert!(plan_mixed(huge, huge, huge, 64).is_err());
    }
}
