//! Opt-in, synchronized same-physical-device cross-logical-device exchange.
//! The Linux opaque FD is process-owned until Vulkan imports it. No host-copy
//! emulation; the separate opt-in foreign bridge requires an explicit unsafe contract.
use super::VulkanBackend;
use crate::{
    instance::AdapterKind,
    memory::{self, Allocation, GpuBuffer, SpecialMemory, SPECIAL_USAGE},
    Error, Result,
};
use ash::vk;
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeMemoryCapabilities {
    pub buffer_device_address: bool,
    pub opaque_fd_extension: bool,
    pub opaque_fd_exportable: bool,
    pub opaque_fd_importable: bool,
    pub opaque_fd_dedicated_only: bool,
}

impl VulkanBackend {
    /// Query the actual adapter's external buffer properties for the exact
    /// storage+transfer usage; extension availability alone is insufficient.
    pub fn native_memory_capabilities(&self) -> Result<NativeMemoryCapabilities> {
        self.check_health()?;
        let mut c = NativeMemoryCapabilities {
            buffer_device_address: self.ctx.buffer_address_extension,
            opaque_fd_extension: self.ctx.external_memory_fd,
            opaque_fd_exportable: false,
            opaque_fd_importable: false,
            opaque_fd_dedicated_only: false,
        };
        if self.ctx.external_memory_fd {
            let instance = self
                .ctx
                .instance
                .as_ref()
                .ok_or_else(|| Error::Internal("missing Vulkan instance".into()))?;
            let request = vk::PhysicalDeviceExternalBufferInfo::default()
                .usage(SPECIAL_USAGE)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let mut properties = vk::ExternalBufferProperties::default();
            unsafe {
                instance
                    .instance
                    .get_physical_device_external_buffer_properties(
                        self.ctx.physical,
                        &request,
                        &mut properties,
                    )
            };
            let props = properties.external_memory_properties;
            if props
                .compatible_handle_types
                .contains(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
            {
                c.opaque_fd_exportable = props
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE);
                c.opaque_fd_importable = props
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE);
                c.opaque_fd_dedicated_only = props
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY);
            }
        }
        Ok(c)
    }
    fn special_buffer(&self, elements: usize, mode: SpecialMemory) -> Result<(GpuBuffer, u32)> {
        let bytes = memory::f32_buffer_bytes(elements, self.info().max_storage_buffer_range)?;
        if elements == 0 {
            return Err(Error::InvalidShape(
                "special native buffers must be nonempty".into(),
            ));
        }
        let created = Allocation::new_special(self.ctx.clone(), bytes, mode)?;
        let allocation = Arc::new(crate::device_pool::DeviceLease::uncached(
            created.allocation,
        ));
        Ok((
            GpuBuffer {
                allocation,
                elements,
            },
            created.memory_type_index,
        ))
    }
    /// Own a genuine address-capable native allocation. A caller cannot
    /// extract an unchecked raw GPU address; address dispatch below binds
    /// the address only while retaining its owning memory lease.
    pub fn upload_addressable(&self, values: &[f32]) -> Result<AddressableBuffer> {
        let output = self.empty_addressable(values.len())?;
        self.upload_values(&output.buffer, values)?;
        Ok(output)
    }
    pub(super) fn empty_addressable(&self, len: usize) -> Result<AddressableBuffer> {
        let (buffer, _) = self.special_buffer(len, SpecialMemory::Address)?;
        let instance = self
            .ctx
            .instance
            .as_ref()
            .ok_or_else(|| Error::Internal("missing Vulkan instance".into()))?;
        let ext =
            ash::khr::buffer_device_address::Device::new(&instance.instance, &self.ctx.device);
        let address = unsafe {
            ext.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(buffer.allocation.buffer),
            )
        };
        if address == 0 || address % 4 != 0 {
            return Err(Error::Internal(
                "invalid native buffer device address".into(),
            ));
        }
        Ok(AddressableBuffer { buffer, address })
    }
    pub fn download_addressable(&self, input: &AddressableBuffer) -> Result<Vec<f32>> {
        self.download(&input.buffer)
    }
}

pub struct AddressableBuffer {
    pub(super) buffer: GpuBuffer,
    pub(super) address: u64,
}
impl AddressableBuffer {
    pub fn len(&self) -> usize {
        self.buffer.len()
    }
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.buffer.allocation_bytes()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeExternalReport {
    pub source_session: u64,
    pub destination_session: u64,
    pub adapter_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    pub adapter_kind: AdapterKind,
    pub payload_bytes: u64,
    pub allocation_bytes: u64,
    pub memory_type_index: u32,
    pub source_release_submissions: u64,
    pub destination_acquire_submissions: u64,
    pub host_staged_copy_bytes: u64,
    pub native_handle_imported: bool,
}

#[cfg(target_os = "linux")]
pub struct ExternalMemoryTicket {
    // Keeps the export allocation/device alive through imported binding.
    source: GpuBuffer,
    fd: OwnedFd,
    driver_uuid: [u8; 16],
    memory_type_index: u32,
}
#[cfg(target_os = "linux")]
fn driver_uuid(ctx: &crate::context::Context) -> Result<[u8; 16]> {
    let instance = ctx
        .instance
        .as_ref()
        .ok_or_else(|| Error::Internal("missing Vulkan instance".into()))?;
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    unsafe {
        instance
            .instance
            .get_physical_device_properties2(ctx.physical, &mut props)
    };
    if id.driver_uuid.iter().all(|b| *b == 0) {
        return Err(Error::Unsupported("zero driver UUID".into()));
    }
    Ok(id.driver_uuid)
}
#[cfg(target_os = "linux")]
fn ownership_barrier(
    ctx: &crate::context::Context,
    buffer: vk::Buffer,
    release: bool,
) -> Result<std::time::Duration> {
    let queue = ctx
        .info
        .compute_queue_family
        .ok_or_else(|| Error::Internal("missing compute queue family".into()))?;
    ctx.submit(|cmd| unsafe {
        let dependency = vk::BufferMemoryBarrier::default()
            .buffer(buffer)
            .size(vk::WHOLE_SIZE)
            .src_access_mask(if release {
                vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE
            } else {
                vk::AccessFlags::empty()
            })
            .dst_access_mask(if release {
                vk::AccessFlags::empty()
            } else {
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ
            })
            .src_queue_family_index(if release {
                queue
            } else {
                vk::QUEUE_FAMILY_EXTERNAL
            })
            .dst_queue_family_index(if release {
                vk::QUEUE_FAMILY_EXTERNAL
            } else {
                queue
            });
        ctx.device.cmd_pipeline_barrier(
            cmd,
            if release {
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER
            } else {
                vk::PipelineStageFlags::TOP_OF_PIPE
            },
            if release {
                vk::PipelineStageFlags::BOTTOM_OF_PIPE
            } else {
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER
            },
            vk::DependencyFlags::empty(),
            &[],
            &[dependency],
            &[],
        );
    })
}

#[cfg(target_os = "linux")]
impl VulkanBackend {
    /// Upload once to an exportable native buffer, release resource ownership
    /// to VK_QUEUE_FAMILY_EXTERNAL and return a consuming opaque ticket.
    /// Export is unsupported on devices that cannot import the same usage.
    pub fn export_native_values(&self, values: &[f32]) -> Result<ExternalMemoryTicket> {
        let cap = self.native_memory_capabilities()?;
        if !cap.opaque_fd_exportable || !cap.opaque_fd_importable {
            return Err(Error::Unsupported(
                "opaque-FD storage+transfer import/export unsupported".into(),
            ));
        }
        if self.info().uuid.iter().all(|b| *b == 0) {
            return Err(Error::InvalidAdapterUuid);
        }
        let driver_uuid = driver_uuid(&self.ctx)?;
        let (source, memory_type_index) =
            self.special_buffer(values.len(), SpecialMemory::ExportFd)?;
        self.upload_values(&source, values)?;
        let fd = source.allocation.external_fd()?;
        let duration = ownership_barrier(&self.ctx, source.allocation.buffer, true)?;
        self.stats.completed(duration);
        Ok(ExternalMemoryTicket {
            source,
            fd,
            driver_uuid,
            memory_type_index,
        })
    }

    /// Consume an export ticket into a distinct logical context on exactly
    /// the same physical device and driver. A CPU fence completion before
    /// return from export plus external queue-family release/acquire
    /// establishes ordering; no host payload transfer, raw FD or pointer
    /// exchange is accepted. The destination becomes an ordinary immutable
    /// resident tensor for actual Vulkan arithmetic.
    pub fn import_native_values(
        &self,
        ticket: ExternalMemoryTicket,
    ) -> Result<(GpuBuffer, NativeExternalReport)> {
        self.check_health()?;
        let cap = self.native_memory_capabilities()?;
        if !cap.opaque_fd_importable || !cap.opaque_fd_exportable {
            return Err(Error::Unsupported(
                "opaque-FD storage+transfer import/export unsupported".into(),
            ));
        }
        let source_ctx = &ticket.source.allocation.ctx;
        if source_ctx.session_id == self.session_id() {
            return Err(Error::TransferPathMismatch);
        }
        if source_ctx.info.uuid != self.info().uuid || driver_uuid(&self.ctx)? != ticket.driver_uuid
        {
            return Err(Error::ForeignBuffer);
        }
        let source_session = source_ctx.session_id;
        let allocation_bytes = ticket.source.allocation.allocation_bytes;
        let payload_bytes = ticket.source.logical_bytes();
        let report = NativeExternalReport {
            source_session,
            destination_session: self.session_id(),
            adapter_uuid: self.info().uuid,
            driver_uuid: ticket.driver_uuid,
            adapter_kind: self.info().kind,
            payload_bytes,
            allocation_bytes,
            memory_type_index: ticket.memory_type_index,
            source_release_submissions: 1,
            destination_acquire_submissions: 1,
            host_staged_copy_bytes: 0,
            native_handle_imported: true,
        };
        let (buffer, _) = self.special_buffer(
            ticket.source.len(),
            SpecialMemory::ImportFd {
                fd: ticket.fd,
                memory_type_index: ticket.memory_type_index,
                allocation_bytes,
            },
        )?;
        let duration = ownership_barrier(&self.ctx, buffer.allocation.buffer, false)?;
        self.stats.completed(duration);
        // Source resource was released, and imported VkDeviceMemory owns a
        // native reference to the shared memory payload. Destroy exporter
        // buffer and memory only after the import and acquire have completed.
        drop(ticket.source);
        Ok((buffer, report))
    }
}

impl VulkanBackend {
    /// Query actual buffer requirements and strict compatible memory-type
    /// candidates without allocating a VkDeviceMemory block.
    pub fn ranked_memory_plan(
        &self,
        elements: usize,
        policy: crate::RankedMemoryPolicy,
    ) -> Result<crate::RankedMemoryPlan> {
        let bytes = memory::f32_buffer_bytes(elements, self.info().max_storage_buffer_range)?;
        Allocation::ranked_plan(self.ctx.clone(), bytes, policy)
    }

    /// Execute opt-in native placement; uncached dedicated storage ensures
    /// the selected memory type is exactly the one reported. Driver OOM
    /// may try the next eligible type; global logical budgets and unsupported
    /// capabilities fail closed. Upload receives exact native buffer.
    pub fn upload_ranked(
        &self,
        values: &[f32],
        policy: crate::RankedMemoryPolicy,
    ) -> Result<(GpuBuffer, crate::RankedAllocationReport)> {
        let bytes = memory::f32_buffer_bytes(values.len(), self.info().max_storage_buffer_range)?;
        let (allocation, report) = Allocation::ranked_storage(self.ctx.clone(), bytes, policy)?;
        let buffer = GpuBuffer {
            allocation: Arc::new(crate::device_pool::DeviceLease::uncached(allocation)),
            elements: values.len(),
        };
        self.upload_values(&buffer, values)?;
        Ok((buffer, report))
    }
}

/// Exchange metadata is intentionally separate from a DLPack raw data
/// pointer. Only exact storage+transfer, dedicated OPAQUE_FD allocations
/// with a completed producer fence are accepted. This is an unsafe native
/// Vulkan bridge, not a generic external pointer or stream reinterpretation.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForeignVulkanMemory {
    pub adapter_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    pub elements: usize,
    pub allocation_bytes: u64,
    pub memory_type_index: u32,
    pub handle_type: vk::ExternalMemoryHandleTypeFlags,
    pub usage: vk::BufferUsageFlags,
    pub dedicated: bool,
    pub producer_fence_completed: bool,
}

#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForeignVulkanImportReport {
    pub descriptor: ForeignVulkanMemory,
    pub destination_session: u64,
    pub destination_acquire_submissions: u64,
    pub host_staged_copy_bytes: u64,
    pub native_handle_imported: bool,
    pub adapter_kind: AdapterKind,
}

#[cfg(target_os = "linux")]
impl ExternalMemoryTicket {
    /// Producer queue ownership has been released and the actual native
    /// fence already completed during ticket creation.
    pub fn foreign_descriptor(&self) -> ForeignVulkanMemory {
        ForeignVulkanMemory {
            adapter_uuid: self.source.allocation.ctx.info.uuid,
            driver_uuid: self.driver_uuid,
            elements: self.source.len(),
            allocation_bytes: self.source.allocation_bytes(),
            memory_type_index: self.memory_type_index,
            handle_type: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
            usage: SPECIAL_USAGE,
            dedicated: true,
            producer_fence_completed: true,
        }
    }

    /// Consume an opaque FD into a compatible independent Vulkan runtime.
    /// The source allocation remains retained throughout the callback.
    /// No host payload is produced by this operation.
    ///
    /// # Safety
    /// Consumer must import the FD into a dedicated VkDeviceMemory binding,
    /// with exactly the specified usage, adapter, driver and allocation.
    /// It must acquire ownership from VK_QUEUE_FAMILY_EXTERNAL, perform
    /// native work and ensure all work and allocation users have completed
    /// and released their resources before returning (including on failure
    /// or unwind). The FD must be relinquished to Vulkan only after
    /// successful vkAllocateMemory, otherwise it remains owned by Rust.
    /// Consumer must not retain pointers or allocation leases beyond scope.
    pub unsafe fn with_foreign_opaque_fd<T>(
        self,
        consumer_adapter_uuid: [u8; 16],
        consumer_driver_uuid: [u8; 16],
        consume: impl FnOnce(OwnedFd, ForeignVulkanMemory) -> Result<T>,
    ) -> Result<T> {
        let desc = self.foreign_descriptor();
        if desc.adapter_uuid != consumer_adapter_uuid || desc.driver_uuid != consumer_driver_uuid {
            return Err(Error::ForeignBuffer);
        }
        let result = consume(self.fd, desc);
        // Retain exporter even while the independently created native
        // device imports and submits; no payload copy or premature free.
        drop(self.source);
        result
    }
}

#[cfg(target_os = "linux")]
impl VulkanBackend {
    pub fn native_driver_uuid(&self) -> Result<[u8; 16]> {
        driver_uuid(&self.ctx)
    }

    /// Adopt an independently exported dedicated opaque FD after an actual
    /// producer external queue-family release and completed fence. The
    /// driver consumes the FD exactly on successful import; native acquire
    /// completes before the resident buffer can participate in operations.
    /// Unsupported handle types and mismatched geometry are not reinterpreted
    /// or copied by the host.
    ///
    /// # Safety
    /// Caller guarantees that descriptor metadata describes the actual
    /// VkDeviceMemory behind this FD, the producer really submitted the
    /// external release and waited for completion, and producer resources
    /// stay alive through this call. The producer relinquishes access to
    /// the shared payload. This is not proof of synchronization merely
    /// from an untrusted boolean: these premises are a foreign API contract.
    pub unsafe fn import_foreign_opaque_fd(
        &self,
        fd: OwnedFd,
        descriptor: ForeignVulkanMemory,
    ) -> Result<(GpuBuffer, ForeignVulkanImportReport)> {
        self.check_health()?;
        if descriptor.handle_type != vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
            || descriptor.usage != SPECIAL_USAGE
            || !descriptor.dedicated
            || !descriptor.producer_fence_completed
        {
            return Err(Error::TransferPathMismatch);
        }
        if descriptor.adapter_uuid != self.info().uuid
            || descriptor.driver_uuid != self.native_driver_uuid()?
        {
            return Err(Error::ForeignBuffer);
        }
        let cap = self.native_memory_capabilities()?;
        if !cap.opaque_fd_importable {
            return Err(Error::Unsupported(
                "foreign opaque FD import unsupported".into(),
            ));
        }
        let (buffer, _) = self.special_buffer(
            descriptor.elements,
            SpecialMemory::ImportFd {
                fd,
                memory_type_index: descriptor.memory_type_index,
                allocation_bytes: descriptor.allocation_bytes,
            },
        )?;
        let duration = ownership_barrier(&self.ctx, buffer.allocation.buffer, false)?;
        self.stats.completed(duration);
        Ok((
            buffer,
            ForeignVulkanImportReport {
                descriptor,
                destination_session: self.session_id(),
                destination_acquire_submissions: 1,
                host_staged_copy_bytes: 0,
                native_handle_imported: true,
                adapter_kind: self.info().kind,
            },
        ))
    }
}
