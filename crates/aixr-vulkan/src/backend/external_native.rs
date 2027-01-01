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

/// An immutable retained native allocation. Cloning retains ownership; no payload copy.
#[derive(Clone)]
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

/// Actual resident source copy and external handoff accounting. The one
/// native device copy creates dedicated export-compatible memory; the shared
/// imported allocation itself is not staged through host tensor bytes.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentExternalReport {
    pub external: NativeExternalReport,
    pub source_offset_elements: usize,
    pub native_resident_copy_bytes: u64,
    pub source_copy_release_submissions: u64,
}

#[cfg(target_os = "linux")]
fn compatible_external_pair(source: &VulkanBackend, dest: &VulkanBackend) -> Result<()> {
    source.check_health()?;
    dest.check_health()?;
    if source.same_session(dest) {
        return Err(Error::TransferPathMismatch);
    }
    if source.info().uuid != dest.info().uuid
        || source.native_driver_uuid()? != dest.native_driver_uuid()?
    {
        return Err(Error::ForeignBuffer);
    }
    let a = source.native_memory_capabilities()?;
    let b = dest.native_memory_capabilities()?;
    if !a.opaque_fd_exportable
        || !a.opaque_fd_importable
        || !b.opaque_fd_importable
        || !b.opaque_fd_exportable
    {
        return Err(Error::Unsupported(
            "resident external FD transfer unsupported".into(),
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
impl VulkanBackend {
    /// Copy a resident contiguous range to a dedicated external allocation
    /// using one real VkCmdCopyBuffer and external ownership-release barrier.
    /// The original immutable source buffer remains usable. No intermediate
    /// CPU vector or payload upload/download is used.
    pub fn export_resident_range(
        &self,
        input: &GpuBuffer,
        range: std::ops::Range<usize>,
        budget: crate::TransferBudget,
    ) -> Result<ExternalMemoryTicket> {
        self.check(input)?;
        let region = crate::transfer::TransferRegion::new(input.len(), range, budget)?;
        if region.elements == 0 {
            return Err(Error::InvalidShape("empty resident external range".into()));
        }
        let cap = self.native_memory_capabilities()?;
        if !cap.opaque_fd_exportable || !cap.opaque_fd_importable {
            return Err(Error::Unsupported(
                "resident external FD export unsupported".into(),
            ));
        }
        let driver_uuid = driver_uuid(&self.ctx)?;
        let (source, memory_type_index) =
            self.special_buffer(region.elements, SpecialMemory::ExportFd)?;
        let fd = source.allocation.external_fd()?;
        let queue = self
            .ctx
            .info
            .compute_queue_family
            .ok_or_else(|| Error::Internal("missing native queue family".into()))?;
        let duration = self.ctx.submit(|cmd| unsafe {
            self.ctx.device.cmd_copy_buffer(
                cmd,
                input.allocation.buffer,
                source.allocation.buffer,
                &[vk::BufferCopy::default()
                    .src_offset(region.offset)
                    .size(region.bytes)],
            );
            let release = vk::BufferMemoryBarrier::default()
                .buffer(source.allocation.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::empty())
                .src_queue_family_index(queue)
                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL);
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[release],
                &[],
            );
        })?;
        self.stats.completed(duration);
        super::add_counter(&self.stats.device_copy_bytes, region.bytes);
        Ok(ExternalMemoryTicket {
            source,
            fd,
            driver_uuid,
            memory_type_index,
        })
    }
    /// Genuine same-native-adapter cross-logical-context resident handoff.
    /// Both sessions and ranges preflight before allocation or traffic.
    /// This path uses host fence completion but never host payload copying.
    pub fn copy_external_resident_from(
        &self,
        source: &VulkanBackend,
        input: &GpuBuffer,
        range: std::ops::Range<usize>,
        budget: crate::TransferBudget,
    ) -> Result<(GpuBuffer, ResidentExternalReport)> {
        compatible_external_pair(source, self)?;
        source.check(input)?;
        let region = crate::transfer::TransferRegion::new(input.len(), range.clone(), budget)?;
        if region.elements == 0 {
            return Err(Error::InvalidShape("empty resident external range".into()));
        }
        memory::f32_buffer_bytes(region.elements, self.info().max_storage_buffer_range)?;
        let ticket = source.export_resident_range(input, range, budget)?;
        let (output, external) = self.import_native_values(ticket)?;
        Ok((
            output,
            ResidentExternalReport {
                external,
                source_offset_elements: region.start,
                native_resident_copy_bytes: region.bytes,
                source_copy_release_submissions: 1,
            },
        ))
    }

    /// Bounded asynchronous resident external transfer. Actual native
    /// submissions are performed by an owned worker; dropping or cancelling
    /// the transfer never abandons an in-flight Vulkan allocation. Cancellation
    /// is logical result suppression, not a claim of queue interruption.
    pub fn submit_external_resident(
        &self,
        source: &VulkanBackend,
        input: &GpuBuffer,
        range: std::ops::Range<usize>,
        budget: crate::TransferBudget,
    ) -> Result<PendingResidentExternal> {
        use std::sync::atomic::Ordering;
        compatible_external_pair(source, self)?;
        source.check(input)?;
        let region = crate::transfer::TransferRegion::new(input.len(), range.clone(), budget)?;
        if region.elements == 0 {
            return Err(Error::InvalidShape("empty resident external range".into()));
        }
        memory::f32_buffer_bytes(region.elements, self.info().max_storage_buffer_range)?;
        // Bound actual worker ownership, including workers whose caller
        // has not consumed their result yet; the pending lease owns the quota.
        EXTERNAL_WORKERS
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                (v < MAX_EXTERNAL_WORKERS).then_some(v + 1)
            })
            .map_err(|v| Error::Limit {
                name: "resident external workers",
                requested: (v + 1) as u64,
                maximum: MAX_EXTERNAL_WORKERS as u64,
            })?;
        let guard = ExternalWorkerGuard;
        let (dest, src, buffer) = (self.clone(), source.clone(), input.clone());
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = cancelled.clone();
        let worker = std::thread::Builder::new()
            .name("aixr-external-resident".into())
            .spawn(move || {
                if flag.load(Ordering::Acquire) {
                    return Err(Error::AsyncCancelled);
                }
                let result = dest.copy_external_resident_from(&src, &buffer, range, budget);
                // Native completion already drained source/destination fences.
                if flag.load(Ordering::Acquire) {
                    return Err(Error::AsyncCancelled);
                }
                result
            })
            .map_err(|e| Error::Internal(format!("external worker spawn: {e}")))?;
        Ok(PendingResidentExternal {
            worker: Some(worker),
            cancelled,
            _guard: guard,
        })
    }
}
#[cfg(target_os = "linux")]
const MAX_EXTERNAL_WORKERS: usize = 16;
#[cfg(target_os = "linux")]
static EXTERNAL_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(target_os = "linux")]
struct ExternalWorkerGuard;
#[cfg(target_os = "linux")]
impl Drop for ExternalWorkerGuard {
    fn drop(&mut self) {
        EXTERNAL_WORKERS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}
#[cfg(target_os = "linux")]
pub struct PendingResidentExternal {
    worker: Option<std::thread::JoinHandle<Result<(GpuBuffer, ResidentExternalReport)>>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    _guard: ExternalWorkerGuard,
}
#[cfg(target_os = "linux")]
impl PendingResidentExternal {
    pub fn is_finished(&self) -> bool {
        self.worker.as_ref().is_none_or(|w| w.is_finished())
    }
    /// Suppress publication even if the native worker completed just before
    /// the call. Native work and resources remain owned until the join.
    pub fn cancel(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }
    pub fn wait(mut self) -> Result<(GpuBuffer, ResidentExternalReport)> {
        let result = self
            .worker
            .take()
            .ok_or(Error::UnknownEvent)?
            .join()
            .map_err(|_| Error::Internal("external transfer worker panicked".into()))?;
        if self.cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::AsyncCancelled);
        }
        result
    }
}
#[cfg(target_os = "linux")]
impl Drop for PendingResidentExternal {
    fn drop(&mut self) {
        self.cancel();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Native stream graph over independently owned logical contexts. Values
/// are always resident; only explicitly named transfers can cross contexts.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternalStreamOp {
    Copy {
        input: usize,
        destination: usize,
        range: std::ops::Range<usize>,
    },
    Binary {
        lhs: usize,
        rhs: usize,
        operation: super::BinaryOp,
    },
    Unary {
        input: usize,
        operation: super::UnaryOp,
    },
}
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalStreamLimits {
    pub max_nodes: usize,
    pub max_live_bytes: u64,
    pub max_transfer_bytes: u64,
}
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResidentValueInfo {
    session: usize,
    elements: usize,
}
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalStreamPlanSummary {
    pub inputs: usize,
    pub nodes: usize,
    pub outputs: usize,
    pub transfer_nodes: usize,
    pub transfer_bytes: u64,
    pub planned_peak_logical_bytes: u64,
}
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalStreamReport {
    pub plan: ExternalStreamPlanSummary,
    pub executed_nodes: usize,
    pub actual_external_transfers: Vec<ResidentExternalReport>,
    pub observed_peak_logical_bytes: u64,
    /// Native queue/fence completion is mandatory at every inter-context
    /// handoff. This is not a physical peer link bandwidth claim.
    pub host_staged_payload_bytes: u64,
}
#[cfg(target_os = "linux")]
pub struct ResidentExternalStream {
    sessions: Vec<VulkanBackend>,
    inputs: Vec<GpuBuffer>,
    operations: Vec<ExternalStreamOp>,
    outputs: Vec<usize>,
    infos: Vec<ResidentValueInfo>,
    consumers: Vec<usize>,
    summary: ExternalStreamPlanSummary,
}
#[cfg(target_os = "linux")]
impl ExternalStreamOp {
    fn dependencies(&self) -> [Option<usize>; 2] {
        match self {
            Self::Copy { input, .. } | Self::Unary { input, .. } => [Some(*input), None],
            Self::Binary { lhs, rhs, .. } => [Some(*lhs), Some(*rhs)],
        }
    }
}
#[cfg(target_os = "linux")]
fn value_bytes(info: ResidentValueInfo) -> Result<u64> {
    u64::try_from(info.elements)
        .map_err(|_| Error::Overflow)?
        .checked_mul(4)
        .ok_or(Error::Overflow)
}
#[cfg(target_os = "linux")]
fn stream_error(message: &str) -> Error {
    Error::InvalidShape(message.into())
}

#[cfg(target_os = "linux")]
impl ResidentExternalStream {
    /// Seal a stream graph and derive exact logical liveness. No shader,
    /// payload copy or device memory allocation occurs during preflight.
    /// Node IDs are inputs in caller order followed by operation order.
    pub fn prepare(
        sessions: &[VulkanBackend],
        inputs: &[(usize, GpuBuffer)],
        operations: &[ExternalStreamOp],
        outputs: &[usize],
        limits: ExternalStreamLimits,
    ) -> Result<Self> {
        use std::collections::BTreeSet;
        if sessions.is_empty()
            || sessions.len() > 8
            || inputs.is_empty()
            || inputs.len() > 256
            || operations.len() > limits.max_nodes
            || operations.len() > 4096
            || outputs.is_empty()
            || outputs.len() > 256
        {
            return Err(stream_error("native external stream cardinality cap"));
        }
        let mut session_ids = BTreeSet::new();
        for s in sessions {
            s.check_health()?;
            if !session_ids.insert(s.session_id()) {
                return Err(stream_error("duplicate native external stream session"));
            }
        }
        let mut infos = Vec::with_capacity(inputs.len() + operations.len());
        for (session, input) in inputs {
            sessions
                .get(*session)
                .ok_or(Error::ForeignBuffer)?
                .check(input)?;
            if input.is_empty() {
                return Err(stream_error("empty native external stream input"));
            }
            infos.push(ResidentValueInfo {
                session: *session,
                elements: input.len(),
            });
        }
        let mut transfer_nodes = 0usize;
        let mut transfer_bytes = 0u64;
        for op in operations {
            let input_info = |id: usize| {
                infos.get(id).copied().ok_or_else(|| {
                    stream_error("native external stream forward or invalid reference")
                })
            };
            let info = match op {
                ExternalStreamOp::Copy {
                    input,
                    destination,
                    range,
                } => {
                    let source = input_info(*input)?;
                    let dest = sessions.get(*destination).ok_or(Error::ForeignBuffer)?;
                    compatible_external_pair(&sessions[source.session], dest)?;
                    let region = crate::transfer::TransferRegion::new(
                        source.elements,
                        range.clone(),
                        crate::TransferBudget {
                            max_payload_bytes: limits.max_transfer_bytes,
                        },
                    )?;
                    if region.elements == 0 {
                        return Err(stream_error("empty stream transfer range"));
                    }
                    transfer_nodes += 1;
                    transfer_bytes = transfer_bytes
                        .checked_add(region.bytes)
                        .ok_or(Error::Overflow)?;
                    if transfer_bytes > limits.max_transfer_bytes {
                        return Err(Error::Limit {
                            name: "stream transfer bytes",
                            requested: transfer_bytes,
                            maximum: limits.max_transfer_bytes,
                        });
                    }
                    ResidentValueInfo {
                        session: *destination,
                        elements: region.elements,
                    }
                }
                ExternalStreamOp::Binary { lhs, rhs, .. } => {
                    let a = input_info(*lhs)?;
                    let b = input_info(*rhs)?;
                    if a != b {
                        return Err(stream_error(
                            "cross-context or mismatched stream binary operands",
                        ));
                    }
                    a
                }
                ExternalStreamOp::Unary { input, .. } => input_info(*input)?,
            };
            memory::f32_buffer_bytes(
                info.elements,
                sessions[info.session].info().max_storage_buffer_range,
            )?;
            infos.push(info);
        }
        let mut consumers = vec![0usize; infos.len()];
        for op in operations {
            for i in op.dependencies().into_iter().flatten() {
                consumers[i] = consumers[i].checked_add(1).ok_or(Error::Overflow)?;
            }
        }
        let mut distinct = BTreeSet::new();
        for &out in outputs {
            if out >= infos.len() || !distinct.insert(out) {
                return Err(stream_error("invalid/duplicate external stream output"));
            }
            consumers[out] += 1;
        }
        // Explicitly model allocation before last-use retirement. Include
        // pinned inputs and final outputs; this is logical payload accounting,
        // not physical VkDeviceMemory budget or staging overhead.
        let mut live = infos[..inputs.len()].iter().try_fold(0u64, |a, i| {
            a.checked_add(value_bytes(*i)?).ok_or(Error::Overflow)
        })?;
        let mut peak = live;
        let mut refs = consumers.clone();
        for i in 0..inputs.len() {
            if refs[i] == 0 {
                live -= value_bytes(infos[i])?;
            }
        }
        for (offset, op) in operations.iter().enumerate() {
            let id = inputs.len() + offset;
            live = live
                .checked_add(value_bytes(infos[id])?)
                .ok_or(Error::Overflow)?;
            peak = peak.max(live);
            for dep in op.dependencies().into_iter().flatten() {
                refs[dep] -= 1;
                if refs[dep] == 0 {
                    live -= value_bytes(infos[dep])?;
                }
            }
            if refs[id] == 0 {
                live -= value_bytes(infos[id])?;
            }
        }
        if peak > limits.max_live_bytes {
            return Err(Error::Limit {
                name: "external stream logical live bytes",
                requested: peak,
                maximum: limits.max_live_bytes,
            });
        }
        let summary = ExternalStreamPlanSummary {
            inputs: inputs.len(),
            nodes: operations.len(),
            outputs: outputs.len(),
            transfer_nodes,
            transfer_bytes,
            planned_peak_logical_bytes: peak,
        };
        Ok(Self {
            sessions: sessions.to_vec(),
            inputs: inputs.iter().map(|(_, x)| x.clone()).collect(),
            operations: operations.to_vec(),
            outputs: outputs.to_vec(),
            infos,
            consumers,
            summary,
        })
    }
    pub fn summary(&self) -> &ExternalStreamPlanSummary {
        &self.summary
    }
    /// Execute one sealed stream on the owning worker/caller. Each command
    /// is genuine Vulkan; native fence completion gates all value retirement.
    /// A cancellation drains all completed work then drops every unpublished
    /// value. Source input allocations remain immutable and externally owned.
    pub fn execute(
        self,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(Vec<GpuBuffer>, ExternalStreamReport)> {
        if cancelled() {
            return Err(Error::AsyncCancelled);
        }
        let mut live = self.infos[..self.inputs.len()]
            .iter()
            .try_fold(0u64, |a, i| {
                a.checked_add(value_bytes(*i)?).ok_or(Error::Overflow)
            })?;
        let mut peak = live;
        let mut values: Vec<Option<GpuBuffer>> = self.inputs.into_iter().map(Some).collect();
        let mut refs = self.consumers;
        for (i, v) in values.iter_mut().enumerate() {
            if refs[i] == 0 {
                v.take();
                live -= value_bytes(self.infos[i])?;
            }
        }
        let mut transfers = Vec::new();
        transfers
            .try_reserve_exact(self.summary.transfer_nodes)
            .map_err(|_| Error::Internal("external stream report allocation".into()))?;
        for op in &self.operations {
            if cancelled() {
                return Err(Error::AsyncCancelled);
            }
            let id = values.len();
            let info = self.infos[id];
            let session = &self.sessions[info.session];
            let get = |i: usize| {
                values
                    .get(i)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| Error::Internal("stream value retired prematurely".into()))
            };
            let result = match op {
                ExternalStreamOp::Copy { input, range, .. } => {
                    let source = &self.sessions[self.infos[*input].session];
                    let (buffer, report) = session.copy_external_resident_from(
                        source,
                        get(*input)?,
                        range.clone(),
                        crate::TransferBudget::UNLIMITED,
                    )?;
                    transfers.push(report);
                    buffer
                }
                ExternalStreamOp::Binary {
                    lhs,
                    rhs,
                    operation,
                } => session.binary_buffers(*operation, get(*lhs)?, get(*rhs)?)?,
                ExternalStreamOp::Unary { input, operation } => {
                    session.unary_buffer(*operation, get(*input)?)?
                }
            };
            if result.len() != info.elements {
                return Err(Error::Internal(
                    "native stream result extent mismatch".into(),
                ));
            }
            live = live
                .checked_add(value_bytes(info)?)
                .ok_or(Error::Overflow)?;
            peak = peak.max(live);
            values.push(Some(result));
            for dep in op.dependencies().into_iter().flatten() {
                refs[dep] -= 1;
                if refs[dep] == 0 {
                    values[dep].take();
                    live -= value_bytes(self.infos[dep])?;
                }
            }
            if refs[id] == 0 {
                values[id].take();
                live -= value_bytes(info)?;
            }
        }
        if cancelled() {
            return Err(Error::AsyncCancelled);
        }
        if peak != self.summary.planned_peak_logical_bytes {
            return Err(Error::Internal("external stream liveness mismatch".into()));
        }
        let results = self
            .outputs
            .iter()
            .map(|&i| {
                values[i]
                    .take()
                    .ok_or_else(|| Error::Internal("missing external stream output".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let host_staged_payload_bytes = transfers.iter().try_fold(0u64, |a, r| {
            a.checked_add(r.external.host_staged_copy_bytes)
                .ok_or(Error::Overflow)
        })?;
        let report = ExternalStreamReport {
            executed_nodes: self.operations.len(),
            plan: self.summary,
            actual_external_transfers: transfers,
            observed_peak_logical_bytes: peak,
            host_staged_payload_bytes,
        };
        Ok((results, report))
    }
}

#[cfg(target_os = "linux")]
type ExternalStreamResult = Result<(Vec<GpuBuffer>, ExternalStreamReport)>;
#[cfg(target_os = "linux")]
pub struct PendingExternalStream {
    worker: Option<std::thread::JoinHandle<ExternalStreamResult>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    _guard: ExternalWorkerGuard,
}
#[cfg(target_os = "linux")]
impl ResidentExternalStream {
    /// Queue the whole sealed stream on one bounded host worker. The caller
    /// does not synchronize each inter-context hop; returned data is visible
    /// only after the native DAG reaches its terminal fenced state.
    pub fn submit(self) -> Result<PendingExternalStream> {
        use std::sync::atomic::Ordering;
        EXTERNAL_WORKERS
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                (v < MAX_EXTERNAL_WORKERS).then_some(v + 1)
            })
            .map_err(|v| Error::Limit {
                name: "resident external workers",
                requested: (v + 1) as u64,
                maximum: MAX_EXTERNAL_WORKERS as u64,
            })?;
        let guard = ExternalWorkerGuard;
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = cancelled.clone();
        let worker = std::thread::Builder::new()
            .name("aixr-native-external-stream".into())
            .spawn(move || self.execute(|| flag.load(Ordering::Acquire)))
            .map_err(|e| Error::Internal(format!("external stream worker spawn: {e}")))?;
        Ok(PendingExternalStream {
            worker: Some(worker),
            cancelled,
            _guard: guard,
        })
    }
}
#[cfg(target_os = "linux")]
impl PendingExternalStream {
    pub fn is_finished(&self) -> bool {
        self.worker.as_ref().is_none_or(|w| w.is_finished())
    }
    pub fn cancel(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }
    pub fn wait(mut self) -> Result<(Vec<GpuBuffer>, ExternalStreamReport)> {
        let result = self
            .worker
            .take()
            .ok_or(Error::UnknownEvent)?
            .join()
            .map_err(|_| Error::Internal("external stream worker panicked".into()))?;
        if self.cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::AsyncCancelled);
        }
        result
    }
}
#[cfg(target_os = "linux")]
impl Drop for PendingExternalStream {
    fn drop(&mut self) {
        self.cancel();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
