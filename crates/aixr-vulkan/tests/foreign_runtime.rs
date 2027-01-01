#![cfg(target_os = "linux")]
//! Independently constructed native Vulkan device/queue, explicitly
//! acquires/releases external queue ownership. No Aixr VulkanBackend is
//! used inside Foreign; only raw Vulkan calls from the separate runtime.
use aixr_vulkan::*;
use ash::{vk, Device, Entry, Instance};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);
struct Foreign {
    _entry: Entry,
    instance: Instance,
    device: Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    uuid: [u8; 16],
    driver: [u8; 16],
    family: u32,
    queue: vk::Queue,
    pool: vk::CommandPool,
}
struct Buffer<'a> {
    foreign: &'a Foreign,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    index: u32,
    allocation_bytes: u64,
}
impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        // Independent runtime waits for all possible outstanding uses even
        // if assertion/test path unwinds.
        unsafe {
            self.foreign.device.device_wait_idle().unwrap();
            self.foreign.device.destroy_buffer(self.buffer, None);
            self.foreign.device.free_memory(self.memory, None);
        }
    }
}
impl Drop for Foreign {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
impl Foreign {
    fn open(uuid: [u8; 16], driver: [u8; 16]) -> Self {
        unsafe {
            let entry = Entry::load().unwrap();
            let app = vk::ApplicationInfo::default()
                .application_name(c"Aixr independent foreign consumer")
                .api_version(vk::API_VERSION_1_1);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .unwrap();
            let physical = instance
                .enumerate_physical_devices()
                .unwrap()
                .into_iter()
                .find(|&p| {
                    let mut id = vk::PhysicalDeviceIDProperties::default();
                    instance.get_physical_device_properties2(
                        p,
                        &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id),
                    );
                    id.device_uuid == uuid && id.driver_uuid == driver
                })
                .unwrap();
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.queue_count > 0)
                .unwrap() as u32;
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let extensions = [ash::khr::external_memory_fd::NAME.as_ptr()];
            let device = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queues)
                        .enabled_extension_names(&extensions),
                    None,
                )
                .unwrap();
            let queue = device.get_device_queue(family, 0);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
                .unwrap();
            let memory = instance.get_physical_device_memory_properties(physical);
            Self {
                _entry: entry,
                instance,
                device,
                memory,
                uuid,
                driver,
                family,
                queue,
                pool,
            }
        }
    }
    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
        (0..self.memory.memory_type_count)
            .find(|&i| {
                bits & (1 << i) != 0
                    && self.memory.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .unwrap()
    }
    fn dedicated_external(
        &self,
        bytes: u64,
        import: Option<(OwnedFd, ForeignVulkanMemory)>,
    ) -> Buffer<'_> {
        unsafe {
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let buffer = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(USAGE)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .push_next(&mut ext),
                    None,
                )
                .unwrap();
            let req = self.device.get_buffer_memory_requirements(buffer);
            let index = if let Some((_, desc)) = &import {
                assert_eq!(desc.adapter_uuid, self.uuid);
                assert_eq!(desc.driver_uuid, self.driver);
                assert_eq!(desc.usage, USAGE);
                assert!(desc.dedicated && desc.producer_fence_completed);
                assert_eq!(
                    desc.handle_type,
                    vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
                );
                assert_eq!(req.size, desc.allocation_bytes);
                assert_ne!(req.memory_type_bits & (1 << desc.memory_type_index), 0);
                desc.memory_type_index
            } else {
                self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            };
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let mut export_info = vk::ExportMemoryAllocateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let mut import_info = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let mut info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(index)
                .push_next(&mut dedicated);
            if let Some((fd, _)) = &import {
                import_info = import_info.fd(fd.as_raw_fd());
                info = info.push_next(&mut import_info);
            } else {
                info = info.push_next(&mut export_info);
            }
            let memory = self.device.allocate_memory(&info, None).unwrap();
            if let Some((fd, _)) = import {
                let _ = fd.into_raw_fd();
            }
            self.device.bind_buffer_memory(buffer, memory, 0).unwrap();
            Buffer {
                foreign: self,
                buffer,
                memory,
                index,
                allocation_bytes: req.size,
            }
        }
    }
    fn staging(&self, bytes: u64) -> Buffer<'_> {
        unsafe {
            let buffer = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap();
            let req = self.device.get_buffer_memory_requirements(buffer);
            let index = self.memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
            let memory = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(index),
                    None,
                )
                .unwrap();
            self.device.bind_buffer_memory(buffer, memory, 0).unwrap();
            Buffer {
                foreign: self,
                buffer,
                memory,
                index,
                allocation_bytes: req.size,
            }
        }
    }
    fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) {
        unsafe {
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            record(cmd);
            self.device.end_command_buffer(cmd).unwrap();
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    fence,
                )
                .unwrap();
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .unwrap();
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.pool, &[cmd]);
        }
    }
    fn ownership(&self, cmd: vk::CommandBuffer, buffer: vk::Buffer, release: bool) {
        let barrier = vk::BufferMemoryBarrier::default()
            .buffer(buffer)
            .size(vk::WHOLE_SIZE)
            .src_queue_family_index(if release {
                self.family
            } else {
                vk::QUEUE_FAMILY_EXTERNAL
            })
            .dst_queue_family_index(if release {
                vk::QUEUE_FAMILY_EXTERNAL
            } else {
                self.family
            })
            .src_access_mask(if release {
                vk::AccessFlags::TRANSFER_WRITE
            } else {
                vk::AccessFlags::empty()
            })
            .dst_access_mask(if release {
                vk::AccessFlags::empty()
            } else {
                vk::AccessFlags::TRANSFER_READ
            });
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                if release {
                    vk::PipelineStageFlags::TRANSFER
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                if release {
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE
                } else {
                    vk::PipelineStageFlags::TRANSFER
                },
                vk::DependencyFlags::empty(),
                &[],
                &[barrier],
                &[],
            );
        }
    }
    fn read_import(&self, fd: OwnedFd, desc: ForeignVulkanMemory) -> Vec<u32> {
        let bytes = desc.elements as u64 * 4;
        let b = self.dedicated_external(bytes, Some((fd, desc)));
        let staging = self.staging(bytes);
        self.submit(|cmd| {
            self.ownership(cmd, b.buffer, false);
            unsafe {
                self.device.cmd_copy_buffer(
                    cmd,
                    b.buffer,
                    staging.buffer,
                    &[vk::BufferCopy::default().size(bytes)],
                );
            }
        });
        unsafe {
            let data = self
                .device
                .map_memory(staging.memory, 0, bytes, vk::MemoryMapFlags::empty())
                .unwrap();
            let result = std::slice::from_raw_parts(data.cast::<u32>(), desc.elements).to_vec();
            self.device.unmap_memory(staging.memory);
            result
        }
    }
    fn produce(&self, words: &[u32]) -> (Buffer<'_>, OwnedFd, ForeignVulkanMemory) {
        let b = self.dedicated_external(words.len() as u64 * 4, None);
        self.submit(|cmd| {
            for (i, &word) in words.iter().enumerate() {
                unsafe {
                    self.device
                        .cmd_fill_buffer(cmd, b.buffer, i as u64 * 4, 4, word);
                }
            }
            self.ownership(cmd, b.buffer, true);
        });
        let extension = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
        let fd = unsafe {
            extension
                .get_memory_fd(
                    &vk::MemoryGetFdInfoKHR::default()
                        .memory(b.memory)
                        .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD),
                )
                .unwrap()
        };
        let descriptor = ForeignVulkanMemory {
            adapter_uuid: self.uuid,
            driver_uuid: self.driver,
            elements: words.len(),
            allocation_bytes: b.allocation_bytes,
            memory_type_index: b.index,
            handle_type: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
            usage: USAGE,
            dedicated: true,
            producer_fence_completed: true,
        };
        (b, unsafe { OwnedFd::from_raw_fd(fd) }, descriptor)
    }
}

#[test]
#[ignore = "actual Vulkan/Linux opaque FD support required"]
fn independent_vulkan_runtime_bidirectional_external_payload() {
    let devices = enumerate_devices().unwrap();
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let backend = VulkanBackend::open(
        AdapterSelector::ExpectedUuid {
            index,
            uuid: devices[index].uuid,
        },
        AdapterPolicy::AnyVulkan,
    )
    .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(backend.info().kind, AdapterKind::SoftwareCpu);
    }
    let caps = backend.native_memory_capabilities().unwrap();
    if !caps.opaque_fd_importable || !caps.opaque_fd_exportable {
        println!("NOT_RUN_UNSUPPORTED actual opaque FD capabilities {caps:?}");
        return;
    }
    let driver = backend.native_driver_uuid().unwrap();
    println!(
        "foreign device {} {:?}, device UUID {:02x?}, driver UUID {:02x?}, driver version {}",
        backend.info().name,
        backend.info().kind,
        backend.info().uuid,
        driver,
        backend.info().driver_version
    );
    let foreign = Foreign::open(backend.info().uuid, driver);
    let mut exact = 0;
    for size in [1usize, 63, 65, 513, 1027, 4097] {
        let values = (0..size)
            .map(|i| ((i * 71 + 13) % 83) as f32 / 4.0 - 10.0)
            .collect::<Vec<_>>();
        let words = values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let ticket = backend.export_native_values(&values).unwrap();
        let before = backend.stats();
        let foreign_words = unsafe {
            ticket.with_foreign_opaque_fd(foreign.uuid, foreign.driver, |fd, desc| {
                Ok(foreign.read_import(fd, desc))
            })
        }
        .unwrap();
        assert_eq!(foreign_words, words);
        exact += size;
        assert_eq!(backend.stats(), before);
        assert_eq!(backend.memory_usage().device.live_bytes, 0);
        let (source, fd, desc) = foreign.produce(&words);
        let before = backend.stats();
        let (native, report) = unsafe { backend.import_foreign_opaque_fd(fd, desc) }.unwrap();
        assert!(report.native_handle_imported);
        assert_eq!(report.host_staged_copy_bytes, 0);
        assert_eq!(report.adapter_kind, backend.info().kind);
        assert_eq!(
            backend.stats().tensor_upload_bytes,
            before.tensor_upload_bytes
        );
        assert_eq!(backend.stats().download_bytes, before.download_bytes);
        assert_eq!(backend.stats().submissions - before.submissions, 1);
        // Foreign producer allocation can be destroyed after imported
        // ownership acquisition; the native imported lease is independent.
        drop(source);
        let result = backend
            .binary_buffers(BinaryOp::Add, &native, &native)
            .unwrap();
        assert_eq!(
            backend.download(&result).unwrap(),
            values.iter().map(|x| x + x).collect::<Vec<_>>()
        );
        assert_eq!(backend.download(&native).unwrap(), values);
        exact += size * 2;
        drop(result);
        drop(native);
        assert_eq!(backend.memory_usage().device.live_bytes, 0);
    }
    // Test preflight rejection before foreign driver sees malformed metadata.
    let mut foreign_id = foreign.uuid;
    foreign_id[0] ^= 1;
    let ticket = backend.export_native_values(&[1.0]).unwrap();
    assert!(unsafe {
        ticket.with_foreign_opaque_fd::<()>(foreign_id, foreign.driver, |_, _| {
            panic!("foreign mismatch must fail")
        })
    }
    .is_err());
    for bad in 0..4 {
        let (_source, fd, mut desc) = foreign.produce(&[1.0f32.to_bits()]);
        match bad {
            0 => desc.handle_type = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            1 => desc.producer_fence_completed = false,
            2 => desc.driver_uuid[0] ^= 1,
            _ => desc.allocation_bytes += 4,
        }
        assert!(unsafe { backend.import_foreign_opaque_fd(fd, desc) }.is_err());
    }
    assert_eq!(backend.memory_usage().device.live_bytes, 0);
    println!("independent native Vulkan exchange {:?}: {exact} exact scalars across both directions, 5 rejected mismatches, 0 staged import/export bytes",backend.info().kind);
}
