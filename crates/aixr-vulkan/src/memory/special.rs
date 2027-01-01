//! Dedicated native buffer allocation for features that must not share or
//! enter the ordinary VkDeviceMemory/range caches.
use super::{choose_memory_type, Allocation, Backing};
use crate::{context::Context, ledger::Category, Error, Result};
use ash::vk;
use std::sync::Arc;

#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, IntoRawFd, OwnedFd};

pub(crate) const SPECIAL_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

pub(crate) enum SpecialMemory {
    Address,
    #[cfg(target_os = "linux")]
    ExportFd,
    #[cfg(target_os = "linux")]
    ImportFd {
        fd: OwnedFd,
        memory_type_index: u32,
        allocation_bytes: u64,
    },
}

pub(crate) struct SpecialAllocation {
    pub allocation: Allocation,
    pub memory_type_index: u32,
}

impl Allocation {
    pub(crate) fn new_special(
        ctx: Arc<Context>,
        bytes: u64,
        mode: SpecialMemory,
    ) -> Result<SpecialAllocation> {
        ctx.check_health()?;
        if bytes == 0 {
            return Err(Error::InvalidShape(
                "special native buffer cannot be empty".into(),
            ));
        }
        let needs_address = matches!(mode, SpecialMemory::Address);
        if needs_address && !ctx.buffer_address_extension {
            return Err(Error::Unsupported(
                "KHR buffer device address not enabled".into(),
            ));
        }
        let external = !needs_address;
        if external && !ctx.external_memory_fd {
            return Err(Error::Unsupported(
                "KHR external memory FD not enabled".into(),
            ));
        }
        let mut external_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut create = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(if needs_address {
                SPECIAL_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            } else {
                SPECIAL_USAGE
            })
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if external {
            create = create.push_next(&mut external_info);
        }
        let buffer = unsafe { ctx.device.create_buffer(&create, None) }
            .map_err(|e| Error::vk("vkCreateBuffer special", e))?;
        let requirements = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let make_memory=|| -> Result<(vk::DeviceMemory,u32,vk::MemoryPropertyFlags,crate::ledger::Reservation)> {
            let required=vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let (index, flags)=choose_memory_type(&ctx.memory,requirements.memory_type_bits,required,vk::MemoryPropertyFlags::empty())
                .ok_or(Error::NoMemoryType { required, type_bits: requirements.memory_type_bits })?;
            #[cfg(target_os="linux")]
            let (index, flags) = if let SpecialMemory::ImportFd { memory_type_index, allocation_bytes,.. }=&mode {
                // OPAQUE_FD import requires the memory type index and size
                // matching the exporter. We only admit our own ticket on the
                // exact same physical device+driver UUID; no arbitrary FD.
                let t=ctx.memory.memory_types[..ctx.memory.memory_type_count as usize]
                    .get(*memory_type_index as usize).ok_or(Error::ForeignBuffer)?;
                let bit=1u32.checked_shl(*memory_type_index).ok_or(Error::Overflow)?;
                if requirements.memory_type_bits & bit==0 || !t.property_flags.contains(required)
                    || requirements.size != *allocation_bytes {
                    return Err(Error::ForeignBuffer);
                }
                (*memory_type_index,t.property_flags)
            } else { (index, flags) };
            let mut reservation=ctx.ledger.reserve_at(Category::Tensor,requirements.size,"special-buffer",index,ctx.memory.memory_types[index as usize].heap_index)?;
            let mut dedicated=vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let mut address=vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            #[cfg(target_os="linux")]
            let mut export=vk::ExportMemoryAllocateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            #[cfg(target_os="linux")]
            let mut import=vk::ImportMemoryFdInfoKHR::default().handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let mut info=vk::MemoryAllocateInfo::default().allocation_size(requirements.size)
                .memory_type_index(index).push_next(&mut dedicated);
            match &mode {
                SpecialMemory::Address=>{info=info.push_next(&mut address);}
                #[cfg(target_os="linux")]
                SpecialMemory::ExportFd=>{info=info.push_next(&mut export);}
                #[cfg(target_os="linux")]
                SpecialMemory::ImportFd {fd,..} => {
                    import=import.fd(fd.as_raw_fd());
                    info=info.push_next(&mut import);
                }
            }
            let memory=unsafe { ctx.allocate_memory(&info,Category::Tensor) }.map_err(|e| Error::vk("vkAllocateMemory special",e))?;
            // On success Vulkan owns an imported FD, even if binding fails.
            // In all other paths Rust retains and closes it normally.
            #[cfg(target_os="linux")]
            if let SpecialMemory::ImportFd {fd,..}=mode {
                let _=fd.into_raw_fd();
            }
            if let Err(err)=unsafe { ctx.device.bind_buffer_memory(buffer,memory,0) } {
                if ctx.may_destroy() {
                    unsafe { ctx.device.free_memory(memory,None) };
                } else {
                    reservation.retain();
                }
                return Err(Error::vk("vkBindBufferMemory special",err));
            }
            reservation.commit();
            Ok((memory,index,flags,reservation))
        };
        let (memory, memory_type_index, flags, reservation) = match make_memory() {
            Ok(v) => v,
            Err(e) => {
                if ctx.may_destroy() {
                    unsafe { ctx.device.destroy_buffer(buffer, None) }
                }
                return Err(e);
            }
        };
        Ok(SpecialAllocation {
            allocation: Self {
                ctx,
                buffer,
                memory,
                bytes,
                allocation_bytes: requirements.size,
                flags,
                backing: Backing::Dedicated(reservation),
                attribution: None,
            }
            .register_resource("special-buffer")?,
            memory_type_index,
        })
    }
    #[cfg(target_os = "linux")]
    pub(crate) fn external_fd(&self) -> Result<OwnedFd> {
        use std::os::fd::FromRawFd;
        let instance = self
            .ctx
            .instance
            .as_ref()
            .ok_or_else(|| Error::Internal("missing Vulkan instance".into()))?;
        let extension =
            ash::khr::external_memory_fd::Device::new(&instance.instance, &self.ctx.device);
        let fd = unsafe {
            extension.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(self.memory)
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD),
            )
        }
        .map_err(|e| Error::vk("vkGetMemoryFdKHR", e))?;
        if fd < 0 {
            return Err(Error::Internal("invalid exported Vulkan FD".into()));
        }
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}
