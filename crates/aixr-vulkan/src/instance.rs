use crate::{Error, Result};
use ash::{vk, Entry, Instance};
use std::{
    ffi::{CStr, CString},
    sync::Arc,
};

/// Classification is based on the driver-reported adapter type, and never
/// implies hardware qualification or benchmark evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterKind {
    IntegratedGpu,
    DiscreteGpu,
    VirtualGpu,
    SoftwareCpu,
    Other,
}
impl AdapterKind {
    pub fn is_physical_gpu(self) -> bool {
        matches!(self, Self::IntegratedGpu | Self::DiscreteGpu)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterPolicy {
    /// Select exactly the requested adapter, including software Vulkan.
    AnyVulkan,
    /// Reject software, virtual and unclassified adapters.
    PhysicalGpuOnly,
}
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub kind: AdapterKind,
    pub vendor_id: u32,
    pub device_id: u32,
    pub uuid: [u8; vk::UUID_SIZE],
    pub api_version: u32,
    pub driver_version: u32,
    pub compute_queue_family: Option<u32>,
    pub max_storage_buffer_range: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_memory_allocation_count: u32,
    pub shader_float64: bool,
    /// Physical shaderInt64 feature; enabled at logical device creation iff
    /// this exact enumerated adapter advertises it. Operation support still
    /// depends on the backend's individual kernel/precision gates.
    pub shader_int64: bool,
    /// The device-reported heap sizes, not a measured free-memory budget.
    pub memory_heaps: Vec<MemoryHeap>,
}
#[derive(Debug, Clone, Copy)]
pub struct MemoryHeap {
    pub size_bytes: u64,
    pub device_local: bool,
}

/// Selection is evaluated against native physical handles from a single
/// enumeration in the instance which will create the logical device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterSelector {
    /// An explicitly requested current enumeration ordinal.
    Index(usize),
    /// Find the unique device reporting this nonzero Vulkan 1.1 deviceUUID.
    Uuid([u8; vk::UUID_SIZE]),
    /// Require the current ordinal and expected nonzero UUID to agree.
    ExpectedUuid {
        index: usize,
        uuid: [u8; vk::UUID_SIZE],
    },
}

pub(crate) fn select_index(selector: AdapterSelector, devices: &[DeviceInfo]) -> Result<usize> {
    let get = |index| {
        devices.get(index).ok_or(Error::DeviceNotFound {
            requested: index,
            available: devices.len(),
        })
    };
    match selector {
        AdapterSelector::Index(index) => {
            get(index)?;
            Ok(index)
        }
        AdapterSelector::ExpectedUuid { index, uuid } => {
            // A zero UUID means identity is unavailable, not a valid match.
            if uuid == [0; vk::UUID_SIZE] {
                return Err(Error::InvalidAdapterUuid);
            }
            let actual = get(index)?.uuid;
            if actual != uuid {
                return Err(Error::AdapterUuidMismatch {
                    index,
                    expected: uuid,
                    actual,
                });
            }
            // Even at the expected ordinal, duplicate UUIDs do not establish
            // identity. Fail closed rather than selecting by ambiguous ID.
            select_index(AdapterSelector::Uuid(uuid), devices)
        }
        AdapterSelector::Uuid(uuid) => {
            if uuid == [0; vk::UUID_SIZE] {
                return Err(Error::InvalidAdapterUuid);
            }
            let mut matches = devices
                .iter()
                .enumerate()
                .filter(|(_, dev)| dev.uuid == uuid);
            let (index, _) = matches.next().ok_or(Error::AdapterUuidNotFound(uuid))?;
            if matches.next().is_some() {
                return Err(Error::AmbiguousAdapterUuid(uuid));
            }
            Ok(index)
        }
    }
}
pub(crate) struct InstanceState {
    // Entry must outlive the instance and every dispatch table derived from it.
    _entry: Entry,
    pub instance: Instance,
}
impl InstanceState {
    pub(crate) fn new() -> Result<Arc<Self>> {
        // ash loads the installed Vulkan loader, not a simulated backend.
        let entry = unsafe { Entry::load() }.map_err(|e| Error::Loader(e.to_string()))?;
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| Error::vk("vkEnumerateInstanceVersion", e))?
            .unwrap_or(vk::API_VERSION_1_0);
        if loader_version < vk::API_VERSION_1_1 {
            return Err(Error::Unsupported("Vulkan 1.1 loader required".into()));
        }
        let app_name = CString::new("AixrTensor").map_err(|e| Error::Internal(e.to_string()))?;
        let app = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(&app_name)
            .application_version(1)
            .engine_version(1)
            .api_version(vk::API_VERSION_1_1);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| Error::vk("vkCreateInstance", e))?;
        Ok(Arc::new(Self {
            _entry: entry,
            instance,
        }))
    }
    pub(crate) fn enumerate(&self) -> Result<Vec<vk::PhysicalDevice>> {
        unsafe { self.instance.enumerate_physical_devices() }
            .map_err(|e| Error::vk("vkEnumeratePhysicalDevices", e))
    }
    pub(crate) fn info(&self, index: usize, physical: vk::PhysicalDevice) -> DeviceInfo {
        let instance = &self.instance;
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let features = unsafe { instance.get_physical_device_features(physical) };
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        // Prefer a dedicated compute queue where available. We intentionally
        // use this same family for copies as well, avoiding ownership transfers.
        let compute = families
            .iter()
            .enumerate()
            .filter(|(_, q)| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .min_by_key(|(_, q)| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|(i, _)| i as u32);
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // Physical device 1.0 adapters remain enumerable, but are unsupported
        // for execution. Their optional UUID is left unset.
        if properties.api_version >= vk::API_VERSION_1_1 {
            unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
        }
        let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let lower = name.to_ascii_lowercase();
        let kind = if lower.contains("llvmpipe")
            || lower.contains("lavapipe")
            || lower.contains("swiftshader")
        {
            AdapterKind::SoftwareCpu
        } else {
            match properties.device_type {
                vk::PhysicalDeviceType::INTEGRATED_GPU => AdapterKind::IntegratedGpu,
                vk::PhysicalDeviceType::DISCRETE_GPU => AdapterKind::DiscreteGpu,
                vk::PhysicalDeviceType::VIRTUAL_GPU => AdapterKind::VirtualGpu,
                vk::PhysicalDeviceType::CPU => AdapterKind::SoftwareCpu,
                _ => AdapterKind::Other,
            }
        };
        let memory_heaps = memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .map(|heap| MemoryHeap {
                size_bytes: heap.size,
                device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            })
            .collect();
        DeviceInfo {
            index,
            name,
            kind,
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            uuid: id.device_uuid,
            api_version: properties.api_version,
            driver_version: properties.driver_version,
            compute_queue_family: compute,
            max_storage_buffer_range: properties.limits.max_storage_buffer_range,
            max_per_stage_descriptor_storage_buffers: properties
                .limits
                .max_per_stage_descriptor_storage_buffers,
            max_descriptor_set_storage_buffers: properties
                .limits
                .max_descriptor_set_storage_buffers,
            max_compute_work_group_count: properties.limits.max_compute_work_group_count,
            max_compute_work_group_size: properties.limits.max_compute_work_group_size,
            max_compute_work_group_invocations: properties
                .limits
                .max_compute_work_group_invocations,
            max_compute_shared_memory_size: properties.limits.max_compute_shared_memory_size,
            max_memory_allocation_count: properties.limits.max_memory_allocation_count,
            shader_float64: features.shader_float64 != 0,
            shader_int64: features.shader_int64 != 0,
            memory_heaps,
        }
    }
}
impl Drop for InstanceState {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) }
    }
}
pub fn enumerate_devices() -> Result<Vec<DeviceInfo>> {
    let instance = InstanceState::new()?;
    Ok(instance
        .enumerate()?
        .into_iter()
        .enumerate()
        .map(|(index, physical)| instance.info(index, physical))
        .collect())
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    fn info(index: usize, uuid: [u8; 16]) -> DeviceInfo {
        DeviceInfo {
            index,
            name: format!("synthetic-{index}"),
            uuid,
            kind: AdapterKind::Other,
            vendor_id: 0,
            device_id: 0,
            api_version: vk::API_VERSION_1_1,
            driver_version: 0,
            compute_queue_family: None,
            max_storage_buffer_range: 0,
            max_per_stage_descriptor_storage_buffers: 0,
            max_descriptor_set_storage_buffers: 0,
            max_compute_work_group_count: [0; 3],
            max_compute_work_group_size: [0; 3],
            max_compute_work_group_invocations: 0,
            max_compute_shared_memory_size: 0,
            max_memory_allocation_count: 0,
            shader_float64: false,
            shader_int64: false,
            memory_heaps: vec![],
        }
    }
    #[test]
    fn uuid_selection_survives_reorder_but_expected_index_fails_closed() {
        let a = [1; 16];
        let b = [2; 16];
        let initial = [info(0, a), info(1, b)];
        let reordered = [info(0, b), info(1, a)];
        assert_eq!(select_index(AdapterSelector::Uuid(a), &initial).unwrap(), 0);
        assert_eq!(
            select_index(AdapterSelector::Uuid(a), &reordered).unwrap(),
            1
        );
        assert!(
            matches!(select_index(AdapterSelector::ExpectedUuid{index:0,uuid:a}, &reordered),
            Err(Error::AdapterUuidMismatch{index:0,expected,actual}) if expected==a && actual==b)
        );
        assert_eq!(
            select_index(
                AdapterSelector::ExpectedUuid { index: 1, uuid: a },
                &reordered
            )
            .unwrap(),
            1
        );
    }
    #[test]
    fn absent_duplicate_zero_and_bad_ordinals_are_rejected() {
        let a = [1; 16];
        let devices = [info(0, a), info(1, a), info(2, [0; 16])];
        assert!(matches!(
            select_index(AdapterSelector::Uuid(a), &devices),
            Err(Error::AmbiguousAdapterUuid(_))
        ));
        assert!(matches!(
            select_index(
                AdapterSelector::ExpectedUuid { index: 0, uuid: a },
                &devices
            ),
            Err(Error::AmbiguousAdapterUuid(_))
        ));
        assert!(matches!(
            select_index(AdapterSelector::Uuid([2; 16]), &devices),
            Err(Error::AdapterUuidNotFound(_))
        ));
        assert!(matches!(
            select_index(
                AdapterSelector::ExpectedUuid {
                    index: 2,
                    uuid: [0; 16]
                },
                &devices
            ),
            Err(Error::InvalidAdapterUuid)
        ));
        assert!(matches!(
            select_index(AdapterSelector::Uuid([0; 16]), &devices),
            Err(Error::InvalidAdapterUuid)
        ));
        assert!(matches!(
            select_index(AdapterSelector::Index(3), &devices),
            Err(Error::DeviceNotFound {
                requested: 3,
                available: 3
            })
        ));
    }
}
