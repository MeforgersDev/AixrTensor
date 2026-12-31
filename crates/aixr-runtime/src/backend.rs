//! Internal strict native dispatch boundary. Each registered Vulkan job uses its
//! own synchronous graph context because the graph executor owns that context.
#[cfg(feature = "vulkan")]
use crate::VulkanDeviceConfig;
use crate::{Error, Result, VulkanAdapterInfo, VulkanExecutionTrace};
use aixr_graph::schema::TensorSet;
use aixr_graph::{Graph, Limits, RunReport};

pub(crate) trait GraphBackend: Send + Sync {
    fn dispatch(&self, graph: &Graph, inputs: &TensorSet, limits: &Limits) -> Result<RunReport>;
    fn vulkan_trace(&self, _report: &RunReport) -> Result<Option<VulkanExecutionTrace>> {
        Ok(None)
    }
}
pub(crate) struct NativeCpu;
impl GraphBackend for NativeCpu {
    fn dispatch(&self, graph: &Graph, inputs: &TensorSet, limits: &Limits) -> Result<RunReport> {
        let report = aixr_graph::execute(graph, inputs, limits)
            .map_err(|e| Error::GraphExecution(e.to_string()))?;
        if report.device != "cpu" || report.fallback_used || report.vulkan.is_some() {
            return Err(Error::Internal(
                "native CPU dispatch returned another backend",
            ));
        }
        Ok(report)
    }
}

#[cfg(feature = "vulkan")]
fn adapter_info(i: aixr_vulkan::DeviceInfo) -> VulkanAdapterInfo {
    VulkanAdapterInfo {
        adapter_index: i.index,
        name: i.name,
        kind: format!("{:?}", i.kind),
        uuid: i.uuid.iter().map(|b| format!("{b:02x}")).collect(),
        vendor_id: i.vendor_id,
        device_id: i.device_id,
        api_version: i.api_version,
        driver_version: i.driver_version,
        physical_gpu: i.kind.is_physical_gpu(),
        software_cpu: i.kind == aixr_vulkan::AdapterKind::SoftwareCpu,
        compute_queue: i.compute_queue_family.is_some(),
        memory_heaps: i
            .memory_heaps
            .iter()
            .map(|h| (h.size_bytes, h.device_local))
            .collect(),
    }
}
pub fn enumerate_vulkan_adapters() -> Result<Vec<VulkanAdapterInfo>> {
    #[cfg(feature = "vulkan")]
    {
        Ok(aixr_vulkan::enumerate_devices()
            .map_err(|e| Error::UnsupportedDevice(e.to_string()))?
            .into_iter()
            .map(adapter_info)
            .collect())
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Err(Error::UnsupportedDevice(
            "Vulkan support requires the vulkan Cargo feature".into(),
        ))
    }
}
#[cfg(feature = "vulkan")]
pub(crate) fn select_vulkan(
    config: &VulkanDeviceConfig,
    adapters: &[VulkanAdapterInfo],
) -> Result<VulkanAdapterInfo> {
    let a = adapters
        .iter()
        .find(|a| a.adapter_index == config.adapter_index)
        .ok_or_else(|| {
            Error::UnsupportedDevice(format!("vulkan:{} absent", config.adapter_index))
        })?;
    if !a.compute_queue {
        return Err(Error::UnsupportedDevice(
            "selected adapter has no compute queue".into(),
        ));
    }
    if !a.physical_gpu && !(a.software_cpu && config.allow_software) {
        return Err(Error::UnsupportedDevice(format!(
            "selected {} adapter requires a physical GPU or explicitly permitted software Vulkan",
            a.kind
        )));
    }
    if let Some(uuid) = &config.expected_uuid {
        if !uuid.eq_ignore_ascii_case(&a.uuid) {
            return Err(Error::AdapterChanged(format!(
                "expected UUID {uuid}, found {}",
                a.uuid
            )));
        }
    }
    if a.uuid.len() != 32 || a.uuid.bytes().all(|b| b == b'0') {
        return Err(Error::UnsupportedDevice(
            "adapter has no valid device UUID".into(),
        ));
    }
    Ok(a.clone())
}
#[cfg(feature = "vulkan")]
fn uuid_bytes(text: &str) -> Result<[u8; 16]> {
    if text.len() != 32 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::AdapterChanged("invalid registered UUID".into()));
    }
    let mut uuid = [0; 16];
    for (i, slot) in uuid.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)
            .map_err(|_| Error::AdapterChanged("invalid registered UUID".into()))?;
    }
    if uuid == [0; 16] {
        return Err(Error::AdapterChanged("zero registered UUID".into()));
    }
    Ok(uuid)
}
#[cfg(feature = "vulkan")]
pub(crate) struct NativeVulkan {
    pub config: VulkanDeviceConfig,
    pub adapter: VulkanAdapterInfo,
}
#[cfg(feature = "vulkan")]
impl NativeVulkan {
    fn confirm_identity(&self) -> Result<()> {
        let current = select_vulkan(&self.config, &enumerate_vulkan_adapters()?)?;
        if current != self.adapter {
            return Err(Error::AdapterChanged(format!(
                "registered adapter {}",
                self.adapter.uuid
            )));
        }
        Ok(())
    }
    fn verify_report(&self, report: &RunReport) -> Result<()> {
        if report.fallback_used || report.device != format!("vulkan:{}", self.adapter.adapter_index)
        {
            return Err(Error::Internal(
                "Vulkan dispatch did not use the exact requested selector",
            ));
        }
        let r = report
            .vulkan
            .as_ref()
            .ok_or(Error::Internal("Vulkan execution stats absent"))?;
        let a = &r.adapter;
        let expected = &self.adapter;
        if a.uuid != expected.uuid
            || a.name != expected.name
            || a.kind != expected.kind
            || a.vendor_id != expected.vendor_id
            || a.device_id != expected.device_id
            || a.api_version != expected.api_version
            || a.driver_version != expected.driver_version
            || a.physical_gpu != expected.physical_gpu
        {
            return Err(Error::AdapterChanged(
                "execution report identity differs from registered adapter".into(),
            ));
        }
        Ok(())
    }
}
#[cfg(feature = "vulkan")]
impl GraphBackend for NativeVulkan {
    fn dispatch(&self, graph: &Graph, inputs: &TensorSet, limits: &Limits) -> Result<RunReport> {
        self.confirm_identity()?;
        let report = aixr_graph::vulkan::execute_vulkan_expected(
            graph,
            inputs,
            limits,
            self.adapter.adapter_index,
            self.config.allow_software,
            uuid_bytes(&self.adapter.uuid)?,
        )
        .map_err(|e| match e {
            aixr_graph::GraphError::Unsupported(s) => Error::GraphUnsupported(s),
            aixr_graph::GraphError::AdapterIdentity(s) => Error::AdapterChanged(s),
            e => Error::GraphExecution(e.to_string()),
        })?;
        self.verify_report(&report)?;
        Ok(report)
    }
    fn vulkan_trace(&self, report: &RunReport) -> Result<Option<VulkanExecutionTrace>> {
        self.verify_report(report)?;
        let r = report.vulkan.as_ref().expect("verified Vulkan report");
        Ok(Some(VulkanExecutionTrace {
            adapter: self.adapter.clone(),
            dispatches: r.dispatches,
            tensor_upload_bytes: r.tensor_upload_bytes,
            parameter_upload_bytes: r.parameter_upload_bytes,
            download_bytes: r.download_bytes,
            submissions: r.submissions,
            host_submit_wait_ns: r.host_submit_wait_ns,
            fallback_used: report.fallback_used,
        }))
    }
}
