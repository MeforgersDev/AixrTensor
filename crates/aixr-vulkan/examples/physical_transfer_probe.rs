//! Explicitly selected, bounded native directed transfer observations.
//! Physical adapter claims require actual physical selection, never software.
//! No device is opened unless UUIDs are supplied on the command line.
use aixr_vulkan::{
    enumerate_devices, AdapterPolicy, DeviceInfo, TransferBudget, TransferPath, VulkanBackend,
};
use ash::{vk, Entry};
use std::{
    collections::BTreeMap,
    ffi::{CStr, CString},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn hex(uuid: [u8; 16]) -> String {
    uuid.iter().map(|b| format!("{b:02x}")).collect()
}
fn parse_uuid(value: &str) -> Result<[u8; 16]> {
    if value.len() != 32 || !value.bytes().all(|x| x.is_ascii_hexdigit()) {
        return Err("expected 32 hex UUID chars".into());
    }
    let mut out = [0; 16];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&value[2 * i..2 * i + 2], 16)?;
    }
    if out == [0; 16] {
        return Err("zero UUID forbidden".into());
    }
    Ok(out)
}
#[derive(Debug, Clone, Copy)]
struct PciAddress {
    domain: u32,
    bus: u32,
    device: u32,
    function: u32,
}
impl PciAddress {
    fn bdf(self) -> String {
        format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}
struct InstanceGuard(ash::Instance);
impl Drop for InstanceGuard {
    fn drop(&mut self) {
        unsafe { self.0.destroy_instance(None) }
    }
}
fn pci_addresses() -> Result<BTreeMap<[u8; 16], PciAddress>> {
    // Read native PCI bus identity only when the driver advertises the
    // corresponding extension; do not guess from ordinal/vendor/device ID.
    let entry = unsafe { Entry::load() }?;
    let name = CString::new("aixr-native-transfer-probe")?;
    let app = vk::ApplicationInfo::default()
        .application_name(&name)
        .api_version(vk::API_VERSION_1_1);
    let create = vk::InstanceCreateInfo::default().application_info(&app);
    let instance = InstanceGuard(unsafe { entry.create_instance(&create, None) }?);
    let mut result = BTreeMap::new();
    for device in unsafe { instance.0.enumerate_physical_devices() }? {
        let extensions = unsafe { instance.0.enumerate_device_extension_properties(device) }?;
        if !extensions.iter().any(|e|unsafe{CStr::from_ptr(e.extension_name.as_ptr())}==ash::ext::pci_bus_info::NAME){continue;}
        let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut pci)
            .push_next(&mut ids);
        unsafe {
            instance
                .0
                .get_physical_device_properties2(device, &mut properties)
        };
        let address = PciAddress {
            domain: pci.pci_domain,
            bus: pci.pci_bus,
            device: pci.pci_device,
            function: pci.pci_function,
        };
        if ids.device_uuid == [0; 16] || result.insert(ids.device_uuid, address).is_some() {
            return Err("duplicate or unavailable PCI device UUID".into());
        }
    }
    Ok(result)
}
fn link_property(address: Option<PciAddress>, field: &str) -> String {
    #[cfg(target_os = "linux")]
    if let Some(address) = address {
        if let Ok(s) =
            std::fs::read_to_string(format!("/sys/bus/pci/devices/{}/{field}", address.bdf()))
        {
            let value = s.trim();
            if !value.is_empty() && value.len() < 128 && !value.contains(['\t', '\n', '\r']) {
                return value.into();
            }
        }
    }
    let _ = (address, field);
    "UNOBSERVED".into()
}
fn identity(device: &DeviceInfo, address: Option<PciAddress>) {
    println!(
        "device\t{}\t{:?}\t{:04x}\t{:04x}\t{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{:?}",
        hex(device.uuid),
        device.kind,
        device.vendor_id,
        device.device_id,
        device.api_version,
        device.driver_version,
        device.compute_queue_family,
        address.map_or("UNOBSERVED".into(), PciAddress::bdf),
        link_property(address, "current_link_speed"),
        link_property(address, "current_link_width"),
        link_property(address, "max_link_speed"),
        link_property(address, "max_link_width"),
        device.name
    );
}
fn sample_data(words: usize, salt: u32) -> Vec<f32> {
    (0..words)
        .map(|i| {
            let bits = (i as u32)
                .wrapping_mul(0x9e3779b9)
                .wrapping_add(salt)
                .rotate_left((i % 31) as u32);
            f32::from_bits(bits)
        })
        .collect()
}
fn probe(
    source: &VulkanBackend,
    dest: &VulkanBackend,
    size: usize,
    samples: usize,
    same: bool,
) -> Result<usize> {
    let words = size / 4;
    let initial = sample_data(words, 0x316acafe);
    let uploaded = source.upload(&initial)?;
    let mut nanos = Vec::new();
    let mut compared = 0usize;
    for run in 0..=samples {
        let budget = TransferBudget {
            max_payload_bytes: size as u64,
        };
        let start = Instant::now();
        let (copy, report) = if same {
            source.copy_device_buffer(&uploaded, 0..words, budget)?
        } else {
            dest.copy_host_staged_from(source, &uploaded, 0..words, budget)?
        };
        let elapsed = start.elapsed().as_nanos();
        let expected_path = if same {
            TransferPath::SameContextDeviceCopy
        } else {
            TransferPath::DistinctContextHostStaged
        };
        if report.path != expected_path
            || report.source.uuid != source.info().uuid
            || report.destination.uuid != dest.info().uuid
            || report.payload_bytes != size as u64
            || report.source_session_id != source.session_id()
            || report.destination_session_id != dest.session_id()
        {
            return Err("transfer report mismatch".into());
        }
        if same {
            if report.host_download_bytes != 0
                || report.host_upload_bytes != 0
                || report.native_device_copy_bytes != size as u64
            {
                return Err("native transfer accounting mismatch".into());
            }
        } else if report.host_download_bytes != size as u64
            || report.host_upload_bytes != size as u64
            || report.native_device_copy_bytes != 0
        {
            return Err("staged transfer accounting mismatch".into());
        }
        let observed = dest.download(&copy)?;
        if observed.len() != words
            || !observed
                .iter()
                .zip(&initial)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return Err("native byte readback mismatch".into());
        }
        compared += words;
        if run != 0 {
            nanos.push(elapsed);
        }
    }
    let mut ordered = nanos.clone();
    ordered.sort_unstable();
    let median = ordered[ordered.len() / 2];
    println!(
        "route\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{}",
        hex(source.info().uuid),
        hex(dest.info().uuid),
        source.session_id(),
        dest.session_id(),
        if same {
            "native_same_context"
        } else {
            "explicit_host_staged"
        },
        size,
        samples,
        median,
        nanos,
        compared
    );
    Ok(compared)
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let available = enumerate_devices()?;
    let addresses = pci_addresses()?;
    let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    println!("schema\t1\tunix_seconds\t{timestamp}\ttransfer_wall_includes_allocation\ttrue\treadback_timed\tfalse\tphysical_p2p_claim\tfalse");
    println!("device_fields\tuuid\tkind\tvendor\tmodel\tapi\tdriver\tqueue_family\tpci_bdf\tlink_speed\tlink_width\tmax_speed\tmax_width\tname");
    for device in &available {
        identity(device, addresses.get(&device.uuid).copied());
    }
    if args.is_empty() || args == ["--list"] {
        return Ok(());
    }
    let mut allow_software = false;
    let mut uuids = Vec::new();
    let mut max_bytes = 8 * 1024 * 1024usize;
    let mut samples = 5usize;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--allow-software" => allow_software = true,
            "--max-bytes" => max_bytes = iter.next().ok_or("missing max bytes")?.parse()?,
            "--samples" => samples = iter.next().ok_or("missing samples")?.parse()?,
            "--uuid" => uuids.push(parse_uuid(iter.next().ok_or("missing device UUID")?)?),
            _ => return Err(format!("unsupported option {arg}").into()),
        }
    }
    if uuids.is_empty()
        || uuids.len() > 4
        || !(256..=16 * 1024 * 1024).contains(&max_bytes)
        || !max_bytes.is_multiple_of(4)
        || !(3..=15).contains(&samples)
        || samples % 2 == 0
    {
        return Err("invalid explicit UUID count, byte cap, or sample count".into());
    }
    let mut unique = uuids.clone();
    unique.sort();
    unique.dedup();
    if unique.len() != uuids.len() {
        return Err("duplicate selected UUID".into());
    }
    let policy = if allow_software {
        AdapterPolicy::AnyVulkan
    } else {
        AdapterPolicy::PhysicalGpuOnly
    };
    let mut sessions = Vec::new();
    for uuid in uuids {
        sessions.push(VulkanBackend::new_by_uuid(uuid, policy)?);
    }
    let duplicate = if sessions.len() == 1 {
        Some(VulkanBackend::new_by_uuid(sessions[0].info().uuid, policy)?)
    } else {
        None
    };
    println!("route_fields\tsource_uuid\tdestination_uuid\tsource_session\tdestination_session\tpath\tbytes\tsamples\tmedian_ns\traw_ns\tall_exact_words");
    let mut total = 0usize;
    let mut sizes = vec![256, 4096, 65536, 1048576, max_bytes];
    sizes.retain(|s| *s <= max_bytes);
    sizes.sort();
    sizes.dedup();
    for size in sizes {
        for (i, source) in sessions.iter().enumerate() {
            for (j, dest) in sessions.iter().enumerate() {
                total += probe(source, dest, size, samples, i == j)?;
            }
            if let Some(dest) = &duplicate {
                total += probe(source, dest, size, samples, false)?;
                total += probe(dest, source, size, samples, false)?;
            }
        }
    }
    println!(
        "summary\texact_words\t{total}\tphysical_only\t{}\tdistinct_physical_adapters\t{}",
        !allow_software,
        sessions
            .iter()
            .filter(|d| d.info().kind.is_physical_gpu())
            .count()
    );
    Ok(())
}
