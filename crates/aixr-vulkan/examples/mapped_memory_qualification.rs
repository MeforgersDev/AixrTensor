//! Explicit hardware-ready native mapped memory qualification. No assumption
//! that a driver exposes noncoherent memory or requests dedicated bindings.
use aixr_vulkan::{AdapterPolicy, VulkanBackend};
fn uuid(value: &str) -> Result<[u8; 16], Box<dyn std::error::Error>> {
    if value.len() != 32 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("UUID must be 32 hex chars".into());
    }
    let mut result = [0; 16];
    for (i, b) in result.iter_mut().enumerate() {
        *b = u8::from_str_radix(&value[2 * i..2 * i + 2], 16)?;
    }
    if result == [0; 16] {
        return Err("zero UUID".into());
    }
    Ok(result)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut selected = None;
    let mut allow_software = false;
    let mut bytes = 65540u64;
    let mut memory_type = None;
    let mut require_noncoherent = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--uuid" => selected = Some(uuid(&args.next().ok_or("missing UUID")?)?),
            "--allow-software" => allow_software = true,
            "--bytes" => bytes = args.next().ok_or("missing bytes")?.parse()?,
            "--memory-type" => {
                memory_type = Some(args.next().ok_or("missing memory type")?.parse::<u32>()?)
            }
            "--require-noncoherent" => require_noncoherent = true,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    let selected =
        selected.ok_or("explicit --uuid required (see physical_transfer_probe --list)")?;
    let policy = if allow_software {
        AdapterPolicy::AnyVulkan
    } else {
        AdapterPolicy::PhysicalGpuOnly
    };
    let backend = VulkanBackend::new_by_uuid(selected, policy)?;
    println!(
        "device {} {:?} driver {} UUID {:02x?}",
        backend.info().name,
        backend.info().kind,
        backend.info().driver_version,
        backend.info().uuid
    );
    let req = backend.mapped_qualification_requirements(bytes)?;
    println!(
        "bytes {} native requirement {} alignment {} atom {} dedicated-required {} preferred {}",
        req.requested_bytes,
        req.requirement_bytes,
        req.alignment,
        req.atom_size,
        req.driver_requires_dedicated,
        req.driver_prefers_dedicated
    );
    for t in &req.memory_types {
        println!(
            "memory-type {} heap {} properties {:#x} compatible {} visible {} coherent {}",
            t.memory_type_index,
            t.heap_index,
            t.property_bits,
            t.compatible,
            t.host_visible,
            t.host_coherent
        );
    }
    if let Some(index) = memory_type {
        let report =
            backend.qualify_mapped_memory_type(bytes, index, require_noncoherent, 0xcafe0001)?;
        println!("PASS actual type {} coherent={} exact={} allocation={} destination_offset={} maps={} copy_submissions={} flush={} invalidate={}",
            report.memory_type_index,report.host_coherent,report.compared_bytes,report.allocation_bytes,report.destination_offset,report.native_maps,report.native_copy_submissions,report.flush_calls,report.invalidate_calls);
    } else if require_noncoherent {
        return Err("--require-noncoherent needs explicit --memory-type".into());
    }
    Ok(())
}
