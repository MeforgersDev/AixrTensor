//! Explicit mixed provider graph CLI. The external library and device UUID
//! are caller-selected trust/placement boundaries; no silent fallback.
use aixr_native_provider::Registry;
use aixr_pipeline_runtime::{
    mixed_native::{MixedSession, ProviderKind},
    typed_provider::ProviderLimits,
};
use aixr_typed_graph as tg;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    sync::atomic::AtomicBool,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn read(path: &Path, cap: usize) -> Result<Vec<u8>> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    if len > cap as u64 {
        return Err("input byte cap".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len as usize)?;
    f.take(cap as u64 + 1).read_to_end(&mut out)?;
    if out.len() > cap {
        return Err("input exceeded cap while reading".into());
    }
    Ok(out)
}
#[cfg(feature = "vulkan")]
fn uuid(s: &str) -> Result<[u8; 16]> {
    if s.len() != 32 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("device UUID must contain 32 hex chars".into());
    }
    let mut out = [0; 16];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)?;
    }
    if out == [0; 16] {
        return Err("zero UUID not allowed".into());
    }
    Ok(out)
}
fn run() -> Result<()> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    let mut i = 0;
    let mut library = None;
    let mut providers = None;
    let mut device = None;
    let mut allow_software = false;
    while i < a.len() && a[i].to_string_lossy().starts_with("--") {
        let flag = a[i].to_string_lossy();
        i += 1;
        match flag.as_ref() {
            "--trusted-library" if library.is_none() => {
                library = Some(a.get(i).ok_or("library path missing")?.clone());
                i += 1;
            }
            "--order" if providers.is_none() => {
                let order = a
                    .get(i)
                    .ok_or("order missing")?
                    .to_str()
                    .ok_or("provider order encoding")?;
                providers = Some(
                    order
                        .split(',')
                        .map(|p| match p {
                            "external" => Ok(ProviderKind::External),
                            "vulkan" => Ok(ProviderKind::Vulkan),
                            "cpu" => Ok(ProviderKind::Cpu),
                            _ => Err("unknown provider"),
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                );
                i += 1;
            }
            "--device-uuid" if device.is_none() => {
                device = Some(
                    a.get(i)
                        .ok_or("device UUID missing")?
                        .to_str()
                        .ok_or("UUID encoding")?
                        .to_owned(),
                );
                i += 1;
            }
            "--allow-software-vulkan" if !allow_software => allow_software = true,
            _ => return Err("unknown or duplicate mixed provider option".into()),
        }
    }
    if a.len().saturating_sub(i) != 3 {
        return Err("usage: aixr-mixed-provider --trusted-library ABS_LIB --order external,vulkan,cpu [--device-uuid UUID] [--allow-software-vulkan] GRAPH INPUT OUTPUT".into());
    }
    let lib = library.ok_or("explicit trusted library required")?;
    let lib = Path::new(&lib);
    if !lib.is_absolute() {
        return Err("explicit absolute trusted library required".into());
    }
    let priority = providers.ok_or("provider order required")?;
    if !priority.contains(&ProviderKind::External) {
        return Err("mixed CLI requires explicit external placement option".into());
    }
    let native = priority.contains(&ProviderKind::Vulkan);
    if native != device.is_some() || allow_software && !native {
        return Err("explicit device UUID required exactly for Vulkan placement".into());
    }
    let graph = Path::new(&a[i]);
    let input = Path::new(&a[i + 1]);
    let output = Path::new(&a[i + 2]);
    if output.exists() {
        return Err("output already exists".into());
    }
    let limits = ProviderLimits::default();
    let graph: tg::Graph = serde_json::from_slice(&read(graph, 16 * 1024 * 1024)?)?;
    tg::validate(&graph, &limits.graph)?;
    let feeds = tg::decode_binary(&read(input, 128 * 1024 * 1024)?, &limits.graph)?;
    let mut registry = Registry::new();
    // The explicitly supplied trusted native library and dependencies execute
    // within caller trust. No automatic load or untrusted plugin sandbox.
    let lease = unsafe { registry.register_trusted(lib) }?;
    let session = if let Some(device) = device {
        #[cfg(feature = "vulkan")]
        {
            use aixr_vulkan::{AdapterPolicy, VulkanBackend};
            let policy = if allow_software {
                AdapterPolicy::AnyVulkan
            } else {
                AdapterPolicy::PhysicalGpuOnly
            };
            let gpu = VulkanBackend::new_by_uuid(uuid(&device)?, policy)?;
            MixedSession::with_vulkan(lease.clone(), limits.clone(), gpu)
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = device;
            return Err("Vulkan backend not built".into());
        }
    } else {
        MixedSession::cpu(lease.clone(), limits.clone())
    };
    let plan = session.compile(&graph, &priority)?;
    let result = session.execute(&plan, &feeds, &AtomicBool::new(false))?;
    let bytes = tg::encode_binary(&result.outputs, &limits.graph)?;
    let report = serde_json::to_string(&result.trace)?;
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    if let Err(e) = f.write_all(&bytes).and_then(|_| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(output);
        return Err(e.into());
    }
    registry.release(&lease)?;
    println!("{report}");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
