//! Native typed provider CLI: exact binary input/output, optional checked
//! owned backing layout descriptors, and actual native region/transfer trace.
use aixr_pipeline_runtime::{
    owned_layout::{LayoutSpec, OwnedTensor},
    typed_provider::{ArtifactLimits, Feeds, Policy, ProviderLimits, Session},
};
use aixr_typed_graph as tg;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};
type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
fn bounded_file(path: &Path, cap: usize) -> AnyResult<Vec<u8>> {
    let f = File::open(path)?;
    let n = f.metadata()?.len();
    if n > cap as u64 {
        return Err("input file exceeds byte cap".into());
    }
    let mut data = Vec::new();
    data.try_reserve_exact(n as usize)?;
    f.take((cap as u64).saturating_add(1))
        .read_to_end(&mut data)?;
    if data.len() > cap {
        return Err("input file exceeded byte cap during read".into());
    }
    Ok(data)
}
fn create_new_output(path: &Path, bytes: &[u8]) -> AnyResult<()> {
    // No truncation/clobber of an existing output. Remove partial newly
    // created output on a write/sync failure; input files are never touched.
    let mut f = OpenOptions::new().create_new(true).write(true).open(path)?;
    if let Err(e) = f.write_all(bytes).and_then(|_| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(path);
        return Err(e.into());
    }
    Ok(())
}
#[derive(Serialize)]
struct Report {
    policy: Policy,
    capabilities: Vec<aixr_pipeline_runtime::typed_provider::Capability>,
    regions: Vec<aixr_pipeline_runtime::typed_provider::RegionInfo>,
    trace: aixr_pipeline_runtime::typed_provider::RunTrace,
}
fn run() -> AnyResult<()> {
    let mut a = std::env::args().skip(1);
    let graph = PathBuf::from(a.next().ok_or("missing GRAPH.json")?);
    let input = PathBuf::from(a.next().ok_or("missing INPUT.axtbin")?);
    let output = PathBuf::from(a.next().ok_or("missing OUTPUT.axtbin")?);
    let mut flags = BTreeMap::new();
    while let Some(k) = a.next() {
        if k != "--provider"
            && k != "--adapter"
            && k != "--layouts"
            && k != "--allow-software-vulkan"
            && k != "--load-plan"
            && k != "--save-plan"
        {
            return Err(format!("unknown option {k}").into());
        }
        let v = if k == "--allow-software-vulkan" || k == "--load-plan" {
            "true".into()
        } else {
            a.next().ok_or("missing option argument")?
        };
        if flags.insert(k, v).is_some() {
            return Err("duplicate option".into());
        }
    }
    let policy = match flags.get("--provider").map(String::as_str).unwrap_or("cpu") {
        "cpu" => Policy::CpuOnly,
        "vulkan" => Policy::StrictVulkan,
        "mixed" => Policy::VulkanWithExplicitCpu,
        _ => return Err("provider must be cpu, vulkan, or mixed".into()),
    };
    let l = ProviderLimits::default();
    let artifact_limits = ArtifactLimits::default();
    let loading = flags.contains_key("--load-plan");
    let graph_bytes = bounded_file(
        &graph,
        if loading {
            artifact_limits.max_bytes
        } else {
            l.graph.max_file_bytes
        },
    )?;
    let raw = tg::decode_binary(&bounded_file(&input, l.graph.max_file_bytes)?, &l.graph)?;
    let mut layouts: BTreeMap<String, LayoutSpec> = if let Some(p) = flags.get("--layouts") {
        serde_json::from_slice(&bounded_file(Path::new(p), l.graph.max_file_bytes)?)?
    } else {
        BTreeMap::new()
    };
    let feeds: Feeds = raw
        .into_iter()
        .map(|(id, v)| {
            let tensor = if let Some(spec) = layouts.remove(&id) {
                // AXTBIN declares the full canonical backing payload; the
                // separate layout spec declares its logical tensor view.
                OwnedTensor::host(v.bytes, v.dtype.into(), spec, &l.layout)?
            } else {
                OwnedTensor::host_binary(v, &l.layout)?
            };
            Ok((id, tensor))
        })
        .collect::<Result<_, aixr_pipeline_runtime::PipelineError>>()?;
    if !layouts.is_empty() {
        return Err("layout names unknown backing".into());
    }
    let session = if policy == Policy::CpuOnly {
        if flags.contains_key("--adapter") || flags.contains_key("--allow-software-vulkan") {
            return Err("native adapter flags require native provider".into());
        }
        Session::cpu(l.clone())
    } else {
        #[cfg(feature = "vulkan")]
        {
            let idx = flags
                .get("--adapter")
                .ok_or("explicit Vulkan adapter required")?
                .parse::<usize>()?;
            let p = if flags.contains_key("--allow-software-vulkan") {
                aixr_vulkan::AdapterPolicy::AnyVulkan
            } else {
                aixr_vulkan::AdapterPolicy::PhysicalGpuOnly
            };
            Session::with_vulkan(l.clone(), aixr_vulkan::VulkanBackend::new(idx, p)?)
        }
        #[cfg(not(feature = "vulkan"))]
        return Err("Vulkan build feature required".into());
    };
    let plan = if loading {
        session.load_artifact(&graph_bytes, policy, &feeds, &artifact_limits)?
    } else {
        let graph: tg::Graph = serde_json::from_slice(&graph_bytes)?;
        session.compile(&graph, policy, &feeds)?
    };
    let result = session
        .execute(&plan, &feeds, &tg::CancellationToken::new())
        .inspect_err(|e| {
            if let Ok(trace) = serde_json::to_string(&e.trace) {
                eprintln!("{trace}");
            }
        })?;
    let bytes = tg::encode_binary(&result.outputs, &l.graph)?;
    create_new_output(&output, &bytes)?;
    if let Some(path) = flags.get("--save-plan") {
        create_new_output(Path::new(path), &plan.export_artifact(&artifact_limits)?)?;
    }
    println!(
        "{}",
        serde_json::to_string(&Report {
            policy,
            capabilities: plan.capabilities().to_vec(),
            regions: plan.regions(),
            trace: result.trace
        })?
    );
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("aixr-provider GRAPH.json INPUT.axtbin OUTPUT.axtbin [--provider cpu|vulkan|mixed] [--adapter N] [--layouts LAYOUTS.json] [--allow-software-vulkan] [--load-plan] [--save-plan ARTIFACT]\n{error}");
        std::process::exit(1);
    }
}
