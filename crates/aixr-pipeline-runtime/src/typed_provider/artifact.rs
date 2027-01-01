//! Portable, process-independent specialization artifact. It never stores
//! executable addresses, native resource handles, or trusted machine code.
//! The loader revalidates and recompiles symbolic operations on the selected
//! provider, then compares the declared claims against the actual native plan.
use super::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"AXRPLAN\0";
const VERSION: u32 = 1;
const HEADER: usize = 8 + 4 + 8 + 32;

#[derive(Debug, Clone)]
pub struct ArtifactLimits {
    pub max_bytes: usize,
}
impl Default for ArtifactLimits {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024,
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    dialect: String,
    graph: tg::Graph,
    graph_sha256: String,
    constants: BTreeMap<String, String>,
    policy: String,
    requirements: Value,
}
fn digest(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn graph_sha(graph: &tg::Graph) -> Result<String> {
    Ok(digest(&serde_json::to_vec(graph).map_err(ext)?))
}
fn constants(graph: &tg::Graph) -> Result<BTreeMap<String, String>> {
    graph
        .inputs
        .iter()
        .filter(|i| i.constant.is_some())
        .map(|i| {
            // Include identity, shape and dtype, not merely scalar values.
            Ok((i.id.clone(), digest(&serde_json::to_vec(i).map_err(ext)?)))
        })
        .collect()
}
fn policy_name(policy: Policy) -> &'static str {
    match policy {
        Policy::CpuOnly => "cpu",
        Policy::StrictVulkan => "vulkan",
        Policy::VulkanWithExplicitCpu => "mixed",
    }
}
/// All fields are portable requirements, not authority. Region partitioning,
/// effects, graph output shapes and input view geometry are checked again
/// after local compile. Device UUID/session/address never leave the process.
fn requirements(plan: &CompiledPlan) -> Value {
    let inputs = plan
        .external
        .iter()
        .map(|(id, d)| {
            let provider = match d.device {
                DeviceIdentity::Cpu => "cpu",
                DeviceIdentity::Vulkan { .. } => "vulkan",
            };
            (
                id.clone(),
                json!({
                    "dtype":d.dtype,"provider":provider,"layout":d.layout,
                    "storage_elements":d.storage_elements,"logical_bytes":d.logical_bytes,
                    "byte_span":d.byte_span,
                }),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let capabilities = plan
        .placements
        .iter()
        .map(|c| {
            json!({
                "node":c.node,"provider":c.selected,"effect":c.effect,
                "dtype":c.output_dtype,"shape":c.output_shape,
            })
        })
        .collect::<Vec<_>>();
    let regions = plan
        .regions()
        .into_iter()
        .map(|r| {
            json!({
                "provider":r.provider,"inputs":r.inputs,"nodes":r.nodes,"outputs":r.outputs,
            })
        })
        .collect::<Vec<_>>();
    json!({"inputs":inputs,"capabilities":capabilities,"regions":regions})
}
impl CompiledPlan {
    /// Serialize validated symbolic provider regions and their placement
    /// contract. This deliberately excludes architecture-specific binaries.
    pub fn export_artifact(&self, limits: &ArtifactLimits) -> Result<Vec<u8>> {
        let manifest = Envelope {
            dialect: "aixr.typed.provider.v1".into(),
            graph: self.source.clone(),
            graph_sha256: graph_sha(&self.source)?,
            constants: constants(&self.source)?,
            policy: policy_name(self.policy).into(),
            requirements: requirements(self),
        };
        let payload = capped(&manifest, limits.max_bytes.saturating_sub(HEADER))?;
        let total = HEADER
            .checked_add(payload.len())
            .ok_or_else(|| bad("artifact length overflow"))?;
        if total > limits.max_bytes {
            return Err(bad("artifact export byte cap"));
        }
        let mut result = Vec::new();
        result.try_reserve_exact(total).map_err(ext)?;
        result.extend_from_slice(MAGIC);
        result.extend_from_slice(&VERSION.to_le_bytes());
        result.extend_from_slice(&u64::try_from(payload.len()).map_err(ext)?.to_le_bytes());
        result.extend_from_slice(&Sha256::digest(&payload));
        result.extend_from_slice(&payload);
        Ok(result)
    }
}
impl Session {
    /// Restore in a fresh session with explicit caller policy. The artifact
    /// cannot escalate CPU policy or request silent fallback. All actual backend
    /// compilation and capability queries take place in this process.
    pub fn load_artifact(
        &self,
        bytes: &[u8],
        policy: Policy,
        feeds: &Feeds,
        limits: &ArtifactLimits,
    ) -> Result<Arc<CompiledPlan>> {
        if bytes.len() < HEADER || bytes.len() > limits.max_bytes {
            return Err(bad("artifact length outside bounds"));
        }
        if &bytes[..8] != MAGIC {
            return Err(bad("artifact magic mismatch"));
        }
        if u32::from_le_bytes(bytes[8..12].try_into().unwrap()) != VERSION {
            return Err(bad("artifact version unsupported"));
        }
        let len =
            usize::try_from(u64::from_le_bytes(bytes[12..20].try_into().unwrap())).map_err(ext)?;
        if HEADER.checked_add(len) != Some(bytes.len()) {
            return Err(bad("artifact declared length mismatch"));
        }
        let payload = &bytes[HEADER..];
        if Sha256::digest(payload)[..] != bytes[20..52] {
            return Err(bad("artifact payload digest mismatch"));
        }
        let manifest: Envelope = serde_json::from_slice(payload).map_err(ext)?;
        // Only canonical encoding is accepted, preventing ambiguous nested
        // duplicate JSON keys, whitespace variants, or type approximations.
        if serde_json::to_vec(&manifest).map_err(ext)? != payload {
            return Err(bad("artifact canonical encoding mismatch"));
        }
        if manifest.dialect != "aixr.typed.provider.v1" || manifest.policy != policy_name(policy) {
            return Err(bad("artifact dialect or explicit provider policy mismatch"));
        }
        if graph_sha(&manifest.graph)? != manifest.graph_sha256
            || constants(&manifest.graph)? != manifest.constants
        {
            return Err(bad("artifact graph or constant digest mismatch"));
        }
        let validated = tg::validate(&manifest.graph, &self.limits.graph).map_err(ext)?;
        // Check before returning a plan; tampered metadata is not trusted.
        // The ordinary compile validates the caller feeds and actual device.
        if policy != Policy::CpuOnly {
            self.require_gpu()?;
        }
        let external = self.verify_feeds(&manifest.graph, feeds)?;
        let identity = self.identity()?;
        let limits_key = self.limits_key()?;
        let key = capped(
            &(&manifest.graph, policy, &external, &identity, &limits_key),
            self.limits.max_key_bytes,
        )?;
        // Rejected artifact admission must not evict or mutate the ordinary
        // compilation cache. A successful restore owns a separate plan.
        let plan = Arc::new(self.compile_uncached(
            &manifest.graph,
            &validated,
            policy,
            Specialization {
                external,
                identity,
                limits_key,
                key_size: key.len(),
            },
        )?);
        if requirements(&plan) != manifest.requirements {
            return Err(bad(
                "artifact local provider/layout/effect contract mismatch",
            ));
        }
        Ok(plan)
    }
}
