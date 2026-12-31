//! Bounded JSON entrypoint for the native retained mixed-storage CPU graph.
//! The descriptor is deliberately narrow and explicit, not ONNX or AXT
//! compatibility. No hidden format conversion during graph execution.
use aixr_cpu_opt::*;
use aixr_precision::FloatFormat;
use aixr_quant::{Granularity, PackedWeights, QuantFormat};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{fs::File, io::Read};

const MAX_FILE: u64 = 16 * 1024 * 1024;
type AnyResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Storage {
    F32,
    F64,
    F16,
    Bf16,
}
impl Storage {
    fn graph(self) -> GraphStorage {
        match self {
            Self::F32 => GraphStorage::F32,
            Self::F64 => GraphStorage::F64,
            Self::F16 => GraphStorage::Compact(FloatFormat::F16),
            Self::Bf16 => GraphStorage::Compact(FloatFormat::Bf16),
        }
    }
}
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Half {
    F16,
    Bf16,
}
impl Half {
    fn format(self) -> FloatFormat {
        match self {
            Self::F16 => FloatFormat::F16,
            Self::Bf16 => FloatFormat::Bf16,
        }
    }
}
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Q {
    Q4,
    Q8,
}
impl Q {
    fn format(self) -> QuantFormat {
        match self {
            Self::Q4 => QuantFormat::Q4,
            Self::Q8 => QuantFormat::Q8,
        }
    }
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    width: usize,
    storage: Storage,
}
#[derive(Debug, Deserialize)]
#[serde(tag = "format", rename_all = "snake_case", deny_unknown_fields)]
enum Payload {
    F32 {
        values: Vec<f32>,
    },
    F64 {
        values: Vec<f64>,
    },
    Compact {
        kind: Half,
        bits: Vec<u16>,
    },
    Symmetric {
        kind: Q,
        block_size: usize,
        values_nk: Vec<f64>,
    },
    Affine {
        codes_nk: Vec<u8>,
        scales: Vec<f32>,
        zero_points: Vec<u8>,
    },
    CalibrateAffine {
        values_nk: Vec<f32>,
    },
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Weight {
    id: u64,
    version: u64,
    k: usize,
    n: usize,
    payload: Payload,
}
impl Weight {
    fn spec(&self) -> GraphWeight {
        let format = match self.payload {
            Payload::F32 { .. } => WeightFormat::F32,
            Payload::F64 { .. } => WeightFormat::F64,
            Payload::Compact { kind, .. } => WeightFormat::Compact(kind.format()),
            Payload::Symmetric { kind, .. } => WeightFormat::Symmetric(kind.format()),
            Payload::Affine { .. } | Payload::CalibrateAffine { .. } => WeightFormat::AffineU8,
        };
        GraphWeight {
            k: self.k,
            n: self.n,
            format,
        }
    }
    fn publish(
        self,
        cache: &WeightCache,
        policy: KernelPolicy,
        source_cap: usize,
    ) -> AnyResult<(GraphWeight, WeightHandle, Option<Value>)> {
        let spec = self.spec();
        let Self {
            id,
            version,
            k,
            n,
            payload,
        } = self;
        // Early shape check, including empty weights, before generating any
        // temporary metadata/quantized representation.
        if k > 65536
            || n > 65536
            || k.checked_mul(n).ok_or("weight shape overflow")? > source_cap / 4
        {
            return Err("weight source element cap".into());
        }
        let (handle, report) = match payload {
            Payload::F32 { values } => (
                cache.publish(
                    id,
                    version,
                    WeightSource::F32 {
                        k,
                        n,
                        values: &values,
                    },
                    policy,
                )?,
                None,
            ),
            Payload::F64 { values } => (
                cache.publish(
                    id,
                    version,
                    WeightSource::F64 {
                        k,
                        n,
                        values: &values,
                    },
                    policy,
                )?,
                None,
            ),
            Payload::Compact { kind, bits } => (
                cache.publish(
                    id,
                    version,
                    WeightSource::Compact {
                        k,
                        n,
                        format: kind.format(),
                        bits: &bits,
                    },
                    policy,
                )?,
                None,
            ),
            Payload::Symmetric {
                kind,
                block_size,
                values_nk,
            } => {
                let q = PackedWeights::quantize_f64(
                    &values_nk,
                    &[n, k],
                    kind.format(),
                    Granularity::PerBlock { block_size },
                )?;
                (
                    cache.publish(id, version, WeightSource::Symmetric(&q), policy)?,
                    None,
                )
            }
            Payload::Affine {
                codes_nk,
                scales,
                zero_points,
            } => {
                let q = AffineWeights::from_parts(n, k, scales, zero_points, codes_nk, source_cap)?;
                (
                    cache.publish(id, version, WeightSource::Affine(&q), policy)?,
                    None,
                )
            }
            Payload::CalibrateAffine { values_nk } => {
                let (q, r) = AffineWeights::calibrate(n, k, &values_nk, source_cap)?;
                let h = cache.publish(id, version, WeightSource::Affine(&q), policy)?;
                (
                    h,
                    Some(
                        json!({"max_abs":r.max_abs_error,"rms":r.rms_error,"original_bytes":r.source_bytes,"encoded_capacity_bytes":r.compact_capacity_bytes}),
                    ),
                )
            }
        };
        Ok((spec, handle, report))
    }
}
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Post {
    Bias { values: Vec<f64> },
    Scale { values: Vec<f64> },
    Relu,
}
impl Post {
    fn native(self) -> LinearPostOp {
        match self {
            Self::Bias { values } => LinearPostOp::Bias(values),
            Self::Scale { values } => LinearPostOp::Scale(values),
            Self::Relu => LinearPostOp::Relu,
        }
    }
}
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Node {
    Linear {
        input: usize,
        weight: usize,
        #[serde(default)]
        post_ops: Vec<Post>,
    },
    Add {
        left: usize,
        right: usize,
    },
    CastCompact {
        input: usize,
        format: Half,
    },
    DecodeCompact {
        input: usize,
    },
    Alias {
        input: usize,
    },
}
impl Node {
    fn native(self) -> MixedOp {
        match self {
            Self::Linear {
                input,
                weight,
                post_ops,
            } => MixedOp::Linear {
                input,
                weight,
                post_ops: post_ops.into_iter().map(Post::native).collect(),
            },
            Self::Add { left, right } => MixedOp::Add { left, right },
            Self::CastCompact { input, format } => MixedOp::CastCompact {
                input,
                format: format.format(),
            },
            Self::DecodeCompact { input } => MixedOp::DecodeCompact { input },
            Self::Alias { input } => MixedOp::Alias { input },
        }
    }
}
#[derive(Debug, Deserialize)]
#[serde(tag = "format", rename_all = "snake_case", deny_unknown_fields)]
enum Feed {
    F32 { values: Vec<f32> },
    F64 { values: Vec<f64> },
    Compact { kind: Half, bits: Vec<u16> },
}
impl Feed {
    fn encode(self, expected: GraphStorage) -> AnyResult<Vec<u8>> {
        Ok(match (self, expected) {
            (Self::F32 { values }, GraphStorage::F32) => {
                values.into_iter().flat_map(f32::to_le_bytes).collect()
            }
            (Self::F64 { values }, GraphStorage::F64) => {
                values.into_iter().flat_map(f64::to_le_bytes).collect()
            }
            (Self::Compact { kind, bits }, GraphStorage::Compact(f)) if kind.format() == f => {
                bits.into_iter().flat_map(u16::to_le_bytes).collect()
            }
            _ => return Err("feed storage tag does not match graph".into()),
        })
    }
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Update {
    slot: usize,
    weight: Weight,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    rows: usize,
    feeds: Vec<Feed>,
    #[serde(default)]
    updates: Vec<Update>,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileSpec {
    version: u32,
    inputs: Vec<Input>,
    weights: Vec<Weight>,
    nodes: Vec<Node>,
    outputs: Vec<usize>,
    runs: Vec<Run>,
    #[serde(default)]
    arena_bytes: Option<usize>,
    #[serde(default)]
    weight_bytes: Option<usize>,
    #[serde(default)]
    tile_elements: Option<usize>,
}
fn output_json(o: MixedOutput) -> Value {
    let format = match o.meta.storage {
        GraphStorage::F32 => "f32",
        GraphStorage::F64 => "f64",
        GraphStorage::Compact(FloatFormat::F16) => "f16",
        GraphStorage::Compact(FloatFormat::Bf16) => "bf16",
    };
    let mut raw = String::with_capacity(o.bytes.len() * 2);
    use std::fmt::Write;
    for b in &o.bytes {
        write!(&mut raw, "{b:02x}").expect("format bytes")
    }
    // Explicit exact bits for IEEE special values (JSON numbers cannot
    // faithfully represent them). Human-friendly numeric values only
    // when all elements are finite.
    let numbers: Option<Vec<f64>> = match o.meta.storage {
        GraphStorage::F32 => o
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| {
                let x = f32::from_le_bytes(*b);
                x.is_finite().then_some(f64::from(x))
            })
            .collect(),
        GraphStorage::F64 => o
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| {
                let x = f64::from_le_bytes(*b);
                x.is_finite().then_some(x)
            })
            .collect(),
        GraphStorage::Compact(f) => o
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| {
                let x = f.decode_f32(u16::from_le_bytes(*b));
                x.is_finite().then_some(f64::from(x))
            })
            .collect(),
    };
    json!({"shape":[o.rows,o.meta.width],"format":format,"bits_le_hex":raw,"values":numbers})
}
fn run() -> AnyResult<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: aixr-mixed INPUT.json [auto|scalar|avx2]")?;
    let policy = match args.next().as_deref() {
        None | Some("auto") => KernelPolicy::Auto,
        Some("scalar") => KernelPolicy::Scalar,
        Some("avx2") => KernelPolicy::Avx2,
        _ => return Err("unknown kernel policy".into()),
    };
    if args.next().is_some() {
        return Err("unexpected arguments".into());
    }
    let mut data = Vec::new();
    File::open(path)?
        .take(MAX_FILE + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > MAX_FILE {
        return Err("mixed descriptor file cap".into());
    }
    let f: FileSpec = serde_json::from_slice(&data)?;
    if f.version != 1 || f.runs.len() > 256 || f.runs.is_empty() {
        return Err("unsupported descriptor version or run count".into());
    }
    let mut limits = MixedLimits::default();
    if let Some(n) = f.arena_bytes {
        if n > limits.arena_capacity_bytes {
            return Err("arena cap above CLI default".into());
        }
        limits.arena_capacity_bytes = n;
    }
    if let Some(n) = f.tile_elements {
        limits.tile_elements = n;
    }
    // JSON output includes exact bytes as hex and optional numeric values;
    // keep CLI per-run result bounded to avoid unbounded serialization.
    limits.output_capacity_bytes = 1024 * 1024;
    let mut cache_limits = WeightCacheLimits::default();
    if let Some(n) = f.weight_bytes {
        if n > cache_limits.payload_bytes {
            return Err("weight cap above CLI default".into());
        }
        cache_limits.payload_bytes = n;
    }
    cache_limits.max_source_bytes = MAX_FILE as usize;
    let cache = WeightCache::new(cache_limits)?;
    if f.inputs.len() > limits.max_inputs || f.weights.len() > limits.max_weights {
        return Err("mixed CLI input/weight count".into());
    }
    let input_meta: Vec<_> = f
        .inputs
        .iter()
        .map(|x| GraphValue {
            width: x.width,
            storage: x.storage.graph(),
        })
        .collect();
    let mut specs = vec![];
    let mut handles = vec![];
    let mut ids = std::collections::BTreeSet::new();
    for w in f.weights {
        if !ids.insert(w.id) {
            return Err("duplicate CLI weight identity".into());
        }
        let (spec, h, report) = w.publish(&cache, policy, cache_limits.max_source_bytes)?;
        if let Some(r) = report {
            eprintln!("weight {} calibration {}", h.identity(), r)
        }
        specs.push(spec);
        handles.push(h);
    }
    let graph = MixedGraph {
        inputs: input_meta.clone(),
        weights: specs.clone(),
        nodes: f.nodes.into_iter().map(Node::native).collect(),
        outputs: f.outputs,
    };
    let mut session = MixedSession::new(graph, limits)?;
    for (index, run) in f.runs.into_iter().enumerate() {
        if run.feeds.len() != input_meta.len() {
            return Err("mixed feed count".into());
        }
        for u in run.updates {
            let current = handles.get(u.slot).ok_or("mixed update slot")?;
            if u.weight.id != current.identity() || u.weight.spec() != specs[u.slot] {
                return Err("mixed update identity/descriptor mismatch".into());
            }
            let (_, next, report) =
                u.weight
                    .publish(&cache, policy, cache_limits.max_source_bytes)?;
            if let Some(r) = report {
                eprintln!("weight {} calibration {}", next.identity(), r)
            }
            handles[u.slot] = next;
        }
        let feeds = run
            .feeds
            .into_iter()
            .zip(&input_meta)
            .map(|(x, m)| x.encode(m.storage))
            .collect::<AnyResult<Vec<_>>>()?;
        let references: Vec<_> = feeds.iter().map(Vec::as_slice).collect();
        let result = session.run(&cache, run.rows, &references, &handles, || false)?;
        let e = result.evidence;
        println!(
            "{}",
            json!({"run":index,"outputs":result.outputs.into_iter().map(output_json).collect::<Vec<_>>(),"evidence":{
            "rows":e.rows,"work_terms":e.work_terms,"node_dispatches":e.node_dispatches,"linear_tiles":e.linear_tiles,"simd_groups":e.simd_groups,
            "scalar_outputs":e.scalar_outputs,"decoded_weights":e.decoded_weights,"compact_left_reads":e.compact_left_reads,"fused_post_ops":e.fused_post_ops,
            "aliases":e.aliases,"compact_cast_elements":e.compact_cast_elements,"explicit_dense_activation_conversion_bytes":e.dense_conversion_bytes,
            "arena_slots":e.arena_slots,"arena_capacity_bytes":e.arena_capacity_bytes,"peak_live_activation_bytes":e.peak_live_activation_bytes,
            "allocation_reuse_events":e.allocation_reuse_events,"arena_reused":e.arena_reused,"output_capacity_bytes":e.output_capacity_bytes,
            "elapsed_ns":e.elapsed_ns.to_string(),"weight_cache":{"bytes":e.cache.retained_bytes,"packs":e.cache.retained_packs,"leased_bytes":e.cache.leased_bytes,
            "repacks":e.cache.repacks,"hits":e.cache.hits,"evictions":e.cache.evictions},"session":{
            "retained_specializations":e.session.retained_specializations,"arena_bytes":e.session.retained_arena_bytes,"plan_hits":e.session.plan_hits,"plan_misses":e.session.plan_misses,
            "plan_evictions":e.session.plan_evictions,"actual_slot_allocations":e.session.actual_slot_allocations}}})
        );
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("aixr-mixed: {e}");
        std::process::exit(1)
    }
}
