//! Registered pure native typed rule graphs. Symbol generation, validated
//! signatures and immutable leases prevent stale-rule admission.
use crate::typed_provider::{ArtifactLimits, CompiledPlan, Feeds, Policy, RunOutput, Session};
use crate::{bad, ext, Result};
use aixr_typed_graph as tg;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

#[derive(Debug, Clone, Serialize)]
pub struct BatchRule {
    pub batch: usize,
    pub input_axes: BTreeMap<String, Option<isize>>,
    pub output_axes: BTreeMap<String, isize>,
    pub outputs: BTreeMap<String, String>,
    pub graph: tg::Graph,
}
#[derive(Debug, Clone, Serialize)]
pub struct Definition {
    pub symbol: String,
    pub primal: tg::Graph,
    pub jvp: tg::Graph,
    pub vjp: tg::Graph,
    pub tangent_inputs: BTreeMap<String, String>,
    pub tangent_outputs: BTreeMap<String, String>,
    pub cotangent_inputs: BTreeMap<String, String>,
    pub cotangent_outputs: BTreeMap<String, String>,
    pub batches: Vec<BatchRule>,
}
#[derive(Debug, Clone, Copy)]
pub enum Rule {
    Primal,
    Jvp,
    Vjp,
    Batch(usize),
}
#[derive(Debug, Clone)]
pub struct RegistryLimits {
    pub graph: tg::Limits,
    pub max_symbols: usize,
    pub max_batches: usize,
    pub max_definition_bytes: usize,
    pub max_total_bytes: usize,
}
impl Default for RegistryLimits {
    fn default() -> Self {
        Self {
            graph: tg::Limits::default(),
            max_symbols: 128,
            max_batches: 16,
            max_definition_bytes: 16 * 1024 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Handle {
    registry: u64,
    pub symbol: String,
    generation: u64,
    digest: [u8; 32],
}
impl Handle {
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
}
struct Entry {
    handle: Handle,
    definition: Definition,
    charge: usize,
}
#[derive(Default)]
struct State {
    generation: u64,
    charge: usize,
    entries: BTreeMap<String, Arc<Entry>>,
}
pub struct Registry {
    id: u64,
    limits: RegistryLimits,
    state: Mutex<State>,
}
static NEXT: AtomicU64 = AtomicU64::new(1);
type Signature = BTreeMap<String, (tg::DType, Vec<usize>)>;
type NormalizedAxes = BTreeMap<String, Option<usize>>;
fn inputs(graph: &tg::Graph) -> Signature {
    graph
        .inputs
        .iter()
        .filter(|i| i.constant.is_none())
        .map(|i| (i.id.clone(), (i.dtype, i.shape.clone())))
        .collect()
}
fn outputs(graph: &tg::Graph, c: &tg::ValidatedGraph) -> Signature {
    graph
        .outputs
        .iter()
        .map(|id| {
            let v = &c.values()[id];
            (id.clone(), (v.dtype, v.shape.clone()))
        })
        .collect()
}
fn verify(graph: &tg::Graph, l: &tg::Limits) -> Result<tg::ValidatedGraph> {
    let c = tg::validate(graph, l).map_err(ext)?;
    // Explicit pure subset. Checked indexing, trapping integer ops,
    // quantization and finite assertions are not valid custom effects.
    for n in &graph.nodes {
        use tg::Op::*;
        if !matches!(
            n.op,
            FloatBinary { .. }
                | FloatUnary { .. }
                | FloatPowI { .. }
                | FloatUnaryChain { .. }
                | FloatReduce { .. }
                | FloatReduceAxes { .. }
                | FloatMatmul
                | Reshape { .. }
                | Permute { .. }
                | Broadcast { .. }
                | Slice { .. }
                | Concat { .. }
                | Stack { .. }
                | Compare { .. }
                | Logical { .. }
                | Not
                | Select
                | BoolReduce { .. }
                | BoolReduceAxes { .. }
        ) {
            return Err(bad(format!(
                "primitive unsupported checked effect at {}",
                n.id
            )));
        }
    }
    Ok(c)
}
fn remap(sig: &Signature, map: &BTreeMap<String, String>) -> Result<Signature> {
    if sig.len() != map.len() {
        return Err(bad("primitive mapping arity"));
    }
    let mut result = Signature::new();
    for (k, v) in sig {
        let name = map
            .get(k)
            .ok_or_else(|| bad("primitive mapping missing symbol"))?;
        if result.insert(name.clone(), v.clone()).is_some() {
            return Err(bad("primitive alias collision"));
        }
    }
    Ok(result)
}
fn merge(mut a: Signature, b: Signature) -> Result<Signature> {
    for (k, v) in b {
        if a.insert(k, v).is_some() {
            return Err(bad("primitive overlapping signature"));
        }
    }
    Ok(a)
}
fn axis(a: isize, rank: usize) -> Result<usize> {
    let n = isize::try_from(rank).map_err(ext)?;
    let a = if a < 0 {
        n.checked_add(a)
            .ok_or_else(|| bad("primitive axis overflow"))?
    } else {
        a
    };
    if a < 0 || a >= n {
        return Err(bad("primitive batch axis out of bounds"));
    }
    usize::try_from(a).map_err(ext)
}
fn expand(
    sig: &Signature,
    axes: &BTreeMap<String, Option<isize>>,
    batch: usize,
) -> Result<(Signature, NormalizedAxes)> {
    if sig.len() != axes.len() {
        return Err(bad("primitive axes arity"));
    }
    let mut geometry = Signature::new();
    let mut normalized = BTreeMap::new();
    for (k, (dt, shape)) in sig {
        let mut shape = shape.clone();
        let a = axes
            .get(k)
            .ok_or_else(|| bad("primitive missing axis"))?
            .map(|a| axis(a, shape.len() + 1))
            .transpose()?;
        if let Some(a) = a {
            shape.insert(a, batch);
        }
        geometry.insert(k.clone(), (*dt, shape));
        normalized.insert(k.clone(), a);
    }
    Ok((geometry, normalized))
}
fn validate(def: &Definition, l: &RegistryLimits) -> Result<([u8; 32], usize)> {
    if def.symbol.is_empty()
        || def.symbol.len() > l.graph.max_id_bytes
        || !def
            .symbol
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(&c))
    {
        return Err(bad("primitive symbol syntax"));
    }
    if def.batches.is_empty() || def.batches.len() > l.max_batches {
        return Err(bad("primitive batch variant cap"));
    }
    let p = verify(&def.primal, &l.graph)?;
    let j = verify(&def.jvp, &l.graph)?;
    let r = verify(&def.vjp, &l.graph)?;
    let pin = inputs(&def.primal);
    let pout = outputs(&def.primal, &p);
    if pin.is_empty()
        || pout.is_empty()
        || pin
            .values()
            .chain(pout.values())
            .any(|(d, _)| !d.is_float())
    {
        return Err(bad(
            "primitive derivative signature must be nonempty floating tuple",
        ));
    }
    if inputs(&def.jvp) != merge(pin.clone(), remap(&pin, &def.tangent_inputs)?)?
        || outputs(&def.jvp, &j) != remap(&pout, &def.tangent_outputs)?
    {
        return Err(bad("primitive JVP signature mismatch"));
    }
    if inputs(&def.vjp) != merge(pin.clone(), remap(&pout, &def.cotangent_inputs)?)?
        || outputs(&def.vjp, &r) != remap(&pin, &def.cotangent_outputs)?
    {
        return Err(bad("primitive VJP signature mismatch"));
    }
    let mut seen = BTreeSet::new();
    for b in &def.batches {
        let c = verify(&b.graph, &l.graph)?;
        if b.batch > l.graph.max_elements {
            return Err(bad("primitive batch cap"));
        }
        let (bin, ia) = expand(&pin, &b.input_axes, b.batch)?;
        let (bout, oa) = expand(
            &pout,
            &b.output_axes
                .iter()
                .map(|(k, v)| (k.clone(), Some(*v)))
                .collect(),
            b.batch,
        )?;
        if !seen.insert((b.batch, ia, oa)) {
            return Err(bad("primitive duplicate normalized batch variant"));
        }
        if inputs(&b.graph) != bin || outputs(&b.graph, &c) != remap(&bout, &b.outputs)? {
            return Err(bad("primitive batch signature mismatch"));
        }
    }
    struct Sink {
        hash: Sha256,
        len: usize,
        cap: usize,
    }
    impl std::io::Write for Sink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let len = self
                .len
                .checked_add(buf.len())
                .ok_or_else(|| std::io::Error::other("primitive length overflow"))?;
            if len > self.cap {
                return Err(std::io::Error::other("primitive byte cap"));
            }
            self.hash.update(buf);
            self.len = len;
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut s = Sink {
        hash: Sha256::new(),
        len: 0,
        cap: l.max_definition_bytes,
    };
    serde_json::to_writer(&mut s, def).map_err(ext)?;
    let charge = s
        .len
        .checked_mul(3)
        .ok_or_else(|| bad("primitive charge overflow"))?;
    Ok((s.hash.finalize().into(), charge))
}
impl Registry {
    pub fn new(limits: RegistryLimits) -> Result<Self> {
        let id = loop {
            let old = NEXT.load(Ordering::Relaxed);
            let next = old
                .checked_add(1)
                .ok_or_else(|| bad("primitive registry identity exhausted"))?;
            if NEXT
                .compare_exchange_weak(old, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break old;
            }
        };
        Ok(Self {
            id,
            limits,
            state: Mutex::new(State::default()),
        })
    }
    /// Initial registration requires None; replacement requires exact prior
    /// handle. Validation and capacity failures change no state.
    pub fn register(&self, definition: Definition, expected: Option<&Handle>) -> Result<Handle> {
        let (digest, charge) = validate(&definition, &self.limits)?;
        let mut s = self.state.lock().map_err(ext)?;
        let old = s.entries.get(&definition.symbol);
        match (old, expected) {
            (Some(e), Some(h)) if e.handle == *h => {}
            (None, None) => {}
            _ => return Err(bad("primitive expected generation mismatch")),
        }
        if old.is_none() && s.entries.len() >= self.limits.max_symbols {
            return Err(bad("primitive symbol cap"));
        }
        let total = s
            .charge
            .checked_sub(old.map_or(0, |e| e.charge))
            .and_then(|v| v.checked_add(charge))
            .ok_or_else(|| bad("primitive charge overflow"))?;
        if total > self.limits.max_total_bytes {
            return Err(bad("primitive registry budget"));
        }
        let generation = s
            .generation
            .checked_add(1)
            .ok_or_else(|| bad("primitive generation exhausted"))?;
        let h = Handle {
            registry: self.id,
            symbol: definition.symbol.clone(),
            generation,
            digest,
        };
        s.entries.insert(
            h.symbol.clone(),
            Arc::new(Entry {
                handle: h.clone(),
                definition,
                charge,
            }),
        );
        s.generation = generation;
        s.charge = total;
        Ok(h)
    }
    fn entry(&self, h: &Handle) -> Result<Arc<Entry>> {
        let s = self.state.lock().map_err(ext)?;
        let e = s
            .entries
            .get(&h.symbol)
            .ok_or_else(|| bad("primitive unknown symbol"))?;
        if e.handle != *h {
            return Err(bad("primitive stale or foreign handle"));
        }
        Ok(e.clone())
    }
    pub fn graph(&self, h: &Handle, rule: Rule) -> Result<tg::Graph> {
        let e = self.entry(h)?;
        let d = &e.definition;
        match rule {
            Rule::Primal => Ok(d.primal.clone()),
            Rule::Jvp => Ok(d.jvp.clone()),
            Rule::Vjp => Ok(d.vjp.clone()),
            Rule::Batch(i) => d
                .batches
                .get(i)
                .map(|b| b.graph.clone())
                .ok_or_else(|| bad("primitive unknown batch variant")),
        }
    }
    pub fn compile(
        &self,
        h: &Handle,
        rule: Rule,
        sess: &Session,
        policy: Policy,
        feeds: &Feeds,
    ) -> Result<RegisteredPlan> {
        let graph = self.graph(h, rule)?;
        let plan = sess.compile(&graph, policy, feeds)?;
        self.entry(h)?;
        Ok(RegisteredPlan {
            handle: h.clone(),
            rule,
            plan,
        })
    }
    pub fn execute(
        &self,
        p: &RegisteredPlan,
        sess: &Session,
        feeds: &Feeds,
        cancel: &tg::CancellationToken,
    ) -> Result<RunOutput> {
        // Admission linearizes at immutable lease acquisition. An already
        // admitted pure invocation may finish after replacement.
        let _lease = self.entry(&p.handle)?;
        sess.execute(&p.plan, feeds, cancel).map_err(ext)
    }
}
pub struct RegisteredPlan {
    handle: Handle,
    rule: Rule,
    plan: Arc<CompiledPlan>,
}

const REGISTERED_MAGIC: &[u8; 8] = b"AXRREG1\0";
const REG_HEADER: usize = 8 + 8 + 32;
impl Registry {
    /// Export the native symbolic rule by its immutable implementation digest.
    /// Generation and registry identity deliberately remain process-local.
    pub fn export_artifact(
        &self,
        plan: &RegisteredPlan,
        limits: &ArtifactLimits,
    ) -> Result<Vec<u8>> {
        self.entry(&plan.handle)?;
        let inner = plan.plan.export_artifact(limits)?;
        let symbol = plan.handle.symbol.as_bytes();
        let symbol_len = u16::try_from(symbol.len()).map_err(ext)?;
        let (tag, index) = match plan.rule {
            Rule::Primal => (0, 0),
            Rule::Jvp => (1, 0),
            Rule::Vjp => (2, 0),
            Rule::Batch(i) => (3, u64::try_from(i).map_err(ext)?),
        };
        let len = 2usize
            .checked_add(symbol.len())
            .and_then(|v| v.checked_add(32 + 1 + 8))
            .and_then(|v| v.checked_add(inner.len()))
            .ok_or_else(|| bad("registered artifact overflow"))?;
        let total = REG_HEADER
            .checked_add(len)
            .ok_or_else(|| bad("registered artifact overflow"))?;
        if total > limits.max_bytes {
            return Err(bad("registered artifact byte limit"));
        }
        let mut result = Vec::new();
        result.try_reserve_exact(total).map_err(ext)?;
        result.extend_from_slice(REGISTERED_MAGIC);
        result.extend_from_slice(&u64::try_from(len).map_err(ext)?.to_le_bytes());
        result.extend_from_slice(&[0; 32]);
        result.extend_from_slice(&symbol_len.to_le_bytes());
        result.extend_from_slice(symbol);
        result.extend_from_slice(&plan.handle.digest);
        result.push(tag);
        result.extend_from_slice(&index.to_le_bytes());
        result.extend_from_slice(&inner);
        let digest = Sha256::digest(&result[REG_HEADER..]);
        result[16..48].copy_from_slice(&digest);
        Ok(result)
    }
    /// Relocate a registered symbol into the current registry and compile the
    /// symbolic artifact in this session. An unregistered or changed rule
    /// rejects before native execution. No address or function pointer crosses
    /// the format boundary.
    pub fn load_artifact(
        &self,
        bytes: &[u8],
        h: &Handle,
        sess: &Session,
        policy: Policy,
        feeds: &Feeds,
        limits: &ArtifactLimits,
    ) -> Result<RegisteredPlan> {
        self.entry(h)?;
        if bytes.len() < REG_HEADER + 2 + 32 + 1 + 8
            || bytes.len() > limits.max_bytes
            || &bytes[..8] != REGISTERED_MAGIC
        {
            return Err(bad("registered artifact header or bound"));
        }
        let len =
            usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().unwrap())).map_err(ext)?;
        if REG_HEADER.checked_add(len) != Some(bytes.len())
            || Sha256::digest(&bytes[REG_HEADER..])[..] != bytes[16..48]
        {
            return Err(bad("registered artifact framing or digest"));
        }
        let name_len =
            u16::from_le_bytes(bytes[REG_HEADER..REG_HEADER + 2].try_into().unwrap()) as usize;
        let cursor = REG_HEADER + 2 + name_len;
        if cursor.checked_add(41).is_none_or(|end| end > bytes.len()) {
            return Err(bad("registered artifact name bound"));
        }
        if &bytes[REG_HEADER + 2..cursor] != h.symbol.as_bytes()
            || bytes[cursor..cursor + 32] != h.digest
        {
            return Err(bad(
                "registered artifact unresolved immutable implementation",
            ));
        }
        let tag = bytes[cursor + 32];
        let index = u64::from_le_bytes(bytes[cursor + 33..cursor + 41].try_into().unwrap());
        let rule = match (tag, index) {
            (0, 0) => Rule::Primal,
            (1, 0) => Rule::Jvp,
            (2, 0) => Rule::Vjp,
            (3, n) => Rule::Batch(usize::try_from(n).map_err(ext)?),
            _ => return Err(bad("registered artifact rule selector")),
        };
        let graph = self.graph(h, rule)?;
        let plan = sess.load_artifact(&bytes[cursor + 41..], policy, feeds, limits)?;
        if serde_json::to_vec(&graph).map_err(ext)?
            != serde_json::to_vec(plan.source_graph()).map_err(ext)?
        {
            return Err(bad("registered artifact rule graph mismatch"));
        }
        self.entry(h)?;
        Ok(RegisteredPlan {
            handle: h.clone(),
            rule,
            plan,
        })
    }
}

mod link;
pub use link::{Call, LinkedPlan, LinkedProgram};
