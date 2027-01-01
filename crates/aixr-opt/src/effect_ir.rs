//! Explicit CPU storage effects and alias-version verification.
//!
//! The ordinary typed graph has immutable values. This opt-in program
//! introduces owning mutable byte buffers, signed affine views, immutable
//! read snapshots, checked writes, and real native typed graph subcomputations.
//! The compiler computes exact bounded address sets; read/overwrite of a
//! stale overlapping version is rejected before any effect executes, while
//! proven disjoint intervening writes do not invalidate independent regions.
//! Only exact matching reads with the same reaching write are deduplicated.
//! No foreign pointer ownership, external mutation, speculative computation,
//! unsafe code or implicit accelerator fallback.
use crate::{OptError, Result};
use aixr_typed_graph as t;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BufferSpec {
    pub id: String,
    pub dtype: t::DType,
    pub storage_elements: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotSpec {
    pub id: String,
    pub dtype: t::DType,
    pub shape: Vec<usize>,
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AffineView {
    pub shape: Vec<usize>,
    pub strides: Vec<i64>,
    pub offset: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EffectOp {
    Read {
        id: String,
        buffer: String,
        view: AffineView,
        observed_version: u64,
    },
    Write {
        buffer: String,
        view: AffineView,
        value: String,
        observed_version: u64,
    },
    /// Invoke the real checked native CPU graph. Bind each external graph
    /// input to a previously produced immutable snapshot. Exactly one
    /// output is supported at this regional boundary.
    Compute {
        id: String,
        graph: t::Graph,
        bindings: BTreeMap<String, String>,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectProgram {
    pub version: u32,
    pub buffers: Vec<BufferSpec>,
    pub inputs: Vec<SnapshotSpec>,
    pub ops: Vec<EffectOp>,
    pub outputs: Vec<String>,
}
#[derive(Debug, Clone)]
pub struct EffectLimits {
    /// Cap untrusted encoded input before deserialization. Direct typed Rust
    /// callers use compile_effects and are checked by the same semantic caps.
    pub max_program_bytes: usize,
    pub max_buffers: usize,
    pub max_snapshots: usize,
    pub max_ops: usize,
    pub max_outputs: usize,
    pub max_name_bytes: usize,
    pub max_rank: usize,
    pub max_view_elements: usize,
    /// Sum of retained ordered and unique address entries (not RSS).
    pub max_proof_entries: usize,
    /// Conservative bounds for enumeration, sorting and intersections.
    pub max_proof_work: u64,
    pub max_owned_buffer_bytes: usize,
    pub max_snapshot_bytes: usize,
    pub max_native_work: u64,
    pub native_graph_limits: t::Limits,
}
impl Default for EffectLimits {
    fn default() -> Self {
        Self {
            max_program_bytes: 16 * 1024 * 1024,
            max_buffers: 64,
            max_snapshots: 4096,
            max_ops: 4096,
            max_outputs: 512,
            max_name_bytes: 128,
            max_rank: 16,
            max_view_elements: 1_048_576,
            max_proof_entries: 16_777_216,
            max_proof_work: 100_000_000,
            max_owned_buffer_bytes: 128 * 1024 * 1024,
            max_snapshot_bytes: 128 * 1024 * 1024,
            max_native_work: 1_000_000_000,
            native_graph_limits: Default::default(),
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EffectOptions {
    pub cse_reads: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VersionEvidence {
    pub instruction: usize,
    pub buffer: String,
    pub observed_version: u64,
    pub current_version: u64,
    pub reaching_write_version: u64,
    /// New version only for a write. Writes are source ordered.
    pub produced_version: Option<u64>,
    pub unique_addresses: usize,
    /// Count of actual exact-intersection disjoint proofs between this
    /// view and a later write than its declared observed version.
    pub disjoint_intervening_writes: usize,
}
#[derive(Debug, Clone, Serialize)]
pub struct EffectCompileReport {
    pub original_ops: usize,
    pub executable_ops: usize,
    pub alias_reads: BTreeMap<String, String>,
    pub versions: Vec<VersionEvidence>,
    pub proof_entries: usize,
    pub proof_work: u64,
    pub owned_buffer_bytes: usize,
    pub snapshot_bytes: usize,
    pub native_work: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct Meta {
    dtype: t::DType,
    shape: Vec<usize>,
    bytes: usize,
}
type Address = usize;
#[derive(Debug)]
struct Region {
    ordered: Vec<Address>,
    unique: Vec<Address>,
}
#[derive(Debug)]
struct WriteVersion {
    version: u64,
    addresses: Vec<Address>,
}
#[derive(Debug)]
struct CompileBuffer {
    dtype: t::DType,
    elements: usize,
    writes: Vec<WriteVersion>,
    current: u64,
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ReadKey {
    buffer: String,
    view: AffineView,
    reaching: u64,
}

#[derive(Debug)]
enum Planned {
    Read {
        instruction: usize,
        id: String,
        buffer: String,
        addresses: Vec<Address>,
        meta: Meta,
        current_version: u64,
    },
    Write {
        instruction: usize,
        buffer: String,
        addresses: Vec<Address>,
        value: String,
        before: u64,
        after: u64,
    },
    Compute {
        instruction: usize,
        id: String,
        graph: t::ValidatedGraph,
        bindings: BTreeMap<String, String>,
        output: String,
        meta: Meta,
    },
}

#[derive(Debug)]
pub struct CheckedEffectPlan {
    buffers: BTreeMap<String, BufferSpec>,
    inputs: BTreeMap<String, Meta>,
    steps: Vec<Planned>,
    outputs: Vec<(String, String)>,
    limits: EffectLimits,
    report: EffectCompileReport,
}
impl CheckedEffectPlan {
    pub fn report(&self) -> &EffectCompileReport {
        &self.report
    }
}
pub type BufferSet = BTreeMap<String, Vec<u8>>;
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffectEvent {
    Read {
        instruction: usize,
        id: String,
        buffer: String,
        version: u64,
        bytes: usize,
    },
    Write {
        instruction: usize,
        buffer: String,
        before: u64,
        after: u64,
        bytes: usize,
    },
    Compute {
        instruction: usize,
        id: String,
        device: &'static str,
        native_nodes: usize,
        bytes: usize,
    },
}
#[derive(Debug)]
pub struct EffectExecution {
    pub outputs: t::BinaryTensorSet,
    pub final_buffers: BufferSet,
    pub final_versions: BTreeMap<String, u64>,
    pub events: Vec<EffectEvent>,
}

fn invalid(e: impl ToString) -> OptError {
    OptError::Invariant(e.to_string())
}
fn overflow(s: &'static str) -> OptError {
    OptError::ArithmeticOverflow(s)
}
fn add(a: usize, b: usize, label: &'static str) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| overflow(label))
}
fn cap(n: usize, max: usize, label: &str) -> Result<()> {
    if n > max {
        Err(invalid(format!("{label} limit exceeded: {n} > {max}")))
    } else {
        Ok(())
    }
}
fn name(id: &str, l: &EffectLimits) -> Result<()> {
    if id.is_empty() || id.len() > l.max_name_bytes || id.contains('\0') {
        return Err(invalid("invalid effect identifier"));
    }
    Ok(())
}
fn byte_count(elements: usize, dtype: t::DType) -> Result<usize> {
    elements
        .checked_mul(dtype.bytes())
        .ok_or_else(|| overflow("effect payload bytes"))
}
fn meta(shape: &[usize], dtype: t::DType, l: &EffectLimits) -> Result<Meta> {
    cap(shape.len(), l.max_rank, "effect rank")?;
    if shape.iter().any(|&d| d > l.max_view_elements) {
        return Err(invalid("effect axis exceeds extent cap"));
    }
    let elements = aixr_core::Layout::checked_numel(shape).map_err(invalid)?;
    cap(elements, l.max_view_elements, "effect view elements")?;
    Ok(Meta {
        dtype,
        shape: shape.to_vec(),
        bytes: byte_count(elements, dtype)?,
    })
}
#[derive(Default)]
struct Budget {
    proof_entries: usize,
    proof_work: u64,
    buffers: usize,
    snapshots: usize,
    native_work: u64,
}
impl Budget {
    fn entries(&mut self, n: usize, l: &EffectLimits) -> Result<()> {
        self.proof_entries = add(self.proof_entries, n, "proof entries")?;
        cap(self.proof_entries, l.max_proof_entries, "proof entries")
    }
    fn proof(&mut self, n: usize, l: &EffectLimits) -> Result<()> {
        self.proof_work = self
            .proof_work
            .checked_add(u64::try_from(n).map_err(|_| overflow("proof work conversion"))?)
            .ok_or_else(|| overflow("proof work"))?;
        if self.proof_work > l.max_proof_work {
            return Err(invalid("alias proof work cap"));
        }
        Ok(())
    }
    fn snapshots(&mut self, n: usize, l: &EffectLimits) -> Result<()> {
        self.snapshots = add(self.snapshots, n, "snapshot bytes")?;
        cap(self.snapshots, l.max_snapshot_bytes, "snapshot bytes")
    }
    fn native(&mut self, n: u64, l: &EffectLimits) -> Result<()> {
        self.native_work = self
            .native_work
            .checked_add(n)
            .ok_or_else(|| overflow("native work"))?;
        if self.native_work > l.max_native_work {
            return Err(invalid("effect native work cap"));
        }
        Ok(())
    }
}
impl AffineView {
    fn prove(
        &self,
        b: &CompileBuffer,
        l: &EffectLimits,
        budget: &mut Budget,
        write: bool,
    ) -> Result<(Meta, Region)> {
        let m = meta(&self.shape, b.dtype, l)?;
        if self.shape.len() != self.strides.len() {
            return Err(invalid("signed affine view rank mismatch"));
        }
        let count = m.bytes / b.dtype.bytes();
        let base = i128::try_from(self.offset).map_err(|_| overflow("effect base offset"))?;
        if count == 0 {
            if self.offset > b.elements {
                return Err(invalid("empty view base outside storage"));
            }
            return Ok((
                m,
                Region {
                    ordered: vec![],
                    unique: vec![],
                },
            ));
        }
        let mut min = base;
        let mut max = base;
        // Exact lower/upper span protects later coordinate enumeration.
        for (&extent, &stride) in self.shape.iter().zip(&self.strides) {
            let d = i128::try_from(extent - 1)
                .map_err(|_| overflow("effect extent"))?
                .checked_mul(i128::from(stride))
                .ok_or_else(|| overflow("effect span"))?;
            if d < 0 {
                min = min
                    .checked_add(d)
                    .ok_or_else(|| overflow("effect lower span"))?;
            } else {
                max = max
                    .checked_add(d)
                    .ok_or_else(|| overflow("effect upper span"))?;
            }
        }
        if min < 0 || max >= i128::try_from(b.elements).map_err(|_| overflow("storage extent"))? {
            return Err(invalid("signed affine span outside owning storage"));
        }
        // Cap temporary proof footprint, coordinate calculations and
        // comparison work before reserving vectors.
        budget.entries(
            count
                .checked_mul(2)
                .ok_or_else(|| overflow("view proof entries"))?,
            l,
        )?;
        let sort_passes = (usize::BITS - count.leading_zeros()) as usize;
        let per = self
            .shape
            .len()
            .checked_add(sort_passes)
            .and_then(|n| n.checked_add(2))
            .ok_or_else(|| overflow("alias proof unit count"))?;
        budget.proof(
            count
                .checked_mul(per)
                .ok_or_else(|| overflow("alias proof enumeration"))?,
            l,
        )?;
        let mut ordered = Vec::new();
        ordered
            .try_reserve_exact(count)
            .map_err(|_| invalid("address proof allocation failed"))?;
        for i in 0..count {
            let mut linear = i;
            let mut address = base;
            for (&extent, &stride) in self.shape.iter().zip(&self.strides).rev() {
                let index = linear % extent;
                linear /= extent;
                let delta = i128::try_from(index)
                    .map_err(|_| overflow("effect coordinate"))?
                    .checked_mul(i128::from(stride))
                    .ok_or_else(|| overflow("effect address delta"))?;
                address = address
                    .checked_add(delta)
                    .ok_or_else(|| overflow("effect address"))?;
            }
            let index =
                usize::try_from(address).map_err(|_| invalid("effect address outside usize"))?;
            if index >= b.elements {
                return Err(invalid("effect address outside buffer"));
            }
            ordered.push(index);
        }
        let mut unique = ordered.clone();
        unique.sort_unstable();
        unique.dedup();
        if write && unique.len() != ordered.len() {
            return Err(invalid(
                "noninjective affine write view (overlapping/zero-stride)",
            ));
        }
        Ok((m, Region { ordered, unique }))
    }
}
fn intersection(a: &[usize], b: &[usize], l: &EffectLimits, budget: &mut Budget) -> Result<bool> {
    budget.proof(1, l)?;
    if a.is_empty() || b.is_empty() {
        return Ok(false);
    }
    if a[a.len() - 1] < b[0] || b[b.len() - 1] < a[0] {
        return Ok(false);
    }
    budget.proof(add(a.len(), b.len(), "intersection work")?, l)?;
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return Ok(true),
        }
    }
    Ok(false)
}
fn inspect_version(
    b: &CompileBuffer,
    region: &Region,
    observed: u64,
    instruction: usize,
    buffer: &str,
    l: &EffectLimits,
    budget: &mut Budget,
) -> Result<VersionEvidence> {
    if observed > b.current {
        return Err(invalid(format!(
            "future version {observed} of {buffer}, current {}",
            b.current
        )));
    }
    let mut reaching = 0;
    let mut disjoint = 0;
    for prior in &b.writes {
        if intersection(&prior.addresses, &region.unique, l, budget)? {
            if prior.version > observed {
                return Err(invalid(format!("stale overlapping version at instruction {instruction}, buffer {buffer}: observed {observed}, conflicting write {}",prior.version)));
            }
            reaching = prior.version;
        } else if prior.version > observed {
            disjoint += 1;
        }
    }
    Ok(VersionEvidence {
        instruction,
        buffer: buffer.into(),
        observed_version: observed,
        current_version: b.current,
        reaching_write_version: reaching,
        produced_version: None,
        unique_addresses: region.unique.len(),
        disjoint_intervening_writes: disjoint,
    })
}
fn declare(
    id: &str,
    m: &Meta,
    known: &mut BTreeMap<String, Meta>,
    l: &EffectLimits,
    budget: &mut Budget,
) -> Result<()> {
    name(id, l)?;
    if known.contains_key(id) {
        return Err(invalid("duplicate immutable snapshot ID"));
    }
    cap(
        add(known.len(), 1, "snapshot count")?,
        l.max_snapshots,
        "snapshot count",
    )?;
    budget.snapshots(m.bytes, l)?;
    known.insert(id.into(), m.clone());
    Ok(())
}
fn alias(id: &str, aliases: &BTreeMap<String, String>) -> String {
    aliases.get(id).cloned().unwrap_or_else(|| id.into())
}

/// Verify every effect, version, shape and bounded graph before compiling.
/// Source order of writes and graph subcomputations is immutable. The only
/// optimization is eliminating repeated observationally equivalent reads.
/// Bounded wire entry point: deserialize only an explicitly bounded
/// input, then run the identical full alias/version and native graph
/// verifier used by the direct Rust API.
pub fn compile_effect_program_bytes(
    bytes: &[u8],
    limits: &EffectLimits,
    options: EffectOptions,
) -> Result<CheckedEffectPlan> {
    cap(
        bytes.len(),
        limits.max_program_bytes,
        "effect program bytes",
    )?;
    let program: EffectProgram = serde_json::from_slice(bytes).map_err(invalid)?;
    compile_effects(&program, limits, options)
}

pub fn compile_effects(
    program: &EffectProgram,
    l: &EffectLimits,
    options: EffectOptions,
) -> Result<CheckedEffectPlan> {
    if program.version != 1 || program.outputs.is_empty() {
        return Err(invalid(
            "unsupported effect program version or empty outputs",
        ));
    }
    cap(program.buffers.len(), l.max_buffers, "effect buffers")?;
    cap(program.ops.len(), l.max_ops, "effect operations")?;
    cap(program.inputs.len(), l.max_snapshots, "effect input count")?;
    cap(program.outputs.len(), l.max_outputs, "effect outputs")?;
    let mut buffers = BTreeMap::new();
    let mut state = BTreeMap::new();
    let mut budget = Budget::default();
    for b in &program.buffers {
        name(&b.id, l)?;
        if buffers.insert(b.id.clone(), b.clone()).is_some() {
            return Err(invalid("duplicate owning buffer ID"));
        }
        budget.buffers = add(
            budget.buffers,
            byte_count(b.storage_elements, b.dtype)?,
            "effect buffer bytes",
        )?;
        cap(
            budget.buffers,
            l.max_owned_buffer_bytes,
            "effect owned buffer bytes",
        )?;
        state.insert(
            b.id.clone(),
            CompileBuffer {
                dtype: b.dtype,
                elements: b.storage_elements,
                writes: Vec::new(),
                current: 0,
            },
        );
    }
    let mut inputs = BTreeMap::new();
    let mut known = BTreeMap::new();
    for i in &program.inputs {
        let m = meta(&i.shape, i.dtype, l)?;
        declare(&i.id, &m, &mut known, l, &mut budget)?;
        inputs.insert(i.id.clone(), m);
    }
    let mut steps = Vec::new();
    let mut evidence = Vec::new();
    let mut keys = BTreeMap::<ReadKey, String>::new();
    let mut aliases = BTreeMap::new();
    for (instruction, op) in program.ops.iter().enumerate() {
        match op {
            EffectOp::Read {
                id,
                buffer,
                view,
                observed_version,
            } => {
                let b = state
                    .get(buffer)
                    .ok_or_else(|| invalid("read of unknown owning buffer"))?;
                let (m, region) = view.prove(b, l, &mut budget, false)?;
                declare(id, &m, &mut known, l, &mut budget)?;
                let e = inspect_version(
                    b,
                    &region,
                    *observed_version,
                    instruction,
                    buffer,
                    l,
                    &mut budget,
                )?;
                let key = ReadKey {
                    buffer: buffer.clone(),
                    view: view.clone(),
                    reaching: e.reaching_write_version,
                };
                if options.cse_reads {
                    if let Some(previous) = keys.get(&key) {
                        aliases.insert(id.clone(), previous.clone());
                        evidence.push(e);
                        continue;
                    }
                    keys.insert(key, id.clone());
                }
                steps.push(Planned::Read {
                    instruction,
                    id: id.clone(),
                    buffer: buffer.clone(),
                    addresses: region.ordered,
                    meta: m,
                    current_version: e.current_version,
                });
                evidence.push(e);
            }
            EffectOp::Write {
                buffer,
                view,
                value,
                observed_version,
            } => {
                let b = state
                    .get_mut(buffer)
                    .ok_or_else(|| invalid("write of unknown owning buffer"))?;
                let (m, region) = view.prove(b, l, &mut budget, true)?;
                if known.get(value) != Some(&m) {
                    return Err(invalid(
                        "write immutable value shape/dtype mismatch or not produced",
                    ));
                }
                let mut e = inspect_version(
                    b,
                    &region,
                    *observed_version,
                    instruction,
                    buffer,
                    l,
                    &mut budget,
                )?;
                let next = b
                    .current
                    .checked_add(1)
                    .ok_or_else(|| overflow("effect version"))?;
                e.produced_version = Some(next);
                b.writes.push(WriteVersion {
                    version: next,
                    addresses: region.unique,
                });
                b.current = next;
                steps.push(Planned::Write {
                    instruction,
                    buffer: buffer.clone(),
                    addresses: region.ordered,
                    value: alias(value, &aliases),
                    before: e.current_version,
                    after: next,
                });
                evidence.push(e);
            }
            EffectOp::Compute {
                id,
                graph,
                bindings,
            } => {
                if graph.outputs.len() != 1 {
                    return Err(invalid(
                        "effect native subgraph must have exactly one declared output",
                    ));
                }
                let v = t::validate(graph, &l.native_graph_limits).map_err(invalid)?;
                let external = graph.inputs.iter().filter(|i| i.constant.is_none());
                if external.clone().count() != bindings.len() {
                    return Err(invalid("effect compute binding count mismatch"));
                }
                let mut resolved = BTreeMap::new();
                for input in external {
                    let value = bindings
                        .get(&input.id)
                        .ok_or_else(|| invalid("missing native compute binding"))?;
                    let expected = meta(&input.shape, input.dtype, l)?;
                    if known.get(value) != Some(&expected) {
                        return Err(invalid("bound snapshot metadata mismatch or absent"));
                    }
                    // A native invocation owns another feed copy even if
                    // two graph ports bind the same immutable snapshot.
                    budget.snapshots(expected.bytes, l)?;
                    resolved.insert(input.id.clone(), alias(value, &aliases));
                }
                let output = graph.outputs[0].clone();
                let actual = &v.values()[&output];
                let m = meta(&actual.shape, actual.dtype, l)?;
                declare(id, &m, &mut known, l, &mut budget)?;
                budget.native(v.estimated_scalar_work(), l)?;
                steps.push(Planned::Compute {
                    instruction,
                    id: id.clone(),
                    graph: v,
                    bindings: resolved,
                    output,
                    meta: m,
                });
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut outputs = Vec::new();
    for id in &program.outputs {
        let m = known
            .get(id)
            .ok_or_else(|| invalid("effect output snapshot absent"))?;
        if !seen.insert(id.clone()) {
            return Err(invalid("duplicate effect output"));
        }
        // Result copies are separately charged, including alias output IDs.
        budget.snapshots(m.bytes, l)?;
        outputs.push((id.clone(), alias(id, &aliases)));
    }
    let report = EffectCompileReport {
        original_ops: program.ops.len(),
        executable_ops: steps.len(),
        alias_reads: aliases,
        versions: evidence,
        proof_entries: budget.proof_entries,
        proof_work: budget.proof_work,
        owned_buffer_bytes: budget.buffers,
        snapshot_bytes: budget.snapshots,
        native_work: budget.native_work,
    };
    Ok(CheckedEffectPlan {
        buffers,
        inputs,
        steps,
        outputs,
        limits: l.clone(),
        report,
    })
}

fn literal_valid(lit: &t::BinaryLiteral, m: &Meta) -> Result<()> {
    if lit.shape != m.shape || lit.dtype != m.dtype || lit.bytes.len() != m.bytes {
        return Err(invalid("effect snapshot payload metadata mismatch"));
    }
    if m.dtype == t::DType::Bool && lit.bytes.iter().any(|&x| x > 1) {
        return Err(invalid("effect snapshot noncanonical BOOL"));
    }
    Ok(())
}
fn byte_span(index: usize, width: usize) -> Result<std::ops::Range<usize>> {
    let start = index
        .checked_mul(width)
        .ok_or_else(|| overflow("effect byte offset"))?;
    let end = start
        .checked_add(width)
        .ok_or_else(|| overflow("effect byte end"))?;
    Ok(start..end)
}
impl CheckedEffectPlan {
    /// Execute against independent owned copies. On any failure, borrowed
    /// caller inputs remain unchanged and no partial new storage/snapshot
    /// escapes. Actual native graph failures are not replayed on CPU from
    /// some other provider: this contract is explicitly CPU-only.
    pub fn execute(
        &self,
        buffers: &BufferSet,
        feeds: &t::BinaryTensorSet,
    ) -> Result<EffectExecution> {
        if buffers.len() != self.buffers.len() || feeds.len() != self.inputs.len() {
            return Err(invalid("effect input count mismatch"));
        }
        for (id, b) in &self.buffers {
            let storage = buffers
                .get(id)
                .ok_or_else(|| invalid("effect owning buffer absent"))?;
            if storage.len() != byte_count(b.storage_elements, b.dtype)? {
                return Err(invalid("effect physical buffer byte length mismatch"));
            }
            if b.dtype == t::DType::Bool && storage.iter().any(|&x| x > 1) {
                return Err(invalid("effect owning BOOL noncanonical"));
            }
        }
        for (id, m) in &self.inputs {
            literal_valid(
                feeds
                    .get(id)
                    .ok_or_else(|| invalid("effect immutable feed absent"))?,
                m,
            )?;
        }
        let mut storage = buffers.clone();
        let mut values = feeds.clone();
        let mut versions: BTreeMap<_, _> =
            self.buffers.keys().map(|id| (id.clone(), 0u64)).collect();
        let mut events = Vec::new();
        events
            .try_reserve_exact(self.steps.len())
            .map_err(|_| invalid("effect event allocation failed"))?;
        for step in &self.steps {
            match step {
                Planned::Read {
                    instruction,
                    id,
                    buffer,
                    addresses,
                    meta,
                    current_version,
                } => {
                    if versions[buffer] != *current_version {
                        return Err(invalid("effect read runtime version differs from plan"));
                    }
                    let backing = &storage[buffer];
                    let width = meta.dtype.bytes();
                    let mut bytes = Vec::new();
                    bytes
                        .try_reserve_exact(meta.bytes)
                        .map_err(|_| invalid("effect read snapshot allocation failed"))?;
                    for &index in addresses {
                        bytes.extend_from_slice(backing.get(byte_span(index, width)?).ok_or_else(
                            || invalid("validated read address no longer in buffer"),
                        )?);
                    }
                    if bytes.len() != meta.bytes {
                        return Err(invalid("read snapshot byte mismatch"));
                    }
                    values.insert(
                        id.clone(),
                        t::BinaryLiteral {
                            shape: meta.shape.clone(),
                            dtype: meta.dtype,
                            bytes,
                        },
                    );
                    events.push(EffectEvent::Read {
                        instruction: *instruction,
                        id: id.clone(),
                        buffer: buffer.clone(),
                        version: *current_version,
                        bytes: meta.bytes,
                    });
                }
                Planned::Write {
                    instruction,
                    buffer,
                    addresses,
                    value,
                    before,
                    after,
                } => {
                    if versions[buffer] != *before {
                        return Err(invalid("effect write runtime version differs from plan"));
                    }
                    let v = &values[value];
                    let width = v.dtype.bytes();
                    let backing = storage
                        .get_mut(buffer)
                        .ok_or_else(|| invalid("validated write buffer missing"))?;
                    for (i, &index) in addresses.iter().enumerate() {
                        let src = v
                            .bytes
                            .get(byte_span(i, width)?)
                            .ok_or_else(|| invalid("write value byte bounds"))?;
                        let dst = backing
                            .get_mut(byte_span(index, width)?)
                            .ok_or_else(|| invalid("write destination byte bounds"))?;
                        dst.copy_from_slice(src);
                    }
                    versions.insert(buffer.clone(), *after);
                    events.push(EffectEvent::Write {
                        instruction: *instruction,
                        buffer: buffer.clone(),
                        before: *before,
                        after: *after,
                        bytes: v.bytes.len(),
                    });
                }
                Planned::Compute {
                    instruction,
                    id,
                    graph,
                    bindings,
                    output,
                    meta,
                } => {
                    let feeds = bindings
                        .iter()
                        .map(|(name, value)| (name.clone(), values[value].clone()))
                        .collect();
                    let mut computed = t::execute_binary_validated(
                        graph,
                        &feeds,
                        &self.limits.native_graph_limits,
                    )
                    .map_err(invalid)?;
                    let value = computed
                        .remove(output)
                        .ok_or_else(|| invalid("native effect subgraph result absent"))?;
                    literal_valid(&value, meta)?;
                    values.insert(id.clone(), value);
                    // Successful binary native execution ran the entire
                    // validated graph; no report is given for a failed call.
                    events.push(EffectEvent::Compute {
                        instruction: *instruction,
                        id: id.clone(),
                        device: "cpu:typed_native",
                        native_nodes: graph.order().len(),
                        bytes: meta.bytes,
                    });
                }
            }
        }
        let outputs = self
            .outputs
            .iter()
            .map(|(id, value)| (id.clone(), values[value].clone()))
            .collect();
        Ok(EffectExecution {
            outputs,
            final_buffers: storage,
            final_versions: versions,
            events,
        })
    }
}
