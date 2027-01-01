//! Explicit staged region writes across disjoint virtual array layers.
//! Each independent source has its own manifest CAS, so cross-source
//! publication is NOT atomic. Failure after the first commit is reported
//! as partial progress, not rolled back or disguised as total failure.
use super::array::PreparedArrayWrite;
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub struct VirtualWriteLimits {
    pub virtual_limits: VirtualLimits,
    /// Upper bound on unique touched source chunks across all manifests.
    pub max_staged_chunks: usize,
    /// Sum of sizes of touched immutable chunks, not just user bytes.
    pub max_staged_bytes: usize,
    /// Aggregate snapshot manifest copies, including transient staging metadata.
    pub max_manifest_bytes: usize,
}
#[derive(Debug)]
pub enum SourceOutcome {
    Committed { generation: Generation },
    Failed { error: KvError },
    OutcomeUnknown,
    NotAttempted,
}
#[derive(Debug)]
pub struct SourceWriteReport {
    /// Index of the first layer referring to this source.
    pub first_layer: usize,
    pub namespace: String,
    pub old_generation: Generation,
    pub outcome: SourceOutcome,
}
#[derive(Debug)]
pub struct VirtualWriteReport {
    pub requested_bytes: usize,
    pub staged_chunks: usize,
    pub staged_bytes: usize,
    pub sources: Vec<SourceWriteReport>,
}
impl VirtualWriteReport {
    pub fn all_committed(&self) -> bool {
        self.sources
            .iter()
            .all(|x| matches!(x.outcome, SourceOutcome::Committed { .. }))
    }
    pub fn reconciliation_required(&self) -> bool {
        self.sources
            .iter()
            .any(|x| matches!(x.outcome, SourceOutcome::OutcomeUnknown))
    }
}

struct Group {
    source: Arc<KvArray>,
    snapshot: ArraySnapshot,
    first_layer: usize,
    layers: Vec<usize>,
}
pub struct WritableVirtualArray {
    len: usize,
    fill: u8,
    layers: Vec<Layer>,
    groups: Vec<Group>,
    /// Destination ordering is independent of user-given layer sequence.
    sorted: Vec<usize>,
    group_by_layer: Vec<usize>,
    limits: VirtualWriteLimits,
    uncertain: bool,
}

impl WritableVirtualArray {
    /// Writable construction rejects overlapping destinations and aliases of
    /// source ranges, even if those aliases would have had a precedence rule
    /// in the read-only API. Multiple disjoint layers sharing the *same*
    /// source handle are grouped and committed with one manifest CAS.
    /// Distinct handles using the same namespace are conservatively rejected
    /// because this backend interface does not expose global storage identity.
    pub fn new(
        len: usize,
        fill: u8,
        layers: Vec<Layer>,
        limits: VirtualWriteLimits,
    ) -> Result<Self> {
        if limits.max_staged_chunks == 0
            || limits.max_staged_chunks > 1_000_000
            || limits.max_staged_bytes == 0
            || limits.max_staged_bytes > 64 << 20
            || limits.max_manifest_bytes == 0
            || limits.max_manifest_bytes > 64 << 20
        {
            return Err(KvError::Limit("virtual write staging limits"));
        }
        if layers.len() > limits.virtual_limits.max_layers {
            return Err(KvError::Limit("virtual layer cap"));
        }
        // Conservative upper bound: retained layer snapshots, group snapshots,
        // preflight/read clones and staged manifest references plus updates.
        let metadata = layers.iter().try_fold(0usize, |n, l| {
            KvArray::manifest_copy_bytes(&l.snapshot).and_then(|v| {
                v.checked_mul(5)
                    .and_then(|x| n.checked_add(x))
                    .ok_or(KvError::Limit("virtual manifest bytes"))
            })
        })?;
        if metadata > limits.max_manifest_bytes {
            return Err(KvError::Limit("virtual manifest metadata cap"));
        }
        VirtualArray::new(len, fill, layers.clone(), limits.virtual_limits)?;
        let mut sorted: Vec<_> = (0..layers.len()).collect();
        sorted.sort_unstable_by_key(|&i| layers[i].destination_start);
        let mut end = 0;
        for &i in &sorted {
            let l = &layers[i];
            if l.len == 0 {
                continue;
            }
            if l.destination_start < end {
                return Err(KvError::Invalid(
                    "overlapping writable virtual destinations",
                ));
            }
            end = l.destination_start + l.len;
        }
        let mut names = BTreeMap::<String, usize>::new();
        let mut groups: Vec<Group> = Vec::new();
        let mut group_by_layer = Vec::with_capacity(layers.len());
        for (i, l) in layers.iter().enumerate() {
            let namespace = l.source.namespace().to_owned();
            let group = if let Some(&g) = names.get(&namespace) {
                let group = &mut groups[g];
                if !Arc::ptr_eq(&group.source, &l.source) {
                    return Err(KvError::Invalid("ambiguous source namespace identity"));
                }
                if group.snapshot.manifest_generation != l.snapshot.manifest_generation {
                    return Err(KvError::Invalid("mixed generations for writable source"));
                }
                group.layers.push(i);
                g
            } else {
                let g = groups.len();
                names.insert(namespace, g);
                groups.push(Group {
                    source: l.source.clone(),
                    snapshot: l.snapshot.clone(),
                    first_layer: i,
                    layers: vec![i],
                });
                g
            };
            group_by_layer.push(group);
        }
        for group in &groups {
            let mut ranges: Vec<_> = group
                .layers
                .iter()
                .map(|&i| &layers[i])
                .filter(|l| l.len > 0)
                .collect();
            ranges.sort_unstable_by_key(|x| x.source_start);
            let mut end = 0;
            for r in ranges {
                if r.source_start < end {
                    return Err(KvError::Invalid(
                        "overlapping writable virtual source ranges",
                    ));
                }
                end = r.source_start + r.len;
            }
        }
        Ok(Self {
            len,
            fill,
            layers,
            groups,
            sorted,
            group_by_layer,
            limits,
            uncertain: false,
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn reconciliation_required(&self) -> bool {
        self.uncertain
    }
    pub fn read_strided(
        &self,
        start: usize,
        count: usize,
        step: i64,
        ctx: &RequestContext,
    ) -> Result<Vec<u8>> {
        if self.uncertain {
            return Err(KvError::Invalid("virtual write outcome unknown; reconstruct from individually reconciled source snapshots"));
        }
        VirtualArray::new(
            self.len,
            self.fill,
            self.layers.clone(),
            self.limits.virtual_limits,
        )?
        .read_strided(start, count, step, ctx)
    }
    /// A contiguous bounded write, with explicit all-source preflight,
    /// immutable staging, then ordered independent CAS publications.
    ///
    /// An error return guarantees *no manifest publication by this operation*
    /// (staging may leave orphan content-addressed chunks). Once commit phase
    /// begins every touched source has an explicit outcome. We stop at first
    /// failure; already published sources remain published. A response with
    /// unknown outcome poisons the view until it is reconstructed from
    /// individually reconciled manifests, rather than guessing/retrying.
    pub fn write_region(
        &mut self,
        offset: usize,
        data: &[u8],
        ctx: &RequestContext,
    ) -> Result<VirtualWriteReport> {
        if self.uncertain {
            return Err(KvError::Invalid("virtual view requires reconciliation"));
        }
        ctx.check()?;
        let end = offset.checked_add(data.len()).ok_or(KvError::Range)?;
        if end > self.len {
            return Err(KvError::Range);
        }
        if data.len() > self.limits.virtual_limits.max_read_bytes {
            return Err(KvError::Limit("virtual write bytes"));
        }
        let mut patches: Vec<Vec<(usize, &[u8])>> = vec![vec![]; self.groups.len()];
        let mut pos = offset;
        if !data.is_empty() {
            for &i in &self.sorted {
                ctx.check()?;
                let l = &self.layers[i];
                let layer_end = l.destination_start + l.len;
                if layer_end <= pos {
                    continue;
                }
                if l.destination_start > pos {
                    break;
                }
                let next = end.min(layer_end);
                if next > pos {
                    patches[self.group_by_layer[i]].push((
                        l.source_start + pos - l.destination_start,
                        &data[pos - offset..next - offset],
                    ));
                    pos = next;
                }
                if pos == end {
                    break;
                }
            }
            // No fill gaps may silently eat writable bytes.
            if pos != end {
                return Err(KvError::Invalid(
                    "virtual write crosses unmapped destination",
                ));
            }
        }
        let mut counters = (0usize, 0usize);
        for (g, p) in self.groups.iter().zip(&mut patches) {
            if p.is_empty() {
                continue;
            }
            p.sort_unstable_by_key(|x| x.0);
            let (count, bytes) = g.source.stage_cost(&g.snapshot, p)?;
            counters.0 = counters
                .0
                .checked_add(count)
                .ok_or(KvError::Limit("virtual staged chunks"))?;
            counters.1 = counters
                .1
                .checked_add(bytes)
                .ok_or(KvError::Limit("virtual staged bytes"))?;
        }
        if counters.0 > self.limits.max_staged_chunks || counters.1 > self.limits.max_staged_bytes {
            return Err(KvError::Limit("virtual staging admission"));
        }
        for (g, p) in self.groups.iter().zip(&patches) {
            if !p.is_empty() {
                g.source.validate_current(&g.snapshot, ctx)?;
            }
        }
        let mut staged: Vec<(usize, PreparedArrayWrite)> = vec![];
        for (i, p) in patches.iter().enumerate() {
            if p.is_empty() {
                continue;
            }
            ctx.check()?;
            let g = &self.groups[i];
            staged.push((i, g.source.prepare_patches(&g.snapshot, p, ctx)?));
        }
        // Cancellation before publication is a clean failure.
        ctx.check()?;
        let mut reports = Vec::with_capacity(staged.len());
        let mut halted = false;
        for (i, prepared) in staged {
            let g = &mut self.groups[i];
            let mut report = SourceWriteReport {
                first_layer: g.first_layer,
                namespace: g.source.namespace().to_owned(),
                old_generation: g.snapshot.manifest_generation,
                outcome: SourceOutcome::NotAttempted,
            };
            if !halted {
                match g.source.commit_prepared(prepared, ctx) {
                    Ok(snapshot) => {
                        report.outcome = SourceOutcome::Committed {
                            generation: snapshot.manifest_generation,
                        };
                        for &l in &g.layers {
                            self.layers[l].snapshot = snapshot.clone();
                        }
                        g.snapshot = snapshot;
                    }
                    Err(KvError::OutcomeUnknown) => {
                        self.uncertain = true;
                        report.outcome = SourceOutcome::OutcomeUnknown;
                        halted = true;
                    }
                    Err(error) => {
                        report.outcome = SourceOutcome::Failed { error };
                        halted = true;
                    }
                }
            }
            reports.push(report);
        }
        Ok(VirtualWriteReport {
            requested_bytes: data.len(),
            staged_chunks: counters.0,
            staged_bytes: counters.1,
            sources: reports,
        })
    }
}
