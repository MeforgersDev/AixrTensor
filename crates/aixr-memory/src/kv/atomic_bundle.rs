//! Multi-store atomic *visibility* with a single durable coordinator CAS.
//! Each participant stages immutable content-addressed objects. Readers
//! observe all participant versions through one manifest snapshot, never
//! separate mutable per-store pointers. Prepared records persist a recovery
//! token. Failed/CAS-conflicted commits may leave immutable garbage; the API
//! does not delete data or claim transactionality for outside raw KV readers.
use super::*;
use sha2::{Digest, Sha256};
const MAGIC: &[u8; 8] = b"AXBUND01";
const PREP: &[u8; 8] = b"AXBPRE01";
const ENTRY: usize = 48;
const HASH: usize = 32;
#[derive(Clone, Debug, PartialEq, Eq)]
struct ObjectRef {
    digest: [u8; 32],
    generation: Generation,
    size: u64,
}
#[derive(Clone, Debug)]
pub struct BundleSnapshot {
    owner: Arc<()>,
    pub generation: Generation,
    publication: [u8; 32],
    refs: Vec<ObjectRef>,
}
impl BundleSnapshot {
    pub fn slots(&self) -> usize {
        self.refs.len()
    }
    pub fn slot_size(&self, slot: usize) -> Option<u64> {
        self.refs.get(slot).map(|r| r.size)
    }
}
#[derive(Clone, Debug)]
pub struct BundleWrite {
    pub slot: usize,
    pub bytes: Vec<u8>,
}
#[derive(Clone, Copy, Debug)]
pub struct BundleLimits {
    pub max_slots: usize,
    pub max_total_bytes: usize,
}
impl Default for BundleLimits {
    fn default() -> Self {
        Self {
            max_slots: 64,
            max_total_bytes: 128 << 20,
        }
    }
}
#[derive(Clone, Debug)]
pub struct PreparedBundle {
    owner: Arc<()>,
    base: Option<Generation>,
    refs: Vec<ObjectRef>,
    token: [u8; 32],
}
impl PreparedBundle {
    pub fn token(&self) -> [u8; 32] {
        self.token
    }
}
#[derive(Clone, Debug)]
pub enum BundleReconciliation {
    Published(BundleSnapshot),
    /// The old manifest is still current. The prepared CAS has not yet
    /// taken effect under this read; use normal conditional publication.
    BaseStillCurrent,
    /// A third manifest is current; the original attempt may have committed
    /// then been replaced. Never infer a definite failure from this state.
    SupersededUnknown,
}
pub struct AtomicBundle {
    coordinator: Arc<dyn KvStore>,
    participants: Vec<Arc<dyn KvStore>>,
    namespace: String,
    owner: Arc<()>,
    limits: BundleLimits,
}
fn hex(d: &[u8; 32]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for b in d {
        write!(&mut s, "{b:02x}").expect("format string");
    }
    s
}
fn digest(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}
fn take_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().expect("validated wire"))
}
impl AtomicBundle {
    pub fn new(
        coordinator: Arc<dyn KvStore>,
        participants: Vec<Arc<dyn KvStore>>,
        namespace: &str,
        limits: BundleLimits,
    ) -> Result<Self> {
        key_valid(namespace, false)?;
        if namespace.len() > 48
            || participants.is_empty()
            || participants.len() > limits.max_slots
            || limits.max_slots > 4096
            || limits.max_total_bytes == 0
        {
            return Err(KvError::Limit("atomic bundle geometry"));
        }
        let metadata = 8 + 8 + participants.len() * ENTRY + HASH + 16 + HASH;
        let cl = coordinator.limits();
        if metadata > cl.max_object_bytes.min(cl.max_read_bytes) {
            return Err(KvError::Limit("atomic bundle metadata cap"));
        }
        Ok(Self {
            coordinator,
            participants,
            namespace: namespace.into(),
            owner: Arc::new(()),
            limits,
        })
    }
    fn manifest_key(&self) -> String {
        format!("{}_bundle", self.namespace)
    }
    fn payload_key(&self, d: &[u8; 32]) -> String {
        format!("{}_blob_{}", self.namespace, hex(d))
    }
    fn prepared_key(&self, d: &[u8; 32]) -> String {
        format!("{}_prep_{}", self.namespace, hex(d))
    }
    fn validate_refs(&self, refs: &[ObjectRef]) -> Result<()> {
        if refs.len() != self.participants.len() {
            return Err(KvError::Corrupt("bundle participant count"));
        }
        let mut total = 0usize;
        for (r, p) in refs.iter().zip(&self.participants) {
            if r.generation.0 == 0 {
                return Err(KvError::Corrupt("bundle reference generation"));
            }
            let n = usize::try_from(r.size).map_err(|_| KvError::Limit("bundle object size"))?;
            if n > p.limits().max_object_bytes.min(p.limits().max_read_bytes) {
                return Err(KvError::Limit("bundle participant size"));
            }
            total = total.checked_add(n).ok_or(KvError::Limit("bundle total"))?;
        }
        if total > self.limits.max_total_bytes {
            return Err(KvError::Limit("bundle total"));
        }
        Ok(())
    }
    fn encode(&self, refs: &[ObjectRef]) -> Result<Vec<u8>> {
        self.validate_refs(refs)?;
        let mut out = Vec::with_capacity(16 + refs.len() * ENTRY + HASH);
        out.extend(MAGIC);
        out.extend((refs.len() as u64).to_le_bytes());
        for r in refs {
            out.extend(r.digest);
            out.extend(r.generation.0.to_le_bytes());
            out.extend(r.size.to_le_bytes());
        }
        let d = digest(&out);
        out.extend(d);
        Ok(out)
    }
    fn decode(&self, bytes: &[u8]) -> Result<Vec<ObjectRef>> {
        let n = self.participants.len();
        if bytes.len() != 16 + n * ENTRY + HASH
            || bytes.get(..8) != Some(MAGIC)
            || take_u64(&bytes[8..16]) != n as u64
        {
            return Err(KvError::Corrupt("bundle metadata layout"));
        }
        let end = bytes.len() - HASH;
        if digest(&bytes[..end]) != bytes[end..] {
            return Err(KvError::Corrupt("bundle metadata digest"));
        }
        let mut refs = Vec::with_capacity(n);
        for b in bytes[16..end].as_chunks::<ENTRY>().0 {
            refs.push(ObjectRef {
                digest: b[..32].try_into().unwrap(),
                generation: Generation(take_u64(&b[32..40])),
                size: take_u64(&b[40..48]),
            });
        }
        self.validate_refs(&refs)?;
        Ok(refs)
    }
    fn encode_record(&self, base: Option<Generation>, refs: &[ObjectRef]) -> Result<Vec<u8>> {
        let mut record = Vec::new();
        record.extend(PREP);
        record.extend(base.map_or(0, |g| g.0).to_le_bytes());
        record.extend(self.encode(refs)?);
        Ok(record)
    }
    fn decode_record(&self, bytes: &[u8]) -> Result<(Option<Generation>, Vec<ObjectRef>)> {
        if bytes.len() < 16 || bytes.get(..8) != Some(PREP) {
            return Err(KvError::Corrupt("bundle publication record"));
        }
        let base = take_u64(&bytes[8..16]);
        Ok((
            (base != 0).then_some(Generation(base)),
            self.decode(&bytes[16..])?,
        ))
    }
    fn owner(&self, owner: &Arc<()>) -> Result<()> {
        if Arc::ptr_eq(&self.owner, owner) {
            Ok(())
        } else {
            Err(KvError::Invalid("foreign atomic bundle snapshot"))
        }
    }
    pub fn snapshot(&self, ctx: &RequestContext) -> Result<BundleSnapshot> {
        let read =
            self.coordinator
                .read(&self.manifest_key(), ByteRange::All, Condition::Any, ctx)?;
        Ok(BundleSnapshot {
            owner: self.owner.clone(),
            generation: read.meta.generation,
            publication: digest(&read.bytes),
            refs: self.decode_record(&read.bytes)?.1,
        })
    }
    pub fn read_slot(
        &self,
        snapshot: &BundleSnapshot,
        slot: usize,
        ctx: &RequestContext,
    ) -> Result<Vec<u8>> {
        self.owner(&snapshot.owner)?;
        let r = snapshot.refs.get(slot).ok_or(KvError::Range)?;
        let object = self.participants[slot].read(
            &self.payload_key(&r.digest),
            ByteRange::All,
            Condition::Match(r.generation),
            ctx,
        )?;
        if object.meta.generation != r.generation
            || object.meta.size != r.size
            || object.bytes.len() as u64 != r.size
            || digest(&object.bytes) != r.digest
        {
            return Err(KvError::Corrupt("bundle payload identity"));
        }
        Ok(object.bytes)
    }
    fn stage_object(
        &self,
        store: &dyn KvStore,
        key: &str,
        bytes: &[u8],
        ctx: &RequestContext,
    ) -> Result<ObjectMeta> {
        match store.put(key, bytes, Condition::Missing, ctx) {
            Ok(m) if m.size == bytes.len() as u64 => Ok(m),
            Ok(_) => Err(KvError::Corrupt("bundle stage size")),
            Err(KvError::Conflict { actual: Some(g) }) => {
                let got = store.read(key, ByteRange::All, Condition::Match(g), ctx)?;
                if got.bytes != bytes || got.meta.size != bytes.len() as u64 {
                    return Err(KvError::Corrupt("immutable bundle collision"));
                }
                Ok(got.meta)
            }
            Err(e) => Err(e),
        }
    }
    /// Stage every changed object before constructing/persisting the prepared
    /// record. Nothing updates the public manifest in this method.
    pub fn prepare(
        &self,
        base: Option<&BundleSnapshot>,
        writes: &[BundleWrite],
        ctx: &RequestContext,
    ) -> Result<PreparedBundle> {
        ctx.check()?;
        if let Some(b) = base {
            self.owner(&b.owner)?;
        }
        if writes.is_empty()
            || writes.len() > self.participants.len()
            || base.is_none() && writes.len() != self.participants.len()
        {
            return Err(KvError::Invalid("atomic bundle incomplete/empty write set"));
        }
        // Complete preflight before performing any participant mutation.
        let mut sizes: Vec<_> = base.map_or_else(
            || vec![0; self.participants.len()],
            |b| b.refs.iter().map(|r| r.size as usize).collect(),
        );
        let mut seen = vec![false; sizes.len()];
        for w in writes {
            let p = self.participants.get(w.slot).ok_or(KvError::Range)?;
            if seen[w.slot] {
                return Err(KvError::Invalid("duplicate bundle slot"));
            }
            seen[w.slot] = true;
            if w.bytes.len() > p.limits().max_object_bytes.min(p.limits().max_read_bytes) {
                return Err(KvError::Limit("bundle slot payload"));
            }
            sizes[w.slot] = w.bytes.len();
        }
        let total = sizes.iter().try_fold(0usize, |a, &b| {
            a.checked_add(b).ok_or(KvError::Limit("bundle total"))
        })?;
        if total > self.limits.max_total_bytes {
            return Err(KvError::Limit("bundle total"));
        }
        let mut refs: Vec<Option<ObjectRef>> = base.map_or_else(
            || vec![None; self.participants.len()],
            |b| b.refs.iter().cloned().map(Some).collect(),
        );
        for w in writes {
            ctx.check()?;
            let d = digest(&w.bytes);
            let m = self.stage_object(
                self.participants[w.slot].as_ref(),
                &self.payload_key(&d),
                &w.bytes,
                ctx,
            )?;
            refs[w.slot] = Some(ObjectRef {
                digest: d,
                generation: m.generation,
                size: m.size,
            });
        }
        let refs = refs
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(KvError::Invalid("missing bundle slots"))?;
        let generation = base.map(|b| b.generation);
        let record = self.encode_record(generation, &refs)?;
        let token = digest(&record);
        self.stage_object(
            self.coordinator.as_ref(),
            &self.prepared_key(&token),
            &record,
            ctx,
        )?;
        Ok(PreparedBundle {
            owner: self.owner.clone(),
            base: generation,
            refs,
            token,
        })
    }
    /// Recover a durable prepared record after process restart using its
    /// content token and the same trusted participant mapping.
    pub fn recover_prepared(
        &self,
        token: [u8; 32],
        ctx: &RequestContext,
    ) -> Result<PreparedBundle> {
        let r = self.coordinator.read(
            &self.prepared_key(&token),
            ByteRange::All,
            Condition::Any,
            ctx,
        )?;
        if r.bytes.len() < 16 || r.bytes.get(..8) != Some(PREP) || digest(&r.bytes) != token {
            return Err(KvError::Corrupt("prepared bundle record"));
        }
        let (base, refs) = self.decode_record(&r.bytes)?;
        Ok(PreparedBundle {
            owner: self.owner.clone(),
            base,
            refs,
            token,
        })
    }
    /// Linearization point: a single conditional write on the coordinator.
    /// A transport OutcomeUnknown is surfaced; call reconcile before
    /// considering retry. No participant mutable manifest is published.
    pub fn publish(
        &self,
        prepared: &PreparedBundle,
        ctx: &RequestContext,
    ) -> Result<BundleSnapshot> {
        self.owner(&prepared.owner)?;
        let data = self.encode_record(prepared.base, &prepared.refs)?;
        if digest(&data) != prepared.token {
            return Err(KvError::Corrupt("prepared publication token"));
        }
        let condition = prepared.base.map_or(Condition::Missing, Condition::Match);
        let m = self
            .coordinator
            .put(&self.manifest_key(), &data, condition, ctx)?;
        Ok(BundleSnapshot {
            owner: self.owner.clone(),
            generation: m.generation,
            publication: prepared.token,
            refs: prepared.refs.clone(),
        })
    }
    pub fn reconcile(
        &self,
        prepared: &PreparedBundle,
        ctx: &RequestContext,
    ) -> Result<BundleReconciliation> {
        self.owner(&prepared.owner)?;
        match self.snapshot(ctx) {
            Ok(s) if Some(s.generation) == prepared.base => {
                Ok(BundleReconciliation::BaseStillCurrent)
            }
            Ok(s) if s.publication == prepared.token => Ok(BundleReconciliation::Published(s)),
            Ok(_) => Ok(BundleReconciliation::SupersededUnknown),
            Err(KvError::Missing) if prepared.base.is_none() => {
                Ok(BundleReconciliation::BaseStillCurrent)
            }
            Err(KvError::Missing) => Ok(BundleReconciliation::SupersededUnknown),
            Err(e) => Err(e),
        }
    }
}
