//! Backend-independent fixed-size byte array. A manifest generation is the
//! atomic publication unit; immutable content-addressed chunks preserve
//! snapshots. Failed CAS can leave orphan chunks; there is no implicit GC.
use super::*;
use sha2::{Digest, Sha256};
const MAGIC: &[u8; 8] = b"AXKVARR1";
const HEADER: usize = 24;
const ENTRY: usize = 40;
#[derive(Clone, Debug)]
struct Ref {
    digest: [u8; 32],
    generation: Generation,
}
#[derive(Clone, Debug)]
pub struct ArraySnapshot {
    pub manifest_generation: Generation,
    identity: Arc<()>,
    size: usize,
    chunk_size: usize,
    refs: Vec<Ref>,
}
impl ArraySnapshot {
    pub fn len(&self) -> usize {
        self.size
    }
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }
}
/// Array namespace is a single safe key <= 48 bytes. Content-addressed keys
/// are scoped by namespace. Reads validate every accessed chunk against SHA256;
/// partial array reads fetch only intersecting chunks, not the entire array.
pub struct KvArray {
    store: Arc<dyn KvStore>,
    name: String,
    identity: Arc<()>,
    max_chunks: usize,
}
impl KvArray {
    pub fn new(store: Arc<dyn KvStore>, name: &str, max_chunks: usize) -> Result<Self> {
        key_valid(name, false)?;
        if name.len() > 48
            || max_chunks == 0
            || max_chunks > store.limits().max_keys
            || max_chunks
                .checked_mul(ENTRY)
                .and_then(|n| n.checked_add(HEADER))
                .is_none_or(|n| {
                    n > store
                        .limits()
                        .max_object_bytes
                        .min(store.limits().max_read_bytes)
                })
        {
            return Err(KvError::Limit("array bounds"));
        }
        Ok(Self {
            store,
            name: name.to_owned(),
            identity: Arc::new(()),
            max_chunks,
        })
    }
    fn manifest_key(&self) -> String {
        format!("{}_manifest", self.name)
    }
    fn chunk_key(&self, digest: &[u8; 32]) -> String {
        let mut key = format!("{}_chunk_", self.name);
        use std::fmt::Write;
        for b in digest {
            write!(&mut key, "{b:02x}").expect("String formatting");
        }
        key
    }
    fn validate_shape(&self, size: usize, chunk_size: usize) -> Result<usize> {
        if chunk_size == 0
            || chunk_size
                > self
                    .store
                    .limits()
                    .max_object_bytes
                    .min(self.store.limits().max_read_bytes)
        {
            return Err(KvError::Limit("chunk size"));
        }
        let chunks = size.div_ceil(chunk_size);
        if chunks > self.max_chunks {
            return Err(KvError::Limit("chunk count"));
        }
        Ok(chunks)
    }
    fn store_chunk(&self, bytes: &[u8], ctx: &RequestContext) -> Result<Ref> {
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        let key = self.chunk_key(&digest);
        let generation = match self.store.put(&key, bytes, Condition::Missing, ctx) {
            Ok(m) => m.generation,
            Err(KvError::Conflict { actual: Some(g) }) => {
                let got = self
                    .store
                    .read(&key, ByteRange::All, Condition::Match(g), ctx)?;
                if got.bytes != bytes {
                    return Err(KvError::Corrupt("immutable chunk content"));
                }
                g
            }
            Err(e) => return Err(e),
        };
        Ok(Ref { digest, generation })
    }
    fn load_chunk(
        &self,
        snapshot: &ArraySnapshot,
        index: usize,
        ctx: &RequestContext,
    ) -> Result<Vec<u8>> {
        let reference = snapshot.refs.get(index).ok_or(KvError::Range)?;
        let expected = snapshot
            .chunk_size
            .min(snapshot.size - index * snapshot.chunk_size);
        let r = self.store.read(
            &self.chunk_key(&reference.digest),
            ByteRange::All,
            Condition::Match(reference.generation),
            ctx,
        )?;
        if r.bytes.len() != expected
            || <[u8; 32]>::from(Sha256::digest(&r.bytes)) != reference.digest
        {
            return Err(KvError::Corrupt("chunk content"));
        }
        Ok(r.bytes)
    }
    fn publish(
        &self,
        size: usize,
        chunk_size: usize,
        refs: Vec<Ref>,
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ArraySnapshot> {
        if refs.len() != self.validate_shape(size, chunk_size)? {
            return Err(KvError::Corrupt("manifest references"));
        }
        let mut data = Vec::with_capacity(HEADER + refs.len() * ENTRY);
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&(size as u64).to_le_bytes());
        data.extend_from_slice(&(chunk_size as u64).to_le_bytes());
        for r in &refs {
            data.extend_from_slice(&r.digest);
            data.extend_from_slice(&r.generation.0.to_le_bytes());
        }
        let m = self
            .store
            .put(&self.manifest_key(), &data, condition, ctx)?;
        Ok(ArraySnapshot {
            manifest_generation: m.generation,
            identity: self.identity.clone(),
            size,
            chunk_size,
            refs,
        })
    }
    pub fn create(
        &self,
        data: &[u8],
        chunk_size: usize,
        ctx: &RequestContext,
    ) -> Result<ArraySnapshot> {
        self.validate_shape(data.len(), chunk_size)?;
        let mut refs = Vec::new();
        for chunk in data.chunks(chunk_size) {
            ctx.check()?;
            refs.push(self.store_chunk(chunk, ctx)?);
        }
        self.publish(data.len(), chunk_size, refs, Condition::Missing, ctx)
    }
    pub fn open(&self, ctx: &RequestContext) -> Result<ArraySnapshot> {
        let r = self
            .store
            .read(&self.manifest_key(), ByteRange::All, Condition::Any, ctx)?;
        let data = r.bytes;
        if data.len() < HEADER || &data[..8] != MAGIC {
            return Err(KvError::Corrupt("array magic"));
        }
        let size = usize::try_from(u64::from_le_bytes(data[8..16].try_into().unwrap()))
            .map_err(|_| KvError::Limit("array size"))?;
        let chunk_size = usize::try_from(u64::from_le_bytes(data[16..24].try_into().unwrap()))
            .map_err(|_| KvError::Limit("chunk size"))?;
        let chunks = self.validate_shape(size, chunk_size)?;
        if data.len() != HEADER + chunks * ENTRY {
            return Err(KvError::Corrupt("manifest size"));
        }
        let mut refs = Vec::with_capacity(chunks);
        for entry in data[HEADER..].as_chunks::<ENTRY>().0 {
            let g = Generation(u64::from_le_bytes(entry[32..].try_into().unwrap()));
            if g.0 == 0 {
                return Err(KvError::Corrupt("chunk generation"));
            }
            refs.push(Ref {
                digest: entry[..32].try_into().unwrap(),
                generation: g,
            });
        }
        Ok(ArraySnapshot {
            manifest_generation: r.meta.generation,
            identity: self.identity.clone(),
            size,
            chunk_size,
            refs,
        })
    }
    pub fn read(
        &self,
        snapshot: &ArraySnapshot,
        range: ByteRange,
        ctx: &RequestContext,
    ) -> Result<Vec<u8>> {
        if !Arc::ptr_eq(&snapshot.identity, &self.identity) {
            return Err(KvError::Invalid("foreign snapshot"));
        }
        let (offset, len) = range_checked(
            range,
            snapshot.size as u64,
            self.store.limits().max_read_bytes,
        )?;
        self.validate_shape(snapshot.size, snapshot.chunk_size)?;
        let offset = offset as usize;
        let end = offset + len;
        let mut out = Vec::with_capacity(len);
        let mut pos = offset;
        while pos < end {
            ctx.check()?;
            let index = pos / snapshot.chunk_size;
            let within = pos % snapshot.chunk_size;
            let bytes = self.load_chunk(snapshot, index, ctx)?;
            let n = (end - pos).min(bytes.len() - within);
            out.extend_from_slice(&bytes[within..within + n]);
            pos += n;
        }
        Ok(out)
    }
    /// Gather arbitrary byte indices from a single snapshot. Each touched
    /// immutable chunk is fetched and checked once, no dense materialization.
    pub fn gather(
        &self,
        snapshot: &ArraySnapshot,
        indices: &[usize],
        ctx: &RequestContext,
    ) -> Result<Vec<u8>> {
        if !Arc::ptr_eq(&snapshot.identity, &self.identity) {
            return Err(KvError::Invalid("foreign snapshot"));
        }
        self.validate_shape(snapshot.size, snapshot.chunk_size)?;
        if indices.len() > self.store.limits().max_read_bytes {
            return Err(KvError::Limit("gather length"));
        }
        let mut groups: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();
        for (out, &index) in indices.iter().enumerate() {
            ctx.check()?;
            if index >= snapshot.size {
                return Err(KvError::Range);
            }
            groups
                .entry(index / snapshot.chunk_size)
                .or_default()
                .push((out, index % snapshot.chunk_size));
        }
        let mut bytes = vec![0; indices.len()];
        for (index, items) in groups {
            let chunk = self.load_chunk(snapshot, index, ctx)?;
            for (output, within) in items {
                bytes[output] = chunk[within];
            }
        }
        Ok(bytes)
    }
    pub fn write(
        &self,
        snapshot: &ArraySnapshot,
        offset: usize,
        data: &[u8],
        ctx: &RequestContext,
    ) -> Result<ArraySnapshot> {
        if !Arc::ptr_eq(&snapshot.identity, &self.identity) {
            return Err(KvError::Invalid("foreign snapshot"));
        }
        let (_, len) = range_checked(
            ByteRange::Exact {
                offset: offset as u64,
                len: data.len(),
            },
            snapshot.size as u64,
            self.store.limits().max_object_bytes,
        )?;
        self.validate_shape(snapshot.size, snapshot.chunk_size)?;
        let mut refs = snapshot.refs.clone();
        let end = offset + len;
        let mut pos = offset;
        while pos < end {
            ctx.check()?;
            let index = pos / snapshot.chunk_size;
            let within = pos % snapshot.chunk_size;
            let mut bytes = self.load_chunk(snapshot, index, ctx)?;
            let n = (end - pos).min(bytes.len() - within);
            bytes[within..within + n].copy_from_slice(&data[pos - offset..pos - offset + n]);
            refs[index] = self.store_chunk(&bytes, ctx)?;
            pos += n;
        }
        self.publish(
            snapshot.size,
            snapshot.chunk_size,
            refs,
            Condition::Match(snapshot.manifest_generation),
            ctx,
        )
    }
}

/// A staged immutable chunk set with exactly one future manifest CAS. Dropped
/// preparations can leave content-addressed orphan chunks, but never publish
/// array state. The original snapshot remains immutable.
pub(super) struct PreparedArrayWrite {
    snapshot: ArraySnapshot,
    refs: Vec<Ref>,
}
impl KvArray {
    pub(super) fn manifest_copy_bytes(snapshot: &ArraySnapshot) -> Result<usize> {
        snapshot
            .refs
            .len()
            .checked_mul(std::mem::size_of::<Ref>())
            .and_then(|n| n.checked_add(HEADER))
            .ok_or(KvError::Limit("manifest copy bytes"))
    }
    pub(super) fn namespace(&self) -> &str {
        &self.name
    }

    /// Preflight verifies ownership, range, and exact current manifest
    /// generation without publishing data. The subsequent CAS is still
    /// required: another process can write between preflight and commit.
    pub(super) fn validate_current(
        &self,
        snapshot: &ArraySnapshot,
        ctx: &RequestContext,
    ) -> Result<()> {
        if !Arc::ptr_eq(&snapshot.identity, &self.identity) {
            return Err(KvError::Invalid("foreign snapshot"));
        }
        self.validate_shape(snapshot.size, snapshot.chunk_size)?;
        let current = self.store.stat(&self.manifest_key(), ctx)?;
        condition_check(
            Condition::Match(snapshot.manifest_generation),
            Some(current.generation),
        )
    }

    /// Return planned touched chunk lengths before any payload I/O.
    /// Patches must be sorted, non-overlapping and in range.
    pub(super) fn stage_cost(
        &self,
        snapshot: &ArraySnapshot,
        patches: &[(usize, &[u8])],
    ) -> Result<(usize, usize)> {
        if !Arc::ptr_eq(&snapshot.identity, &self.identity) {
            return Err(KvError::Invalid("foreign snapshot"));
        }
        self.validate_shape(snapshot.size, snapshot.chunk_size)?;
        let mut last = 0usize;
        let mut last_chunk = None;
        let mut count = 0usize;
        let mut bytes = 0usize;
        for &(offset, data) in patches {
            let (_, len) = range_checked(
                ByteRange::Exact {
                    offset: offset as u64,
                    len: data.len(),
                },
                snapshot.size as u64,
                self.store.limits().max_object_bytes,
            )?;
            if offset < last {
                return Err(KvError::Invalid("overlapping array patches"));
            }
            last = offset.checked_add(len).ok_or(KvError::Range)?;
            if len == 0 {
                continue;
            }
            for chunk in offset / snapshot.chunk_size..=(last - 1) / snapshot.chunk_size {
                if last_chunk == Some(chunk) {
                    continue;
                }
                last_chunk = Some(chunk);
                count = count
                    .checked_add(1)
                    .ok_or(KvError::Limit("staged chunk count"))?;
                bytes = bytes
                    .checked_add(
                        snapshot
                            .chunk_size
                            .min(snapshot.size - chunk * snapshot.chunk_size),
                    )
                    .ok_or(KvError::Limit("staged chunk bytes"))?;
            }
        }
        Ok((count, bytes))
    }

    pub(super) fn prepare_patches(
        &self,
        snapshot: &ArraySnapshot,
        patches: &[(usize, &[u8])],
        ctx: &RequestContext,
    ) -> Result<PreparedArrayWrite> {
        self.stage_cost(snapshot, patches)?;
        let mut refs = snapshot.refs.clone();
        // Sorted patch intervals can share one chunk without overlap;
        // accumulate all such fragments and store this chunk exactly once.
        let mut active: Option<(usize, Vec<u8>)> = None;
        for &(offset, data) in patches {
            let end = offset + data.len();
            let mut pos = offset;
            while pos < end {
                ctx.check()?;
                let index = pos / snapshot.chunk_size;
                if active.as_ref().is_none_or(|(i, _)| *i != index) {
                    if let Some((old, bytes)) = active.take() {
                        refs[old] = self.store_chunk(&bytes, ctx)?;
                    }
                    active = Some((index, self.load_chunk(snapshot, index, ctx)?));
                }
                let (_, bytes) = active.as_mut().expect("active chunk");
                let within = pos % snapshot.chunk_size;
                let n = (end - pos).min(bytes.len() - within);
                bytes[within..within + n].copy_from_slice(&data[pos - offset..pos - offset + n]);
                pos += n;
            }
        }
        if let Some((index, bytes)) = active.take() {
            refs[index] = self.store_chunk(&bytes, ctx)?;
        }
        Ok(PreparedArrayWrite {
            snapshot: snapshot.clone(),
            refs,
        })
    }

    pub(super) fn commit_prepared(
        &self,
        prepared: PreparedArrayWrite,
        ctx: &RequestContext,
    ) -> Result<ArraySnapshot> {
        if !Arc::ptr_eq(&prepared.snapshot.identity, &self.identity) {
            return Err(KvError::Invalid("foreign prepared snapshot"));
        }
        self.publish(
            prepared.snapshot.size,
            prepared.snapshot.chunk_size,
            prepared.refs,
            Condition::Match(prepared.snapshot.manifest_generation),
            ctx,
        )
    }
}
