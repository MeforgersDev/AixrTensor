//! Durable immutable rank checkpoint attempts. The only commit point is an
//! atomic no-replace hard link into the checkpoint root. A rank failure after
//! that point may leave acknowledgement ambiguous; recovery reads the marker,
//! never guesses from rank files or a caller's in-memory optimizer state.
use crate::{
    load_fsdp_checkpoint, Error, FsdpLayer, FsdpLimits, FsdpShard, GlobalSampler, LoopbackRank,
    Result, SamplerCheckpoint, SamplerConfig, SamplerLimits,
};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

const HASH: u64 = 0xcbf29ce484222325;
fn checksum(mut h: u64, b: &[u8]) -> u64 {
    for x in b {
        h = (h ^ u64::from(*x)).wrapping_mul(0x100000001b3);
    }
    h
}
fn err(e: std::io::Error) -> Error {
    Error::Transport(format!("elastic checkpoint: {e}"))
}
fn usize64(v: u64) -> Result<usize> {
    usize::try_from(v).map_err(|_| Error::Overflow)
}
fn words(v: &[u64]) -> Vec<f64> {
    v.iter()
        .flat_map(|&x| [f64::from(x as u32), f64::from((x >> 32) as u32)])
        .collect()
}
fn decode_words(v: &[f64]) -> Result<Vec<u64>> {
    if !v.len().is_multiple_of(2)
        || v.iter()
            .any(|x| !x.is_finite() || *x < 0. || *x > u32::MAX as f64 || x.fract() != 0.)
    {
        return Err(Error::Mismatch);
    }
    Ok(v.as_chunks::<2>()
        .0
        .iter()
        .map(|a| a[0] as u64 | ((a[1] as u64) << 32))
        .collect())
}
fn encode(magic: &[u8; 8], values: &[u64]) -> Vec<u8> {
    let mut out = magic.to_vec();
    for x in values {
        out.extend(x.to_le_bytes());
    }
    out.extend(checksum(HASH, &out).to_le_bytes());
    out
}
fn decode(path: &Path, magic: &[u8; 8], count: usize) -> Result<Vec<u64>> {
    let size = count
        .checked_mul(8)
        .and_then(|n| n.checked_add(16))
        .ok_or(Error::Overflow)?;
    let mut f = File::open(path).map_err(err)?;
    if f.metadata().map_err(err)?.len() != size as u64 {
        return Err(Error::Mismatch);
    }
    let mut b = vec![0; size];
    f.read_exact(&mut b).map_err(err)?;
    if &b[..8] != magic
        || checksum(HASH, &b[..size - 8]) != u64::from_le_bytes(b[size - 8..].try_into().unwrap())
    {
        return Err(Error::Mismatch);
    }
    Ok(b[8..size - 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| u64::from_le_bytes(*x))
        .collect())
}
fn sync_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        File::open(path).and_then(|f| f.sync_all()).map_err(err)?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        return Err(Error::Invalid(
            "durable directory sync not qualified on this platform",
        ));
    }
    Ok(())
}
fn write_new(path: &Path, b: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(err)?;
    f.write_all(b).and_then(|()| f.sync_all()).map_err(err)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElasticCursor {
    pub sampler: SamplerCheckpoint,
    /// Application-defined stable dataset/content identity.
    pub dataset_id: u64,
    /// Counter-based RNG key and next counter. Only advance for committed work.
    pub rng_key: u64,
    pub rng_counter: u64,
}
impl ElasticCursor {
    fn fields(self) -> [u64; 11] {
        let s = self.sampler;
        [
            s.config.rows as u64,
            s.config.global_batch_size as u64,
            s.config.seed,
            u64::from(s.config.shuffle),
            s.epoch,
            s.cursor as u64,
            s.committed_steps,
            s.order_checksum,
            self.dataset_id,
            self.rng_key,
            self.rng_counter,
        ]
    }
    fn from_fields(f: &[u64], limits: SamplerLimits) -> Result<Self> {
        if f.len() != 11 || f[3] > 1 {
            return Err(Error::Mismatch);
        }
        let result = Self {
            sampler: SamplerCheckpoint {
                config: SamplerConfig {
                    rows: usize64(f[0])?,
                    global_batch_size: usize64(f[1])?,
                    seed: f[2],
                    shuffle: f[3] != 0,
                },
                epoch: f[4],
                cursor: usize64(f[5])?,
                committed_steps: f[6],
                order_checksum: f[7],
            },
            dataset_id: f[8],
            rng_key: f[9],
            rng_counter: f[10],
        };
        GlobalSampler::restore(result.sampler, limits)?;
        Ok(result)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct ElasticLimits {
    pub fsdp: FsdpLimits,
    pub sampler: SamplerLimits,
    pub max_directory_entries: usize,
    pub max_world: usize,
}
impl Default for ElasticLimits {
    fn default() -> Self {
        Self {
            fsdp: FsdpLimits::default(),
            sampler: SamplerLimits::default(),
            max_directory_entries: 4096,
            max_world: 64,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElasticGeneration {
    pub generation: u64,
    pub attempt: u64,
    pub prior: u64,
}
impl ElasticGeneration {
    fn dir(self, root: &Path) -> PathBuf {
        root.join(format!("attempt-{}-{}", self.generation, self.attempt))
    }
    fn commit(self, root: &Path) -> PathBuf {
        root.join(format!("commit-{}.bin", self.generation))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishPhase {
    RankSynced,
    BeforeCommit,
    AfterCommitBeforeAck,
}
pub struct RecoveredRank {
    pub generation: ElasticGeneration,
    pub cursor: ElasticCursor,
    pub state: FsdpShard,
}
fn latest_marker(root: &Path, limits: ElasticLimits) -> Result<Option<ElasticGeneration>> {
    let mut latest = 0;
    let mut count = 0usize;
    for e in fs::read_dir(root).map_err(err)? {
        let e = e.map_err(err)?;
        count += 1;
        if count > limits.max_directory_entries {
            return Err(Error::Limit("elastic directory entries"));
        }
        let name = e.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if let Some(t) = name
            .strip_prefix("commit-")
            .and_then(|s| s.strip_suffix(".bin"))
        {
            let n = t.parse::<u64>().map_err(|_| Error::Mismatch)?;
            if n == 0 || n.to_string() != t || !e.file_type().map_err(err)?.is_file() {
                return Err(Error::Mismatch);
            }
            latest = latest.max(n);
        }
    }
    if latest == 0 {
        return Ok(None);
    }
    let f = decode(&root.join(format!("commit-{latest}.bin")), b"AXELCM01", 6)?;
    if f[0] != latest || f[1] == 0 || f[2] >= latest {
        return Err(Error::Mismatch);
    }
    let g = ElasticGeneration {
        generation: f[0],
        attempt: f[1],
        prior: f[2],
    };
    // Commit marker binds exact metadata. Never fall back to an older epoch
    // if the latest marker points at a missing/corrupt committed attempt.
    let meta = decode(&g.dir(root).join("cursor.bin"), b"AXELCU01", 11)?;
    if checksum(HASH, &encode(b"AXELCU01", &meta)) != f[3] {
        return Err(Error::Mismatch);
    }
    let world = usize64(f[5])?;
    if world == 0 || world > limits.max_world.min(64) {
        return Err(Error::Mismatch);
    }
    let manifest = decode(&g.dir(root).join("manifest.bin"), b"AXFSDP01", 9 + world)?;
    if manifest[2] != f[5] || checksum(HASH, &encode(b"AXFSDP01", &manifest)) != f[4] {
        return Err(Error::Mismatch);
    }
    Ok(Some(g))
}
pub fn recover_latest(
    root: &Path,
    world: usize,
    rank: usize,
    limits: ElasticLimits,
) -> Result<Option<RecoveredRank>> {
    if world == 0 || world > limits.max_world.min(64) || rank >= world {
        return Err(Error::Invalid("elastic rank"));
    }
    let Some(generation) = latest_marker(root, limits)? else {
        return Ok(None);
    };
    let dir = generation.dir(root);
    let cursor = ElasticCursor::from_fields(
        &decode(&dir.join("cursor.bin"), b"AXELCU01", 11)?,
        limits.sampler,
    )?;
    let state = load_fsdp_checkpoint(&dir, world, rank, limits.fsdp)?;
    if state.step != cursor.sampler.committed_steps {
        return Err(Error::Mismatch);
    }
    Ok(Some(RecoveredRank {
        generation,
        cursor,
        state,
    }))
}
fn manifest_fields(s: &FsdpShard) -> [u64; 9] {
    [
        s.layer,
        s.elements as u64,
        s.world as u64,
        s.step,
        s.config.learning_rate.to_bits(),
        s.config.beta1.to_bits(),
        s.config.beta2.to_bits(),
        s.config.epsilon.to_bits(),
        s.config.weight_decay.to_bits(),
    ]
}
fn write_shard(dir: &Path, s: &FsdpShard) -> Result<u64> {
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(dir.join(format!("rank-{}.bin", s.rank)))
        .map_err(err)?;
    let mut h = HASH;
    for v in [&s.parameters, &s.first, &s.second] {
        for x in v {
            let b = x.to_le_bytes();
            f.write_all(&b).map_err(err)?;
            h = checksum(h, &b);
        }
    }
    f.sync_all().map_err(err)?;
    Ok(h)
}
/// Participants must discard speculative training state on any error, then
/// query the durable marker. `hook` is an observation boundary (for example
/// a supervisor can terminate a rank there). It receives no raw state.
/// Root must exist on one trusted local file system supporting hard links.
#[allow(clippy::too_many_arguments)]
pub fn publish_rank<F: FnMut(PublishPhase)>(
    root: &Path,
    generation: ElasticGeneration,
    rank: &mut LoopbackRank,
    layer: &FsdpLayer,
    cursor: ElasticCursor,
    limits: ElasticLimits,
    timeout: Duration,
    mut hook: F,
) -> Result<()> {
    let result = publish_inner(
        root, generation, rank, layer, cursor, limits, timeout, &mut hook,
    );
    if result.is_err() {
        let _ = rank.cancel_group();
    }
    result
}
#[allow(clippy::too_many_arguments)]
fn publish_inner(
    root: &Path,
    g: ElasticGeneration,
    rank: &mut LoopbackRank,
    layer: &FsdpLayer,
    cursor: ElasticCursor,
    limits: ElasticLimits,
    timeout: Duration,
    hook: &mut impl FnMut(PublishPhase),
) -> Result<()> {
    let s = layer.shard();
    if s.world != rank.world_size()
        || s.rank != rank.id()
        || s.world > limits.max_world.min(64)
        || s.step != cursor.sampler.committed_steps
        || g.generation == 0
        || g.attempt == 0
        || g.prior >= g.generation
    {
        return Err(Error::Invalid("elastic generation metadata"));
    }
    GlobalSampler::restore(cursor.sampler, limits.sampler)?;
    let manifest = manifest_fields(s);
    let cursor_fields = cursor.fields();
    let fields: Vec<_> = [g.generation, g.attempt, g.prior]
        .into_iter()
        .chain(manifest)
        .chain(cursor_fields)
        .collect();
    let header = words(&fields);
    let remote = rank.all_gather(&header, timeout)?;
    if remote.len() != header.len() * s.world
        || !remote.chunks_exact(header.len()).all(|r| r == header)
    {
        return Err(Error::Mismatch);
    }
    let dir = g.dir(root);
    if s.rank == 0 {
        let actual = latest_marker(root, limits)?.map_or(0, |v| v.generation);
        if actual != g.prior {
            return Err(Error::Mismatch);
        }
        fs::create_dir(&dir).map_err(err)?;
        sync_dir(root)?;
    }
    rank.broadcast(0, 1, (s.rank == 0).then_some(&[1.]), timeout)?;
    let h = write_shard(&dir, s)?;
    hook(PublishPhase::RankSynced);
    let checks = decode_words(&rank.all_gather(&words(&[h]), timeout)?)?;
    if checks.len() != s.world {
        return Err(Error::Mismatch);
    }
    if s.rank == 0 {
        let all: Vec<_> = manifest.into_iter().chain(checks).collect();
        let manifest_bytes = encode(b"AXFSDP01", &all);
        write_new(&dir.join("manifest.bin"), &manifest_bytes)?;
        // Re-read actual rank payloads and all checksums before publication.
        load_fsdp_checkpoint(&dir, s.world, 0, limits.fsdp)?;
        let cursor_bytes = encode(b"AXELCU01", &cursor_fields);
        write_new(&dir.join("cursor.bin"), &cursor_bytes)?;
        let marker = encode(
            b"AXELCM01",
            &[
                g.generation,
                g.attempt,
                g.prior,
                checksum(HASH, &cursor_bytes),
                checksum(HASH, &manifest_bytes),
                s.world as u64,
            ],
        );
        let staged = dir.join("commit.bin");
        write_new(&staged, &marker)?;
        sync_dir(&dir)?;
        hook(PublishPhase::BeforeCommit);
        // Reject writers on the same generation via hard-link no-replace.
        // One trusted supervisor owns generation selection; independent
        // concurrent branches with distinct generation numbers are excluded.
        let actual = latest_marker(root, limits)?.map_or(0, |v| v.generation);
        if actual != g.prior {
            return Err(Error::Mismatch);
        }
        fs::hard_link(&staged, g.commit(root)).map_err(err)?;
        sync_dir(root)?;
        hook(PublishPhase::AfterCommitBeforeAck);
    }
    rank.broadcast(0, 1, (s.rank == 0).then_some(&[1.]), timeout)?;
    Ok(())
}
