//! Multi-layer durable rank publication. Individual layer roots are private
//! to one attempt and never selected until the outer commit marker is synced.
use super::*;
use crate::{
    elastic_checkpoint::{self, ElasticCursor, ElasticGeneration, ElasticLimits, PublishPhase},
    DynamicLossScaler,
};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};
const MAGIC: &[u8; 8] = b"AXMLF001";
fn io(e: std::io::Error) -> Error {
    Error::Transport(format!("FSDP model checkpoint: {e}"))
}
fn hash(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, x| {
        (h ^ u64::from(*x)).wrapping_mul(0x100000001b3)
    })
}
#[cfg(unix)]
fn sync(path: &Path) -> Result<()> {
    File::open(path).and_then(|f| f.sync_all()).map_err(io)
}
#[cfg(not(unix))]
fn sync(_: &Path) -> Result<()> {
    Err(Error::Invalid("model directory sync unsupported"))
}
fn attempt(root: &Path, g: ElasticGeneration) -> PathBuf {
    root.join(format!("model-attempt-{}-{}", g.generation, g.attempt))
}
fn marker(root: &Path, g: u64) -> PathBuf {
    root.join(format!("model-commit-{g}"))
}
fn latest(root: &Path, max: usize) -> Result<u64> {
    let mut g = 0;
    for (i, e) in fs::read_dir(root).map_err(io)?.enumerate() {
        if i >= max {
            return Err(Error::Limit("model checkpoint entries"));
        }
        let e = e.map_err(io)?;
        let name = e.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if let Some(s) = name.strip_prefix("model-commit-") {
            let n = s.parse::<u64>().map_err(|_| Error::Mismatch)?;
            if n == 0 || s != n.to_string() || !e.file_type().map_err(io)?.is_file() {
                return Err(Error::Mismatch);
            }
            g = g.max(n);
        }
    }
    Ok(g)
}
fn manifest(g: ElasticGeneration, model: &ShardedMlp, scaler: DynamicLossScaler) -> Vec<u64> {
    let mut v = vec![g.generation, g.attempt, g.prior, model.layers.len() as u64];
    v.extend(scaler.checkpoint_words());
    for (s, l) in model.shapes.iter().zip(&model.layers) {
        v.extend([s.input as u64, s.output as u64, l.shard().layer]);
    }
    v
}
fn encode(v: &[u64]) -> Vec<u8> {
    let mut b = MAGIC.to_vec();
    for x in v {
        b.extend(x.to_le_bytes());
    }
    b.extend(hash(&b).to_le_bytes());
    b
}
fn decode(path: &Path, max_layers: usize) -> Result<Vec<u64>> {
    let mut f = File::open(path).map_err(io)?;
    let len = usize::try_from(f.metadata().map_err(io)?.len()).map_err(|_| Error::Overflow)?;
    let max = max_layers
        .checked_mul(24)
        .and_then(|x| x.checked_add(104))
        .ok_or(Error::Overflow)?;
    if len < 128 || len > max || !len.is_multiple_of(8) {
        return Err(Error::Mismatch);
    }
    let mut b = vec![0; len];
    f.read_exact(&mut b).map_err(io)?;
    if &b[..8] != MAGIC
        || hash(&b[..len - 8]) != u64::from_le_bytes(b[len - 8..].try_into().unwrap())
    {
        return Err(Error::Mismatch);
    }
    Ok(b[8..len - 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| u64::from_le_bytes(*x))
        .collect())
}
fn vote(rank: &mut LoopbackRank, ok: bool, timeout: Duration) -> Result<()> {
    if rank.all_reduce(Reduction::Maximum, &[f64::from(!ok)], timeout)? != [0.] {
        return Err(Error::Mismatch);
    }
    Ok(())
}
fn match_words(rank: &mut LoopbackRank, v: &[u64], timeout: Duration) -> Result<()> {
    let mut wire = Vec::new();
    for x in v {
        for w in [*x as u32, (*x >> 32) as u32] {
            wire.extend([w as f64, -(w as f64)]);
        }
    }
    if rank
        .all_reduce(Reduction::Maximum, &wire, timeout)?
        .as_chunks::<2>()
        .0
        .iter()
        .any(|x| x[0] != -x[1])
    {
        return Err(Error::Mismatch);
    }
    Ok(())
}
/// Caller supplies the same trusted directory and synchronized cursor on
/// all actual OS ranks. Aborted attempt roots are never selected.
#[allow(clippy::too_many_arguments)]
pub fn publish(
    root: &Path,
    g: ElasticGeneration,
    rank: &mut LoopbackRank,
    model: &ShardedMlp,
    cursor: ElasticCursor,
    scaler: DynamicLossScaler,
    limits: ElasticLimits,
    timeout: Duration,
    mut hook: impl FnMut(PublishPhase),
) -> Result<()> {
    let result = (|| {
        let words = manifest(g, model, scaler);
        let valid = g.generation != 0
            && g.attempt != 0
            && g.generation == g.prior.checked_add(1).unwrap_or(0)
            && model.layers[0].shard().step == cursor.sampler.committed_steps;
        vote(rank, valid, timeout)?;
        match_words(rank, &words[..4], timeout)?;
        match_words(rank, &words, timeout)?;
        let current = latest(root, limits.max_directory_entries);
        vote(rank, current.as_ref().is_ok_and(|x| *x == g.prior), timeout)?;
        let dir = attempt(root, g);
        let created = if rank.id() == 0 {
            (|| {
                fs::create_dir(&dir).map_err(io)?;
                for i in 0..model.layers.len() {
                    fs::create_dir(dir.join(format!("layer-{i}"))).map_err(io)?;
                }
                sync(&dir)?;
                sync(root)
            })()
        } else {
            Ok(())
        };
        vote(rank, created.is_ok(), timeout)?;
        created?;
        for (i, l) in model.layers.iter().enumerate() {
            elastic_checkpoint::publish_rank(
                &dir.join(format!("layer-{i}")),
                ElasticGeneration {
                    generation: 1,
                    attempt: 1,
                    prior: 0,
                },
                rank,
                l,
                cursor,
                limits,
                timeout,
                |_| {},
            )?;
        }
        hook(PublishPhase::RankSynced);
        let publication = if rank.id() == 0 {
            (|| {
                let p = dir.join("model.bin");
                let mut f = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&p)
                    .map_err(io)?;
                f.write_all(&encode(&words))
                    .and_then(|()| f.sync_all())
                    .map_err(io)?;
                sync(&dir)?;
                hook(PublishPhase::BeforeCommit);
                fs::hard_link(p, marker(root, g.generation)).map_err(io)?;
                sync(root)?;
                hook(PublishPhase::AfterCommitBeforeAck);
                Ok(())
            })()
        } else {
            Ok(())
        };
        vote(rank, publication.is_ok(), timeout)?;
        publication
    })();
    if result.is_err() {
        let _ = rank.cancel_group();
    }
    result
}
pub struct RecoveredModel {
    pub generation: ElasticGeneration,
    pub cursor: ElasticCursor,
    pub model: ShardedMlp,
    pub scaler: DynamicLossScaler,
}
pub fn recover(
    root: &Path,
    world: usize,
    rank: usize,
    limits: ElasticLimits,
    model_limits: ModelLimits,
) -> Result<Option<RecoveredModel>> {
    let latest = latest(root, limits.max_directory_entries)?;
    if latest == 0 {
        return Ok(None);
    }
    let words = decode(&marker(root, latest), model_limits.max_layers)?;
    let g = ElasticGeneration {
        generation: words[0],
        attempt: words[1],
        prior: words[2],
    };
    let n = usize::try_from(words[3]).map_err(|_| Error::Overflow)?;
    if latest != g.generation
        || g.generation != g.prior.checked_add(1).unwrap_or(0)
        || g.attempt == 0
        || n == 0
        || n > model_limits.max_layers
        || words.len() != 11 + n * 3
    {
        return Err(Error::Mismatch);
    }
    let scaler = DynamicLossScaler::from_checkpoint_words(words[4..11].try_into().unwrap())?;
    let mut shards = Vec::new();
    let mut shapes = Vec::new();
    let mut cursor = None;
    for (i, v) in words[11..].as_chunks::<3>().0.iter().enumerate() {
        let r = elastic_checkpoint::recover_latest(
            &attempt(root, g).join(format!("layer-{i}")),
            world,
            rank,
            limits,
        )?
        .ok_or(Error::Mismatch)?;
        if r.state.layer != v[2] || cursor.is_some_and(|c| c != r.cursor) {
            return Err(Error::Mismatch);
        }
        cursor = Some(r.cursor);
        shapes.push(DenseShape {
            input: usize::try_from(v[0]).map_err(|_| Error::Overflow)?,
            output: usize::try_from(v[1]).map_err(|_| Error::Overflow)?,
        });
        shards.push(r.state);
    }
    let model = ShardedMlp::restore(shapes, shards, limits.fsdp, model_limits)?;
    Ok(Some(RecoveredModel {
        generation: g,
        cursor: cursor.ok_or(Error::Mismatch)?,
        model,
        scaler,
    }))
}

/// File-backed model session: between calls only immutable rank checkpoint
/// files own the parameters and moment payload. Each call restores the
/// local shard state, obtains only this rank's deterministic sample IDs,
/// stages updated shard candidates asynchronously to a new file worker,
/// and publishes a single outer durable commit after all rank votes.
/// A skipped overflow publishes the backed-off scaler and unchanged
/// sampler/parameters, not a consumed batch. Caller controls attempt IDs.
#[allow(clippy::too_many_arguments)]
pub fn advance_file_backed(
    root: &Path,
    rank: &mut LoopbackRank,
    attempt_id: u64,
    expected_dataset: u64,
    offload_root: &Path,
    offload_limits: crate::OffloadLimits,
    limits: ElasticLimits,
    model_limits: ModelLimits,
    timeout: Duration,
    mut load: impl FnMut(&[usize]) -> Result<(Vec<f64>, Vec<f64>)>,
) -> Result<ModelStep> {
    let restored = recover(root, rank.world_size(), rank.id(), limits, model_limits);
    vote(rank, restored.as_ref().is_ok_and(|r| r.is_some()), timeout)?;
    let mut r = restored?.ok_or(Error::Mismatch)?;
    vote(
        rank,
        r.cursor.dataset_id == expected_dataset && attempt_id != 0,
        timeout,
    )?;
    let mut sampler = crate::GlobalSampler::restore(r.cursor.sampler, limits.sampler)?;
    let batch = sampler.prepare(rank.world_size())?;
    let samples = load(batch.rank_ids(rank.id())?);
    vote(
        rank,
        samples.as_ref().is_ok_and(|(x, y)| {
            x.len()
                == batch
                    .rank_sample_count(rank.id())
                    .unwrap_or(usize::MAX)
                    .saturating_mul(r.model.shapes[0].input)
                && y.len()
                    == batch
                        .rank_sample_count(rank.id())
                        .unwrap_or(usize::MAX)
                        .saturating_mul(r.model.shapes.last().unwrap().output)
        }),
        timeout,
    )?;
    let (x, y) = samples?;
    let worker = crate::OptimizerOffload::open(offload_root, offload_limits);
    vote(rank, worker.is_ok(), timeout)?;
    let worker = worker?;
    match_words(rank, &r.scaler.checkpoint_words(), timeout)?;
    let result = r
        .model
        .train_offloaded(rank, &x, &y, r.scaler.scale(), timeout, &worker)?;
    r.scaler.observe_fsdp(result.outcome)?;
    if matches!(result.outcome, FsdpStep::Applied(_)) {
        r.cursor.sampler = sampler.commit(&batch)?;
        r.cursor.rng_counter = r.cursor.rng_counter.checked_add(1).ok_or(Error::Overflow)?;
    }
    let g = ElasticGeneration {
        generation: r
            .generation
            .generation
            .checked_add(1)
            .ok_or(Error::Overflow)?,
        attempt: attempt_id,
        prior: r.generation.generation,
    };
    publish(
        root,
        g,
        rank,
        &r.model,
        r.cursor,
        r.scaler,
        limits,
        timeout,
        |_| {},
    )?;
    Ok(result)
}
