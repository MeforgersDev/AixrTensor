//! Layer-granular fully sharded CPU parameters. Persistent storage on a rank
//! contains only its actual parameter and optimizer shards. Dense layer
//! replicas exist only inside a gather lease, never in the optimizer.
use crate::{Error, LoopbackRank, Partition, Reduction, Result};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FsdpConfig {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
}
impl FsdpConfig {
    fn valid(self) -> bool {
        self.learning_rate.is_finite()
            && self.learning_rate > 0.
            && (0.0..1.0).contains(&self.beta1)
            && (0.0..1.0).contains(&self.beta2)
            && self.epsilon.is_finite()
            && self.epsilon > 0.
            && self.weight_decay.is_finite()
            && self.weight_decay >= 0.
            && self.learning_rate * self.weight_decay <= 1.
    }
}
#[derive(Clone, Copy, Debug)]
pub struct FsdpLimits {
    pub max_layer_elements: usize,
    pub max_padded_elements: usize,
    pub max_workspace_elements: usize,
}
impl Default for FsdpLimits {
    fn default() -> Self {
        Self {
            max_layer_elements: 4_000_000,
            max_padded_elements: 4_000_064,
            max_workspace_elements: 32_000_000,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct FsdpShard {
    pub layer: u64,
    pub elements: usize,
    pub world: usize,
    pub rank: usize,
    pub step: u64,
    pub config: FsdpConfig,
    pub parameters: Vec<f64>,
    pub first: Vec<f64>,
    pub second: Vec<f64>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsdpMemory {
    pub local_parameter_elements: usize,
    pub local_optimizer_elements: usize,
    pub persistent_capacity_bytes: usize,
    pub full_parameter_lease_elements: usize,
    pub max_workspace_elements: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsdpStep {
    Applied(u64),
    EmptyBatch,
    SkippedOverflow,
}
#[derive(Debug)]
pub struct FsdpLayer {
    shard: FsdpShard,
    partition: Partition,
    limits: FsdpLimits,
}
fn zero(n: usize) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| Error::Limit("FSDP allocation"))?;
    out.resize(n, 0.);
    Ok(out)
}
fn check_finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn words(x: u64) -> [f64; 2] {
    [f64::from(x as u32), f64::from((x >> 32) as u32)]
}
fn workspace(p: Partition) -> Result<usize> {
    p.padded_elements()
        .checked_mul(6)
        .and_then(|n| n.checked_add(128))
        .ok_or(Error::Overflow)
}
impl FsdpLayer {
    pub fn new_shard(
        layer: u64,
        elements: usize,
        world: usize,
        rank: usize,
        parameters: Vec<f64>,
        config: FsdpConfig,
        limits: FsdpLimits,
    ) -> Result<Self> {
        let n = parameters.len();
        Self::restore(
            FsdpShard {
                layer,
                elements,
                world,
                rank,
                step: 0,
                config,
                parameters,
                first: zero(n)?,
                second: zero(n)?,
            },
            limits,
        )
    }
    pub fn restore(shard: FsdpShard, limits: FsdpLimits) -> Result<Self> {
        if !shard.config.valid() {
            return Err(Error::Invalid("FSDP config"));
        }
        if shard.elements > limits.max_layer_elements {
            return Err(Error::Limit("FSDP layer elements"));
        }
        let p = Partition::new(shard.elements, shard.world, limits.max_padded_elements)?;
        let n = p.actual_range(shard.rank)?.len();
        if shard.parameters.len() != n || shard.first.len() != n || shard.second.len() != n {
            return Err(Error::Invalid("FSDP shard length"));
        }
        if !check_finite(&shard.parameters)
            || !check_finite(&shard.first)
            || !check_finite(&shard.second)
            || shard.second.iter().any(|x| *x < 0.)
        {
            return Err(Error::NonFinite);
        }
        if workspace(p)? > limits.max_workspace_elements {
            return Err(Error::Limit("FSDP workspace"));
        }
        Ok(Self {
            shard,
            partition: p,
            limits,
        })
    }
    pub fn shard(&self) -> &FsdpShard {
        &self.shard
    }
    pub fn memory(&self) -> FsdpMemory {
        FsdpMemory {
            local_parameter_elements: self.shard.parameters.len(),
            local_optimizer_elements: self.shard.first.len() + self.shard.second.len(),
            persistent_capacity_bytes: 8
                * (self.shard.parameters.capacity()
                    + self.shard.first.capacity()
                    + self.shard.second.capacity()),
            full_parameter_lease_elements: self.partition.padded_elements(),
            max_workspace_elements: workspace(self.partition).expect("validated"),
        }
    }
    fn preflight(
        &self,
        rank: &mut LoopbackRank,
        operation: u64,
        invalid: bool,
        nonfinite: bool,
        timeout: Duration,
    ) -> Result<bool> {
        let s = &self.shard;
        let mut fields = vec![
            f64::from(invalid || rank.id() != s.rank || rank.world_size() != s.world),
            f64::from(nonfinite),
        ];
        for item in [
            operation,
            s.layer,
            s.elements as u64,
            s.world as u64,
            s.step,
            s.config.learning_rate.to_bits(),
            s.config.beta1.to_bits(),
            s.config.beta2.to_bits(),
            s.config.epsilon.to_bits(),
            s.config.weight_decay.to_bits(),
        ] {
            for x in words(item) {
                fields.extend([x, -x]);
            }
        }
        let result = rank.all_reduce(Reduction::Maximum, &fields, timeout)?;
        if result.len() != fields.len()
            || result[2..].as_chunks::<2>().0.iter().any(|x| x[0] != -x[1])
        {
            return Err(Error::Mismatch);
        }
        if result[0] != 0. {
            return Err(Error::Invalid("FSDP local input"));
        }
        Ok(result[1] != 0.)
    }
    /// Gather a temporary replica for forward or recomputed backward. The
    /// callback receives a borrow scoped to this call, and the transport
    /// replica is dropped on both success and error. No hidden persistent copy.
    pub fn with_parameters<T>(
        &self,
        rank: &mut LoopbackRank,
        timeout: Duration,
        f: impl FnOnce(&[f64]) -> Result<T>,
    ) -> Result<T> {
        if self.preflight(rank, 1, false, false, timeout)? {
            return Err(Error::NonFinite);
        }
        let local = zero(self.partition.wire_chunk_elements());
        let vote = rank.all_reduce(Reduction::Maximum, &[f64::from(local.is_err())], timeout)?;
        if vote.as_slice() != [0.] {
            return Err(Error::Limit("FSDP gather allocation"));
        }
        let mut local = local?;
        local[..self.shard.parameters.len()].copy_from_slice(&self.shard.parameters);
        let full = rank.all_gather(&local, timeout)?;
        if full.len() != self.partition.padded_elements()
            || !check_finite(&full)
            || full[self.shard.elements..].iter().any(|x| *x != 0.)
        {
            return Err(Error::Mismatch);
        }
        f(&full[..self.shard.elements])
    }
    /// The caller computes a local sum using a transient layer replica.
    /// The unsharded gradient is reduced/scattered, then discarded. AdamW
    /// moments and parameter candidates are committed only after every rank
    /// agrees they are finite. No post-update parameter allgather.
    pub fn train_step(
        &mut self,
        rank: &mut LoopbackRank,
        gradient_sum: &[f64],
        samples: u64,
        timeout: Duration,
    ) -> Result<FsdpStep> {
        let invalid = (gradient_sum.len() != self.shard.elements
            && !(samples == 0 && gradient_sum.is_empty()))
            || (samples == 0 && gradient_sum.iter().any(|x| *x != 0.))
            || samples > (1u64 << 53) / (self.shard.world as u64)
            || self.shard.step == u64::MAX;
        if self.preflight(rank, 2, invalid, !check_finite(gradient_sum), timeout)? {
            return Ok(FsdpStep::SkippedOverflow);
        }
        let total = rank.all_reduce(Reduction::Sum, &[samples as f64], timeout)?;
        if total.len() != 1
            || !total[0].is_finite()
            || total[0] < 0.
            || total[0] > (1u64 << 53) as f64
            || total[0].fract() != 0.
        {
            return Err(Error::Mismatch);
        }
        if total[0] == 0. {
            return Ok(FsdpStep::EmptyBatch);
        }
        let n = self.shard.parameters.len();
        let allocated = (|| {
            Ok::<_, Error>((
                zero(self.partition.padded_elements())?,
                zero(n)?,
                zero(n)?,
                zero(n)?,
            ))
        })();
        let vote = rank.all_reduce(
            Reduction::Maximum,
            &[f64::from(allocated.is_err())],
            timeout,
        )?;
        if vote.as_slice() != [0.] {
            return Err(Error::Limit("FSDP step allocation"));
        }
        let (mut local, mut p, mut m, mut v) = allocated?;
        for (dst, src) in local.iter_mut().zip(gradient_sum) {
            *dst = *src / total[0];
        }
        let reduced = rank.reduce_scatter(Reduction::Sum, &local, timeout)?;
        drop(local);
        if reduced.len() != self.partition.wire_chunk_elements()
            || reduced[n..].iter().any(|x| *x != 0.)
        {
            return Err(Error::Mismatch);
        }
        let c = self.shard.config;
        let step = self.shard.step + 1;
        let corr1 = 1. - c.beta1.powf(step as f64);
        let corr2 = 1. - c.beta2.powf(step as f64);
        for i in 0..n {
            let g = reduced[i];
            m[i] = c.beta1 * self.shard.first[i] + (1. - c.beta1) * g;
            v[i] = c.beta2 * self.shard.second[i] + (1. - c.beta2) * g * g;
            p[i] = self.shard.parameters[i] * (1. - c.learning_rate * c.weight_decay)
                - c.learning_rate * (m[i] / corr1) / ((v[i] / corr2).sqrt() + c.epsilon);
        }
        let valid =
            check_finite(&p) && check_finite(&m) && check_finite(&v) && v.iter().all(|x| *x >= 0.);
        let voted = rank.all_reduce(Reduction::Maximum, &[f64::from(!valid)], timeout)?;
        if voted.as_slice() == [1.] {
            return Ok(FsdpStep::SkippedOverflow);
        }
        if voted.as_slice() != [0.] {
            return Err(Error::Mismatch);
        }
        self.shard.parameters = p;
        self.shard.first = m;
        self.shard.second = v;
        self.shard.step = step;
        Ok(FsdpStep::Applied(step))
    }
    pub fn limits(&self) -> FsdpLimits {
        self.limits
    }
}
/// Restore one rank from exact complete old-world shard coverage. Only the
/// required overlap is copied; no full-model replica is reconstructed.
pub fn reshard_layer(
    shards: &[FsdpShard],
    new_world: usize,
    new_rank: usize,
    limits: FsdpLimits,
) -> Result<FsdpShard> {
    let first = shards
        .first()
        .ok_or(Error::Invalid("FSDP checkpoint empty"))?;
    if first.elements > limits.max_layer_elements || shards.len() != first.world {
        return Err(Error::Invalid("FSDP checkpoint coverage"));
    }
    let old = Partition::new(first.elements, first.world, limits.max_padded_elements)?;
    let new = Partition::new(first.elements, new_world, limits.max_padded_elements)?;
    if workspace(new)? > limits.max_workspace_elements {
        return Err(Error::Limit("FSDP workspace"));
    }
    let dst = new.actual_range(new_rank)?;
    let mut out = FsdpShard {
        layer: first.layer,
        elements: first.elements,
        world: new_world,
        rank: new_rank,
        step: first.step,
        config: first.config,
        parameters: zero(dst.len())?,
        first: zero(dst.len())?,
        second: zero(dst.len())?,
    };
    let mut seen = vec![false; first.world];
    for s in shards {
        if s.rank >= first.world
            || seen[s.rank]
            || s.layer != first.layer
            || s.elements != first.elements
            || s.world != first.world
            || s.step != first.step
            || s.config != first.config
            || !s.config.valid()
        {
            return Err(Error::Mismatch);
        }
        seen[s.rank] = true;
        let src = old.actual_range(s.rank)?;
        if s.parameters.len() != src.len()
            || s.first.len() != src.len()
            || s.second.len() != src.len()
            || !check_finite(&s.parameters)
            || !check_finite(&s.first)
            || !check_finite(&s.second)
            || s.second.iter().any(|x| *x < 0.)
        {
            return Err(Error::Mismatch);
        }
        let start = src.start.max(dst.start);
        let end = src.end.min(dst.end);
        if start < end {
            let a = start - src.start..end - src.start;
            let b = start - dst.start..end - dst.start;
            out.parameters[b.clone()].copy_from_slice(&s.parameters[a.clone()]);
            out.first[b.clone()].copy_from_slice(&s.first[a.clone()]);
            out.second[b].copy_from_slice(&s.second[a]);
        }
    }
    Ok(out)
}

/// Publish a new immutable local checkpoint directory. Rank payloads are
/// synced before a manifest is atomically renamed into place. Existing
/// directories are never overwritten; a partial checkpoint is not loadable.
/// The FNV checksum detects accidental corruption, not untrusted-file forgery.
pub fn save_fsdp_checkpoint(
    path: &std::path::Path,
    shards: &[FsdpShard],
    limits: FsdpLimits,
) -> Result<()> {
    use std::io::Write;
    let first = shards
        .first()
        .ok_or(Error::Invalid("FSDP checkpoint empty"))?;
    // Validate exact old-world coverage without collecting a full replica.
    reshard_layer(shards, first.world, 0, limits)?;
    std::fs::create_dir(path).map_err(io_error)?;
    let mut manifest = Vec::from(b"AXFSDP01".as_slice());
    for v in [
        first.layer,
        first.elements as u64,
        first.world as u64,
        first.step,
        first.config.learning_rate.to_bits(),
        first.config.beta1.to_bits(),
        first.config.beta2.to_bits(),
        first.config.epsilon.to_bits(),
        first.config.weight_decay.to_bits(),
    ] {
        manifest.extend(v.to_le_bytes());
    }
    for rank in 0..first.world {
        let shard = shards
            .iter()
            .find(|s| s.rank == rank)
            .ok_or(Error::Mismatch)?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path.join(format!("rank-{rank}.bin")))
            .map_err(io_error)?;
        let mut checksum = 0xcbf29ce484222325;
        for values in [&shard.parameters, &shard.first, &shard.second] {
            for x in values {
                let bytes = x.to_bits().to_le_bytes();
                checksum = checksum_bytes(checksum, &bytes);
                file.write_all(&bytes).map_err(io_error)?;
            }
        }
        file.sync_all().map_err(io_error)?;
        manifest.extend(checksum.to_le_bytes());
    }
    manifest.extend(checksum_bytes(0xcbf29ce484222325, &manifest).to_le_bytes());
    let temp = path.join("manifest.tmp");
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(io_error)?;
    file.write_all(&manifest).map_err(io_error)?;
    file.sync_all().map_err(io_error)?;
    drop(file);
    std::fs::rename(temp, path.join("manifest.bin")).map_err(io_error)?;
    #[cfg(unix)]
    std::fs::File::open(path)
        .and_then(|f| f.sync_all())
        .map_err(io_error)?;
    Ok(())
}
fn io_error(e: std::io::Error) -> Error {
    Error::Transport(format!("FSDP checkpoint I/O: {e}"))
}
fn checksum_bytes(mut h: u64, b: &[u8]) -> u64 {
    for &x in b {
        h = (h ^ u64::from(x)).wrapping_mul(0x100000001b3);
    }
    h
}
fn read_u64(reader: &mut impl std::io::Read) -> Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes).map_err(io_error)?;
    Ok(u64::from_le_bytes(bytes))
}
/// Load one target-world shard. Stream old files in bounded scalar chunks,
/// verifying every file checksum and exact length, while retaining only the
/// overlapping target range. No full old-world parameter replica is built.
pub fn load_fsdp_checkpoint(
    path: &std::path::Path,
    new_world: usize,
    new_rank: usize,
    limits: FsdpLimits,
) -> Result<FsdpShard> {
    use std::io::{BufReader, Read};
    let mut manifest =
        BufReader::new(std::fs::File::open(path.join("manifest.bin")).map_err(io_error)?);
    let mut magic = [0; 8];
    manifest.read_exact(&mut magic).map_err(io_error)?;
    if &magic != b"AXFSDP01" {
        return Err(Error::Mismatch);
    }
    let layer = read_u64(&mut manifest)?;
    let elements = usize::try_from(read_u64(&mut manifest)?).map_err(|_| Error::Overflow)?;
    let world = usize::try_from(read_u64(&mut manifest)?).map_err(|_| Error::Overflow)?;
    let step = read_u64(&mut manifest)?;
    let config = FsdpConfig {
        learning_rate: f64::from_bits(read_u64(&mut manifest)?),
        beta1: f64::from_bits(read_u64(&mut manifest)?),
        beta2: f64::from_bits(read_u64(&mut manifest)?),
        epsilon: f64::from_bits(read_u64(&mut manifest)?),
        weight_decay: f64::from_bits(read_u64(&mut manifest)?),
    };
    if !config.valid() || elements > limits.max_layer_elements {
        return Err(Error::Invalid("FSDP manifest"));
    }
    let old = Partition::new(elements, world, limits.max_padded_elements)?;
    let new = Partition::new(elements, new_world, limits.max_padded_elements)?;
    if workspace(new)? > limits.max_workspace_elements {
        return Err(Error::Limit("FSDP workspace"));
    }
    let mut manifest_checksum = checksum_bytes(0xcbf29ce484222325, &magic);
    for value in [
        layer,
        elements as u64,
        world as u64,
        step,
        config.learning_rate.to_bits(),
        config.beta1.to_bits(),
        config.beta2.to_bits(),
        config.epsilon.to_bits(),
        config.weight_decay.to_bits(),
    ] {
        manifest_checksum = checksum_bytes(manifest_checksum, &value.to_le_bytes());
    }
    let dst = new.actual_range(new_rank)?;
    let mut shard = FsdpShard {
        layer,
        elements,
        world: new_world,
        rank: new_rank,
        step,
        config,
        parameters: zero(dst.len())?,
        first: zero(dst.len())?,
        second: zero(dst.len())?,
    };
    for rank in 0..world {
        let expected = read_u64(&mut manifest)?;
        manifest_checksum = checksum_bytes(manifest_checksum, &expected.to_le_bytes());
        let src = old.actual_range(rank)?;
        let mut file = BufReader::new(
            std::fs::File::open(path.join(format!("rank-{rank}.bin"))).map_err(io_error)?,
        );
        let mut checksum = 0xcbf29ce484222325;
        for (kind, target) in [&mut shard.parameters, &mut shard.first, &mut shard.second]
            .into_iter()
            .enumerate()
        {
            for i in src.clone() {
                let bits = read_u64(&mut file)?;
                checksum = checksum_bytes(checksum, &bits.to_le_bytes());
                let x = f64::from_bits(bits);
                if !x.is_finite() || (kind == 2 && x < 0.) {
                    return Err(Error::NonFinite);
                }
                if dst.contains(&i) {
                    target[i - dst.start] = x;
                }
            }
        }
        if file.read(&mut [0]).map_err(io_error)? != 0 || checksum != expected {
            return Err(Error::Mismatch);
        }
    }
    if read_u64(&mut manifest)? != manifest_checksum
        || manifest.read(&mut [0]).map_err(io_error)? != 0
    {
        return Err(Error::Mismatch);
    }
    Ok(shard)
}
