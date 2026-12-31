//! Opt-in owned checkpoint directory. Publication uses create-new staging,
//! sync and atomic manifest replacement. Only checksum-matching files known
//! to the previous committed manifest may be retired; unrelated files and
//! crash orphans are never traversed/deleted. One writer, trusted directory.
use super::*;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointRanking {
    Minimize,
    Maximize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointPolicy {
    pub keep_last: usize,
    pub keep_best: usize,
    pub ranking: CheckpointRanking,
    /// Upper bound per checkpoint blob, including an active window.
    pub max_checkpoint_bytes: usize,
}
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointEntry {
    pub sequence: u64,
    pub step: u64,
    pub metric: f64,
    pub bytes: usize,
    pub checksum: u64,
}
pub struct CheckpointVault {
    directory: PathBuf,
    policy: CheckpointPolicy,
    next_sequence: u64,
    retained: Vec<CheckpointEntry>,
}
const MAGIC: &[u8; 8] = b"AXVAULT1";
const MAX_ENTRIES: usize = 4096;
const ENTRY_BYTES: usize = 40;
const HEADER: usize = 56;

fn io_error(e: std::io::Error) -> Error {
    Error::Io(e)
}
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
fn validate_policy(p: CheckpointPolicy) -> Result<usize> {
    let n = checked_add(p.keep_last, p.keep_best)?;
    if n == 0 || n > MAX_ENTRIES || p.max_checkpoint_bytes == 0 {
        return Err(invalid("invalid vault retention/byte policy"));
    }
    checked_add(HEADER, checked_add(checked_mul(n, ENTRY_BYTES)?, 8)?)
}
fn name(seq: u64) -> String {
    format!("checkpoint-{seq:020}.axwin")
}
fn regular(path: &Path) -> Result<fs::Metadata> {
    let m = fs::symlink_metadata(path).map_err(io_error)?;
    if !m.file_type().is_file() {
        return Err(invalid("checkpoint path is not a regular file"));
    }
    Ok(m)
}
fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    let meta = regular(path)?;
    let n = usize::try_from(meta.len()).map_err(|_| Error::Overflow)?;
    if n > max {
        return Err(Error::Limit("vault file bytes"));
    }
    let mut out = reserve(n)?;
    // The cap protects against growth after metadata validation.
    File::open(path)
        .map_err(io_error)?
        .take(
            u64::try_from(max)
                .map_err(|_| Error::Overflow)?
                .saturating_add(1),
        )
        .read_to_end(&mut out)
        .map_err(io_error)?;
    if out.len() != n || out.len() > max {
        return Err(Error::Corrupt("vault file changed while reading"));
    }
    Ok(out)
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io_error)?;
    file.write_all(bytes).map_err(io_error)?;
    file.sync_all().map_err(io_error)?;
    Ok(())
}
#[cfg(unix)]
fn sync_directory(directory: &Path) -> Result<()> {
    File::open(directory)
        .map_err(io_error)?
        .sync_all()
        .map_err(io_error)
}
#[cfg(not(unix))]
fn sync_directory(_directory: &Path) -> Result<()> {
    Ok(())
}

impl CheckpointVault {
    /// Never adopts an existing directory, even if empty. This prevents an
    /// implicit retention policy from touching unrelated user checkpoints.
    pub fn create(directory: impl AsRef<Path>, policy: CheckpointPolicy) -> Result<Self> {
        validate_policy(policy)?;
        fs::create_dir(directory.as_ref()).map_err(io_error)?;
        let directory = directory.as_ref().canonicalize().map_err(io_error)?;
        let vault = Self {
            directory,
            policy,
            next_sequence: 1,
            retained: Vec::new(),
        };
        vault.publish_manifest(1, &[])?;
        Ok(vault)
    }
    /// Explicitly reopen an existing vault, validating every manifest and
    /// checkpoint checksum before exposing it. Policy is not changed on open.
    pub fn open(directory: impl AsRef<Path>, policy: CheckpointPolicy) -> Result<Self> {
        let max = validate_policy(policy)?;
        let directory = directory.as_ref().canonicalize().map_err(io_error)?;
        let bytes = read_bounded(&directory.join("manifest.axv"), max)?;
        let end = bytes
            .len()
            .checked_sub(8)
            .ok_or(Error::Corrupt("vault manifest length"))?;
        if end < HEADER
            || &bytes[..8] != MAGIC
            || hash(&bytes[..end]) != u64::from_le_bytes(bytes[end..].try_into().expect("8 bytes"))
        {
            return Err(Error::Corrupt("vault manifest checksum/version"));
        }
        let word = |i: usize| {
            u64::from_le_bytes(bytes[i..i + 8].try_into().expect("checked manifest field"))
        };
        let expected_ranking = if policy.ranking == CheckpointRanking::Minimize {
            0
        } else {
            1
        };
        if word(8) != u64::try_from(policy.keep_last).map_err(|_| Error::Overflow)?
            || word(16) != u64::try_from(policy.keep_best).map_err(|_| Error::Overflow)?
            || word(24) != expected_ranking
            || word(32)
                != u64::try_from(policy.max_checkpoint_bytes).map_err(|_| Error::Overflow)?
        {
            return Err(Error::Corrupt("vault retention policy mismatch"));
        }
        let next = word(40);
        let count = usize::try_from(word(48)).map_err(|_| Error::Overflow)?;
        if count > policy.keep_last + policy.keep_best
            || end != checked_add(HEADER, checked_mul(count, ENTRY_BYTES)?)?
            || next == 0
        {
            return Err(Error::Corrupt("vault manifest length/sequence"));
        }
        let mut retained = reserve(count)?;
        let mut prev = 0;
        for i in 0..count {
            let pos = HEADER + i * ENTRY_BYTES;
            let entry = CheckpointEntry {
                sequence: word(pos),
                step: word(pos + 8),
                metric: f64::from_bits(word(pos + 16)),
                bytes: usize::try_from(word(pos + 24)).map_err(|_| Error::Overflow)?,
                checksum: word(pos + 32),
            };
            if entry.sequence <= prev
                || entry.sequence >= next
                || !entry.metric.is_finite()
                || entry.bytes > policy.max_checkpoint_bytes
            {
                return Err(Error::Corrupt("vault manifest entry"));
            }
            prev = entry.sequence;
            retained.push(entry);
        }
        let vault = Self {
            directory,
            policy,
            next_sequence: next,
            retained,
        };
        for e in &vault.retained {
            vault.verified_bytes(e)?;
        }
        Ok(vault)
    }
    pub fn entries(&self) -> &[CheckpointEntry] {
        &self.retained
    }
    pub fn directory(&self) -> &Path {
        &self.directory
    }
    fn verified_bytes(&self, entry: &CheckpointEntry) -> Result<Vec<u8>> {
        let bytes = read_bounded(
            &self.directory.join(name(entry.sequence)),
            self.policy.max_checkpoint_bytes,
        )?;
        if bytes.len() != entry.bytes || hash(&bytes) != entry.checksum {
            return Err(Error::Corrupt("vault checkpoint checksum"));
        }
        Ok(bytes)
    }
    fn manifest(&self, next: u64, entries: &[CheckpointEntry]) -> Result<Vec<u8>> {
        let max = validate_policy(self.policy)?;
        let mut bytes = reserve(max)?;
        bytes.extend_from_slice(MAGIC);
        for value in [
            u64::try_from(self.policy.keep_last).map_err(|_| Error::Overflow)?,
            u64::try_from(self.policy.keep_best).map_err(|_| Error::Overflow)?,
            if self.policy.ranking == CheckpointRanking::Minimize {
                0
            } else {
                1
            },
            u64::try_from(self.policy.max_checkpoint_bytes).map_err(|_| Error::Overflow)?,
            next,
            u64::try_from(entries.len()).map_err(|_| Error::Overflow)?,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for e in entries {
            for value in [
                e.sequence,
                e.step,
                e.metric.to_bits(),
                u64::try_from(e.bytes).map_err(|_| Error::Overflow)?,
                e.checksum,
            ] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let h = hash(&bytes);
        bytes.extend_from_slice(&h.to_le_bytes());
        if bytes.len() > max {
            return Err(Error::Limit("vault manifest size"));
        }
        Ok(bytes)
    }
    fn publish_manifest(&self, next: u64, entries: &[CheckpointEntry]) -> Result<()> {
        let stage = self.directory.join(format!(".manifest-{next:020}.stage"));
        let path = self.directory.join("manifest.axv");
        let bytes = self.manifest(next, entries)?;
        write_new(&stage, &bytes)?;
        // Caller must have exclusive directory access; no symlink is
        // followed, and a stale stage intentionally blocks publication.
        match fs::symlink_metadata(&path) {
            Ok(_) => {
                regular(&path)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_error(e)),
        }
        fs::rename(&stage, &path).map_err(io_error)?;
        // Post-publication failure is ambiguous. Reopen to discover the
        // manifest outcome; callers must not retry blindly.
        sync_directory(&self.directory)
    }
    /// Select union(best N, last N); metric ties choose the newer sequence.
    /// The returned sequence can be absent if the offered checkpoint was
    /// worse than retained best and keep_last == 0.
    pub fn record(&mut self, trainer: &WindowTrainer, metric: f64) -> Result<u64> {
        if !metric.is_finite() {
            return Err(invalid("finite retention metric required"));
        }
        // Refuse a stale writer or externally changed manifest rather than
        // overwriting another retention state. Directory exclusivity is
        // still a caller requirement; this is not a cross-process CAS.
        let current = read_bounded(
            &self.directory.join("manifest.axv"),
            validate_policy(self.policy)?,
        )?;
        if current != self.manifest(self.next_sequence, &self.retained)? {
            return Err(invalid(
                "checkpoint vault manifest changed; reopen required",
            ));
        }
        let bytes = trainer.to_bytes()?;
        if bytes.len() > self.policy.max_checkpoint_bytes {
            return Err(Error::Limit("vault checkpoint bytes"));
        }
        let seq = self.next_sequence;
        let next = seq.checked_add(1).ok_or(Error::Overflow)?;
        let new = CheckpointEntry {
            sequence: seq,
            step: trainer.steps(),
            metric,
            bytes: bytes.len(),
            checksum: hash(&bytes),
        };
        let mut candidates = self.retained.clone();
        candidates.push(new.clone());
        let mut selected: BTreeSet<u64> = candidates
            .iter()
            .rev()
            .take(self.policy.keep_last)
            .map(|e| e.sequence)
            .collect();
        let mut ranked = candidates.iter().collect::<Vec<_>>();
        ranked.sort_by(|a, b| {
            let metric = if self.policy.ranking == CheckpointRanking::Minimize {
                a.metric.partial_cmp(&b.metric).expect("finite metric")
            } else {
                b.metric.partial_cmp(&a.metric).expect("finite metric")
            };
            metric.then_with(|| b.sequence.cmp(&a.sequence))
        });
        selected.extend(
            ranked
                .into_iter()
                .take(self.policy.keep_best)
                .map(|e| e.sequence),
        );
        let retained = candidates
            .into_iter()
            .filter(|e| selected.contains(&e.sequence))
            .collect::<Vec<_>>();
        if selected.contains(&seq) {
            // create_new ensures no unknown file at this sequence can be
            // overwritten; interrupted writes leave an explicit orphan.
            write_new(&self.directory.join(name(seq)), &bytes)?;
            sync_directory(&self.directory)?;
        }
        self.publish_manifest(next, &retained)?;
        let old = std::mem::replace(&mut self.retained, retained);
        self.next_sequence = next;
        // Retirement happens after publication; modified/missing/orphan
        // entries remain untouched rather than risking unrelated file deletion.
        for e in old {
            if !selected.contains(&e.sequence) && self.verified_bytes(&e).is_ok() {
                let _ = fs::remove_file(self.directory.join(name(e.sequence)));
            }
        }
        let _ = sync_directory(&self.directory);
        Ok(seq)
    }
    pub fn restore(
        &self,
        sequence: u64,
        plan: GraphGrad,
        config: WindowConfig,
    ) -> Result<WindowTrainer> {
        let entry = self
            .retained
            .iter()
            .find(|e| e.sequence == sequence)
            .ok_or_else(|| invalid("checkpoint not retained"))?;
        let bytes = self.verified_bytes(entry)?;
        let trainer = WindowTrainer::from_bytes(plan, config, &bytes)?;
        if trainer.steps() != entry.step {
            return Err(Error::Corrupt("vault checkpoint step mismatch"));
        }
        Ok(trainer)
    }
}
