//! Durable, correctness-gated tuning records. A record is a measured policy,
//! not executable code. The content digest detects damaged data, not hostile
//! writers; use an application-owned directory. Selection never bypasses
//! the resident kernel's own validation.
use crate::{
    resident_tune::CANDIDATES, CandidateTiming, CpuCapabilities, CpuError, ResidentAlgorithm,
    ResidentRhs, ResidentTuneConfig, ResidentTuneKey, ResidentTuneReport, ResidentTuner, Result,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    ops::Range,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const FORMAT: u32 = 1;
const MAX_RECORD_BYTES: u64 = 64 * 1024;
static SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn invalid(msg: impl Into<String>) -> CpuError {
    CpuError::InvalidConfig(msg.into())
}
fn io_err(error: std::io::Error) -> CpuError {
    invalid(format!("persistent tuner I/O: {error}"))
}
fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn executable_sha() -> Result<String> {
    let path = std::env::current_exe().map_err(io_err)?;
    let mut file = File::open(path).map_err(io_err)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buffer).map_err(io_err)?;
        if n == 0 {
            return Ok(format!("{:x}", hash.finalize()));
        }
        hash.update(&buffer[..n]);
    }
}

fn bounded_system_text(path: &str) -> String {
    let mut text = String::new();
    if let Ok(file) = File::open(path) {
        let _ = file.take(1024 * 1024).read_to_string(&mut text);
    }
    text
}

fn cpu_identity() -> String {
    // Do not include per-core clock readings; these are measurements, not
    // stable device identity. Include CPU family/model/stepping/microcode,
    // advertised instruction flags and OS affinity, where exposed.
    let cpu = bounded_system_text("/proc/cpuinfo");
    let mut ids: Vec<_> = cpu
        .lines()
        .filter_map(|line| {
            let (k, v) = line.split_once(':')?;
            match k.trim() {
                "vendor_id" | "cpu family" | "model" | "model name" | "stepping" | "microcode"
                | "flags" | "Features" | "CPU implementer" | "CPU architecture" | "CPU variant"
                | "CPU part" | "CPU revision" => Some(format!("{}={}", k.trim(), v.trim())),
                _ => None,
            }
        })
        .collect();
    ids.sort();
    ids.dedup();
    let status = bounded_system_text("/proc/self/status");
    for line in status
        .lines()
        .filter(|s| s.starts_with("Cpus_allowed_list:") || s.starts_with("Mems_allowed_list:"))
    {
        ids.push(line.to_owned());
    }
    ids.push(
        bounded_system_text("/proc/sys/kernel/osrelease")
            .trim()
            .to_owned(),
    );
    for name in [
        "PROCESSOR_IDENTIFIER",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
    ] {
        if let Ok(value) = std::env::var(name) {
            ids.push(format!("{name}={value}"));
        }
    }
    sha(ids.join("\n").as_bytes())
}

/// Application-owned context includes non-discoverable scheduler/driver and
/// measurement conditions (e.g. CPU power profile, affinity policy, VM
/// image or native library revision). Change it whenever those change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentTuneContext {
    environment: String,
}
impl PersistentTuneContext {
    pub fn new(environment: impl Into<String>) -> Result<Self> {
        let environment = environment.into();
        if environment.is_empty() || environment.len() > 4096 {
            return Err(invalid("persistent tuning context length"));
        }
        Ok(Self { environment })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersistentTuneOrigin {
    Measured,
    Disk,
}
#[derive(Debug, Clone)]
pub struct PersistentTuneOutcome {
    pub origin: PersistentTuneOrigin,
    pub report: ResidentTuneReport,
    pub sha_key: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    format: u32,
    executable: String,
    implementation: String,
    arch: String,
    os: String,
    host: String,
    environment: String,
    capabilities: String,
    config: [usize; 5],
    problem: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    algorithm: usize,
    samples_ns: Vec<u128>,
    median_ns: u128,
    p95_ns: u128,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    identity: Identity,
    selected: usize,
    qualified_values: usize,
    scalar_terms_bound: usize,
    trial_scratch_capacity_bytes: usize,
    trials: Vec<Trial>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    digest: String,
    record: Record,
}
fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| invalid(format!("tuning serialization: {e}")))
}

fn index(algorithm: ResidentAlgorithm) -> Result<usize> {
    CANDIDATES
        .iter()
        .position(|a| *a == algorithm)
        .ok_or_else(|| invalid("unknown tuning algorithm"))
}

impl Record {
    fn from_report(identity: Identity, report: &ResidentTuneReport) -> Result<Self> {
        Ok(Self {
            identity,
            selected: index(report.selected)?,
            qualified_values: report.qualified_values,
            scalar_terms_bound: report.scalar_terms_bound,
            trial_scratch_capacity_bytes: report.trial_scratch_capacity_bytes,
            trials: report
                .candidates
                .iter()
                .map(|t| {
                    Ok(Trial {
                        algorithm: index(t.algorithm)?,
                        samples_ns: t.samples_ns.clone(),
                        median_ns: t.median_ns,
                        p95_ns: t.p95_ns,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        })
    }
    fn validate(
        &self,
        expected: &Identity,
        key: ResidentTuneKey,
        config: ResidentTuneConfig,
    ) -> Result<ResidentTuneReport> {
        let values = key.tile.len();
        let count = 1 + CANDIDATES.len() * (1 + config.warmups + config.samples);
        let terms = values
            .checked_mul(key.k)
            .and_then(|v| v.checked_mul(count))
            .ok_or(CpuError::Overflow)?;
        let minimum_scratch = values
            .checked_mul(key.dtype.size_bytes())
            .and_then(|v| v.checked_mul(2))
            .ok_or(CpuError::Overflow)?;
        if &self.identity != expected
            || values == 0
            || key.k == 0
            || self.qualified_values != values
            || self.scalar_terms_bound != terms
            || terms > config.max_tuning_scalar_terms
            || self.trial_scratch_capacity_bytes < minimum_scratch
            || self.trial_scratch_capacity_bytes > config.max_trial_scratch_bytes
            || self.trials.len() != CANDIDATES.len()
        {
            return Err(invalid("stale or malformed persistent tuning record"));
        }
        let mut timings = Vec::with_capacity(CANDIDATES.len());
        for (i, trial) in self.trials.iter().enumerate() {
            if trial.algorithm != i || trial.samples_ns.len() != config.samples {
                return Err(invalid("malformed tuning trial order or sample count"));
            }
            let mut ordered = trial.samples_ns.clone();
            ordered.sort_unstable();
            let median = ordered[ordered.len() / 2];
            let p95 = ordered[(ordered.len() * 95).div_ceil(100) - 1];
            if median != trial.median_ns || p95 != trial.p95_ns {
                return Err(invalid("tuning sample statistics mismatch"));
            }
            timings.push(CandidateTiming {
                algorithm: CANDIDATES[i],
                samples_ns: trial.samples_ns.clone(),
                median_ns: median,
                p95_ns: p95,
            });
        }
        let selected = timings
            .iter()
            .min_by_key(|t| (t.median_ns, t.p95_ns))
            .expect("fixed nonempty")
            .algorithm;
        if index(selected)? != self.selected {
            return Err(invalid("tuning winner mismatch"));
        }
        Ok(ResidentTuneReport {
            key,
            selected,
            cache_hit: true,
            qualified_values: values,
            scalar_terms_bound: terms,
            trial_scratch_capacity_bytes: self.trial_scratch_capacity_bytes,
            candidates: timings,
        })
    }
}

fn read_record(
    path: &Path,
    identity: &Identity,
    key: ResidentTuneKey,
    config: ResidentTuneConfig,
) -> Result<Option<ResidentTuneReport>> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_err(e)),
    };
    if file.metadata().map_err(io_err)?.len() > MAX_RECORD_BYTES {
        return Err(invalid("oversized tuning record"));
    }
    let mut bytes = Vec::new();
    file.take(MAX_RECORD_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(io_err)?;
    if bytes.len() as u64 > MAX_RECORD_BYTES {
        return Err(invalid("oversized tuning record"));
    }
    let envelope: Envelope = serde_json::from_slice(&bytes)
        .map_err(|e| invalid(format!("invalid tuning record: {e}")))?;
    if sha(&encode(&envelope.record)?) != envelope.digest {
        return Err(invalid("persistent tuning record digest mismatch"));
    }
    Ok(Some(envelope.record.validate(identity, key, config)?))
}

struct PendingFile(PathBuf);
impl Drop for PendingFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn publish(dir: &Path, path: &Path, record: Record) -> Result<()> {
    let envelope = Envelope {
        digest: sha(&encode(&record)?),
        record,
    };
    let data = encode(&envelope)?;
    if data.len() as u64 > MAX_RECORD_BYTES {
        return Err(invalid("oversized tuning record"));
    }
    let mut attempts = 0;
    let (pending, mut file) = loop {
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".trial-{}-{seq}.tmp", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => break (PendingFile(tmp), file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempts < 16 => {
                attempts += 1
            }
            Err(e) => return Err(io_err(e)),
        }
    };
    file.write_all(&data).map_err(io_err)?;
    file.sync_all().map_err(io_err)?;
    drop(file);
    // Hard-link installation provides atomic no-replace publication on
    // same-filesystem NTFS and POSIX; concurrent writers cannot replace a
    // winner. Caller validates an existing record after publication.
    match fs::hard_link(&pending.0, path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(io_err(e)),
    }
    #[cfg(unix)]
    File::open(dir).and_then(|f| f.sync_all()).map_err(io_err)?;
    Ok(())
}

pub struct PersistentResidentTuner {
    directory: PathBuf,
    context: PersistentTuneContext,
    executable: String,
    implementation: String,
    config: ResidentTuneConfig,
    local: ResidentTuner,
}
impl PersistentResidentTuner {
    pub fn new(
        directory: impl AsRef<Path>,
        context: PersistentTuneContext,
        config: ResidentTuneConfig,
    ) -> Result<Self> {
        let local = ResidentTuner::new(config)?;
        fs::create_dir_all(directory.as_ref()).map_err(io_err)?;
        let executable = executable_sha()?;
        let implementation = sha([
            include_str!("resident_tune.rs"),
            include_str!("resident_blocked.rs"),
            include_str!("resident.rs"),
            include_str!("persistent_tune.rs"),
        ]
        .join("\n")
        .as_bytes());
        Ok(Self {
            directory: directory.as_ref().to_path_buf(),
            context,
            executable,
            implementation,
            config,
            local,
        })
    }
    pub fn update_context(&mut self, context: PersistentTuneContext) {
        if self.context != context {
            self.context = context;
            self.local.invalidate();
        }
    }
    pub fn select(
        &mut self,
        rhs: &ResidentRhs,
        m: usize,
        left: &[u8],
        range: Range<usize>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PersistentTuneOutcome> {
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        let current = CpuCapabilities::detect();
        let key = self.local.key(rhs, m, left, range.clone())?;
        if key.capabilities != current {
            self.local.invalidate();
        }
        let key = self.local.key(rhs, m, left, range.clone())?;
        let identity = Identity {
            format: FORMAT,
            executable: self.executable.clone(),
            implementation: self.implementation.clone(),
            arch: std::env::consts::ARCH.into(),
            os: std::env::consts::OS.into(),
            host: cpu_identity(),
            environment: self.context.environment.clone(),
            capabilities: format!("{current:?}"),
            config: [
                self.config.max_entries,
                self.config.max_tuning_scalar_terms,
                self.config.max_trial_scratch_bytes,
                self.config.warmups,
                self.config.samples,
            ],
            problem: format!("{key:?}"),
        };
        let sha_key = sha(&encode(&identity)?);
        let path = self.directory.join(format!("{sha_key}.json"));
        // Always validate disk state first: stale/corrupt records are not
        // masked by an in-memory cache. No unbounded directory scan.
        if let Some(report) = read_record(&path, &identity, key.clone(), self.config)? {
            return Ok(PersistentTuneOutcome {
                origin: PersistentTuneOrigin::Disk,
                report,
                sha_key,
            });
        }
        // A new on-disk key can arise from a host/context/config change even
        // with the same matrix shape. Do not reuse process-local timings.
        self.local.invalidate();
        let report = self.local.select(rhs, m, left, range, &mut cancelled)?;
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        let record = Record::from_report(identity.clone(), &report)?;
        publish(&self.directory, &path, record)?;
        let installed = read_record(&path, &identity, key, self.config)?
            .ok_or_else(|| invalid("tuning record disappeared after publication"))?;
        // Concurrent writers can legitimately choose different timings;
        // select the installed, independently validated winner consistently.
        let mut report = installed;
        report.cache_hit = false;
        Ok(PersistentTuneOutcome {
            origin: PersistentTuneOrigin::Measured,
            report,
            sha_key,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KernelPolicy;
    use aixr_core::DType;

    #[test]
    fn semantic_guards_reject_valid_checksum_with_altered_key_or_statistics() {
        let rhs = ResidentRhs::new(
            DType::F64,
            3,
            2,
            [1., 2., 3., 4., 5., 6.].into_iter(),
            4096,
            KernelPolicy::Scalar,
        )
        .unwrap();
        let lhs = [2f64, 4., 8.]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>();
        let config = ResidentTuneConfig {
            samples: 3,
            warmups: 0,
            ..Default::default()
        };
        let mut tuner = ResidentTuner::new(config).unwrap();
        let report = tuner.select(&rhs, 1, &lhs, 0..2, || false).unwrap();
        let identity = Identity {
            format: FORMAT,
            executable: "test-exe".into(),
            implementation: "test-impl".into(),
            arch: "test-arch".into(),
            os: "test-os".into(),
            host: "test-host".into(),
            environment: "test-driver".into(),
            capabilities: "test-caps".into(),
            config: [16, 100_000_000, 8 * 1024 * 1024, 0, 3],
            problem: "test-problem".into(),
        };
        let record = Record::from_report(identity.clone(), &report).unwrap();
        let serialized = encode(&record).unwrap();
        let original: Record = serde_json::from_slice(&serialized).unwrap();
        assert!(original
            .validate(&identity, report.key.clone(), config)
            .is_ok());
        for mutation in 0..8 {
            let mut altered: Record = serde_json::from_slice(&serialized).unwrap();
            match mutation {
                0 => altered.identity.host = "another-device".into(),
                1 => altered.identity.environment = "another-driver".into(),
                2 => altered.identity.implementation = "another-implementation".into(),
                3 => altered.trials[0].median_ns = altered.trials[0].median_ns.saturating_add(1),
                4 => altered.selected = (altered.selected + 1) % CANDIDATES.len(),
                5 => altered.trials[0].samples_ns.pop().map(|_| ()).unwrap(),
                6 => altered.trial_scratch_capacity_bytes = 0,
                _ => altered.scalar_terms_bound = 1,
            };
            // The attacker could update the integrity digest; validation
            // still rejects impossible/foreign metadata independently.
            let envelope = Envelope {
                digest: sha(&encode(&altered).unwrap()),
                record: altered,
            };
            assert_eq!(envelope.digest, sha(&encode(&envelope.record).unwrap()));
            assert!(envelope
                .record
                .validate(&identity, report.key.clone(), config)
                .is_err());
        }
    }
}
