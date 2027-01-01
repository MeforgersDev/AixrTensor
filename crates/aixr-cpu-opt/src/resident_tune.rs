//! Explicit correctness-gated resident kernel tuning.
//! In-memory profiles are not portable hardware claims.
//! All candidates execute on the same retained payload and caller data,
//! preallocated output, strict native rounding. A hit never runs trials.
use crate::{CpuCapabilities, CpuError, ResidentAlgorithm, ResidentRhs, ResolvedKernel, Result};
use aixr_core::DType;
use std::{collections::VecDeque, ops::Range, time::Instant};

pub(crate) const CANDIDATES: [ResidentAlgorithm; 6] = [
    ResidentAlgorithm::SingleRow,
    ResidentAlgorithm::MultiRow,
    ResidentAlgorithm::Blocked { block_k: 32 },
    ResidentAlgorithm::Blocked { block_k: 64 },
    ResidentAlgorithm::Blocked { block_k: 128 },
    ResidentAlgorithm::Blocked { block_k: 256 },
];

#[derive(Debug, Clone, Copy)]
pub struct ResidentTuneConfig {
    pub max_entries: usize,
    /// Maximum scalar products including independent oracle, conformance,
    /// warmups and all timed candidate invocations for one cache miss.
    pub max_tuning_scalar_terms: usize,
    /// Cap of two temporary output buffers including actual Vec capacities.
    pub max_trial_scratch_bytes: usize,
    pub warmups: usize,
    /// Odd number, 3..=15, median selection with deterministic tie break.
    pub samples: usize,
}

impl Default for ResidentTuneConfig {
    fn default() -> Self {
        Self {
            max_entries: 16,
            max_tuning_scalar_terms: 100_000_000,
            max_trial_scratch_bytes: 8 * 1024 * 1024,
            warmups: 1,
            samples: 5,
        }
    }
}

impl ResidentTuneConfig {
    pub fn validate(self) -> Result<()> {
        if !(1..=256).contains(&self.max_entries)
            || !(3..=15).contains(&self.samples)
            || self.samples.is_multiple_of(2)
            || self.warmups > 5
            || self.max_trial_scratch_bytes == 0
            || self.max_tuning_scalar_terms == 0
        {
            return Err(bad("resident tuner limits"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentTuneKey {
    pub dtype: DType,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub tile: Range<usize>,
    pub kernel: ResolvedKernel,
    pub capabilities: CpuCapabilities,
    /// Explicit strict numerical contract and layout revision.
    pub revision: u32,
}

#[derive(Debug, Clone)]
pub struct CandidateTiming {
    pub algorithm: ResidentAlgorithm,
    /// Raw timings in execution order for this candidate.
    pub samples_ns: Vec<u128>,
    pub median_ns: u128,
    pub p95_ns: u128,
}

#[derive(Debug, Clone)]
pub struct ResidentTuneReport {
    pub key: ResidentTuneKey,
    pub selected: ResidentAlgorithm,
    pub cache_hit: bool,
    pub qualified_values: usize,
    pub scalar_terms_bound: usize,
    pub trial_scratch_capacity_bytes: usize,
    pub candidates: Vec<CandidateTiming>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentTuneDecision {
    pub selected: ResidentAlgorithm,
    pub cache_hit: bool,
    pub trial_scratch_capacity_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidentTuneStats {
    pub hits: usize,
    pub misses: usize,
    pub evictions: usize,
    pub entries: usize,
}

pub struct ResidentTuner {
    capabilities: CpuCapabilities,
    config: ResidentTuneConfig,
    entries: VecDeque<ResidentTuneReport>,
    stats: ResidentTuneStats,
}

fn bad(s: &str) -> CpuError {
    CpuError::InvalidConfig(s.into())
}

fn mul(x: usize, y: usize) -> Result<usize> {
    x.checked_mul(y).ok_or(CpuError::Overflow)
}

fn add(x: usize, y: usize) -> Result<usize> {
    x.checked_add(y).ok_or(CpuError::Overflow)
}

fn reserve_bytes(count: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| CpuError::Allocation { elements: count })?;
    result.resize(count, 0);
    Ok(result)
}

fn compare(dt: DType, a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    macro_rules! check {
        ($t:ty,$size:literal) => {
            a.as_chunks::<$size>()
                .0
                .iter()
                .zip(b.as_chunks::<$size>().0)
                .all(|(a, b)| {
                    a == b || (<$t>::from_le_bytes(*a).is_nan() && <$t>::from_le_bytes(*b).is_nan())
                })
        };
    }
    match dt {
        DType::F32 => check!(f32, 4),
        DType::F64 => check!(f64, 8),
    }
}

impl ResidentTuner {
    pub fn new(config: ResidentTuneConfig) -> Result<Self> {
        config.validate()?;
        let mut entries = VecDeque::new();
        entries
            .try_reserve_exact(config.max_entries)
            .map_err(|_| CpuError::Allocation {
                elements: config.max_entries,
            })?;
        Ok(Self {
            capabilities: CpuCapabilities::detect(),
            config,
            entries,
            stats: ResidentTuneStats::default(),
        })
    }

    pub fn stats(&self) -> ResidentTuneStats {
        ResidentTuneStats {
            entries: self.entries.len(),
            ..self.stats
        }
    }

    pub fn profiles(&self) -> impl Iterator<Item = &ResidentTuneReport> {
        self.entries.iter()
    }

    /// Explicitly drop cached timing records when caller changes thermal,
    /// affinity, thread placement or other host conditions.
    pub fn invalidate(&mut self) {
        self.entries.clear();
        self.capabilities = CpuCapabilities::detect();
    }

    pub(crate) fn key(
        &self,
        rhs: &ResidentRhs,
        m: usize,
        left: &[u8],
        tile: Range<usize>,
    ) -> Result<ResidentTuneKey> {
        let [k, n] = rhs.shape();
        let key = ResidentTuneKey {
            dtype: rhs.dtype(),
            m,
            k,
            n,
            tile: tile.clone(),
            kernel: rhs.kernel(),
            capabilities: self.capabilities,
            revision: 1,
        };
        let values = tile
            .end
            .checked_sub(tile.start)
            .ok_or_else(|| bad("reversed tuning tile"))?;
        mul(values, rhs.dtype().size_bytes())?;
        if left.len() != mul(mul(m, k)?, rhs.dtype().size_bytes())? || tile.end > mul(m, n)? {
            return Err(bad("tuning input extent"));
        }
        Ok(key)
    }
    /// Hot path: hit returns the selected algorithm without allocating or
    /// cloning the stored raw timing series. Explicit profile retrieval
    /// remains available through select/profiles.
    pub fn select_algorithm(
        &mut self,
        rhs: &ResidentRhs,
        m: usize,
        left: &[u8],
        tile: Range<usize>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<ResidentTuneDecision> {
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        let key = self.key(rhs, m, left, tile.clone())?;
        if let Some(index) = self.entries.iter().position(|p| p.key == key) {
            let entry = self.entries.remove(index).expect("validated cache index");
            let selected = entry.selected;
            self.entries.push_back(entry);
            self.stats.hits = self.stats.hits.saturating_add(1);
            return Ok(ResidentTuneDecision {
                selected,
                cache_hit: true,
                trial_scratch_capacity_bytes: 0,
            });
        }
        let report = self.select(rhs, m, left, tile, &mut cancelled)?;
        Ok(ResidentTuneDecision {
            selected: report.selected,
            cache_hit: false,
            trial_scratch_capacity_bytes: report.trial_scratch_capacity_bytes,
        })
    }

    pub fn select(
        &mut self,
        rhs: &ResidentRhs,
        m: usize,
        left: &[u8],
        tile: Range<usize>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<ResidentTuneReport> {
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        let key = self.key(rhs, m, left, tile.clone())?;
        let values = tile.len();
        let bytes = mul(values, rhs.dtype().size_bytes())?;
        let k = key.k;
        if let Some(index) = self.entries.iter().position(|report| report.key == key) {
            let entry = self
                .entries
                .remove(index)
                .expect("position returned by same container");
            let report = ResidentTuneReport {
                cache_hit: true,
                ..entry.clone()
            };
            self.entries.push_back(entry);
            self.stats.hits = self.stats.hits.saturating_add(1);
            return Ok(report);
        }
        if values == 0 || k == 0 {
            return Err(bad("empty work cannot be meaningfully timed"));
        }
        // One independent scalar oracle, then one conformance and N warmups
        // and M measurements per candidate. No candidate reaches timer until
        // ALL have passed oracle comparison on this same input.
        let count = add(
            1,
            mul(
                CANDIDATES.len(),
                add(1, add(self.config.warmups, self.config.samples)?)?,
            )?,
        )?;
        let scalar_terms_bound = mul(mul(values, k)?, count)?;
        if scalar_terms_bound > self.config.max_tuning_scalar_terms
            || mul(bytes, 2)? > self.config.max_trial_scratch_bytes
        {
            return Err(bad("resident tuning work or scratch exceeds cap"));
        }
        let mut expected = reserve_bytes(bytes)?;
        let mut out = reserve_bytes(bytes)?;
        let scratch = add(expected.capacity(), out.capacity())?;
        if scratch > self.config.max_trial_scratch_bytes {
            return Err(bad("actual tuning scratch capacity exceeds cap"));
        }
        rhs.reference_tile(m, left, tile.clone(), &mut expected, &mut cancelled)?;
        for &algorithm in &CANDIDATES {
            out.fill(0xa5);
            rhs.multiply_tile_algorithm(
                m,
                left,
                tile.clone(),
                &mut out,
                &mut cancelled,
                algorithm,
            )?;
            if !compare(key.dtype, &out, &expected) {
                return Err(CpuError::InternalShape(format!(
                    "tuning candidate {algorithm:?} failed oracle"
                )));
            }
        }
        let mut records: Vec<CandidateTiming> = CANDIDATES
            .iter()
            .map(|&algorithm| CandidateTiming {
                algorithm,
                samples_ns: Vec::with_capacity(self.config.samples),
                median_ns: 0,
                p95_ns: 0,
            })
            .collect();
        // Alternate cyclic start for every round, avoiding a permanent
        // first/last warm-cache advantage for a given candidate.
        for _ in 0..self.config.warmups {
            for &algorithm in &CANDIDATES {
                out.fill(0xa5);
                rhs.multiply_tile_algorithm(
                    m,
                    left,
                    tile.clone(),
                    &mut out,
                    &mut cancelled,
                    algorithm,
                )?;
            }
        }
        for round in 0..self.config.samples {
            for offset in 0..CANDIDATES.len() {
                let index = (round + offset) % CANDIDATES.len();
                if cancelled() {
                    return Err(CpuError::Cancelled);
                }
                out.fill(0xa5);
                let start = Instant::now();
                std::hint::black_box(rhs.multiply_tile_algorithm(
                    m,
                    left,
                    tile.clone(),
                    &mut out,
                    &mut cancelled,
                    CANDIDATES[index],
                )?);
                records[index].samples_ns.push(start.elapsed().as_nanos());
                if !compare(key.dtype, &out, &expected) {
                    return Err(CpuError::InternalShape(
                        "timed candidate changed result".into(),
                    ));
                }
            }
        }
        for record in &mut records {
            let mut ordered = record.samples_ns.clone();
            ordered.sort_unstable();
            record.median_ns = ordered[ordered.len() / 2];
            record.p95_ns = ordered[(ordered.len() * 95).div_ceil(100) - 1];
        }
        let selected = records
            .iter()
            .min_by_key(|r| (r.median_ns, r.p95_ns))
            .expect("fixed nonempty candidates")
            .algorithm;
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        let report = ResidentTuneReport {
            key,
            selected,
            cache_hit: false,
            qualified_values: values,
            scalar_terms_bound,
            trial_scratch_capacity_bytes: scratch,
            candidates: records,
        };
        if self.entries.len() == self.config.max_entries {
            self.entries.pop_front();
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        self.entries.push_back(report.clone());
        self.stats.misses = self.stats.misses.saturating_add(1);
        Ok(report)
    }
}
