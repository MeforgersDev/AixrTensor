//! Native host worker partitions over immutable resident weights. Optional
//! Linux affinity is applied only to the newly created scoped workers,
//! never to the caller. Affinity is checked rather than inferred from CPU
//! count; inaccessible package/core/node metadata remains None.
use crate::{CpuError, Result, WeightLease, WeightLeft, WeightTileEvidence};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

fn bad(s: &str) -> CpuError {
    CpuError::InvalidConfig(s.into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(CpuError::Overflow)
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuLocation {
    pub logical_cpu: usize,
    pub package: Option<u32>,
    pub core: Option<u32>,
    pub numa_node: Option<u32>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    /// Current allowed affinity mask, not whole-machine CPU inventory.
    pub allowed: Vec<CpuLocation>,
}
impl CpuTopology {
    pub fn discover() -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let mask = linux::mask()?;
            let allowed = (0..libc::CPU_SETSIZE as usize)
                .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &mask) })
                .map(linux::location)
                .collect::<Vec<_>>();
            if allowed.is_empty() {
                return Err(bad("empty observed CPU affinity mask"));
            }
            Ok(Self { allowed })
        }
        #[cfg(not(target_os = "linux"))]
        Err(CpuError::UnsupportedKernel(
            "verified CPU affinity discovery is Linux-only".into(),
        ))
    }
}
/// Deterministic affinity planning over observed allowed CPU topology.
/// None/unknown metadata is rejected when a policy needs it; selecting
/// CPUs on a NUMA node does not claim physical memory-page placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyPolicy {
    FirstAllowed,
    DistinctPhysicalCores,
    NumaLocal { node: u32, distinct_cores: bool },
    SpreadNuma { distinct_cores: bool },
}
impl CpuTopology {
    pub fn select_workers(&self, workers: usize, policy: TopologyPolicy) -> Result<Vec<usize>> {
        use std::collections::{BTreeMap, BTreeSet, VecDeque};
        if !(1..=256).contains(&workers) || workers > self.allowed.len() {
            return Err(bad("topology worker count"));
        }
        let mut locations = self.allowed.iter().collect::<Vec<_>>();
        locations.sort_by_key(|c| c.logical_cpu);
        if locations
            .windows(2)
            .any(|w| w[0].logical_cpu == w[1].logical_cpu)
        {
            return Err(bad("duplicate observed logical CPU"));
        }
        let distinct = match policy {
            TopologyPolicy::DistinctPhysicalCores => true,
            TopologyPolicy::NumaLocal { distinct_cores, .. }
            | TopologyPolicy::SpreadNuma { distinct_cores } => distinct_cores,
            TopologyPolicy::FirstAllowed => false,
        };
        if let TopologyPolicy::NumaLocal { node, .. } = policy {
            locations.retain(|c| c.numa_node == Some(node));
        }
        if distinct {
            let mut cores = BTreeSet::new();
            let mut eligible = Vec::new();
            for c in locations {
                let package = c
                    .package
                    .ok_or_else(|| bad("physical CPU package metadata unavailable"))?;
                let core = c
                    .core
                    .ok_or_else(|| bad("physical CPU core metadata unavailable"))?;
                if cores.insert((package, core)) {
                    eligible.push(c);
                }
            }
            locations = eligible;
        }
        let ordered: Vec<usize> = if matches!(policy, TopologyPolicy::SpreadNuma { .. }) {
            let mut groups = BTreeMap::<u32, VecDeque<usize>>::new();
            for c in locations {
                let node = c
                    .numa_node
                    .ok_or_else(|| bad("NUMA node metadata unavailable"))?;
                groups.entry(node).or_default().push_back(c.logical_cpu);
            }
            let mut ordered = Vec::new();
            loop {
                let mut active = false;
                for group in groups.values_mut() {
                    if let Some(cpu) = group.pop_front() {
                        ordered.push(cpu);
                        active = true;
                    }
                }
                if !active {
                    break;
                }
            }
            ordered
        } else {
            locations.iter().map(|c| c.logical_cpu).collect()
        };
        if ordered.len() < workers {
            return Err(bad("topology policy lacks enough eligible CPUs"));
        }
        Ok(ordered.into_iter().take(workers).collect())
    }
    /// Refresh and verify CPU affinity when creating a runnable native plan.
    pub fn discover_placement(workers: usize, policy: TopologyPolicy) -> Result<WorkerPlacement> {
        Self::discover()?
            .select_workers(workers, policy)
            .map(WorkerPlacement::Pinned)
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{bad, CpuLocation, Result};
    use std::{fs, path::PathBuf};
    pub fn mask() -> Result<libc::cpu_set_t> {
        let mut mask = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
        // Safety: mask is properly initialized/aligned and exact cpu_set_t
        // bytes; pid 0 selects the current calling thread on Linux.
        let rc = unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&mask), &mut mask) };
        if rc != 0 {
            return Err(bad(&format!(
                "sched_getaffinity: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(mask)
    }
    pub fn location(cpu: usize) -> CpuLocation {
        let base = PathBuf::from(format!("/sys/devices/system/cpu/cpu{cpu}"));
        let number = |name: &str| {
            fs::read_to_string(base.join("topology").join(name))
                .ok()?
                .trim()
                .parse()
                .ok()
        };
        let numa_node = fs::read_dir(&base).ok().and_then(|dir| {
            dir.filter_map(|e| e.ok())
                .filter_map(|e| {
                    e.file_name()
                        .to_str()?
                        .strip_prefix("node")?
                        .parse::<u32>()
                        .ok()
                })
                .min()
        });
        CpuLocation {
            logical_cpu: cpu,
            package: number("physical_package_id"),
            core: number("core_id"),
            numa_node,
        }
    }
    pub fn pin(cpu: usize) -> Result<()> {
        if cpu >= libc::CPU_SETSIZE as usize {
            return Err(bad("CPU index outside affinity mask representation"));
        }
        let mut new = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
        unsafe { libc::CPU_SET(cpu, &mut new) };
        // Safety: change only the fresh worker's own affinity mask.
        if unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&new), &new) } != 0 {
            return Err(bad(&format!(
                "sched_setaffinity: {}",
                std::io::Error::last_os_error()
            )));
        }
        let observed = mask()?;
        if !unsafe { libc::CPU_ISSET(cpu, &observed) } || unsafe { libc::CPU_COUNT(&observed) } != 1
        {
            return Err(bad("worker affinity verification failed"));
        }
        Ok(())
    }
    pub fn current() -> Option<usize> {
        let cpu = unsafe { libc::sched_getcpu() };
        usize::try_from(cpu).ok()
    }
}
#[derive(Debug, Clone)]
pub enum WorkerPlacement {
    /// Portable scoped threads, OS chooses CPU.
    Unpinned,
    /// One explicit allowed CPU per requested worker; duplicate CPU IDs
    /// disallowed, no policy silently changes caller-requested placement.
    Pinned(Vec<usize>),
}
#[derive(Debug, Clone)]
pub struct ResidentParallelConfig {
    pub workers: usize,
    pub placement: WorkerPlacement,
    pub max_output_bytes: usize,
    pub max_work_terms: usize,
    /// Maximum disjoint caller output range owned by a worker, in bytes.
    /// This is not stack size, RSS, or virtual-memory quota.
    pub max_worker_output_bytes: usize,
}
impl Default for ResidentParallelConfig {
    fn default() -> Self {
        Self {
            workers: 1,
            placement: WorkerPlacement::Unpinned,
            max_output_bytes: 128 * 1024 * 1024,
            max_work_terms: 1_000_000_000,
            max_worker_output_bytes: 128 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerEvidence {
    pub first_row: usize,
    pub end_row: usize,
    pub output_bytes: usize,
    pub pinned_cpu: Option<usize>,
    pub observed_cpu: Option<usize>,
    pub tile: WeightTileEvidence,
}
#[derive(Debug)]
pub struct ResidentParallelRun {
    pub bytes: Vec<u8>,
    pub workers: Vec<WorkerEvidence>,
    pub elapsed_ns: u128,
    pub output_capacity_bytes: usize,
    pub retained_rhs_bytes: usize,
    pub dense_conversion_bytes: usize,
}
pub(crate) fn observe() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        linux::current()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}
/// Revalidate only the live affinity mask at dispatch admission. Full
/// package/core/node discovery is separate and never inferred from CPU IDs.
pub(crate) fn validate_allowed(ids: &[usize], workers: usize) -> Result<()> {
    if ids.len() != workers {
        return Err(bad("one CPU per requested worker"));
    }
    #[cfg(target_os = "linux")]
    {
        let mask = linux::mask()?;
        let mut seen = std::collections::BTreeSet::new();
        for &cpu in ids {
            if cpu >= libc::CPU_SETSIZE as usize
                || !seen.insert(cpu)
                || !unsafe { libc::CPU_ISSET(cpu, &mask) }
            {
                return Err(bad("worker CPU disallowed or duplicated"));
            }
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    Err(CpuError::UnsupportedKernel(
        "worker pinning requires Linux".into(),
    ))
}
pub(crate) fn pin(cpu: usize) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        linux::pin(cpu)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu;
        Err(CpuError::UnsupportedKernel(
            "worker pinning requires Linux".into(),
        ))
    }
}
impl WeightLease {
    /// Real disjoint row partitions, one scoped thread per selected stream.
    /// Validate all admission bounds before spawning, cancel cooperatively,
    /// join all workers before returning and never publish partially
    /// computed output on failure. No nested thread pool or split-K.
    pub fn multiply_parallel(
        &self,
        m: usize,
        left: WeightLeft<'_>,
        config: ResidentParallelConfig,
        cancel: &AtomicBool,
    ) -> Result<ResidentParallelRun> {
        if config.workers == 0 || config.workers > 256 {
            return Err(bad("parallel worker count must be 1..=256"));
        }
        let [k, n] = self.shape();
        let count = mul(m, n)?;
        let size = self.output_dtype().size_bytes();
        let output_bytes = mul(count, size)?;
        let terms = mul(count, add(k, 1)?)?;
        if output_bytes > config.max_output_bytes || terms > config.max_work_terms {
            return Err(bad("parallel output/work cap"));
        }
        // Validate input representation even when m or n is zero.
        let mut none = [];
        self.multiply_tile(m, left, 0..0, &mut none, || cancel.load(Ordering::Acquire))?;
        let cpus = match &config.placement {
            WorkerPlacement::Unpinned => None,
            WorkerPlacement::Pinned(ids) => {
                if ids.len() != config.workers {
                    return Err(bad("one affinity CPU per requested worker"));
                }
                let top = CpuTopology::discover()?;
                let mut unique = std::collections::BTreeSet::new();
                if ids
                    .iter()
                    .any(|x| !unique.insert(*x) || !top.allowed.iter().any(|c| c.logical_cpu == *x))
                {
                    return Err(bad("duplicate or disallowed worker affinity"));
                }
                Some(ids.as_slice())
            }
        };
        let streams = if count == 0 { 0 } else { config.workers.min(m) };
        let widest_rows = if streams == 0 { 0 } else { m.div_ceil(streams) };
        if mul(mul(widest_rows, n)?, size)? > config.max_worker_output_bytes {
            return Err(bad("parallel per-stream output cap"));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(CpuError::Cancelled);
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(output_bytes)
            .map_err(|_| CpuError::Allocation {
                elements: output_bytes,
            })?;
        if output.capacity() > config.max_output_bytes {
            return Err(bad("parallel actual output capacity cap"));
        }
        output.resize(output_bytes, 0);
        let start = Instant::now();
        let abort = AtomicBool::new(false);
        let stopped = || cancel.load(Ordering::Acquire) || abort.load(Ordering::Acquire);
        let workers = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            let mut remaining = output.as_mut_slice();
            let mut row = 0;
            let mut spawn_failure = None;
            for i in 0..streams {
                let rows = m / streams + usize::from(i < m % streams);
                let first = row;
                let end = first + rows;
                row = end;
                let bytes = rows * n * size;
                let (tile, rest) = remaining.split_at_mut(bytes);
                remaining = rest;
                let assigned = cpus.map(|ids| ids[i]);
                let abort_ref = &abort;
                let stopped_ref = &stopped;
                let job = std::thread::Builder::new()
                    .name(format!("aixr-resident-{i}"))
                    .spawn_scoped(scope, move || {
                        let r = (|| {
                            if let Some(cpu) = assigned {
                                pin(cpu)?;
                            }
                            if stopped_ref() {
                                return Err(CpuError::Cancelled);
                            }
                            let evidence =
                                self.multiply_tile(m, left, first * n..end * n, tile, stopped_ref)?;
                            let observed = observe();
                            if assigned.is_some() && assigned != observed {
                                return Err(bad(
                                    "worker execution CPU did not match verified affinity",
                                ));
                            }
                            Ok(WorkerEvidence {
                                first_row: first,
                                end_row: end,
                                output_bytes: bytes,
                                pinned_cpu: assigned,
                                observed_cpu: observed,
                                tile: evidence,
                            })
                        })();
                        if r.is_err() {
                            abort_ref.store(true, Ordering::Release)
                        }
                        r
                    });
                match job {
                    Ok(j) => joins.push(j),
                    Err(e) => {
                        abort.store(true, Ordering::Release);
                        spawn_failure = Some(CpuError::WorkerSpawn(e.to_string()));
                        break;
                    }
                }
            }
            let mut outcome = Vec::with_capacity(joins.len());
            let mut failure = spawn_failure;
            for j in joins {
                match j.join() {
                    Ok(Ok(w)) => outcome.push(w),
                    Ok(Err(e)) => {
                        if failure.is_none()
                            || (matches!(failure, Some(CpuError::Cancelled))
                                && !matches!(e, CpuError::Cancelled))
                        {
                            failure = Some(e)
                        }
                    }
                    Err(_) => {
                        abort.store(true, Ordering::Release);
                        failure = Some(CpuError::WorkerPanic)
                    }
                }
            }
            if let Some(e) = failure {
                Err(e)
            } else {
                Ok(outcome)
            }
        })?;
        if cancel.load(Ordering::Acquire) {
            return Err(CpuError::Cancelled);
        }
        let dense_conversion_bytes = workers
            .iter()
            .try_fold(0, |a, w| add(a, w.tile.dense_conversion_bytes))?;
        Ok(ResidentParallelRun {
            output_capacity_bytes: output.capacity(),
            bytes: output,
            workers,
            elapsed_ns: start.elapsed().as_nanos(),
            retained_rhs_bytes: self.capacity_bytes(),
            dense_conversion_bytes,
        })
    }
}
