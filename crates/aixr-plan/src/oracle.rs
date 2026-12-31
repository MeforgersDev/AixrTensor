//! Independent bounded exhaustive mathematical oracle for small planning graphs.
//! Enumerates topological task orders, placements, route choices, and known finite
//! release-time delays. It does not call the greedy scheduler or its interval sweep.
//! Exact within this discrete serial-copy model, not a physical device benchmark.
use crate::memory::{aligned_bytes, Interval, MemoryClass};
use crate::schedule::{unique_inputs, Graph, GraphIndex, PlanOptions, Task};
use crate::topology::{Route, Topology};
use crate::{checked_add, DeviceId, Error, Result, TaskId, ValueId};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OracleLimits {
    pub max_tasks: usize,
    pub max_states: u64,
}
impl Default for OracleLimits {
    fn default() -> Self {
        Self {
            max_tasks: 7,
            max_states: 100_000,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleStep {
    pub task: TaskId,
    pub device: DeviceId,
    pub kernel_start_ns: u64,
    pub finish_ns: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OraclePlan {
    pub steps: Vec<OracleStep>,
    pub makespan_ns: u64,
    pub transfer_bytes: u64,
    pub explored_states: u64,
}
impl OraclePlan {
    pub fn objective(&self) -> (u64, u64) {
        (self.makespan_ns, self.transfer_bytes)
    }
}
#[derive(Clone, Copy)]
struct Location {
    device: DeviceId,
    bytes: u64,
    finish: u64,
    last: u64,
    allocation: usize,
}
#[derive(Clone)]
struct OState {
    allocated: Vec<(DeviceId, Interval)>,
    whereis: BTreeMap<ValueId, Location>,
    outstanding: BTreeMap<ValueId, usize>,
    done: BTreeSet<TaskId>,
    queues: BTreeMap<DeviceId, u64>,
    copy: u64,
    steps: Vec<OracleStep>,
    finish: u64,
    traffic: u64,
}
fn append(
    s: &mut OState,
    device: DeviceId,
    start: u64,
    end: Option<u64>,
    bytes: u64,
    class: MemoryClass,
) -> usize {
    let idx = s.allocated.len();
    s.allocated.push((
        device,
        Interval {
            start,
            end,
            bytes,
            class,
        },
    ));
    idx
}
/// Independent brute-force memory check: evaluate every allocation start, not incremental deltas.
fn fits(s: &OState, t: &Topology) -> Result<bool> {
    for (dev, interval) in &s.allocated {
        let at = interval.start;
        let (mut total, mut staging) = (0u128, 0u128);
        for (d, a) in &s.allocated {
            if d == dev && a.start <= at && a.end.is_none_or(|end| at < end) {
                total = total
                    .checked_add(u128::from(a.bytes))
                    .ok_or(Error::Overflow)?;
                if a.class == MemoryClass::Staging {
                    staging = staging
                        .checked_add(u128::from(a.bytes))
                        .ok_or(Error::Overflow)?;
                }
            }
        }
        let d = t.device(*dev)?;
        if total > u128::from(d.memory_budget) || staging > u128::from(d.staging_budget) {
            return Ok(false);
        }
    }
    Ok(true)
}
fn initial(g: &Graph, index: &GraphIndex, t: &Topology) -> Result<OState> {
    let mut s = OState {
        allocated: Vec::new(),
        whereis: BTreeMap::new(),
        outstanding: index.uses.clone(),
        done: BTreeSet::new(),
        queues: t.devices().map(|d| (d.id, d.queue_busy_until_ns)).collect(),
        copy: 0,
        steps: Vec::new(),
        finish: 0,
        traffic: 0,
    };
    for x in &g.inputs {
        let retained = g.retain.contains(&x.id) || index.uses.get(&x.id).copied().unwrap_or(0) > 0;
        let slot = append(
            &mut s,
            x.device,
            0,
            (!retained).then_some(0),
            aligned_bytes(x.bytes, t.device(x.device)?.allocation_alignment)?,
            MemoryClass::Resident,
        );
        s.whereis.insert(
            x.id,
            Location {
                device: x.device,
                bytes: x.bytes,
                finish: 0,
                last: 0,
                allocation: slot,
            },
        );
    }
    Ok(s)
}
fn route_combinations(
    s: &OState,
    t: &Topology,
    task: &Task,
    dev: DeviceId,
    opts: PlanOptions,
) -> Result<Vec<Vec<(ValueId, Route)>>> {
    let mut all = vec![vec![]];
    for id in unique_inputs(task) {
        let src = &s.whereis[&id];
        if src.device == dev {
            continue;
        }
        let choices = t.routes(src.device, dev, src.bytes, opts.policy)?;
        let count = all
            .len()
            .checked_mul(choices.len())
            .ok_or(Error::Overflow)?;
        if count > opts.route_combination_limit {
            return Err(Error::Unsupported(
                "oracle route search limit exceeded".into(),
            ));
        }
        let mut next = Vec::with_capacity(count);
        for partial in all {
            for r in &choices {
                let mut xs = partial.clone();
                xs.push((id, r.clone()));
                next.push(xs);
            }
        }
        all = next;
    }
    Ok(all)
}
#[allow(clippy::too_many_arguments)]
fn replay_one(
    s: &OState,
    g: &Graph,
    t: &Topology,
    task: &Task,
    dev: DeviceId,
    opts: PlanOptions,
    route_set: &[(ValueId, Route)],
    delay: u64,
) -> Result<Option<OState>> {
    let profile = t.device(dev)?;
    let kp = &profile.kernels[&task.kernel];
    let kernel_time = checked_add(kp.duration(opts.timing), kp.conversion_ns)?;
    if kernel_time == 0 {
        return Err(Error::Invalid("zero-duration kernel".into()));
    }
    let mut next = s.clone();
    let mut start = next.queues[&dev].max(delay);
    let inputs = unique_inputs(task);
    for id in &inputs {
        start = start.max(next.whereis[id].finish);
    }
    let mut arrived = BTreeMap::new();
    let mut incoming = Vec::new();
    for (id, route) in route_set {
        let begin = start.max(next.copy);
        let mut end = begin;
        // Independently sum each route hop rather than using the aggregate.
        for leg in &route.hops {
            end = checked_add(end, leg.predicted_ns)?;
        }
        if !route.hops.is_empty() {
            next.copy = end;
        }
        if let Some(host) = route.staging {
            append(
                &mut next,
                host,
                begin,
                Some(end),
                aligned_bytes(route.payload_bytes, t.device(host)?.allocation_alignment)?,
                MemoryClass::Staging,
            );
        }
        incoming.push((
            begin,
            aligned_bytes(route.payload_bytes, profile.allocation_alignment)?,
        ));
        arrived.insert(*id, end);
        for _ in &route.hops {
            next.traffic = checked_add(next.traffic, route.payload_bytes)?;
        }
        start = end;
    }
    let end = checked_add(start, kernel_time)?;
    for (begin, size) in incoming {
        append(
            &mut next,
            dev,
            begin,
            Some(end),
            size,
            MemoryClass::Resident,
        );
    }
    append(
        &mut next,
        dev,
        start,
        Some(end),
        aligned_bytes(kp.scratch_bytes, profile.allocation_alignment)?,
        MemoryClass::Scratch,
    );
    for id in inputs {
        let loc = next.whereis.get_mut(&id).unwrap();
        loc.last = loc.last.max(arrived.get(&id).copied().unwrap_or(end));
        let count = next.outstanding.get_mut(&id).unwrap();
        *count -= 1;
        if *count == 0 && !g.retain.contains(&id) {
            next.allocated[loc.allocation].1.end = Some(loc.last);
        }
    }
    let retained = g.retain.contains(&task.output)
        || next.outstanding.get(&task.output).copied().unwrap_or(0) > 0;
    let slot = append(
        &mut next,
        dev,
        start,
        (!retained).then_some(end),
        aligned_bytes(task.output_bytes, profile.allocation_alignment)?,
        MemoryClass::Resident,
    );
    next.whereis.insert(
        task.output,
        Location {
            device: dev,
            bytes: task.output_bytes,
            finish: end,
            last: end,
            allocation: slot,
        },
    );
    if !fits(&next, t)? {
        return Ok(None);
    }
    next.queues.insert(dev, end);
    next.finish = next.finish.max(end);
    next.done.insert(task.id);
    next.steps.push(OracleStep {
        task: task.id,
        device: dev,
        kernel_start_ns: start,
        finish_ns: end,
    });
    Ok(Some(next))
}
struct Search<'a> {
    g: &'a Graph,
    t: &'a Topology,
    index: &'a GraphIndex,
    opts: PlanOptions,
    limits: OracleLimits,
    visited: u64,
    best: Option<OraclePlan>,
}
impl Search<'_> {
    fn visit(&mut self, s: OState) -> Result<()> {
        self.visited = checked_add(self.visited, 1)?;
        if self.visited > self.limits.max_states {
            return Err(Error::Unsupported(
                "oracle state limit exceeded; result is not exhaustive".into(),
            ));
        }
        if self
            .best
            .as_ref()
            .is_some_and(|b| (s.finish, s.traffic) > b.objective())
        {
            return Ok(());
        }
        if s.done.len() == self.index.tasks.len() {
            if self
                .best
                .as_ref()
                .is_none_or(|b| (s.finish, s.traffic) < b.objective())
            {
                self.best = Some(OraclePlan {
                    steps: s.steps,
                    makespan_ns: s.finish,
                    transfer_bytes: s.traffic,
                    explored_states: 0,
                });
            }
            return Ok(());
        }
        let mut delays = BTreeSet::from([0]);
        delays.extend(s.allocated.iter().filter_map(|(_, i)| i.end));
        for task in self.index.tasks.values() {
            if s.done.contains(&task.id) || !task.inputs.iter().all(|i| s.whereis.contains_key(i)) {
                continue;
            }
            for device in self.t.devices() {
                if !task.permitted_devices.is_empty()
                    && !task.permitted_devices.contains(&device.id)
                {
                    continue;
                }
                let Some(k) = device.kernels.get(&task.kernel) else {
                    continue;
                };
                if !self.opts.policy.accepts(&k.evidence, &device.fingerprint) {
                    continue;
                }
                let routes = match route_combinations(&s, self.t, task, device.id, self.opts) {
                    Ok(r) => r,
                    Err(Error::NoRoute { .. }) => continue,
                    Err(e) => return Err(e),
                };
                for route_set in routes {
                    // Equal delay values may imply the same start; suppress duplicate children.
                    let mut seen = BTreeSet::new();
                    for delay in &delays {
                        if let Some(next) = replay_one(
                            &s, self.g, self.t, task, device.id, self.opts, &route_set, *delay,
                        )? {
                            let step = next.steps.last().unwrap();
                            if seen.insert((step.kernel_start_ns, step.finish_ns, next.copy)) {
                                self.visit(next)?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
pub fn exhaustive(
    g: &Graph,
    t: &Topology,
    opts: PlanOptions,
    limits: OracleLimits,
) -> Result<Option<OraclePlan>> {
    if g.tasks.len() > limits.max_tasks
        || limits.max_states == 0
        || opts.route_combination_limit == 0
    {
        return Err(Error::Unsupported("oracle limits exclude graph".into()));
    }
    let index = g.validate(t)?;
    let initial = initial(g, &index, t)?;
    if !fits(&initial, t)? {
        return Ok(None);
    }
    let mut search = Search {
        g,
        t,
        index: &index,
        opts,
        limits,
        visited: 0,
        best: None,
    };
    search.visit(initial)?;
    if let Some(p) = &mut search.best {
        p.explored_states = search.visited;
    }
    Ok(search.best)
}
