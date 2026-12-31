//! Deterministic dependency-aware placement over finite time/byte profiles.
//! This is an analytical model; no execution, physical allocation, or performance claims.
use crate::memory::{aligned_bytes, interval_peak, Interval, IntervalPeak, MemoryClass};
use crate::topology::{KernelKey, ProfilePolicy, Route, Timing, Topology};
use crate::{checked_add, DeviceId, Error, Result, TaskId, ValueId};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    pub id: ValueId,
    pub bytes: u64,
    pub device: DeviceId,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Task {
    pub id: TaskId,
    pub kernel: KernelKey,
    pub inputs: Vec<ValueId>,
    pub output: ValueId,
    pub output_bytes: u64,
    /// Empty means any supporting device. Unlike dtype/layout compatibility, placement limits are explicit.
    pub permitted_devices: BTreeSet<DeviceId>,
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Graph {
    pub inputs: Vec<Input>,
    pub tasks: Vec<Task>,
    /// Explicit output/backward-save retention until plan end/beyond.
    pub retain: BTreeSet<ValueId>,
}
#[derive(Debug, Clone)]
pub struct GraphIndex {
    pub(crate) tasks: BTreeMap<TaskId, Task>,
    pub(crate) producer: BTreeMap<ValueId, Option<TaskId>>,
    pub(crate) uses: BTreeMap<ValueId, usize>,
    pub order: Vec<TaskId>,
}
impl Graph {
    pub fn validate(&self, t: &Topology) -> Result<GraphIndex> {
        let mut producer = BTreeMap::new();
        let mut tasks = BTreeMap::new();
        let mut uses = BTreeMap::<ValueId, usize>::new();
        for i in &self.inputs {
            t.device(i.device)?;
            if producer.insert(i.id, None).is_some() {
                return Err(Error::Invalid("duplicate input value".into()));
            }
        }
        for task in &self.tasks {
            if tasks.insert(task.id, task.clone()).is_some() {
                return Err(Error::Invalid("duplicate task id".into()));
            }
            if producer.insert(task.output, Some(task.id)).is_some() {
                return Err(Error::Invalid("duplicate graph value".into()));
            }
            for &d in &task.permitted_devices {
                t.device(d)?;
            }
        }
        for v in &self.retain {
            if !producer.contains_key(v) {
                return Err(Error::Invalid("unknown retained value".into()));
            }
        }
        let mut dependencies = BTreeMap::<TaskId, BTreeSet<TaskId>>::new();
        for task in tasks.values() {
            let mut deps = BTreeSet::new();
            for v in unique_inputs(task) {
                let p = producer
                    .get(&v)
                    .ok_or_else(|| Error::Invalid(format!("unknown value {v:?}")))?;
                if let Some(p) = p {
                    deps.insert(*p);
                }
                let n = uses.entry(v).or_default();
                *n = n.checked_add(1).ok_or(Error::Overflow)?;
            }
            dependencies.insert(task.id, deps);
        }
        let mut order = Vec::new();
        let mut done = BTreeSet::new();
        while order.len() < tasks.len() {
            let Some(id) = dependencies.iter().find_map(|(&id, deps)| {
                (!done.contains(&id) && deps.is_subset(&done)).then_some(id)
            }) else {
                return Err(Error::Invalid("graph contains dependency cycle".into()));
            };
            order.push(id);
            done.insert(id);
        }
        Ok(GraphIndex {
            tasks,
            producer,
            uses,
            order,
        })
    }
}
pub(crate) fn unique_inputs(task: &Task) -> BTreeSet<ValueId> {
    task.inputs.iter().copied().collect()
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanOptions {
    pub policy: ProfilePolicy,
    pub timing: Timing,
    /// Maximum Cartesian route combinations considered per task/device. Explicit bound.
    pub route_combination_limit: usize,
}
impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            policy: ProfilePolicy::AllowSynthetic,
            timing: Timing::WarmP50,
            route_combination_limit: 256,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementPolicy {
    EarliestFinish,
    ComputeOnly,
    RoundRobin,
    Fixed(DeviceId),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimateKind {
    ProfileBased,
    SyntheticPermitted,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTransfer {
    pub value: ValueId,
    pub route: Route,
    pub start_ns: u64,
    pub finish_ns: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateSummary {
    pub finish_ns: u64,
    pub kernel_start_ns: u64,
    pub kernel_ns: u64,
    pub conversion_ns: u64,
    pub queue_wait_ns: u64,
    pub transfer_ns: u64,
    pub transfer_bytes: u64,
    pub peak: IntervalPeak,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AlternativeOutcome {
    Eligible(CandidateSummary),
    Rejected(Error),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alternative {
    pub device: DeviceId,
    pub outcome: AlternativeOutcome,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub task: TaskId,
    pub device: DeviceId,
    pub output: ValueId,
    pub device_fingerprint: String,
    pub estimate: CandidateSummary,
    pub transfers: Vec<PlannedTransfer>,
    pub alternatives: Vec<Alternative>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub estimate_kind: EstimateKind,
    pub placement_policy: PlacementPolicy,
    pub steps: Vec<Step>,
    pub makespan_ns: u64,
    /// Payload counted once for each physical/logical route hop.
    pub transfer_bytes: u64,
    pub peak_memory: BTreeMap<DeviceId, IntervalPeak>,
    /// Historical origin/production device for each value; use retained_values for live outputs.
    pub resident_devices: BTreeMap<ValueId, DeviceId>,
    pub retained_values: BTreeMap<ValueId, DeviceId>,
}
impl Plan {
    pub fn objective(&self) -> (u64, u64) {
        (self.makespan_ns, self.transfer_bytes)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanFailure {
    Invalid(Error),
    NoFeasibleReadyTask {
        alternatives: BTreeMap<TaskId, Vec<Alternative>>,
        scheduled: Vec<TaskId>,
    },
}
impl std::fmt::Display for PlanFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(e) => write!(f, "{e}"),
            Self::NoFeasibleReadyTask { alternatives, .. } => {
                write!(f, "no feasible ready task: {alternatives:?}")
            }
        }
    }
}
impl std::error::Error for PlanFailure {}
impl From<Error> for PlanFailure {
    fn from(e: Error) -> Self {
        Self::Invalid(e)
    }
}
pub type PlanResult<T> = std::result::Result<T, PlanFailure>;

#[derive(Debug, Clone)]
struct Residency {
    device: DeviceId,
    bytes: u64,
    ready: u64,
    slot: usize,
    last_use: u64,
}
#[derive(Debug, Clone)]
pub(crate) struct State {
    intervals: BTreeMap<DeviceId, Vec<Interval>>,
    values: BTreeMap<ValueId, Residency>,
    queue: BTreeMap<DeviceId, u64>,
    copy_until: u64,
    remaining: BTreeMap<ValueId, usize>,
    done: BTreeSet<TaskId>,
    steps: Vec<Step>,
    traffic: u64,
    makespan: u64,
}
#[derive(Debug)]
pub(crate) struct Candidate {
    state: State,
    step: Step,
}
fn add_interval(state: &mut State, device: DeviceId, i: Interval) -> Result<usize> {
    let v = state
        .intervals
        .get_mut(&device)
        .ok_or(Error::MissingDevice(device))?;
    let idx = v.len();
    v.push(i);
    Ok(idx)
}
fn budget_check(t: &Topology, s: &State) -> Result<BTreeMap<DeviceId, IntervalPeak>> {
    let mut peaks = BTreeMap::new();
    for (d, intervals) in &s.intervals {
        let p = interval_peak(intervals)?;
        let profile = t.device(*d)?;
        if p.total > profile.memory_budget {
            return Err(Error::OutOfBudget {
                device: *d,
                requested: p.total,
                available: profile.memory_budget,
            });
        }
        if p.staging > profile.staging_budget {
            return Err(Error::OutOfBudget {
                device: *d,
                requested: p.staging,
                available: profile.staging_budget,
            });
        }
        peaks.insert(*d, p);
    }
    Ok(peaks)
}
impl State {
    pub(crate) fn new(graph: &Graph, index: &GraphIndex, t: &Topology) -> Result<Self> {
        let mut s = Self {
            intervals: t.devices().map(|d| (d.id, Vec::new())).collect(),
            values: BTreeMap::new(),
            queue: t.devices().map(|d| (d.id, d.queue_busy_until_ns)).collect(),
            copy_until: 0,
            remaining: index.uses.clone(),
            done: BTreeSet::new(),
            steps: Vec::new(),
            traffic: 0,
            makespan: 0,
        };
        for input in &graph.inputs {
            let d = t.device(input.device)?;
            let bytes = aligned_bytes(input.bytes, d.allocation_alignment)?;
            let end = if graph.retain.contains(&input.id)
                || s.remaining.get(&input.id).copied().unwrap_or(0) > 0
            {
                None
            } else {
                Some(0)
            };
            let slot = add_interval(
                &mut s,
                input.device,
                Interval {
                    start: 0,
                    end,
                    bytes,
                    class: MemoryClass::Resident,
                },
            )?;
            s.values.insert(
                input.id,
                Residency {
                    device: input.device,
                    bytes: input.bytes,
                    slot,
                    ready: 0,
                    last_use: 0,
                },
            );
        }
        budget_check(t, &s)?;
        Ok(s)
    }
    pub(crate) fn ready(&self, index: &GraphIndex) -> Vec<TaskId> {
        index
            .tasks
            .values()
            .filter(|task| {
                !self.done.contains(&task.id)
                    && task.inputs.iter().all(|v| {
                        index
                            .producer
                            .get(v)
                            .and_then(|p| *p)
                            .is_none_or(|p| self.done.contains(&p))
                    })
            })
            .map(|task| task.id)
            .collect()
    }
    fn need_delay_points(&self) -> BTreeSet<u64> {
        let mut points = BTreeSet::from([0]);
        for i in self.intervals.values().flatten() {
            if let Some(e) = i.end {
                points.insert(e);
            }
        }
        points
    }
    pub(crate) fn evaluate(
        &self,
        graph: &Graph,
        t: &Topology,
        task: &Task,
        device: DeviceId,
        opts: PlanOptions,
    ) -> Result<Candidate> {
        let d = t.device(device)?;
        if !task.permitted_devices.is_empty() && !task.permitted_devices.contains(&device) {
            return Err(Error::Unsupported(
                "excluded by task placement constraints".into(),
            ));
        }
        let kernel = d.kernels.get(&task.kernel).ok_or_else(|| {
            Error::Unsupported(format!("missing exact kernel profile {:?}", task.kernel))
        })?;
        if !opts.policy.accepts(&kernel.evidence, &d.fingerprint) {
            return Err(Error::Unsupported(
                "kernel profile lacks accepted provenance or is stale".into(),
            ));
        }
        let total_kernel = checked_add(kernel.duration(opts.timing), kernel.conversion_ns)?;
        if total_kernel == 0 {
            return Err(Error::Invalid(
                "zero-duration kernel would bypass lifetime accounting".into(),
            ));
        }
        if opts.route_combination_limit == 0 {
            return Err(Error::Invalid("zero route combination limit".into()));
        }
        let mut routes: Vec<(ValueId, Vec<Route>)> = Vec::new();
        let mut comb = 1usize;
        for v in unique_inputs(task) {
            let r = self
                .values
                .get(&v)
                .ok_or_else(|| Error::Invalid("input not yet ready".into()))?;
            if r.device != device {
                let rs = t.routes(r.device, device, r.bytes, opts.policy)?;
                comb = comb.checked_mul(rs.len()).ok_or(Error::Overflow)?;
                if comb > opts.route_combination_limit {
                    return Err(Error::Unsupported("route search limit exceeded".into()));
                }
                routes.push((v, rs));
            }
        }
        let mut best: Option<Candidate> = None;
        let mut first_error = None;
        for n in 0..comb {
            let mut idx = n;
            let mut selected = Vec::new();
            for (v, rs) in &routes {
                selected.push((*v, rs[idx % rs.len()].clone()));
                idx /= rs.len();
            }
            for delay in self.need_delay_points() {
                match self.placement(graph, t, task, device, opts, &selected, delay) {
                    Ok(c) => {
                        let key = |c: &Candidate| {
                            (
                                c.step.estimate.finish_ns,
                                c.step.estimate.transfer_bytes,
                                c.step.estimate.kernel_start_ns,
                                c.step.device,
                            )
                        };
                        if best.as_ref().is_none_or(|b| key(&c) < key(b)) {
                            best = Some(c);
                        }
                        // Later delay can never improve this same route's earliest finish.
                        break;
                    }
                    Err(e) => {
                        if first_error.is_none() {
                            first_error = Some(e);
                        }
                    }
                }
            }
        }
        best.ok_or_else(|| {
            first_error.unwrap_or_else(|| Error::Unsupported("no viable placement".into()))
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn placement(
        &self,
        graph: &Graph,
        t: &Topology,
        task: &Task,
        device: DeviceId,
        opts: PlanOptions,
        routes: &[(ValueId, Route)],
        delay: u64,
    ) -> Result<Candidate> {
        let d = t.device(device)?;
        let kernel = &d.kernels[&task.kernel];
        let mut s = self.clone();
        let mut transfers = Vec::new();
        let queue_free = s.queue[&device];
        let inputs = unique_inputs(task);
        // This model has a single serial copy lane; independent device kernel queues can overlap.
        // No same-destination compute/transfer overlap is assumed.
        let deps_ready = inputs.iter().map(|v| s.values[v].ready).max().unwrap_or(0);
        let mut ready = deps_ready.max(delay).max(queue_free);
        let mut transfer_ns = 0u64;
        let mut transfer_bytes = 0u64;
        let mut temp_inputs = Vec::new();
        let mut source_last = BTreeMap::new();
        for (v, r) in routes {
            let start = ready.max(s.copy_until);
            let end = checked_add(start, r.total_predicted_ns)?;
            if !r.hops.is_empty() {
                s.copy_until = end;
            }
            transfer_bytes = checked_add(transfer_bytes, r.traffic_bytes()?)?;
            transfer_ns = checked_add(transfer_ns, r.total_predicted_ns)?;
            if let Some(host) = r.staging {
                let h = t.device(host)?;
                let size = aligned_bytes(r.payload_bytes, h.allocation_alignment)?;
                add_interval(
                    &mut s,
                    host,
                    Interval {
                        start,
                        end: Some(end),
                        bytes: size,
                        class: MemoryClass::Staging,
                    },
                )?;
            }
            let size = aligned_bytes(r.payload_bytes, d.allocation_alignment)?;
            temp_inputs.push((start, size));
            source_last.insert(*v, end);
            transfers.push(PlannedTransfer {
                value: *v,
                route: r.clone(),
                start_ns: start,
                finish_ns: end,
            });
            ready = end;
        }
        let kernel_start = ready;
        let finish = checked_add(
            checked_add(kernel_start, kernel.conversion_ns)?,
            kernel.duration(opts.timing),
        )?;
        for (start, bytes) in temp_inputs {
            add_interval(
                &mut s,
                device,
                Interval {
                    start,
                    end: Some(finish),
                    bytes,
                    class: MemoryClass::Resident,
                },
            )?;
        }
        let scratch = aligned_bytes(kernel.scratch_bytes, d.allocation_alignment)?;
        add_interval(
            &mut s,
            device,
            Interval {
                start: kernel_start,
                end: Some(finish),
                bytes: scratch,
                class: MemoryClass::Scratch,
            },
        )?;
        // Source stays live until every consumer has finished using it (or transferred its copy).
        for v in inputs {
            let r = s
                .values
                .get_mut(&v)
                .ok_or_else(|| Error::Invalid("missing residency".into()))?;
            r.last_use = r
                .last_use
                .max(source_last.get(&v).copied().unwrap_or(finish));
            let n = s
                .remaining
                .get_mut(&v)
                .ok_or_else(|| Error::Invalid("missing use count".into()))?;
            *n = n
                .checked_sub(1)
                .ok_or_else(|| Error::Invalid("use count already exhausted".into()))?;
            if *n == 0 && !graph.retain.contains(&v) {
                s.intervals.get_mut(&r.device).unwrap()[r.slot].end = Some(r.last_use);
            }
        }
        let output_size = aligned_bytes(task.output_bytes, d.allocation_alignment)?;
        let output_end = if graph.retain.contains(&task.output)
            || s.remaining.get(&task.output).copied().unwrap_or(0) > 0
        {
            None
        } else {
            Some(finish)
        };
        let slot = add_interval(
            &mut s,
            device,
            Interval {
                start: kernel_start,
                end: output_end,
                bytes: output_size,
                class: MemoryClass::Resident,
            },
        )?;
        s.values.insert(
            task.output,
            Residency {
                device,
                bytes: task.output_bytes,
                ready: finish,
                slot,
                last_use: finish,
            },
        );
        let peaks = budget_check(t, &s)?;
        s.queue.insert(device, finish);
        s.makespan = s.makespan.max(finish);
        s.traffic = checked_add(s.traffic, transfer_bytes)?;
        s.done.insert(task.id);
        let step = Step {
            task: task.id,
            device,
            output: task.output,
            device_fingerprint: d.fingerprint.clone(),
            estimate: CandidateSummary {
                finish_ns: finish,
                kernel_start_ns: kernel_start,
                kernel_ns: kernel.duration(opts.timing),
                conversion_ns: kernel.conversion_ns,
                queue_wait_ns: queue_free.saturating_sub(deps_ready),
                transfer_ns,
                transfer_bytes,
                peak: peaks[&device],
            },
            transfers,
            alternatives: Vec::new(),
        };
        Ok(Candidate { state: s, step })
    }
    pub(crate) fn accept(c: Candidate, alternatives: Vec<Alternative>) -> State {
        let Candidate {
            mut state,
            mut step,
        } = c;
        step.alternatives = alternatives;
        state.steps.push(step);
        state
    }
    pub(crate) fn plan(
        self,
        g: &Graph,
        t: &Topology,
        opts: PlanOptions,
        placement_policy: PlacementPolicy,
    ) -> Result<Plan> {
        let peak_memory = budget_check(t, &self)?;
        let resident_devices = self.values.iter().map(|(v, r)| (*v, r.device)).collect();
        let retained_values = g
            .retain
            .iter()
            .map(|v| (*v, self.values[v].device))
            .collect();
        Ok(Plan {
            placement_policy,
            estimate_kind: if matches!(opts.policy, ProfilePolicy::AllowSynthetic) {
                EstimateKind::SyntheticPermitted
            } else {
                EstimateKind::ProfileBased
            },
            steps: self.steps,
            makespan_ns: self.makespan,
            transfer_bytes: self.traffic,
            peak_memory,
            resident_devices,
            retained_values,
        })
    }
}
/// Greedy list scheduling. A feasible placement, not a global optimum guarantee.
pub fn schedule(g: &Graph, t: &Topology, opts: PlanOptions) -> PlanResult<Plan> {
    schedule_with_policy(g, t, opts, PlacementPolicy::EarliestFinish)
}
/// Baselines differ only in ranking choices; all share strict legality and budget checks.
/// Non-time-aware baselines process ready task IDs in ascending order, skipping temporarily
/// infeasible tasks. Round robin rotates among the ordered device IDs, skipping rejected devices.
pub fn schedule_with_policy(
    g: &Graph,
    t: &Topology,
    opts: PlanOptions,
    policy: PlacementPolicy,
) -> PlanResult<Plan> {
    let index = g.validate(t)?;
    if let PlacementPolicy::Fixed(d) = policy {
        t.device(d)?;
    }
    let mut state = State::new(g, &index, t)?;
    let devices: Vec<_> = t.devices().map(|d| d.id).collect();
    let mut round_robin = 0usize;
    while state.done.len() < index.tasks.len() {
        let mut best: Option<(Candidate, Vec<Alternative>)> = None;
        let mut rejected = BTreeMap::new();
        for id in state.ready(&index) {
            let mut alternatives = Vec::new();
            let mut best_dev: Option<Candidate> = None;
            let rank = |c: &Candidate| -> (u64, u64, DeviceId) {
                match policy {
                    PlacementPolicy::EarliestFinish => (
                        c.step.estimate.finish_ns,
                        c.step.estimate.transfer_bytes,
                        c.step.device,
                    ),
                    PlacementPolicy::ComputeOnly => (
                        c.step.estimate.kernel_ns + c.step.estimate.conversion_ns,
                        0,
                        c.step.device,
                    ),
                    PlacementPolicy::RoundRobin => {
                        let pos = devices
                            .binary_search(&c.step.device)
                            .expect("known topology device");
                        let rank = if pos >= round_robin {
                            pos - round_robin
                        } else {
                            devices.len() - (round_robin - pos)
                        };
                        (u64::try_from(rank).unwrap_or(u64::MAX), 0, c.step.device)
                    }
                    PlacementPolicy::Fixed(_) => (0, 0, c.step.device),
                }
            };
            for dev in t.devices() {
                let result = if matches!(policy,PlacementPolicy::Fixed(d) if d!=dev.id) {
                    Err(Error::Unsupported(
                        "excluded by fixed-device baseline".into(),
                    ))
                } else {
                    state.evaluate(g, t, &index.tasks[&id], dev.id, opts)
                };
                let (outcome, c) = match result {
                    Ok(c) => (
                        AlternativeOutcome::Eligible(c.step.estimate.clone()),
                        Some(c),
                    ),
                    Err(e) => (AlternativeOutcome::Rejected(e), None),
                };
                alternatives.push(Alternative {
                    device: dev.id,
                    outcome,
                });
                if let Some(c) = c {
                    if best_dev.as_ref().is_none_or(|b| rank(&c) < rank(b)) {
                        best_dev = Some(c);
                    }
                }
            }
            if let Some(c) = best_dev {
                let key = |c: &Candidate| {
                    if policy == PlacementPolicy::EarliestFinish {
                        (
                            c.step.estimate.finish_ns,
                            c.step.estimate.transfer_bytes,
                            c.step.task,
                            c.step.device,
                        )
                    } else {
                        (u64::from(c.step.task.0), 0, c.step.task, c.step.device)
                    }
                };
                if best.as_ref().is_none_or(|(b, _)| key(&c) < key(b)) {
                    best = Some((c, alternatives));
                }
                if policy != PlacementPolicy::EarliestFinish {
                    break;
                }
            } else {
                rejected.insert(id, alternatives);
            }
        }
        let Some((candidate, alternatives)) = best else {
            return Err(PlanFailure::NoFeasibleReadyTask {
                alternatives: rejected,
                scheduled: state.steps.iter().map(|s| s.task).collect(),
            });
        };
        if policy == PlacementPolicy::RoundRobin {
            round_robin = (devices
                .binary_search(&candidate.step.device)
                .expect("known device")
                + 1)
                % devices.len();
        }
        state = State::accept(candidate, alternatives);
    }
    state.plan(g, t, opts, policy).map_err(Into::into)
}
/// Re-run the same deterministic policy and reject changed profile/result or tampered trace.
/// This checks reproducibility of the estimate; physical performance requires measured execution.
pub fn replay(g: &Graph, t: &Topology, options: PlanOptions, expected: &Plan) -> PlanResult<()> {
    let actual = schedule_with_policy(g, t, options, expected.placement_policy)?;
    if &actual == expected {
        Ok(())
    } else {
        Err(Error::Invalid("planner replay trace mismatch".into()).into())
    }
}
