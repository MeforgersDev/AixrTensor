//! General typed state ports, scoped to an inference request rather than to
//! a model family or globally mutable graph. Publication is transactional:
//! state assignments and public outputs become visible at one commit point.
//! Native state may remain on the registered Vulkan device between calls.
//! Device transfers and physical native dispatch counts are those of the
//! existing provider, not predictions.
use super::{provider_of, Feeds, Policy, Provider, RunFailure, RunTrace, Session};
use crate::owned_layout::{Descriptor, OwnedTensor};
use aixr_typed_graph as tg;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard, TryLockError,
    },
};

static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub enum StateError {
    Invalid(String),
    StaleVersion { expected: u64, actual: u64 },
    StaleGeneration { expected: u64, actual: u64 },
    Busy,
    Capacity(&'static str),
    Cancelled(Option<RunTrace>),
    Execution(RunFailure),
    Overflow,
    Poisoned,
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(s) => write!(f, "stateful model: {s}"),
            Self::StaleVersion { expected, actual } => {
                write!(f, "stale state version {expected}; current {actual}")
            }
            Self::StaleGeneration { expected, actual } => {
                write!(f, "stale property generation {expected}; current {actual}")
            }
            Self::Busy => f.write_str("request already has an active state transaction"),
            Self::Capacity(s) => write!(f, "stateful model capacity: {s}"),
            Self::Cancelled(_) => f.write_str("stateful inference cancelled before publication"),
            Self::Execution(e) => write!(f, "stateful execution: {e}"),
            Self::Overflow => f.write_str("stateful model counter overflow"),
            Self::Poisoned => f.write_str("stateful model lock poisoned"),
        }
    }
}
impl std::error::Error for StateError {}
pub type StateResult<T> = std::result::Result<T, StateError>;

fn invalid(e: impl fmt::Display) -> StateError {
    StateError::Invalid(e.to_string())
}
fn add(a: usize, b: usize) -> StateResult<usize> {
    a.checked_add(b).ok_or(StateError::Overflow)
}
fn lock<T>(m: &Mutex<T>) -> StateResult<MutexGuard<'_, T>> {
    m.lock().map_err(|_| StateError::Poisoned)
}
fn request_lock(m: &Mutex<RequestState>) -> StateResult<MutexGuard<'_, RequestState>> {
    match m.try_lock() {
        Ok(guard) => Ok(guard),
        Err(TryLockError::WouldBlock) => Err(StateError::Busy),
        Err(TryLockError::Poisoned(_)) => Err(StateError::Poisoned),
    }
}
fn cancel_check(cancel: &tg::CancellationToken) -> StateResult<()> {
    if cancel.is_cancelled() {
        Err(StateError::Cancelled(None))
    } else {
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct VariableBinding {
    /// Request-visible name independent of graph SSA identifiers.
    pub name: String,
    pub read_input: String,
    pub write_output: String,
    /// Canonical little-endian initial state in graph dtype and shape.
    pub initial: tg::BinaryLiteral,
    /// Fixed state placement. Vulkan requires the exact registered context.
    pub placement: Provider,
}

#[derive(Debug, Clone, Serialize)]
pub struct VariableInfo {
    pub name: String,
    pub read_input: String,
    pub write_output: String,
    pub shape: Vec<usize>,
    pub dtype: tg::DType,
    pub placement: Provider,
    pub logical_bytes: usize,
    /// Dense resident allocation range, conservatively charged per request
    /// even when immutable initial storage is shared by several requests.
    pub charged_resident_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RequestId {
    model: u64,
    sequence: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelLimits {
    pub max_requests: usize,
    pub max_inflight: usize,
    /// State templates + per-request state charges + admitted graph payload
    /// estimates. Not RSS or a global GPU allocator measurement.
    pub max_charged_bytes: usize,
}

impl Default for ModelLimits {
    fn default() -> Self {
        Self {
            max_requests: 128,
            max_inflight: 8,
            max_charged_bytes: 512 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelProperties {
    pub max_requests: usize,
    pub max_inflight: usize,
    pub max_charged_bytes: usize,
    pub max_region_device_bytes: u64,
    pub policy: Policy,
    pub require_dense_external: bool,
}

impl ModelProperties {
    pub fn bounded(limits: ModelLimits, policy: Policy, max_region_device_bytes: u64) -> Self {
        Self {
            max_requests: limits.max_requests,
            max_inflight: limits.max_inflight,
            max_charged_bytes: limits.max_charged_bytes,
            max_region_device_bytes,
            policy,
            require_dense_external: false,
        }
    }
}

/// Discoverable, typed model properties. Admission caps are enforced in the
/// actual request manager. A policy/region/layout change creates a fresh
/// immutable provider generation (including a fresh compiled-plan cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PropertyKey {
    MaxRequests,
    MaxInflight,
    MaxChargedBytes,
    MaxRegionDeviceBytes,
    Policy,
    RequireDenseExternal,
    RegisteredVulkan,
    VariableCount,
    Generation,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum PropertyValue {
    Count(u64),
    Flag(bool),
    Policy(Policy),
}
#[derive(Debug, Clone, Serialize)]
pub struct PropertyDescriptor {
    pub key: PropertyKey,
    pub value: PropertyValue,
    pub mutable: bool,
    pub minimum: Option<u64>,
    pub maximum: Option<u64>,
    pub allowed: Vec<PropertyValue>,
    pub scope: &'static str,
    pub provenance: &'static str,
}
#[derive(Debug, Clone, Serialize)]
pub struct PropertySnapshot {
    pub generation: u64,
    pub values: ModelProperties,
    pub descriptors: Vec<PropertyDescriptor>,
}
struct Generation {
    id: u64,
    properties: ModelProperties,
    provider: Arc<Session>,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ModelStats {
    pub open_requests: usize,
    pub inflight: usize,
    pub template_bytes: usize,
    pub request_state_bytes: usize,
    pub inflight_bytes: usize,
    pub peak_charged_bytes: usize,
    pub successful_commits: u64,
    pub aborted_inferences: u64,
    pub rejected_admission: u64,
}

struct Control {
    generation: Arc<Generation>,
    stats: ModelStats,
    next_request: u64,
}

struct Variable {
    info: VariableInfo,
    initial: OwnedTensor,
}

struct ModelInner {
    model_id: u64,
    graph: tg::Graph,
    variables: BTreeMap<String, Variable>,
    state_reads: BTreeSet<String>,
    user_inputs: BTreeMap<String, tg::ValueInfo>,
    state_writes: BTreeMap<String, Provider>,
    public_outputs: Vec<String>,
    graph_charge: usize,
    state_charge: usize,
    caps: ModelLimits,
    max_region_device_bytes: u64,
    registered_vulkan: bool,
    initial_trace: RunTrace,
    control: Mutex<Control>,
    // Native backend clones share counters and queue context. Serialize native
    // work across all property generations so trace deltas are attributable.
    // CPU-only models use no global execution lock.
    native_gate: Mutex<()>,
}
#[derive(Clone)]
pub struct StatefulModel(Arc<ModelInner>);

fn validate_properties(
    p: ModelProperties,
    hard: ModelLimits,
    max_region: u64,
    registered_vulkan: bool,
) -> StateResult<()> {
    if p.max_requests == 0
        || p.max_requests > hard.max_requests
        || p.max_inflight == 0
        || p.max_inflight > hard.max_inflight
        || p.max_inflight > p.max_requests
        || p.max_charged_bytes == 0
        || p.max_charged_bytes > hard.max_charged_bytes
        || p.max_region_device_bytes == 0
        || p.max_region_device_bytes > max_region
    {
        return Err(invalid("property limits outside hard bounds"));
    }
    if p.policy != Policy::CpuOnly && !registered_vulkan {
        return Err(invalid(
            "property policy requires a registered native provider",
        ));
    }
    Ok(())
}
fn checked_generation_session(old: &Session, properties: ModelProperties) -> Session {
    let mut limits = old.limits.clone();
    limits.max_resident_per_region = properties.max_region_device_bytes;
    #[cfg(feature = "vulkan")]
    if let Some(gpu) = &old.gpu {
        return Session::with_vulkan(limits, gpu.clone());
    }
    Session::cpu(limits)
}
fn current_charge(stats: &ModelStats) -> StateResult<usize> {
    add(
        add(stats.template_bytes, stats.request_state_bytes)?,
        stats.inflight_bytes,
    )
}

impl StatefulModel {
    pub fn new(
        provider: Session,
        graph: tg::Graph,
        bindings: Vec<VariableBinding>,
        public_outputs: Vec<String>,
        caps: ModelLimits,
        properties: ModelProperties,
    ) -> StateResult<Self> {
        #[cfg(feature = "vulkan")]
        let registered = provider.gpu.is_some();
        #[cfg(not(feature = "vulkan"))]
        let registered = false;
        let max_region = provider.limits.max_resident_per_region;
        validate_properties(properties, caps, max_region, registered)?;
        if bindings.is_empty()
            || bindings.len() > provider.limits.graph.max_inputs
            || public_outputs.len() > provider.limits.graph.max_outputs
        {
            return Err(invalid("state binding count"));
        }
        let validated = tg::validate(&graph, &provider.limits.graph).map_err(invalid)?;
        let external = graph
            .inputs
            .iter()
            .filter(|input| input.constant.is_none())
            .map(|input| (input.id.clone(), validated.values()[&input.id].clone()))
            .collect::<BTreeMap<_, _>>();
        let mut variables = BTreeMap::new();
        let mut state_reads = BTreeSet::new();
        let mut state_writes = BTreeMap::new();
        let mut initial_trace = RunTrace::default();
        let mut state_charge = 0;
        // Validate all bindings/placements before uploading any native state.
        let mut checking = BTreeSet::new();
        for b in &bindings {
            if b.name.is_empty()
                || b.name.len() > provider.limits.graph.max_id_bytes
                || b.name.contains('\0')
                || !checking.insert(b.name.clone())
                || !state_reads.insert(b.read_input.clone())
                || state_writes
                    .insert(b.write_output.clone(), b.placement)
                    .is_some()
            {
                return Err(invalid("duplicate or invalid state name/read/write"));
            }
            if b.placement == Provider::Vulkan && !registered {
                return Err(invalid("native state requires registered Vulkan device"));
            }
            let r = external
                .get(&b.read_input)
                .ok_or_else(|| invalid("state read is not external input"))?;
            let w = validated
                .values()
                .get(&b.write_output)
                .filter(|_| graph.outputs.contains(&b.write_output))
                .ok_or_else(|| invalid("state write is not graph output"))?;
            if r != w
                || b.initial.dtype != r.dtype
                || b.initial.shape != r.shape
                || b.initial.bytes.len() != r.logical_bytes
                || (r.dtype == tg::DType::Bool && b.initial.bytes.iter().any(|v| *v > 1))
            {
                return Err(invalid("state read/write/initializer dtype/shape mismatch"));
            }
            let scalar = crate::owned_layout::Scalar::from(r.dtype);
            let layout =
                crate::owned_layout::LayoutSpec::contiguous(&r.shape, &provider.limits.layout)
                    .map_err(invalid)?;
            crate::owned_layout::CheckedLayout::new(
                layout,
                scalar,
                r.elements,
                &provider.limits.layout,
            )
            .map_err(invalid)?;
            #[cfg(feature = "vulkan")]
            if b.placement == Provider::Vulkan {
                let gpu = provider
                    .gpu
                    .as_ref()
                    .ok_or_else(|| invalid("native state provider absent"))?;
                gpu.validate_typed_shape_dtype(&r.shape, scalar.vk())
                    .map_err(invalid)?;
                gpu.validate_typed_shape_dtype(&[r.elements], scalar.vk())
                    .map_err(invalid)?;
            }
        }
        let visible = public_outputs.iter().cloned().collect::<BTreeSet<_>>();
        if visible.len() != public_outputs.len()
            || visible.iter().any(|id| !graph.outputs.contains(id))
            || graph
                .outputs
                .iter()
                .any(|id| !visible.contains(id) && !state_writes.contains_key(id))
        {
            return Err(invalid(
                "public and state outputs must cover declared graph outputs",
            ));
        }
        let user_inputs = external
            .into_iter()
            .filter(|(id, _)| !state_reads.contains(id))
            .collect();
        // Preflight exact dense payload charge, including packed native
        // u32 word padding, before uploading any state template.
        let min_bytes = bindings.iter().try_fold(0usize, |n, b| {
            let logical = b.initial.bytes.len();
            let charge = match b.placement {
                Provider::Cpu => logical,
                Provider::Vulkan => {
                    #[cfg(feature = "vulkan")]
                    {
                        let count = validated.values()[&b.read_input].elements;
                        let dtype = crate::owned_layout::Scalar::from(b.initial.dtype).vk();
                        let physical = dtype.resident_bytes_for(count).map_err(invalid)?;
                        usize::try_from(physical)
                            .map_err(|_| StateError::Overflow)?
                            .max(logical)
                    }
                    #[cfg(not(feature = "vulkan"))]
                    return Err(invalid("native state unavailable"));
                }
            };
            add(n, charge)
        })?;
        if min_bytes > properties.max_charged_bytes {
            return Err(StateError::Capacity("state template"));
        }
        let session = checked_generation_session(&provider, properties);
        for b in bindings {
            let initial =
                OwnedTensor::host_binary(b.initial, &session.limits.layout).map_err(invalid)?;
            let initial = session
                .move_value(&b.name, &initial, b.placement, &mut initial_trace)
                .map_err(invalid)?;
            let descriptor = initial.descriptor();
            let resident =
                usize::try_from(descriptor.resident_bytes).map_err(|_| StateError::Overflow)?;
            let charge = resident.max(descriptor.logical_bytes);
            state_charge = add(state_charge, charge)?;
            if state_charge > properties.max_charged_bytes {
                return Err(StateError::Capacity("resident state template"));
            }
            let info = VariableInfo {
                name: b.name.clone(),
                read_input: b.read_input,
                write_output: b.write_output,
                shape: descriptor.layout.shape.clone(),
                dtype: descriptor.dtype.graph_dtype().map_err(invalid)?,
                placement: b.placement,
                logical_bytes: descriptor.logical_bytes,
                charged_resident_bytes: charge,
            };
            variables.insert(b.name, Variable { info, initial });
        }
        let graph_charge = tg::reservation(&validated).map_err(invalid)?.total_bytes;
        let model_id = NEXT_MODEL
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| StateError::Overflow)?;
        let stats = ModelStats {
            template_bytes: state_charge,
            peak_charged_bytes: state_charge,
            ..ModelStats::default()
        };
        Ok(Self(Arc::new(ModelInner {
            model_id,
            graph,
            variables,
            state_reads,
            user_inputs,
            state_writes,
            public_outputs,
            graph_charge,
            state_charge,
            caps,
            max_region_device_bytes: max_region,
            registered_vulkan: registered,
            initial_trace,
            control: Mutex::new(Control {
                generation: Arc::new(Generation {
                    id: 0,
                    properties,
                    provider: Arc::new(session),
                }),
                stats,
                next_request: 1,
            }),
            native_gate: Mutex::new(()),
        })))
    }

    pub fn variables(&self) -> Vec<VariableInfo> {
        self.0.variables.values().map(|v| v.info.clone()).collect()
    }
    pub fn initialization_trace(&self) -> &RunTrace {
        &self.0.initial_trace
    }
    pub fn stats(&self) -> StateResult<ModelStats> {
        Ok(lock(&self.0.control)?.stats)
    }
    pub fn cache_stats(&self) -> StateResult<super::CacheStats> {
        let generation = lock(&self.0.control)?.generation.clone();
        generation.provider.cache_stats().map_err(invalid)
    }
    pub fn properties(&self) -> StateResult<PropertySnapshot> {
        let ctl = lock(&self.0.control)?;
        self.snapshot(&ctl.generation)
    }
    fn snapshot(&self, generation: &Generation) -> StateResult<PropertySnapshot> {
        let p = generation.properties;
        let count = |n: usize| u64::try_from(n).map_err(|_| StateError::Overflow);
        let descriptor = |key, value, maximum| PropertyDescriptor {
            key,
            value: PropertyValue::Count(value),
            mutable: true,
            minimum: Some(1),
            maximum: Some(maximum),
            allowed: vec![],
            scope: "compiled_model",
            provenance: "caller_hard_limit",
        };
        let flag_or_policy = |key, value, allowed| PropertyDescriptor {
            key,
            value,
            mutable: true,
            minimum: None,
            maximum: None,
            allowed,
            scope: "compiled_model",
            provenance: "registered_native_provider",
        };
        let ro = |key, value| PropertyDescriptor {
            key,
            value,
            mutable: false,
            minimum: None,
            maximum: None,
            allowed: vec![],
            scope: "compiled_model",
            provenance: "runtime",
        };
        let mut allowed = vec![PropertyValue::Policy(Policy::CpuOnly)];
        if self.0.registered_vulkan {
            allowed.extend([
                PropertyValue::Policy(Policy::StrictVulkan),
                PropertyValue::Policy(Policy::VulkanWithExplicitCpu),
            ]);
        }
        let descriptors = vec![
            descriptor(
                PropertyKey::MaxRequests,
                count(p.max_requests)?,
                count(self.0.caps.max_requests)?,
            ),
            descriptor(
                PropertyKey::MaxInflight,
                count(p.max_inflight)?,
                count(self.0.caps.max_inflight)?,
            ),
            descriptor(
                PropertyKey::MaxChargedBytes,
                count(p.max_charged_bytes)?,
                count(self.0.caps.max_charged_bytes)?,
            ),
            descriptor(
                PropertyKey::MaxRegionDeviceBytes,
                p.max_region_device_bytes,
                self.0.max_region_device_bytes,
            ),
            flag_or_policy(
                PropertyKey::Policy,
                PropertyValue::Policy(p.policy),
                allowed,
            ),
            flag_or_policy(
                PropertyKey::RequireDenseExternal,
                PropertyValue::Flag(p.require_dense_external),
                vec![PropertyValue::Flag(false), PropertyValue::Flag(true)],
            ),
            ro(
                PropertyKey::RegisteredVulkan,
                PropertyValue::Flag(self.0.registered_vulkan),
            ),
            ro(
                PropertyKey::VariableCount,
                PropertyValue::Count(count(self.0.variables.len())?),
            ),
            ro(PropertyKey::Generation, PropertyValue::Count(generation.id)),
        ];
        Ok(PropertySnapshot {
            generation: generation.id,
            values: p,
            descriptors,
        })
    }

    /// Atomic property CAS. Active transactions retain their admitted
    /// generation; a failed patch cannot mutate limits, cache, or the device.
    /// Cap reductions that would undercut live reservations are rejected.
    pub fn update_properties(
        &self,
        expected: u64,
        changes: &[(PropertyKey, PropertyValue)],
    ) -> StateResult<PropertySnapshot> {
        let mut control = lock(&self.0.control)?;
        let current = &control.generation;
        if current.id != expected {
            return Err(StateError::StaleGeneration {
                expected,
                actual: current.id,
            });
        }
        if changes.is_empty() || changes.len() > 6 {
            return Err(invalid("empty or oversized property patch"));
        }
        let mut p = current.properties;
        let mut seen = BTreeSet::new();
        let count = |value| usize::try_from(value).map_err(|_| StateError::Overflow);
        for (key, value) in changes {
            if !seen.insert(*key) {
                return Err(invalid("duplicate property change"));
            }
            match (*key, *value) {
                (PropertyKey::MaxRequests, PropertyValue::Count(v)) => p.max_requests = count(v)?,
                (PropertyKey::MaxInflight, PropertyValue::Count(v)) => p.max_inflight = count(v)?,
                (PropertyKey::MaxChargedBytes, PropertyValue::Count(v)) => {
                    p.max_charged_bytes = count(v)?
                }
                (PropertyKey::MaxRegionDeviceBytes, PropertyValue::Count(v)) => {
                    p.max_region_device_bytes = v
                }
                (PropertyKey::Policy, PropertyValue::Policy(v)) => p.policy = v,
                (PropertyKey::RequireDenseExternal, PropertyValue::Flag(v)) => {
                    p.require_dense_external = v
                }
                _ => return Err(invalid("read-only property or mismatched value type")),
            }
        }
        validate_properties(
            p,
            self.0.caps,
            self.0.max_region_device_bytes,
            self.0.registered_vulkan,
        )?;
        if p.max_requests < control.stats.open_requests
            || p.max_inflight < control.stats.inflight
            || p.max_charged_bytes < current_charge(&control.stats)?
        {
            return Err(StateError::Capacity(
                "live reservations prevent property reduction",
            ));
        }
        let id = current.id.checked_add(1).ok_or(StateError::Overflow)?;
        let provider = checked_generation_session(&current.provider, p);
        let new = Arc::new(Generation {
            id,
            properties: p,
            provider: Arc::new(provider),
        });
        let snapshot = self.snapshot(&new)?;
        control.generation = new;
        Ok(snapshot)
    }

    pub fn open_request(&self) -> StateResult<InferRequest> {
        let mut ctl = lock(&self.0.control)?;
        let p = ctl.generation.properties;
        if ctl.stats.open_requests >= p.max_requests
            || add(current_charge(&ctl.stats)?, self.0.state_charge)? > p.max_charged_bytes
        {
            ctl.stats.rejected_admission = ctl.stats.rejected_admission.saturating_add(1);
            return Err(StateError::Capacity("request count or retained state"));
        }
        let id = RequestId {
            model: self.0.model_id,
            sequence: ctl.next_request,
        };
        let next = ctl
            .next_request
            .checked_add(1)
            .ok_or(StateError::Overflow)?;
        let request_bytes = add(ctl.stats.request_state_bytes, self.0.state_charge)?;
        let new_charge = add(
            add(ctl.stats.template_bytes, request_bytes)?,
            ctl.stats.inflight_bytes,
        )?;
        let values = self
            .0
            .variables
            .iter()
            .map(|(name, v)| (name.clone(), v.initial.clone()))
            .collect();
        ctl.next_request = next;
        ctl.stats.request_state_bytes = request_bytes;
        ctl.stats.open_requests += 1;
        ctl.stats.peak_charged_bytes = ctl.stats.peak_charged_bytes.max(new_charge);
        Ok(InferRequest {
            model: self.0.clone(),
            id,
            state: Mutex::new(RequestState { version: 0, values }),
        })
    }
}

struct RequestState {
    version: u64,
    values: Feeds,
}
/// A non-global, independent inference state. References to the request can
/// be shared by callers; simultaneous mutations return Busy rather than race.
pub struct InferRequest {
    model: Arc<ModelInner>,
    id: RequestId,
    state: Mutex<RequestState>,
}
#[derive(Debug, Clone)]
pub struct StateSnapshot {
    pub request: RequestId,
    pub version: u64,
    /// Owned host snapshots; modifying these cannot mutate request state.
    pub values: tg::BinaryTensorSet,
    pub descriptors: BTreeMap<String, Descriptor>,
    pub trace: RunTrace,
}
#[derive(Debug)]
pub struct StatePublication {
    pub request: RequestId,
    pub version_before: u64,
    pub version_after: u64,
    pub property_generation: u64,
    pub outputs: tg::BinaryTensorSet,
    pub trace: RunTrace,
}
#[derive(Debug)]
pub struct StateAssignment {
    pub version: u64,
    pub trace: RunTrace,
}

struct Lease {
    model: Arc<ModelInner>,
    generation: Arc<Generation>,
    charge: usize,
    inference: bool,
    committed: bool,
}
impl Drop for Lease {
    fn drop(&mut self) {
        // Release bookkeeping even during unwinding. No work is published
        // by Drop, including for a discarded PreparedInference.
        let mut ctl = self.model.control.lock().unwrap_or_else(|p| p.into_inner());
        ctl.stats.inflight -= 1;
        ctl.stats.inflight_bytes -= self.charge;
        if self.inference {
            if self.committed {
                ctl.stats.successful_commits = ctl.stats.successful_commits.saturating_add(1);
            } else {
                ctl.stats.aborted_inferences = ctl.stats.aborted_inferences.saturating_add(1);
            }
        }
    }
}

impl ModelInner {
    fn reserve(self: &Arc<Self>, charge: usize, inference: bool) -> StateResult<Lease> {
        let mut control = lock(&self.control)?;
        let p = control.generation.properties;
        let total = add(current_charge(&control.stats)?, charge)?;
        if control.stats.inflight >= p.max_inflight || total > p.max_charged_bytes {
            control.stats.rejected_admission = control.stats.rejected_admission.saturating_add(1);
            return Err(StateError::Capacity("in-flight jobs or graph bytes"));
        }
        control.stats.inflight += 1;
        control.stats.inflight_bytes = add(control.stats.inflight_bytes, charge)?;
        control.stats.peak_charged_bytes = control.stats.peak_charged_bytes.max(total);
        Ok(Lease {
            model: self.clone(),
            generation: control.generation.clone(),
            charge,
            inference,
            committed: false,
        })
    }
    fn native_lock(&self) -> StateResult<Option<MutexGuard<'_, ()>>> {
        if self.registered_vulkan {
            Ok(Some(lock(&self.native_gate)?))
        } else {
            Ok(None)
        }
    }
    fn validate_state(&self, name: &str, value: &OwnedTensor) -> StateResult<()> {
        let variable = self
            .variables
            .get(name)
            .ok_or_else(|| invalid("unknown state name"))?;
        let descriptor = value.descriptor();
        let expected = variable.initial.descriptor();
        // Device includes native session identity; UUID equality alone is
        // insufficient. Dense backing prevents retaining a giant unrelated
        // view as a small state value or hiding a mutable alias.
        if descriptor.dtype != expected.dtype
            || descriptor.layout.shape != expected.layout.shape
            || descriptor.device != expected.device
            || provider_of(descriptor) != variable.info.placement
            || descriptor.logical_bytes != variable.info.logical_bytes
            || !value.checked_layout().is_dense_backing()
            || descriptor.resident_bytes > variable.info.charged_resident_bytes as u64
        {
            return Err(invalid(format!(
                "state {name} dtype, shape, placement or storage mismatch"
            )));
        }
        Ok(())
    }
    fn validate_literal(&self, name: &str, value: &tg::BinaryLiteral) -> StateResult<()> {
        let i = &self
            .variables
            .get(name)
            .ok_or_else(|| invalid("unknown state name"))?
            .info;
        if value.dtype != i.dtype
            || value.shape != i.shape
            || value.bytes.len() != i.logical_bytes
            || (i.dtype == tg::DType::Bool && value.bytes.iter().any(|v| *v > 1))
        {
            return Err(invalid(format!(
                "state {name} initializer shape/dtype/payload mismatch"
            )));
        }
        Ok(())
    }
    fn verify_expected(&self, state: &RequestState, expected: u64) -> StateResult<u64> {
        if state.version != expected {
            return Err(StateError::StaleVersion {
                expected,
                actual: state.version,
            });
        }
        state.version.checked_add(1).ok_or(StateError::Overflow)
    }
}
impl InferRequest {
    pub fn id(&self) -> RequestId {
        self.id
    }
    pub fn version(&self) -> StateResult<u64> {
        Ok(request_lock(&self.state)?.version)
    }

    pub fn query_state(&self) -> StateResult<StateSnapshot> {
        let state = request_lock(&self.state)?;
        let generation = lock(&self.model.control)?.generation.clone();
        let _native = self.model.native_lock()?;
        let mut trace = RunTrace::default();
        let mut values = BTreeMap::new();
        let mut descriptors = BTreeMap::new();
        for (name, value) in &state.values {
            descriptors.insert(name.clone(), value.descriptor().clone());
            let host = generation
                .provider
                .move_value(name, value, Provider::Cpu, &mut trace)
                .map_err(invalid)?;
            values.insert(
                name.clone(),
                host.host_literal(&generation.provider.limits.layout)
                    .map_err(invalid)?,
            );
        }
        Ok(StateSnapshot {
            request: self.id,
            version: state.version,
            values,
            descriptors,
            trace,
        })
    }

    /// Set one or several immutable provider-owned values atomically. No
    /// implicit transfer or shape conversion. A foreign Vulkan context is
    /// rejected even when the device UUID matches.
    pub fn assign_owned(&self, expected: u64, updates: &Feeds) -> StateResult<u64> {
        let mut state = request_lock(&self.state)?;
        let next = self.model.verify_expected(&state, expected)?;
        if updates.is_empty() || updates.len() > self.model.variables.len() {
            return Err(invalid("state assignment count"));
        }
        for (name, value) in updates {
            self.model.validate_state(name, value)?;
        }
        // Every name and payload validated before replacing anything.
        for (name, value) in updates {
            state.values.insert(name.clone(), value.clone());
        }
        state.version = next;
        Ok(next)
    }

    /// Explicit host→declared placement state assignment. This can upload
    /// native state, and reports exactly which transfers happened. All values
    /// are validated first and the old snapshot is retained until success.
    pub fn assign_from_host(
        &self,
        expected: u64,
        updates: tg::BinaryTensorSet,
        cancel: &tg::CancellationToken,
    ) -> StateResult<StateAssignment> {
        let mut state = request_lock(&self.state)?;
        let next = self.model.verify_expected(&state, expected)?;
        if updates.is_empty() || updates.len() > self.model.variables.len() {
            return Err(invalid("state assignment count"));
        }
        cancel_check(cancel)?;
        let mut charge = 0;
        for (name, value) in &updates {
            self.model.validate_literal(name, value)?;
            charge = add(
                charge,
                self.model.variables[name].info.charged_resident_bytes,
            )?;
            charge = add(charge, value.bytes.len())?;
        }
        let _lease = self.model.reserve(charge, false)?;
        let session = &_lease.generation.provider;
        let _native = self.model.native_lock()?;
        let mut candidates = BTreeMap::new();
        let mut trace = RunTrace::default();
        for (name, value) in updates {
            if cancel.is_cancelled() {
                return Err(StateError::Cancelled(Some(trace)));
            }
            let value = OwnedTensor::host_binary(value, &session.limits.layout).map_err(invalid)?;
            let placement = self.model.variables[&name].info.placement;
            let value = session
                .move_value(&name, &value, placement, &mut trace)
                .map_err(invalid)?;
            self.model.validate_state(&name, &value)?;
            candidates.insert(name, value);
        }
        if cancel.is_cancelled() {
            return Err(StateError::Cancelled(Some(trace)));
        }
        state.values.extend(candidates);
        state.version = next;
        Ok(StateAssignment {
            version: next,
            trace,
        })
    }

    /// Reset all state ports, or selected names. Reset aliases the immutable
    /// initial values, not another request's current state.
    pub fn reset_state(&self, expected: u64, names: Option<&[String]>) -> StateResult<u64> {
        let mut state = request_lock(&self.state)?;
        let next = self.model.verify_expected(&state, expected)?;
        let names = if let Some(names) = names {
            if names.is_empty() || names.len() > self.model.variables.len() {
                return Err(invalid("state reset count"));
            }
            let unique = names.iter().collect::<BTreeSet<_>>();
            if unique.len() != names.len()
                || unique
                    .iter()
                    .any(|name| !self.model.variables.contains_key(*name))
            {
                return Err(invalid("duplicate or unknown state reset name"));
            }
            names.to_vec()
        } else {
            self.model.variables.keys().cloned().collect()
        };
        for name in names {
            state
                .values
                .insert(name.clone(), self.model.variables[&name].initial.clone());
        }
        state.version = next;
        Ok(next)
    }

    pub fn infer(
        &self,
        expected: u64,
        external: &Feeds,
        cancel: &tg::CancellationToken,
    ) -> StateResult<StatePublication> {
        self.prepare(expected, external, cancel)?.commit()
    }

    /// Execute native graph but retain all tentative state and public values
    /// privately. The returned transaction owns the request lock and admission
    /// lease. Commit checks cancellation again; dropping the transaction
    /// discards tentative values. There is no public output before commit.
    pub fn prepare(
        &self,
        expected: u64,
        external: &Feeds,
        cancel: &tg::CancellationToken,
    ) -> StateResult<PreparedInference<'_>> {
        let state = request_lock(&self.state)?;
        let next = self.model.verify_expected(&state, expected)?;
        cancel_check(cancel)?;
        if external.len() != self.model.user_inputs.len() {
            return Err(invalid(
                "external feed count; internal state cannot be overridden",
            ));
        }
        let mut charge = self.model.graph_charge;
        // Charge retained graph outputs and candidate state conservatively,
        // even if they alias existing storage. Caller-owned external payload
        // remains explicitly counted while admitted, including large views.
        charge = add(charge, self.model.state_charge)?;
        for (name, value) in external {
            if self.model.state_reads.contains(name) {
                return Err(invalid("external state read override"));
            }
            let expected = self
                .model
                .user_inputs
                .get(name)
                .ok_or_else(|| invalid("unknown external graph feed"))?;
            let d = value.descriptor();
            if d.layout.shape != expected.shape
                || d.dtype.graph_dtype().map_err(invalid)? != expected.dtype
                || d.logical_bytes != expected.logical_bytes
            {
                return Err(invalid("external feed dtype/shape mismatch"));
            }
            charge = add(
                charge,
                usize::try_from(d.resident_bytes.max(d.logical_bytes as u64))
                    .map_err(|_| StateError::Overflow)?,
            )?;
        }
        let lease = self.model.reserve(charge, true)?;
        let provider = &lease.generation.provider;
        if lease.generation.properties.require_dense_external
            && external
                .values()
                .any(|v| !v.checked_layout().is_dense_backing())
        {
            return Err(invalid("generation requires dense external layout"));
        }
        let mut merged = external.clone();
        for (name, value) in &state.values {
            merged.insert(
                self.model.variables[name].info.read_input.clone(),
                value.clone(),
            );
        }
        let native = self.model.native_lock()?;
        cancel_check(cancel)?;
        let plan = provider
            .compile(
                &self.model.graph,
                lease.generation.properties.policy,
                &merged,
            )
            .map_err(invalid)?;
        let (mut outputs, mut trace) =
            match provider.execute_owned(&plan, &merged, &self.model.state_writes, cancel) {
                Ok(v) => v,
                Err(e) if cancel.is_cancelled() => {
                    return Err(StateError::Cancelled(Some(e.trace)))
                }
                Err(e) => return Err(StateError::Execution(e)),
            };
        // Public outputs may alias a state write; they are explicitly read
        // back while the separately immutable resident candidate is retained.
        let mut public = BTreeMap::new();
        for id in &self.model.public_outputs {
            if cancel.is_cancelled() {
                return Err(StateError::Cancelled(Some(trace)));
            }
            let value = outputs
                .get(id)
                .ok_or_else(|| invalid("missing public output"))?;
            let host = provider
                .move_value(id, value, Provider::Cpu, &mut trace)
                .map_err(invalid)?;
            public.insert(
                id.clone(),
                host.host_literal(&provider.limits.layout)
                    .map_err(invalid)?,
            );
        }
        let mut candidates = BTreeMap::new();
        for (name, variable) in &self.model.variables {
            let value = outputs
                .remove(&variable.info.write_output)
                .ok_or_else(|| invalid("missing state assignment output"))?;
            self.model.validate_state(name, &value)?;
            candidates.insert(name.clone(), value);
        }
        if cancel.is_cancelled() {
            return Err(StateError::Cancelled(Some(trace)));
        }
        drop(native);
        Ok(PreparedInference {
            id: self.id,
            state,
            lease,
            next,
            cancel: cancel.clone(),
            candidates,
            public,
            trace,
        })
    }
}

impl Drop for InferRequest {
    fn drop(&mut self) {
        let mut control = self.model.control.lock().unwrap_or_else(|p| p.into_inner());
        control.stats.open_requests -= 1;
        control.stats.request_state_bytes -= self.model.state_charge;
    }
}
#[must_use = "dropping a prepared inference aborts without publishing state"]
pub struct PreparedInference<'a> {
    id: RequestId,
    state: MutexGuard<'a, RequestState>,
    lease: Lease,
    next: u64,
    cancel: tg::CancellationToken,
    candidates: Feeds,
    public: tg::BinaryTensorSet,
    trace: RunTrace,
}
impl PreparedInference<'_> {
    /// Diagnostic execution evidence only; data output remains unpublished.
    pub fn trace(&self) -> &RunTrace {
        &self.trace
    }
    pub fn generation(&self) -> u64 {
        self.lease.generation.id
    }
    /// Linearization point is the final token check while holding the request
    /// lock. A cancellation arriving after this decision does not undo a
    /// successful commit. The entire state map is replaced, never per-output.
    pub fn commit(mut self) -> StateResult<StatePublication> {
        if self.cancel.is_cancelled() {
            return Err(StateError::Cancelled(Some(self.trace)));
        }
        let before = self.state.version;
        self.state.values = self.candidates;
        self.state.version = self.next;
        self.lease.committed = true;
        Ok(StatePublication {
            request: self.id,
            version_before: before,
            version_after: self.next,
            property_generation: self.lease.generation.id,
            outputs: self.public,
            trace: self.trace,
        })
    }
}
