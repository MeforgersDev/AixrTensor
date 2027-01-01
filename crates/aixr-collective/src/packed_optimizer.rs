//! One native CPU packed optimizer traversal across heterogeneous tensors.
//! Parameter/moment arenas and candidate arenas are preallocated. A failed
//! candidate never mutates published state or per-tensor step counters.
use crate::{Error, Result};
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PackedAlgorithm {
    AdamW {
        learning_rate: f64,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
        weight_decay: f64,
    },
    Sgd {
        learning_rate: f64,
        momentum: f64,
        nesterov: bool,
        weight_decay: f64,
    },
}
impl PackedAlgorithm {
    fn valid(self) -> bool {
        match self {
            Self::AdamW {
                learning_rate,
                beta1,
                beta2,
                epsilon,
                weight_decay,
            } => {
                learning_rate.is_finite()
                    && learning_rate > 0.
                    && (0.0..1.0).contains(&beta1)
                    && (0.0..1.0).contains(&beta2)
                    && epsilon.is_finite()
                    && epsilon > 0.
                    && weight_decay.is_finite()
                    && weight_decay >= 0.
                    && learning_rate * weight_decay <= 1.
            }
            Self::Sgd {
                learning_rate,
                momentum,
                nesterov,
                weight_decay,
            } => {
                learning_rate.is_finite()
                    && learning_rate > 0.
                    && (0.0..1.0).contains(&momentum)
                    && (!nesterov || momentum > 0.)
                    && weight_decay.is_finite()
                    && weight_decay >= 0.
            }
        }
    }
}
#[derive(Clone, Debug)]
pub struct PackedParameter {
    pub id: u64,
    pub shape: Vec<usize>,
    pub group: usize,
    pub values: Vec<f64>,
}
#[derive(Clone, Copy, Debug)]
pub struct PackedOptimizerLimits {
    pub max_tensors: usize,
    pub max_rank: usize,
    pub max_groups: usize,
    pub max_elements: usize,
    pub max_arena_bytes: usize,
    pub tile_elements: usize,
}
impl Default for PackedOptimizerLimits {
    fn default() -> Self {
        Self {
            max_tensors: 8192,
            max_rank: 16,
            max_groups: 128,
            max_elements: 4_000_000,
            max_arena_bytes: 256 * 1024 * 1024,
            tile_elements: 256,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedTensorInfo {
    pub id: u64,
    pub shape: Vec<usize>,
    pub group: usize,
    pub offset: usize,
    pub elements: usize,
    pub step: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedMemoryPlan {
    pub tensor_count: usize,
    pub logical_elements: usize,
    pub arena_scalar_elements: usize,
    pub state_capacity_bytes: usize,
    pub candidate_capacity_bytes: usize,
    pub gradient_capacity_bytes: usize,
    pub total_numeric_capacity_bytes: usize,
    pub tile_elements: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct PackedGradient<'a> {
    pub id: u64,
    pub values: &'a [f64],
}
#[derive(Clone, Copy, Debug)]
pub struct PackedStepOptions {
    pub loss_scale: f64,
    pub max_norm: Option<f64>,
}
impl Default for PackedStepOptions {
    fn default() -> Self {
        Self {
            loss_scale: 1.,
            max_norm: None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PackedStep {
    Applied {
        active_tensors: usize,
        active_elements: usize,
        tiles: usize,
        unclipped_norm: f64,
        clip_factor: f64,
    },
    Empty,
    SkippedOverflow,
}
#[derive(Debug)]
struct Arena {
    parameters: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
}
impl Arena {
    fn new(n: usize) -> Result<Self> {
        Ok(Self {
            parameters: zero(n)?,
            first: zero(n)?,
            second: zero(n)?,
        })
    }
    fn bytes(&self) -> usize {
        8 * (self.parameters.capacity() + self.first.capacity() + self.second.capacity())
    }
    fn copy_from(&mut self, other: &Arena) {
        self.parameters.copy_from_slice(&other.parameters);
        self.first.copy_from_slice(&other.first);
        self.second.copy_from_slice(&other.second);
    }
}
fn zero(n: usize) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| Error::Limit("packed optimizer allocation"))?;
    out.resize(n, 0.);
    Ok(out)
}
fn size(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |x, n| x.checked_mul(*n).ok_or(Error::Overflow))
}
#[derive(Debug)]
pub struct PackedOptimizer {
    tensors: Vec<PackedTensorInfo>,
    lookup: BTreeMap<u64, usize>,
    groups: Vec<PackedAlgorithm>,
    state: Arena,
    candidate: Arena,
    gradient: Vec<f64>,
    active: Vec<bool>,
    next_steps: Vec<u64>,
    tile_elements: usize,
}
impl PackedOptimizer {
    pub fn new(
        parameters: Vec<PackedParameter>,
        groups: Vec<PackedAlgorithm>,
        limits: PackedOptimizerLimits,
    ) -> Result<Self> {
        if parameters.is_empty()
            || parameters.len() > limits.max_tensors
            || groups.is_empty()
            || groups.len() > limits.max_groups
            || limits.tile_elements == 0
            || groups.iter().any(|g| !g.valid())
        {
            return Err(Error::Invalid("packed optimizer config"));
        }
        let mut tensors = Vec::with_capacity(parameters.len());
        let mut lookup = BTreeMap::new();
        let mut total = 0usize;
        for p in &parameters {
            if p.shape.len() > limits.max_rank
                || p.group >= groups.len()
                || lookup.insert(p.id, tensors.len()).is_some()
            {
                return Err(Error::Invalid("packed optimizer tensor"));
            }
            let n = size(&p.shape)?;
            if p.values.len() != n || p.values.iter().any(|v| !v.is_finite()) {
                return Err(Error::Invalid("packed optimizer parameter data"));
            }
            let offset = total;
            total = total.checked_add(n).ok_or(Error::Overflow)?;
            if total > limits.max_elements {
                return Err(Error::Limit("packed optimizer elements"));
            }
            tensors.push(PackedTensorInfo {
                id: p.id,
                shape: p.shape.clone(),
                group: p.group,
                offset,
                elements: n,
                step: 0,
            });
        }
        let bytes = total.checked_mul(7 * 8).ok_or(Error::Overflow)?;
        if bytes > limits.max_arena_bytes {
            return Err(Error::Limit("packed optimizer arena"));
        }
        let mut state = Arena::new(total)?;
        for (p, t) in parameters.iter().zip(&tensors) {
            state.parameters[t.offset..t.offset + t.elements].copy_from_slice(&p.values);
        }
        let candidate = Arena::new(total)?;
        let gradient = zero(total)?;
        let actual = state
            .bytes()
            .checked_add(candidate.bytes())
            .and_then(|x| x.checked_add(gradient.capacity() * 8))
            .ok_or(Error::Overflow)?;
        if actual > limits.max_arena_bytes {
            return Err(Error::Limit("packed optimizer arena capacity"));
        }
        let n = tensors.len();
        Ok(Self {
            tensors,
            lookup,
            groups,
            state,
            candidate,
            gradient,
            active: vec![false; n],
            next_steps: vec![0; n],
            tile_elements: limits.tile_elements,
        })
    }
    fn index(&self, id: u64) -> Result<usize> {
        self.lookup
            .get(&id)
            .copied()
            .ok_or(Error::Invalid("packed tensor id"))
    }
    fn range(&self, id: u64) -> Result<Range<usize>> {
        let t = &self.tensors[self.index(id)?];
        Ok(t.offset..t.offset + t.elements)
    }
    pub fn tensors(&self) -> &[PackedTensorInfo] {
        &self.tensors
    }
    pub fn parameters(&self, id: u64) -> Result<&[f64]> {
        Ok(&self.state.parameters[self.range(id)?])
    }
    pub fn moments(&self, id: u64) -> Result<(&[f64], &[f64])> {
        let r = self.range(id)?;
        Ok((&self.state.first[r.clone()], &self.state.second[r]))
    }
    pub fn memory(&self) -> PackedMemoryPlan {
        PackedMemoryPlan {
            tensor_count: self.tensors.len(),
            logical_elements: self.gradient.len(),
            arena_scalar_elements: self.gradient.len() * 7,
            state_capacity_bytes: self.state.bytes(),
            candidate_capacity_bytes: self.candidate.bytes(),
            gradient_capacity_bytes: self.gradient.capacity() * 8,
            total_numeric_capacity_bytes: self.state.bytes()
                + self.candidate.bytes()
                + self.gradient.capacity() * 8,
            tile_elements: self.tile_elements,
        }
    }
    /// Deterministic parameter-order traversal, not caller gradient order.
    /// A missing gradient skips that tensor entirely (including decoupled
    /// decay and step). An explicit zero gradient still runs the algorithm.
    pub fn step(
        &mut self,
        gradients: &[PackedGradient<'_>],
        options: PackedStepOptions,
    ) -> Result<PackedStep> {
        if !options.loss_scale.is_finite()
            || options.loss_scale <= 0.
            || options.max_norm.is_some_and(|x| !x.is_finite() || x <= 0.)
        {
            return Err(Error::Invalid("packed optimizer step options"));
        }
        if gradients.len() > self.tensors.len() {
            return Err(Error::Invalid("packed gradient count"));
        }
        self.active.fill(false);
        for g in gradients {
            let i = self.index(g.id)?;
            let t = &self.tensors[i];
            if self.active[i] || g.values.len() != t.elements {
                return Err(Error::Invalid("duplicate or malformed packed gradient"));
            }
            self.active[i] = true;
            self.gradient[t.offset..t.offset + t.elements].copy_from_slice(g.values);
        }
        if gradients.is_empty() {
            return Ok(PackedStep::Empty);
        }
        // Numerically stable global L2 from the active unscaled gradient
        // arena. NaN/Inf in any group skips all state changes.
        let mut scale = 0f64;
        let mut squares = 0f64;
        let mut active_elements = 0usize;
        for (i, t) in self.tensors.iter().enumerate() {
            self.next_steps[i] = t.step;
            if !self.active[i] {
                continue;
            }
            self.next_steps[i] = t.step.checked_add(1).ok_or(Error::Overflow)?;
            active_elements += t.elements;
            for g in &mut self.gradient[t.offset..t.offset + t.elements] {
                *g /= options.loss_scale;
                let x = g.abs();
                if !x.is_finite() {
                    return Ok(PackedStep::SkippedOverflow);
                }
                if x == 0. {
                    continue;
                }
                if scale < x {
                    let ratio = scale / x;
                    squares = 1. + squares * ratio * ratio;
                    scale = x;
                } else {
                    let ratio = x / scale;
                    squares += ratio * ratio;
                }
            }
        }
        let norm = scale * squares.sqrt();
        let clip = if let Some(max) = options.max_norm {
            if scale == 0. {
                1.
            } else {
                ((max / scale) / squares.sqrt()).min(1.)
            }
        } else {
            1.
        };
        self.candidate.copy_from(&self.state);
        // Run a single tiled traversal over active contiguous tensor ranges.
        // Per-tensor coefficient setup is outside the scalar hot loop.
        let mut tiles = 0usize;
        for (i, t) in self.tensors.iter().enumerate() {
            if !self.active[i] {
                continue;
            }
            let algorithm = self.groups[t.group];
            let step = self.next_steps[i] as f64;
            let (correction1, correction2) = match algorithm {
                PackedAlgorithm::AdamW { beta1, beta2, .. } => {
                    (1. - beta1.powf(step), 1. - beta2.powf(step))
                }
                PackedAlgorithm::Sgd { .. } => (1., 1.),
            };
            let end = t.offset + t.elements;
            let mut start = t.offset;
            while start < end {
                let stop = start.saturating_add(self.tile_elements).min(end);
                tiles += 1;
                for j in start..stop {
                    let g = self.gradient[j] * clip;
                    let p = self.state.parameters[j];
                    let (new, m, v) = match algorithm {
                        PackedAlgorithm::AdamW {
                            learning_rate,
                            beta1,
                            beta2,
                            epsilon,
                            weight_decay,
                        } => {
                            let m = beta1 * self.state.first[j] + (1. - beta1) * g;
                            let v = beta2 * self.state.second[j] + (1. - beta2) * g * g;
                            let new = p * (1. - learning_rate * weight_decay)
                                - learning_rate * (m / correction1)
                                    / ((v / correction2).sqrt() + epsilon);
                            (new, m, v)
                        }
                        PackedAlgorithm::Sgd {
                            learning_rate,
                            momentum,
                            nesterov,
                            weight_decay,
                        } => {
                            let g = g + weight_decay * p;
                            let m = momentum * self.state.first[j] + g;
                            let effective = if nesterov { g + momentum * m } else { m };
                            (p - learning_rate * effective, m, 0.)
                        }
                    };
                    if !new.is_finite() || !m.is_finite() || !v.is_finite() || v < 0. {
                        return Ok(PackedStep::SkippedOverflow);
                    }
                    self.candidate.parameters[j] = new;
                    self.candidate.first[j] = m;
                    self.candidate.second[j] = v;
                }
                start = stop;
            }
        }
        std::mem::swap(&mut self.state, &mut self.candidate);
        for (t, s) in self.tensors.iter_mut().zip(&self.next_steps) {
            t.step = *s;
        }
        Ok(PackedStep::Applied {
            active_tensors: gradients.len(),
            active_elements,
            tiles,
            unclipped_norm: norm,
            clip_factor: clip,
        })
    }
}
