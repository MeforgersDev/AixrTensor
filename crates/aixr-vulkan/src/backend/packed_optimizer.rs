use super::*;
/// Per-slot optimizer. All slots share one resident packed allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PackedGpuAlgorithm {
    AdamW {
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
    },
    Sgd {
        learning_rate: f32,
        momentum: f32,
        weight_decay: f32,
        nesterov: bool,
    },
}
impl PackedGpuAlgorithm {
    fn verify(self) -> Result<()> {
        let nonnegative = |x: f32| x.is_finite() && x >= 0.;
        let beta = |x: f32| (0. ..1.).contains(&x);
        let ok = match self {
            Self::AdamW {
                learning_rate,
                beta1,
                beta2,
                epsilon,
                weight_decay,
            } => {
                nonnegative(learning_rate)
                    && beta(beta1)
                    && beta(beta2)
                    && epsilon.is_finite()
                    && epsilon > 0.
                    && nonnegative(weight_decay)
            }
            Self::Sgd {
                learning_rate,
                momentum,
                weight_decay,
                nesterov,
            } => {
                nonnegative(learning_rate)
                    && beta(momentum)
                    && nonnegative(weight_decay)
                    && (!nesterov || momentum > 0.)
            }
        };
        if !ok {
            return Err(Error::InvalidShape(
                "invalid packed optimizer coefficients".into(),
            ));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackedGpuSlot {
    pub elements: usize,
    pub algorithm: PackedGpuAlgorithm,
}
#[derive(Debug)]
pub struct PackedGpuOptimizer {
    state: GpuBuffer,
    candidate: GpuBuffer,
    slots: Vec<PackedGpuSlot>,
    ends: Vec<u32>,
    steps: Vec<u64>,
    elements: usize,
    numeric_bytes: u64,
}
impl PackedGpuOptimizer {
    pub fn steps(&self) -> &[u64] {
        &self.steps
    }
    pub fn slots(&self) -> &[PackedGpuSlot] {
        &self.slots
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.state.allocation_bytes() + self.candidate.allocation_bytes()
    }
    pub fn elements(&self) -> usize {
        self.elements
    }
    /// Two actual resident arenas, each containing parameter, m and v planes.
    /// Excludes caller gradients, transient descriptor parameters and validation flag.
    pub fn logical_arena_bytes(&self) -> u64 {
        self.numeric_bytes
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedGpuStep {
    pub active_slots: usize,
    pub active_elements: usize,
    pub candidate_dispatches: u32,
    pub validation_download_bytes: u64,
}
impl VulkanBackend {
    /// Copy parameters to an independently owned native tensor; never expose
    /// aliases into the reusable transactional candidate arena.
    pub fn copy_packed_optimizer_parameters(
        &self,
        opt: &PackedGpuOptimizer,
        budget: crate::TransferBudget,
    ) -> Result<GpuBuffer> {
        self.copy_device_buffer(&opt.state, 0..opt.elements, budget)
            .map(|x| x.0)
    }
    pub fn download_packed_optimizer(&self, opt: &PackedGpuOptimizer) -> Result<Vec<f32>> {
        self.download(&opt.state)
    }
    pub fn create_packed_optimizer(
        &self,
        parameters: &[f32],
        slots: &[PackedGpuSlot],
        max_arena_bytes: u64,
    ) -> Result<PackedGpuOptimizer> {
        self.construct_packed_optimizer(parameters, slots, None, max_arena_bytes)
    }
    fn construct_packed_optimizer(
        &self,
        parameters: &[f32],
        slots: &[PackedGpuSlot],
        restored: Option<(&[f32], &[u64])>,
        max_arena_bytes: u64,
    ) -> Result<PackedGpuOptimizer> {
        if slots.is_empty() || slots.len() > 65536 {
            return Err(Error::InvalidShape(
                "packed optimizer slot count outside 1..=65536".into(),
            ));
        }
        let mut ends = Vec::with_capacity(slots.len());
        let mut total = 0usize;
        for slot in slots {
            slot.algorithm.verify()?;
            total = total.checked_add(slot.elements).ok_or(Error::Overflow)?;
            ends.push(u32::try_from(total).map_err(|_| Error::Overflow)?);
        }
        if total != parameters.len() || parameters.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidShape(
                "packed optimizer invalid initial parameters or length".into(),
            ));
        }
        let state_len = total.checked_mul(3).ok_or(Error::Overflow)?;
        let state_bytes =
            memory::f32_buffer_bytes(state_len, self.info().max_storage_buffer_range)?;
        let numeric_bytes = state_bytes.checked_mul(2).ok_or(Error::Overflow)?;
        if numeric_bytes > max_arena_bytes {
            return Err(Error::Limit {
                name: "packed optimizer resident arenas",
                requested: numeric_bytes,
                maximum: max_arena_bytes,
            });
        }
        memory::f32_buffer_bytes(3 + slots.len() * 9, self.info().max_storage_buffer_range)?;
        Kernel::PackedOptimizer.check_descriptor_limits(&self.ctx)?;
        if total != 0 {
            check_dispatch(
                [groups_for(total as u32, 64), 1, 1],
                self.info().max_compute_work_group_count,
            )?;
        }
        let (state, steps) = if let Some((planes, steps)) = restored {
            if planes.len() != state_len || steps.len() != slots.len() {
                return Err(Error::InvalidShape("invalid restored packed state".into()));
            }
            (self.upload(planes)?, steps.to_vec())
        } else {
            let mut host = vec![0.; state_len];
            host[..total].copy_from_slice(parameters);
            (self.upload(&host)?, vec![0; slots.len()])
        };
        Ok(PackedGpuOptimizer {
            state,
            candidate: self.empty_or_output(state_len)?,
            slots: slots.to_vec(),
            ends,
            steps,
            elements: total,
            numeric_bytes,
        })
    }
    /// Single heterogeneous candidate dispatch and device finite scan.
    /// The old resident arena is never modified, and counters advance only
    /// after all candidate values pass. An inactive slot ignores its gradient.
    /// Caller supplies a finite positive unscale/clip multiplier.
    pub fn step_packed_optimizer(
        &self,
        opt: &mut PackedGpuOptimizer,
        gradient: &GpuBuffer,
        active: &[bool],
        gradient_multiplier: f32,
    ) -> Result<PackedGpuStep> {
        self.check(&opt.state)?;
        self.check(&opt.candidate)?;
        self.check(gradient)?;
        if gradient.len() != opt.elements
            || active.len() != opt.slots.len()
            || !gradient_multiplier.is_finite()
            || gradient_multiplier <= 0.
        {
            return Err(Error::InvalidShape(
                "packed optimizer gradient metadata mismatch".into(),
            ));
        }
        let mut next = opt.steps.clone();
        let mut params = Vec::with_capacity(3 + opt.slots.len() * 9);
        params.extend([
            opt.elements as u32,
            opt.slots.len() as u32,
            gradient_multiplier.to_bits(),
        ]);
        let mut active_slots = 0;
        let mut active_elements = 0;
        for (i, slot) in opt.slots.iter().enumerate() {
            let enabled = active[i] && slot.elements > 0;
            if enabled {
                next[i] = next[i].checked_add(1).ok_or(Error::Overflow)?;
                active_slots += 1;
                active_elements += slot.elements;
            }
            let (mode, coeff) = match slot.algorithm {
                PackedGpuAlgorithm::AdamW {
                    learning_rate,
                    beta1,
                    beta2,
                    epsilon,
                    weight_decay,
                } => {
                    let t = next[i] as f64;
                    (
                        1,
                        [
                            learning_rate,
                            beta1,
                            beta2,
                            epsilon,
                            weight_decay,
                            (1. - (beta1 as f64).powf(t)) as f32,
                            (1. - (beta2 as f64).powf(t)) as f32,
                        ],
                    )
                }
                PackedGpuAlgorithm::Sgd {
                    learning_rate,
                    momentum,
                    weight_decay,
                    nesterov,
                } => (
                    if nesterov { 3 } else { 2 },
                    [learning_rate, momentum, 0., 0., weight_decay, 0., 0.],
                ),
            };
            params.extend([opt.ends[i], if enabled { mode } else { 0 }]);
            params.extend(coeff.map(f32::to_bits));
        }
        if active_elements == 0 {
            return Ok(PackedGpuStep {
                active_slots,
                active_elements,
                candidate_dispatches: 0,
                validation_download_bytes: 0,
            });
        }
        self.dispatch_allocations(
            Kernel::PackedOptimizer,
            &[&opt.state.allocation, &gradient.allocation],
            &opt.candidate,
            &params,
            [groups_for(opt.elements as u32, 64), 1, 1],
        )?;
        self.require_finite(&opt.candidate, "packed optimizer candidate")?;
        std::mem::swap(&mut opt.state, &mut opt.candidate);
        opt.steps = next;
        Ok(PackedGpuStep {
            active_slots,
            active_elements,
            candidate_dispatches: 1,
            validation_download_bytes: 4,
        })
    }
}

const CHECKPOINT_MAGIC: &[u8; 8] = b"AXVKOP01";
const SLOT_BYTES: usize = 40;
const HEADER_BYTES: usize = 24;
const DIGEST_BYTES: usize = 32;
fn slot_wire(slot: PackedGpuSlot) -> [u8; 32] {
    let (mode, parts) = match slot.algorithm {
        PackedGpuAlgorithm::AdamW {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
        } => (1u32, [learning_rate, beta1, beta2, epsilon, weight_decay]),
        PackedGpuAlgorithm::Sgd {
            learning_rate,
            momentum,
            weight_decay,
            nesterov,
        } => (
            if nesterov { 3 } else { 2 },
            [learning_rate, momentum, 0., 0., weight_decay],
        ),
    };
    let mut b = [0; 32];
    b[..8].copy_from_slice(&(slot.elements as u64).to_le_bytes());
    b[8..12].copy_from_slice(&mode.to_le_bytes());
    for (i, x) in parts.iter().enumerate() {
        let start = 12 + i * 4;
        b[start..start + 4].copy_from_slice(&x.to_le_bytes());
    }
    b
}
fn checkpoint_len(slots: usize, n: usize) -> Result<usize> {
    HEADER_BYTES
        .checked_add(slots.checked_mul(SLOT_BYTES).ok_or(Error::Overflow)?)
        .and_then(|x| x.checked_add(n.checked_mul(12)?))
        .and_then(|x| x.checked_add(DIGEST_BYTES))
        .ok_or(Error::Overflow)
}
fn checkpoint_cap(bytes: usize, cap: usize) -> Result<()> {
    if bytes > cap {
        return Err(Error::Limit {
            name: "packed optimizer checkpoint bytes",
            requested: bytes as u64,
            maximum: cap as u64,
        });
    }
    Ok(())
}
impl VulkanBackend {
    /// Explicit checkpoint readback. Versioned little-endian binary carries
    /// exact float bits, per-slot coefficients, geometry and step counters.
    /// Hash is an integrity check, not sender authentication.
    pub fn checkpoint_packed_optimizer(
        &self,
        opt: &PackedGpuOptimizer,
        max_wire_bytes: usize,
    ) -> Result<Vec<u8>> {
        use sha2::{Digest, Sha256};
        self.check(&opt.state)?;
        let len = checkpoint_len(opt.slots.len(), opt.elements)?;
        checkpoint_cap(len, max_wire_bytes)?;
        let mut out = Vec::with_capacity(len);
        out.extend(CHECKPOINT_MAGIC);
        out.extend((opt.slots.len() as u64).to_le_bytes());
        out.extend((opt.elements as u64).to_le_bytes());
        for (&slot, &step) in opt.slots.iter().zip(&opt.steps) {
            out.extend(slot_wire(slot));
            out.extend(step.to_le_bytes());
        }
        for v in self.download(&opt.state)? {
            out.extend(v.to_le_bytes());
        }
        out.extend(Sha256::digest(&out));
        debug_assert_eq!(out.len(), len);
        Ok(out)
    }
    /// Restore into independently allocated native arenas, validating caller
    /// supplied slot identity before allocating or uploading any tensor data.
    /// Forged hash with malformed metadata is still rejected.
    pub fn restore_packed_optimizer(
        &self,
        wire: &[u8],
        expected_slots: &[PackedGpuSlot],
        max_wire_bytes: usize,
        max_arena_bytes: u64,
    ) -> Result<PackedGpuOptimizer> {
        use sha2::{Digest, Sha256};
        checkpoint_cap(wire.len(), max_wire_bytes)?;
        if expected_slots.is_empty() || expected_slots.len() > 65536 {
            return Err(Error::InvalidShape(
                "invalid expected packed slot count".into(),
            ));
        }
        let n = expected_slots.iter().try_fold(0usize, |n, s| {
            s.algorithm.verify()?;
            n.checked_add(s.elements).ok_or(Error::Overflow)
        })?;
        let len = checkpoint_len(expected_slots.len(), n)?;
        if wire.len() != len || wire.get(..8) != Some(CHECKPOINT_MAGIC.as_slice()) {
            return Err(Error::InvalidShape(
                "packed optimizer checkpoint length or magic".into(),
            ));
        }
        if wire[8..16] != (expected_slots.len() as u64).to_le_bytes()
            || wire[16..24] != (n as u64).to_le_bytes()
        {
            return Err(Error::InvalidShape(
                "packed optimizer checkpoint header".into(),
            ));
        }
        let size = memory::f32_buffer_bytes(
            n.checked_mul(3).ok_or(Error::Overflow)?,
            self.info().max_storage_buffer_range,
        )?;
        let bytes = size.checked_mul(2).ok_or(Error::Overflow)?;
        if bytes > max_arena_bytes {
            return Err(Error::Limit {
                name: "packed optimizer resident arenas",
                requested: bytes,
                maximum: max_arena_bytes,
            });
        }
        let end = len - DIGEST_BYTES;
        if Sha256::digest(&wire[..end])[..] != wire[end..] {
            return Err(Error::InvalidShape(
                "packed optimizer checkpoint digest".into(),
            ));
        }
        let mut steps = Vec::with_capacity(expected_slots.len());
        for (slot, b) in expected_slots.iter().zip(
            wire[HEADER_BYTES..HEADER_BYTES + SLOT_BYTES * expected_slots.len()]
                .as_chunks::<SLOT_BYTES>()
                .0
                .iter(),
        ) {
            if b[..32] != slot_wire(*slot) {
                return Err(Error::InvalidShape(
                    "packed optimizer checkpoint slot mismatch".into(),
                ));
            }
            let step = u64::from_le_bytes(b[32..40].try_into().unwrap());
            if slot.elements == 0 && step != 0 {
                return Err(Error::InvalidShape(
                    "empty packed slot with nonzero step".into(),
                ));
            }
            steps.push(step);
        }
        let mut planes = Vec::with_capacity(n * 3);
        for b in wire[HEADER_BYTES + SLOT_BYTES * expected_slots.len()..end]
            .as_chunks::<4>()
            .0
            .iter()
        {
            let v = f32::from_le_bytes(*b);
            if !v.is_finite() {
                return Err(Error::NonFinite {
                    operation: "packed optimizer checkpoint",
                });
            }
            planes.push(v);
        }
        let mut offset = 0;
        for (s, &step) in expected_slots.iter().zip(&steps) {
            let range = offset..offset + s.elements;
            for i in range {
                let (m, v) = (planes[n + i], planes[2 * n + i]);
                // Second moment is always zero for SGD; initial moments
                // and steps are consistent, and Adam variance is nonnegative.
                if v < 0.
                    || (step == 0 && (m != 0. || v != 0.))
                    || matches!(s.algorithm, PackedGpuAlgorithm::Sgd { .. }) && v != 0.
                    || matches!(s.algorithm, PackedGpuAlgorithm::Sgd { momentum: 0., .. })
                        && m != 0.
                {
                    return Err(Error::InvalidShape(
                        "packed optimizer invalid checkpoint moments".into(),
                    ));
                }
            }
            offset += s.elements;
        }
        self.construct_packed_optimizer(
            &planes[..n],
            expected_slots,
            Some((&planes, &steps)),
            max_arena_bytes,
        )
    }
}
