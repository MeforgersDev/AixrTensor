//! Strict opt-in memory-type/heap fallback. Only driver-compatible,
//! DEVICE_LOCAL types admitted by the caller and advisory budget are tried.
//! No CPU memory fallback or relaxation of required placement flags.
use super::{Allocation, Backing};
use crate::{
    context::Context, ledger::Category, DriverBudgetPolicy, DriverBudgetSnapshot, Error, Result,
};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankedMemoryPolicy {
    /// Vulkan memory-type index mask. Zero explicitly admits none.
    pub allowed_memory_types: u32,
    /// Heap mask; excludes even otherwise compatible types.
    pub excluded_heaps: u32,
    /// Preferred Vulkan property-bit mask, not relaxed requirements.
    pub preferred_property_bits: u32,
    /// Bound number of actual allocation attempts after ranking.
    pub max_attempts: u8,
    /// If present, advisory driver budget is required; do not silently drop
    /// the policy on a driver without VK_EXT_memory_budget.
    pub driver_budget: Option<DriverBudgetPolicy>,
}
impl Default for RankedMemoryPolicy {
    fn default() -> Self {
        Self {
            allowed_memory_types: u32::MAX,
            excluded_heaps: 0,
            preferred_property_bits: 0,
            max_attempts: 32,
            driver_budget: None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryCandidateStatus {
    Eligible,
    Incompatible,
    Excluded,
    MissingDeviceLocal,
    HeapTooSmall,
    DriverBudgetDenied,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankedMemoryCandidate {
    pub memory_type_index: u32,
    pub heap_index: u32,
    pub property_bits: u32,
    pub heap_bytes: u64,
    pub preferred_matches: u32,
    pub advisory_headroom: Option<u64>,
    pub status: MemoryCandidateStatus,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankedMemoryPlan {
    pub requirement_bytes: u64,
    pub requirement_alignment: u64,
    pub native_memory_type_bits: u32,
    pub driver_requires_dedicated: bool,
    pub driver_prefers_dedicated: bool,
    pub candidates: Vec<RankedMemoryCandidate>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeAttemptStatus {
    OutOfDeviceMemory,
    Allocated,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeMemoryAttempt {
    pub memory_type_index: u32,
    pub heap_index: u32,
    pub status: NativeAttemptStatus,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankedAllocationReport {
    pub plan: RankedMemoryPlan,
    pub attempts: Vec<NativeMemoryAttempt>,
    pub memory_type_index: u32,
    pub heap_index: u32,
    pub allocation_bytes: u64,
}
fn rank(
    properties: &vk::PhysicalDeviceMemoryProperties,
    req: vk::MemoryRequirements,
    policy: RankedMemoryPolicy,
    budget: Option<&DriverBudgetSnapshot>,
) -> Result<Vec<RankedMemoryCandidate>> {
    if policy.max_attempts == 0 || policy.max_attempts > 32 {
        return Err(Error::InvalidShape(
            "ranked memory attempts must be 1..32".into(),
        ));
    }
    if req.size == 0 || !req.alignment.is_power_of_two() {
        return Err(Error::Internal("invalid native memory requirements".into()));
    }
    let mut candidates = Vec::with_capacity(properties.memory_type_count as usize);
    for (i, t) in properties.memory_types[..properties.memory_type_count as usize]
        .iter()
        .enumerate()
    {
        let heap = properties
            .memory_heaps
            .get(t.heap_index as usize)
            .filter(|_| t.heap_index < properties.memory_heap_count)
            .ok_or_else(|| Error::Internal("memory type references absent heap".into()))?;
        let bit = 1u32.checked_shl(i as u32).ok_or(Error::Overflow)?;
        let heap_bit = 1u32.checked_shl(t.heap_index).ok_or(Error::Overflow)?;
        let headroom = budget
            .and_then(|b| b.heaps.get(t.heap_index as usize))
            .map(|h| h.estimated_headroom());
        let status = if req.memory_type_bits & bit == 0 {
            MemoryCandidateStatus::Incompatible
        } else if policy.allowed_memory_types & bit == 0 || policy.excluded_heaps & heap_bit != 0 {
            MemoryCandidateStatus::Excluded
        } else if !t
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            MemoryCandidateStatus::MissingDeviceLocal
        } else if heap.size < req.size {
            MemoryCandidateStatus::HeapTooSmall
        } else if let Some(p) = policy.driver_budget {
            let b = budget.ok_or_else(|| {
                Error::Unsupported("ranked heap policy needs actual driver budget".into())
            })?;
            if b.pressure_decision(t.heap_index as usize, req.size, p)?
                .permitted
            {
                MemoryCandidateStatus::Eligible
            } else {
                MemoryCandidateStatus::DriverBudgetDenied
            }
        } else {
            MemoryCandidateStatus::Eligible
        };
        candidates.push(RankedMemoryCandidate {
            memory_type_index: i as u32,
            heap_index: t.heap_index,
            property_bits: t.property_flags.as_raw(),
            heap_bytes: heap.size,
            preferred_matches: (t.property_flags.as_raw() & policy.preferred_property_bits)
                .count_ones(),
            advisory_headroom: headroom,
            status,
        });
    }
    // Eligible first, preferred bits then estimated/nominal capacity, then
    // deterministic lower memory-type index. Actual allocation remains the
    // authority; advisory heap size never becomes a promised free budget.
    candidates.sort_unstable_by_key(|c| {
        (
            c.status != MemoryCandidateStatus::Eligible,
            std::cmp::Reverse(c.preferred_matches),
            std::cmp::Reverse(c.advisory_headroom.unwrap_or(c.heap_bytes)),
            c.memory_type_index,
        )
    });
    Ok(candidates)
}

struct Unbound {
    ctx: Arc<Context>,
    buffer: vk::Buffer,
}
impl Drop for Unbound {
    fn drop(&mut self) {
        if self.buffer != vk::Buffer::null() && self.ctx.may_destroy() {
            unsafe { self.ctx.device.destroy_buffer(self.buffer, None) }
        }
    }
}
fn create_unbound(ctx: Arc<Context>, bytes: u64) -> Result<Unbound> {
    ctx.check_health()?;
    if bytes == 0 {
        return Err(Error::InvalidShape("zero ranked backing request".into()));
    }
    let buffer = unsafe {
        ctx.device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(super::SPECIAL_USAGE)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| Error::vk("vkCreateBuffer ranked", e))?;
    Ok(Unbound { ctx, buffer })
}
fn make_plan(resource: &Unbound, policy: RankedMemoryPolicy) -> Result<RankedMemoryPlan> {
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut req2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    unsafe {
        resource.ctx.device.get_buffer_memory_requirements2(
            &vk::BufferMemoryRequirementsInfo2::default().buffer(resource.buffer),
            &mut req2,
        )
    };
    let requirement = req2.memory_requirements;
    let budget = policy
        .driver_budget
        .map(|_| resource.ctx.query_driver_budget())
        .transpose()?;
    let candidates = rank(&resource.ctx.memory, requirement, policy, budget.as_ref())?;
    Ok(RankedMemoryPlan {
        requirement_bytes: requirement.size,
        requirement_alignment: requirement.alignment,
        native_memory_type_bits: requirement.memory_type_bits,
        driver_requires_dedicated: dedicated.requires_dedicated_allocation != 0,
        driver_prefers_dedicated: dedicated.prefers_dedicated_allocation != 0,
        candidates,
    })
}
impl Allocation {
    pub(crate) fn ranked_plan(
        ctx: Arc<Context>,
        bytes: u64,
        policy: RankedMemoryPolicy,
    ) -> Result<RankedMemoryPlan> {
        let resource = create_unbound(ctx, bytes)?;
        make_plan(&resource, policy)
    }
    pub(crate) fn ranked_storage(
        ctx: Arc<Context>,
        bytes: u64,
        policy: RankedMemoryPolicy,
    ) -> Result<(Self, RankedAllocationReport)> {
        let mut resource = create_unbound(ctx.clone(), bytes)?;
        let plan = make_plan(&resource, policy)?;
        let mut report = Vec::new();
        let mut last_error = None;
        for c in plan
            .candidates
            .iter()
            .filter(|c| c.status == MemoryCandidateStatus::Eligible)
            .take(policy.max_attempts as usize)
        {
            // Global ledger pressure cannot be fixed by trying another heap:
            // preserve that error rather than issuing speculative allocations.
            let mut reservation = ctx.ledger.reserve_at(
                Category::Tensor,
                plan.requirement_bytes,
                "ranked-buffer",
                c.memory_type_index,
                ctx.memory.memory_types[c.memory_type_index as usize].heap_index,
            )?;
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(resource.buffer);
            let mut allocate = vk::MemoryAllocateInfo::default()
                .allocation_size(plan.requirement_bytes)
                .memory_type_index(c.memory_type_index);
            if plan.driver_requires_dedicated || plan.driver_prefers_dedicated {
                allocate = allocate.push_next(&mut dedicated);
            }
            let memory = match unsafe { ctx.allocate_memory(&allocate, Category::Tensor) } {
                Ok(v) => v,
                Err(e) if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
                    last_error = Some(Error::vk("vkAllocateMemory ranked", e));
                    report.push(NativeMemoryAttempt {
                        memory_type_index: c.memory_type_index,
                        heap_index: c.heap_index,
                        status: NativeAttemptStatus::OutOfDeviceMemory,
                    });
                    continue;
                }
                Err(e) => return Err(Error::vk("vkAllocateMemory ranked", e)),
            };
            if let Err(e) = unsafe { ctx.device.bind_buffer_memory(resource.buffer, memory, 0) } {
                if ctx.may_destroy() {
                    unsafe { ctx.device.free_memory(memory, None) }
                } else {
                    reservation.retain();
                }
                return Err(Error::vk("vkBindBufferMemory ranked", e));
            }
            reservation.commit();
            report.push(NativeMemoryAttempt {
                memory_type_index: c.memory_type_index,
                heap_index: c.heap_index,
                status: NativeAttemptStatus::Allocated,
            });
            let buffer = std::mem::replace(&mut resource.buffer, vk::Buffer::null());
            let memory_type_index = c.memory_type_index;
            let heap_index = c.heap_index;
            let allocation_bytes = plan.requirement_bytes;
            let flags = vk::MemoryPropertyFlags::from_raw(c.property_bits);
            return Ok((
                Self {
                    ctx,
                    buffer,
                    memory,
                    bytes,
                    allocation_bytes,
                    flags,
                    backing: Backing::Dedicated(reservation),
                    attribution: None,
                }
                .register_resource("ranked-buffer")?,
                RankedAllocationReport {
                    plan,
                    attempts: report,
                    memory_type_index,
                    heap_index,
                    allocation_bytes,
                },
            ));
        }
        Err(last_error.unwrap_or(Error::NoMemoryType {
            required: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            type_bits: plan.native_memory_type_bits,
        }))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_respects_type_heap_flags_and_deterministic_order() {
        let mut seed = 0x5062_70eau64;
        for _ in 0..4096 {
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 32) as u32
            };
            let mut properties = vk::PhysicalDeviceMemoryProperties {
                memory_type_count: 8,
                memory_heap_count: 4,
                ..Default::default()
            };
            for heap in properties.memory_heaps.iter_mut().take(4) {
                heap.size = u64::from(next() % 16384);
            }
            for memory in properties.memory_types.iter_mut().take(8) {
                memory.heap_index = next() % 4;
                memory.property_flags = vk::MemoryPropertyFlags::from_raw(next() % 16);
            }
            let req = vk::MemoryRequirements {
                size: 1 + u64::from(next() % 8192),
                alignment: 64,
                memory_type_bits: next() % 256,
            };
            let policy = RankedMemoryPolicy {
                allowed_memory_types: next() % 256,
                excluded_heaps: next() % 16,
                preferred_property_bits: next() % 16,
                max_attempts: 8,
                driver_budget: None,
            };
            let got = rank(&properties, req, policy, None).unwrap();
            let mut expected = (0..8)
                .filter(|i| {
                    let t = properties.memory_types[*i];
                    req.memory_type_bits & (1 << i) != 0
                        && policy.allowed_memory_types & (1 << i) != 0
                        && policy.excluded_heaps & (1 << t.heap_index) == 0
                        && t.property_flags.as_raw() & 1 != 0
                        && properties.memory_heaps[t.heap_index as usize].size >= req.size
                })
                .collect::<Vec<_>>();
            expected.sort_by(|a, b| {
                let a_type = properties.memory_types[*a];
                let b_type = properties.memory_types[*b];
                let pa =
                    (a_type.property_flags.as_raw() & policy.preferred_property_bits).count_ones();
                let pb =
                    (b_type.property_flags.as_raw() & policy.preferred_property_bits).count_ones();
                pb.cmp(&pa)
                    .then_with(|| {
                        properties.memory_heaps[b_type.heap_index as usize]
                            .size
                            .cmp(&properties.memory_heaps[a_type.heap_index as usize].size)
                    })
                    .then_with(|| a.cmp(b))
            });
            assert_eq!(
                got.iter()
                    .filter(|c| c.status == MemoryCandidateStatus::Eligible)
                    .map(|c| c.memory_type_index as usize)
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }
}
