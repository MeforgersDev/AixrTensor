//! A bounded native owning registry for quiescent relocation. Neither an
//! externally held VkBuffer nor a Vulkan address is mutated in place.
use crate::{
    AdapterPolicy, AdapterSelector, BinaryOp, Error, ExecutionStats, GpuBuffer, MemoryBudget,
    MemoryUsage, Result, StagingPoolConfig, SuballocationConfig, SuballocationPolicy,
    SuballocationPurge, SuballocationUsage, TransferBudget, UnaryOp, VulkanBackend,
};
use std::{
    collections::BTreeMap,
    sync::{Mutex, MutexGuard},
};

/// Opaque, process-local owner identity and monotonic allocation identity.
/// Relocating a live tensor does not invalidate its handle; removal does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RelocationHandle {
    owner: u64,
    id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelocationLimits {
    pub max_tensors: usize,
    pub max_logical_bytes: u64,
    pub max_copy_bytes_per_pass: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelocationState {
    pub live_tensors: usize,
    pub live_logical_bytes: u64,
    pub epoch: u64,
    pub allocation: SuballocationUsage,
    pub native: MemoryUsage,
    pub execution: ExecutionStats,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelocationReport {
    pub before: RelocationState,
    pub after: RelocationState,
    pub old_blocks: SuballocationPurge,
    pub native_copy_bytes: u64,
    pub moved_tensors: usize,
}

struct State {
    next_id: u64,
    epoch: u64,
    bytes: u64,
    entries: BTreeMap<u64, GpuBuffer>,
}

/// Owns a dedicated Vulkan session. All native commands retain their private
/// leases and complete synchronously under the registry mutex. The mutex
/// excludes operations, releases and compaction from each other; no public
/// method returns a raw buffer, device handle or borrowed tensor view.
/// Consequently all registry-owned resources are quiescent at a move.
pub struct RelocatableStore {
    backend: VulkanBackend,
    limits: RelocationLimits,
    state: Mutex<State>,
}
impl RelocatableStore {
    pub fn open(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: MemoryBudget,
        config: SuballocationConfig,
        allocator: SuballocationPolicy,
        limits: RelocationLimits,
    ) -> Result<Self> {
        if limits.max_tensors == 0 || limits.max_tensors > 1_048_576 {
            return Err(Error::InvalidShape(
                "invalid relocation metadata cap".into(),
            ));
        }
        let backend = VulkanBackend::open_with_suballocation_policy(
            selector,
            policy,
            budget,
            StagingPoolConfig::DISABLED,
            config,
            allocator,
        )?;
        Ok(Self {
            backend,
            limits,
            state: Mutex::new(State {
                next_id: 1,
                epoch: 0,
                bytes: 0,
                entries: BTreeMap::new(),
            }),
        })
    }
    pub fn adapter(&self) -> &crate::DeviceInfo {
        self.backend.info()
    }
    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| Error::Internal("relocation registry poisoned".into()))
    }
    fn admit(&self, state: &State, elements: usize) -> Result<u64> {
        let count = state.entries.len().checked_add(1).ok_or(Error::Overflow)?;
        if count > self.limits.max_tensors {
            return Err(Error::Limit {
                name: "relocation tensor count",
                requested: count as u64,
                maximum: self.limits.max_tensors as u64,
            });
        }
        let bytes = u64::try_from(elements)
            .map_err(|_| Error::Overflow)?
            .checked_mul(4)
            .ok_or(Error::Overflow)?;
        let total = state.bytes.checked_add(bytes).ok_or(Error::Overflow)?;
        if total > self.limits.max_logical_bytes {
            return Err(Error::Limit {
                name: "relocation logical bytes",
                requested: total,
                maximum: self.limits.max_logical_bytes,
            });
        }
        state.next_id.checked_add(1).ok_or(Error::Overflow)?;
        Ok(total)
    }
    fn insert(&self, state: &mut State, buffer: GpuBuffer, total: u64) -> RelocationHandle {
        let id = state.next_id;
        state.next_id += 1;
        state.bytes = total;
        state.entries.insert(id, buffer);
        RelocationHandle {
            owner: self.backend.session_id(),
            id,
        }
    }
    fn get<'a>(&self, state: &'a State, handle: RelocationHandle) -> Result<&'a GpuBuffer> {
        if handle.owner != self.backend.session_id() {
            return Err(Error::ForeignBuffer);
        }
        state
            .entries
            .get(&handle.id)
            .ok_or_else(|| Error::InvalidShape("stale relocation handle".into()))
    }
    pub fn upload(&self, values: &[f32]) -> Result<RelocationHandle> {
        let mut state = self.lock()?;
        let total = self.admit(&state, values.len())?;
        let buffer = self.backend.upload(values)?;
        Ok(self.insert(&mut state, buffer, total))
    }
    pub fn download(&self, handle: RelocationHandle) -> Result<Vec<f32>> {
        let state = self.lock()?;
        self.backend.download(self.get(&state, handle)?)
    }
    pub fn unary(&self, op: UnaryOp, input: RelocationHandle) -> Result<RelocationHandle> {
        let mut state = self.lock()?;
        let buffer = self.get(&state, input)?;
        let total = self.admit(&state, buffer.len())?;
        let output = self.backend.unary_buffer(op, buffer)?;
        Ok(self.insert(&mut state, output, total))
    }
    pub fn binary(
        &self,
        op: BinaryOp,
        a: RelocationHandle,
        b: RelocationHandle,
    ) -> Result<RelocationHandle> {
        let mut state = self.lock()?;
        let lhs = self.get(&state, a)?;
        let rhs = self.get(&state, b)?;
        if lhs.len() != rhs.len() {
            return Err(Error::InvalidShape(
                "relocation binary length mismatch".into(),
            ));
        }
        let total = self.admit(&state, lhs.len())?;
        let output = self.backend.binary_buffers(op, lhs, rhs)?;
        Ok(self.insert(&mut state, output, total))
    }
    pub fn matmul(
        &self,
        a: RelocationHandle,
        b: RelocationHandle,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<RelocationHandle> {
        let mut state = self.lock()?;
        let lhs = self.get(&state, a)?;
        let rhs = self.get(&state, b)?;
        let total = self.admit(&state, m.checked_mul(n).ok_or(Error::Overflow)?)?;
        let output = self.backend.matmul_buffers(lhs, rhs, m, k, n)?;
        Ok(self.insert(&mut state, output, total))
    }
    pub fn remove(&self, handle: RelocationHandle) -> Result<()> {
        let mut state = self.lock()?;
        let bytes = self.get(&state, handle)?.logical_bytes();
        state.entries.remove(&handle.id);
        state.bytes -= bytes;
        Ok(())
    }
    fn snapshot_locked(&self, state: &State) -> RelocationState {
        RelocationState {
            live_tensors: state.entries.len(),
            live_logical_bytes: state.bytes,
            epoch: state.epoch,
            allocation: self
                .backend
                .suballocation_usage()
                .expect("private backend always shared"),
            native: self.backend.memory_usage(),
            execution: self.backend.stats(),
        }
    }
    pub fn snapshot(&self) -> Result<RelocationState> {
        let state = self.lock()?;
        Ok(self.snapshot_locked(&state))
    }
    /// Retire old blocks, then copy all live buffers in descending physical
    /// size into fresh native backing. Only after every fence succeeds are
    /// owners replaced atomically. Failure can leave old blocks retired
    /// (no new allocations into those blocks), but preserves all old handle
    /// values and epoch; no half-relocated registry is published.
    pub fn compact(&self) -> Result<RelocationReport> {
        let mut state = self.lock()?;
        self.backend.check_health()?;
        let before = self.snapshot_locked(&state);
        if state.bytes > self.limits.max_copy_bytes_per_pass {
            return Err(Error::Limit {
                name: "relocation copy budget",
                requested: state.bytes,
                maximum: self.limits.max_copy_bytes_per_pass,
            });
        }
        let epoch = state.epoch.checked_add(1).ok_or(Error::Overflow)?;
        let mut plan = Vec::new();
        plan.try_reserve_exact(state.entries.len())
            .map_err(|_| Error::Internal("relocation plan metadata".into()))?;
        plan.extend(
            state
                .entries
                .iter()
                .map(|(&id, value)| (id, value.allocation_bytes())),
        );
        plan.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let old_blocks = self
            .backend
            .purge_suballocation()
            .expect("private backend always shared");
        let mut replacements = BTreeMap::new();
        for (id, _) in plan {
            let input = &state.entries[&id];
            let (output, _) = self.backend.copy_device_buffer(
                input,
                0..input.len(),
                TransferBudget::UNLIMITED,
            )?;
            replacements.insert(id, output);
        }
        // All copies have completed their native fences. No method outside
        // this lock can access these private buffers. Swap then drop old
        // bindings; retired block owners release at their last lease.
        let prior = std::mem::replace(&mut state.entries, replacements);
        state.epoch = epoch;
        drop(prior);
        let after = self.snapshot_locked(&state);
        Ok(RelocationReport {
            before,
            after,
            old_blocks,
            native_copy_bytes: state.bytes,
            moved_tensors: state.entries.len(),
        })
    }
}
