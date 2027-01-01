use crate::{
    instance::{select_index, AdapterPolicy, AdapterSelector, DeviceInfo, InstanceState},
    Error, Result,
};
use ash::{vk, Device};
use std::sync::{
    atomic::{AtomicU64, AtomicU8, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

const HEALTHY: u8 = 0;
const LOST: u8 = 1;
const UNKNOWN: u8 = 2;
// Process-local monotonically allocated identity, not a native handle.
static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
fn allocate_session_id() -> Result<u64> {
    let mut id = NEXT_SESSION.load(Ordering::Relaxed);
    loop {
        let next = id.checked_add(1).ok_or(Error::Overflow)?;
        match NEXT_SESSION.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(id),
            Err(observed) => id = observed,
        }
    }
}

pub(crate) struct Context {
    pub(crate) session_id: u64,
    pub(crate) compute_profile: Mutex<Option<crate::backend::compute_profile::Profiler>>,
    pub(crate) native_cache: Mutex<Option<crate::pipeline_cache::NativePipelineCache>>,
    pub(crate) transient: Mutex<crate::transient_pool::TransientPool>,
    pub(crate) ledger: Arc<crate::ledger::MemoryLedger>,
    // Instance retained until device/dispatch-table destruction.
    pub(crate) instance: Option<Arc<InstanceState>>,
    pub(crate) device: Device,
    pub(crate) info: DeviceInfo,
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) memory_budget_extension: bool,
    pub(crate) memory_priority: Option<crate::MemoryPriorityPolicy>,
    pub(crate) buffer_address_extension: bool,
    pub(crate) external_memory_fd: bool,
    pub(crate) non_coherent_atom_size: u64,
    pub(crate) queue: vk::Queue,
    command_pool: vk::CommandPool,
    queue_lock: Mutex<()>,
    health: AtomicU8,
}
impl Context {
    pub(crate) fn new(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
    ) -> Result<Arc<Self>> {
        Self::new_prioritized(selector, policy, budget, None)
    }
    pub(crate) fn new_prioritized(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
        memory_priority: Option<crate::MemoryPriorityPolicy>,
    ) -> Result<Arc<Self>> {
        if let Some(p) = memory_priority {
            p.validate()?;
        }
        let session_id = allocate_session_id()?;
        let instance = InstanceState::new()?;
        let devices = instance.enumerate()?;
        let infos: Vec<_> = devices
            .iter()
            .enumerate()
            .map(|(index, &physical)| instance.info(index, physical))
            .collect();
        let index = select_index(selector, &infos)?;
        let physical = devices[index];
        let info = infos
            .into_iter()
            .nth(index)
            .ok_or_else(|| Error::Internal("selected device missing".into()))?;
        if policy == AdapterPolicy::PhysicalGpuOnly && !info.kind.is_physical_gpu() {
            return Err(Error::DeviceKindMismatch(format!(
                "{} ({:?})",
                info.name, info.kind
            )));
        }
        if info.api_version < vk::API_VERSION_1_1 {
            return Err(Error::Unsupported(format!(
                "{} does not support Vulkan 1.1",
                info.name
            )));
        }
        if info.max_compute_work_group_invocations < 64
            || info.max_compute_work_group_size[0] < 64
            || info.max_compute_work_group_size[1] < 8
            || info.max_compute_shared_memory_size < 1280
        {
            return Err(Error::Unsupported(
                "minimum compute workgroup size/shared memory not met".into(),
            ));
        }
        let family = info
            .compute_queue_family
            .ok_or_else(|| Error::Unsupported("no compute queue".into()))?;
        let non_coherent_atom_size =
            unsafe { instance.instance.get_physical_device_properties(physical) }
                .limits
                .non_coherent_atom_size;
        if !non_coherent_atom_size.is_power_of_two() {
            return Err(Error::Internal("invalid nonCoherentAtomSize".into()));
        }
        let memory = unsafe {
            instance
                .instance
                .get_physical_device_memory_properties(physical)
        };
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let extensions = unsafe {
            instance
                .instance
                .enumerate_device_extension_properties(physical)
        }
        .map_err(|e| Error::vk("vkEnumerateDeviceExtensionProperties", e))?;
        let has_extension = |name: &std::ffi::CStr| {
            extensions.iter().any(|extension| unsafe {
                std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) == name
            })
        };
        let memory_budget_extension = has_extension(ash::ext::memory_budget::NAME);
        // Instance requests Vulkan 1.1: only enable the explicitly
        // advertised KHR extension, not a guessed core-1.2 dispatch path.
        let mut address_features = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let buffer_address_extension = if has_extension(ash::khr::buffer_device_address::NAME) {
            let mut queried =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut address_features);
            unsafe {
                instance
                    .instance
                    .get_physical_device_features2(physical, &mut queried)
            };
            address_features.buffer_device_address != 0
        } else {
            false
        };
        let external_memory_fd =
            cfg!(target_os = "linux") && has_extension(ash::khr::external_memory_fd::NAME);
        let mut priority_feature = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
        if memory_priority.is_some() {
            if !has_extension(ash::ext::memory_priority::NAME) {
                return Err(Error::Unsupported(
                    "VK_EXT_memory_priority not advertised by selected device".into(),
                ));
            }
            let mut queried =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut priority_feature);
            unsafe {
                instance
                    .instance
                    .get_physical_device_features2(physical, &mut queried)
            };
            if priority_feature.memory_priority == 0 {
                return Err(Error::Unsupported(
                    "memoryPriority device feature not advertised".into(),
                ));
            }
        }
        let mut enabled_extensions = Vec::new();
        if memory_priority.is_some() {
            enabled_extensions.push(ash::ext::memory_priority::NAME.as_ptr());
        }
        if memory_budget_extension {
            enabled_extensions.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        if buffer_address_extension {
            enabled_extensions.push(ash::khr::buffer_device_address::NAME.as_ptr());
        }
        if external_memory_fd {
            enabled_extensions.push(ash::khr::external_memory_fd::NAME.as_ptr());
        }
        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .shader_int64(info.shader_int64)
            .shader_float64(info.shader_float64);
        let mut address_enabled = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
            .buffer_device_address(buffer_address_extension);
        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&enabled_features)
            .enabled_extension_names(&enabled_extensions);
        if buffer_address_extension {
            create_info = create_info.push_next(&mut address_enabled);
        }
        // Query structure may have been written by the driver; use a fresh
        // enabled feature with no borrowed query-chain pointers.
        let mut priority_enabled =
            vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
        if memory_priority.is_some() {
            create_info = create_info.push_next(&mut priority_enabled);
        }
        let device = unsafe {
            instance
                .instance
                .create_device(physical, &create_info, None)
        }
        .map_err(|e| Error::vk("vkCreateDevice", e))?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                unsafe { device.destroy_device(None) };
                return Err(Error::vk("vkCreateCommandPool", err));
            }
        };
        let ledger = crate::ledger::MemoryLedger::new(budget, info.max_memory_allocation_count);
        Ok(Arc::new(Self {
            session_id,
            compute_profile: Mutex::new(None),
            native_cache: Mutex::new(None),
            transient: Mutex::new(crate::transient_pool::TransientPool::default()),
            ledger,
            instance: Some(instance),
            device,
            info,
            memory,
            physical,
            memory_budget_extension,
            memory_priority,
            buffer_address_extension,
            external_memory_fd,
            non_coherent_atom_size,
            queue,
            command_pool,
            queue_lock: Mutex::new(()),
            health: AtomicU8::new(HEALTHY),
        }))
    }
    /// Apply the priority extension on every physical allocation, preserving
    /// the existing chain (dedicated/export/import/device-address requests).
    pub(crate) unsafe fn allocate_memory(
        &self,
        info: &vk::MemoryAllocateInfo<'_>,
        category: crate::ledger::Category,
    ) -> std::result::Result<vk::DeviceMemory, vk::Result> {
        if let Some(policy) = self.memory_priority {
            let mut priority =
                vk::MemoryPriorityAllocateInfoEXT::default().priority(policy.value(category));
            let info = (*info).push_next(&mut priority);
            unsafe { self.device.allocate_memory(&info, None) }
        } else {
            unsafe { self.device.allocate_memory(info, None) }
        }
    }
    pub(crate) fn check_health(&self) -> Result<()> {
        if self.health.load(Ordering::Acquire) == HEALTHY {
            Ok(())
        } else {
            Err(Error::UnusableDevice)
        }
    }
    // If waiting for submitted work failed and completion couldn't be established,
    // destruction/reuse of referenced native resources would be unsound. Leak
    // them instead (extraordinary driver-error path); reject all new submissions.
    pub(crate) fn may_destroy(&self) -> bool {
        self.health.load(Ordering::Acquire) != UNKNOWN
    }
    fn recover_submit_failure(&self, err: vk::Result) {
        if err == vk::Result::ERROR_DEVICE_LOST {
            self.health.store(LOST, Ordering::Release);
            self.transient
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .drain(self);
            return;
        }
        match unsafe { self.device.device_wait_idle() } {
            Ok(()) => {}
            Err(e) if e == vk::Result::ERROR_DEVICE_LOST => {
                self.health.store(LOST, Ordering::Release);
                self.transient
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .drain(self);
            }
            Err(_) => self.health.store(UNKNOWN, Ordering::Release),
        }
    }

    /// Record then synchronously submit one command buffer. Queue/pool access is
    /// externally synchronized by a mutex. Callers retain all referenced buffers
    /// and descriptor objects until the completion fence returns.
    pub(crate) fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<Duration> {
        self.check_health()?;
        let _lock = self
            .queue_lock
            .lock()
            .map_err(|_| Error::Internal("queue mutex poisoned".into()))?;
        self.check_health()?;
        let commands = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| Error::vk("vkAllocateCommandBuffers", e))?;
        let command = *commands
            .first()
            .ok_or_else(|| Error::Internal("empty command allocation".into()))?;
        let mut resources = SubmissionResources {
            ctx: self,
            command,
            fence: vk::Fence::null(),
        };
        unsafe {
            self.device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|e| Error::vk("vkBeginCommandBuffer", e))?;
        record(command);
        unsafe { self.device.end_command_buffer(command) }
            .map_err(|e| Error::vk("vkEndCommandBuffer", e))?;
        resources.fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| Error::vk("vkCreateFence", e))?;
        let command_buffers = [command];
        let submit = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        let begin = Instant::now();
        if let Err(err) = unsafe {
            self.device
                .queue_submit(self.queue, &submit, resources.fence)
        } {
            self.recover_submit_failure(err);
            return Err(Error::vk("vkQueueSubmit", err));
        }
        if let Err(err) = unsafe {
            self.device
                .wait_for_fences(&[resources.fence], true, u64::MAX)
        } {
            self.recover_submit_failure(err);
            return Err(Error::vk("vkWaitForFences", err));
        }
        Ok(begin.elapsed())
    }
}
struct SubmissionResources<'a> {
    ctx: &'a Context,
    command: vk::CommandBuffer,
    fence: vk::Fence,
}
impl Drop for SubmissionResources<'_> {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe {
                if self.fence != vk::Fence::null() {
                    self.ctx.device.destroy_fence(self.fence, None);
                }
                self.ctx
                    .device
                    .free_command_buffers(self.ctx.command_pool, &[self.command]);
            }
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if !self.may_destroy() {
            // Keep the loader and instance alive along with the abandoned device
            // resources. This is preferable to freeing possibly in-flight memory.
            if let Some(instance) = self.instance.take() {
                std::mem::forget(instance);
            }
            return;
        }
        let profile = self
            .compute_profile
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(p) = profile {
            p.destroy(self);
        }
        let mut transient = std::mem::take(
            self.transient
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        transient.drain(self);
        unsafe {
            // Every synchronous submission awaited its fence. Async event owners
            // retain Context until they drain. Device-lost is
            // already terminal, and in that case destruction is still possible.
            if let Some(cache) = self
                .native_cache
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                self.device.destroy_pipeline_cache(cache.handle, None);
            }
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
        }
    }
}

/// Owns one independently recorded native submission. Each asynchronous event
/// uses a private transient command pool; recording/freeing it does not borrow
/// the shared synchronous pool. Waiting/polling never holds the queue mutex.
/// Callers MUST retain every resource referenced by the command until this
/// owner has completed or been dropped (field order enforces this in the
/// asynchronous executor).
pub(crate) struct NativeSubmission {
    ctx: Arc<Context>,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    armed: bool,
    completed: bool,
    submitted_at: Instant,
}

impl Context {
    pub(crate) fn submit_native(
        self: &Arc<Self>,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<NativeSubmission> {
        self.check_health()?;
        let family = self
            .info
            .compute_queue_family
            .ok_or_else(|| Error::Internal("missing compute queue".into()))?;
        let recycled = self
            .transient
            .lock()
            .map_err(|_| Error::Internal("transient pool poisoned".into()))?
            .command();
        let mut submission = if let Some(slot) = recycled {
            NativeSubmission {
                ctx: self.clone(),
                pool: slot.pool,
                command: slot.command,
                fence: slot.fence,
                armed: false,
                completed: false,
                submitted_at: Instant::now(),
            }
        } else {
            let pool = unsafe {
                self.device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
            }
            .map_err(|e| Error::vk("vkCreateCommandPool", e))?;
            let mut submission = NativeSubmission {
                ctx: self.clone(),
                pool,
                command: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                armed: false,
                completed: false,
                submitted_at: Instant::now(),
            };
            self.transient
                .lock()
                .map_err(|_| Error::Internal("transient pool poisoned".into()))?
                .new_command();
            submission.command = unsafe {
                self.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .map_err(|e| Error::vk("vkAllocateCommandBuffers", e))?
            .into_iter()
            .next()
            .ok_or_else(|| Error::Internal("empty command allocation".into()))?;
            submission.fence = unsafe {
                self.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .map_err(|e| Error::vk("vkCreateFence", e))?;
            submission
        };
        let command = submission.command;
        unsafe {
            self.device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|e| Error::vk("vkBeginCommandBuffer", e))?;
        record(command);
        unsafe { self.device.end_command_buffer(command) }
            .map_err(|e| Error::vk("vkEndCommandBuffer", e))?;
        let buffers = [command];
        let submits = [vk::SubmitInfo::default().command_buffers(&buffers)];
        let _queue_guard = self
            .queue_lock
            .lock()
            .map_err(|_| Error::Internal("queue mutex poisoned".into()))?;
        self.check_health()?;
        submission.submitted_at = Instant::now();
        // Do not wait after successful vkQueueSubmit. The event owns this pool
        // and fence, independently of any subsequent submissions.
        if let Err(err) = unsafe {
            self.device
                .queue_submit(self.queue, &submits, submission.fence)
        } {
            self.recover_submit_failure(err);
            return Err(Error::vk("vkQueueSubmit", err));
        }
        submission.armed = true;
        Ok(submission)
    }

    fn recover_native_wait_failure(&self, err: vk::Result) {
        // device_wait_idle, if needed, must be synchronized with queue_submit.
        // A poisoned lock does not establish completion; retain native backing.
        match self.queue_lock.lock() {
            Ok(_guard) => {
                if self.may_destroy() {
                    self.recover_submit_failure(err);
                }
            }
            Err(_) => self.health.store(UNKNOWN, Ordering::Release),
        }
    }
}

impl NativeSubmission {
    /// None means an actual unsignalled fence, not a host queue placeholder.
    /// A zero-duration timeout performs vkGetFenceStatus; other durations use
    /// vkWaitForFences with the exact (saturated) timeout.
    pub(crate) fn observe(&mut self, timeout: Duration) -> Result<Option<Duration>> {
        if !self.armed {
            return Err(Error::Internal("native event already observed".into()));
        }
        if !self.ctx.may_destroy() {
            self.armed = false;
            return Err(Error::UnusableDevice);
        }
        let result = if timeout.is_zero() {
            unsafe { self.ctx.device.get_fence_status(self.fence) }
        } else {
            match unsafe {
                self.ctx.device.wait_for_fences(
                    &[self.fence],
                    true,
                    u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX),
                )
            } {
                Ok(()) => Ok(true),
                Err(vk::Result::TIMEOUT) => Ok(false),
                Err(err) => Err(err),
            }
        };
        match result {
            Ok(false) => Ok(None),
            Ok(true) => {
                self.armed = false;
                self.completed = true;
                Ok(Some(self.submitted_at.elapsed()))
            }
            Err(err) => {
                self.ctx.recover_native_wait_failure(err);
                self.armed = false;
                Err(Error::vk(
                    if timeout.is_zero() {
                        "vkGetFenceStatus"
                    } else {
                        "vkWaitForFences"
                    },
                    err,
                ))
            }
        }
    }
}
impl Drop for NativeSubmission {
    fn drop(&mut self) {
        // This path covers early returns and panic unwinding as well as
        // dropping an event before polling. It never frees in-flight handles.
        while self.armed {
            if !matches!(self.observe(Duration::MAX), Ok(None)) {
                break;
            }
        }
        // Even on a poisoned bookkeeping mutex the existing resource
        // safety contract is retained. Never cache a failed or unobserved slot.
        let slot = crate::transient_pool::CommandSlot {
            pool: self.pool,
            command: self.command,
            fence: self.fence,
        };
        self.ctx
            .transient
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .return_command(&self.ctx, slot, self.completed);
    }
}

/// A genuinely reusable command buffer (not ONE_TIME_SUBMIT). The owning
/// plan retains resource descriptors and never changes them after recording.
pub(crate) struct NativeRecording {
    ctx: Arc<Context>,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
}
impl Context {
    pub(crate) fn record_reusable(
        self: &Arc<Self>,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<NativeRecording> {
        self.check_health()?;
        let family = self
            .info
            .compute_queue_family
            .ok_or_else(|| Error::Unsupported("no compute queue".into()))?;
        let pool = unsafe {
            self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateCommandPool reusable", e))?;
        let mut owner = NativeRecording {
            ctx: self.clone(),
            pool,
            command: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
        };
        owner.command = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| Error::vk("vkAllocateCommandBuffers reusable", e))?[0];
        unsafe {
            self.device
                .begin_command_buffer(owner.command, &vk::CommandBufferBeginInfo::default())
        }
        .map_err(|e| Error::vk("vkBeginCommandBuffer reusable", e))?;
        record(owner.command);
        unsafe { self.device.end_command_buffer(owner.command) }
            .map_err(|e| Error::vk("vkEndCommandBuffer reusable", e))?;
        owner.fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| Error::vk("vkCreateFence reusable", e))?;
        Ok(owner)
    }
}
impl NativeRecording {
    pub(crate) fn replay(&mut self) -> Result<Duration> {
        let ctx = &self.ctx;
        let _queue = ctx
            .queue_lock
            .lock()
            .map_err(|_| Error::Internal("queue mutex poisoned".into()))?;
        ctx.check_health()?;
        unsafe { ctx.device.reset_fences(&[self.fence]) }
            .map_err(|e| Error::vk("vkResetFences reusable", e))?;
        let cmds = [self.command];
        let infos = [vk::SubmitInfo::default().command_buffers(&cmds)];
        let begin = Instant::now();
        if let Err(e) = unsafe { ctx.device.queue_submit(ctx.queue, &infos, self.fence) } {
            ctx.recover_submit_failure(e);
            return Err(Error::vk("vkQueueSubmit reusable", e));
        }
        if let Err(e) = unsafe { ctx.device.wait_for_fences(&[self.fence], true, u64::MAX) } {
            ctx.recover_submit_failure(e);
            return Err(Error::vk("vkWaitForFences reusable", e));
        }
        Ok(begin.elapsed())
    }
}
impl Drop for NativeRecording {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe {
                if self.fence != vk::Fence::null() {
                    self.ctx.device.destroy_fence(self.fence, None);
                }
                self.ctx.device.destroy_command_pool(self.pool, None);
            }
        }
    }
}

#[cfg(test)]
mod native_event_tests {
    use super::*;

    #[test]
    #[ignore = "requires actual Vulkan ICD; injected result classification only"]
    fn real_idle_context_rejects_issue_after_injected_device_lost_result() {
        let index = std::env::var("AIXR_VULKAN_DEVICE").map_or(0, |v| v.parse().unwrap());
        let ctx = Context::new(
            AdapterSelector::Index(index),
            AdapterPolicy::AnyVulkan,
            crate::MemoryBudget::UNLIMITED,
        )
        .unwrap();
        let mut work = ctx.submit_native(|_| {}).unwrap();
        assert!(matches!(work.observe(Duration::MAX), Ok(Some(_))));
        drop(work);
        // The VkDevice is deliberately idle and healthy; classify an
        // *injected* Vulkan error by the production recovery path, not a
        // real physical device failure or an unobserved pending command.
        ctx.recover_submit_failure(vk::Result::ERROR_DEVICE_LOST);
        assert!(matches!(ctx.check_health(), Err(Error::UnusableDevice)));
        assert!(matches!(
            ctx.submit_native(|_| {}),
            Err(Error::UnusableDevice)
        ));
        assert!(ctx.may_destroy()); // driver-reported LOST differs from UNKNOWN
    }

    #[test]
    #[ignore = "actual Vulkan objects with injected idle device-loss classification"]
    fn actual_transient_idle_slots_retired_after_injected_device_lost() {
        let ctx = Context::new(
            AdapterSelector::Index(0),
            AdapterPolicy::AnyVulkan,
            crate::MemoryBudget::UNLIMITED,
        )
        .unwrap();
        ctx.transient
            .lock()
            .unwrap()
            .configure(
                &ctx,
                crate::TransientPoolConfig {
                    max_idle_commands: 2,
                    max_idle_descriptors: 2,
                },
            )
            .unwrap();
        let mut work = ctx.submit_native(|_| {}).unwrap();
        assert!(matches!(work.observe(Duration::MAX), Ok(Some(_))));
        drop(work);
        let before = ctx.transient.lock().unwrap().stats();
        assert_eq!(before.idle_commands, 1);
        // No actual device loss is caused: the real driver is idle, and we
        // exercise the production terminal-state classification.
        ctx.recover_submit_failure(vk::Result::ERROR_DEVICE_LOST);
        let after = ctx.transient.lock().unwrap().stats();
        assert_eq!(after.idle_commands, 0);
        assert_eq!(after.command_destroyed, before.command_destroyed + 1);
        assert!(matches!(
            ctx.submit_native(|_| {}),
            Err(Error::UnusableDevice)
        ));
    }

    #[test]
    #[ignore = "requires actual Vulkan ICD"]
    fn actual_unsignalled_fence_observation_and_timeout() {
        let index = std::env::var("AIXR_VULKAN_DEVICE").map_or(0, |v| v.parse().unwrap());
        let ctx = Context::new(
            AdapterSelector::Index(index),
            AdapterPolicy::AnyVulkan,
            crate::MemoryBudget::UNLIMITED,
        )
        .unwrap();
        if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
            assert_eq!(ctx.info.kind, crate::AdapterKind::SoftwareCpu);
        }
        // An actual unsubmitted Vulkan fence is deterministically unsignalled.
        // This exercises the same poll and timed-wait paths without depending
        // on GPU kernel duration or introducing an illegal host-signalled event
        // wait into a pending queue.
        let pool = unsafe {
            ctx.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.info.compute_queue_family.unwrap()),
                None,
            )
        }
        .unwrap();
        let fence = unsafe {
            ctx.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .unwrap();
        let mut event = NativeSubmission {
            ctx: ctx.clone(),
            pool,
            command: vk::CommandBuffer::null(),
            fence,
            armed: true,
            completed: false,
            submitted_at: Instant::now(),
        };
        let polled = event.observe(Duration::ZERO);
        let timed = event.observe(Duration::from_millis(1));
        // This test owner was never submitted, so disarm BEFORE assertions.
        event.armed = false;
        assert!(matches!(polled, Ok(None)));
        assert!(matches!(timed, Ok(None)));
        drop(event);
        // Then qualify a real submitted empty command list and actual fence.
        let mut actual = ctx.submit_native(|_| {}).unwrap();
        assert!(matches!(actual.observe(Duration::MAX), Ok(Some(_))));
        drop(actual);
        ctx.check_health().unwrap();
    }
}
