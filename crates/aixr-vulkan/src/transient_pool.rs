//! Bounded private native object reuse. Only successfully observed fences
//! return command slots; descriptor owners use the existing fence-retained
//! lifetime contract. Cached objects never retain tensor or descriptor sets.
use crate::{context::Context, Error, Result};
use ash::vk;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransientPoolConfig {
    pub max_idle_commands: usize,
    pub max_idle_descriptors: usize,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransientPoolStats {
    pub command_created: u64,
    pub command_reused: u64,
    pub command_recycled: u64,
    pub command_destroyed: u64,
    pub descriptor_created: u64,
    pub descriptor_reused: u64,
    pub descriptor_recycled: u64,
    pub descriptor_destroyed: u64,
    pub idle_commands: usize,
    pub idle_descriptors: usize,
}
#[derive(Clone, Copy)]
pub(crate) struct CommandSlot {
    pub pool: vk::CommandPool,
    pub command: vk::CommandBuffer,
    pub fence: vk::Fence,
}
#[derive(Default)]
pub(crate) struct TransientPool {
    config: TransientPoolConfig,
    stats: TransientPoolStats,
    commands: Vec<CommandSlot>,
    descriptors: Vec<(u32, vk::DescriptorPool)>,
}
impl TransientPool {
    fn inc(counter: &mut u64) {
        *counter = counter.saturating_add(1);
    }
    pub(crate) fn stats(&self) -> TransientPoolStats {
        TransientPoolStats {
            idle_commands: self.commands.len(),
            idle_descriptors: self.descriptors.len(),
            ..self.stats
        }
    }
    pub(crate) fn configure(&mut self, ctx: &Context, config: TransientPoolConfig) -> Result<()> {
        if config.max_idle_commands > 256 || config.max_idle_descriptors > 256 {
            return Err(Error::Limit {
                name: "transient idle handle count",
                requested: config.max_idle_commands.max(config.max_idle_descriptors) as u64,
                maximum: 256,
            });
        }
        self.config = config;
        while self.commands.len() > config.max_idle_commands {
            let slot = self.commands.pop().unwrap();
            self.destroy_command(ctx, slot);
        }
        while self.descriptors.len() > config.max_idle_descriptors {
            let (_, pool) = self.descriptors.pop().unwrap();
            self.destroy_descriptor(ctx, pool);
        }
        Ok(())
    }
    pub(crate) fn command(&mut self) -> Option<CommandSlot> {
        let slot = self.commands.pop()?;
        Self::inc(&mut self.stats.command_reused);
        Some(slot)
    }
    pub(crate) fn new_command(&mut self) {
        Self::inc(&mut self.stats.command_created);
    }
    pub(crate) fn destroy_command(&mut self, ctx: &Context, slot: CommandSlot) {
        if ctx.may_destroy() {
            unsafe {
                if slot.fence != vk::Fence::null() {
                    ctx.device.destroy_fence(slot.fence, None);
                }
                ctx.device.destroy_command_pool(slot.pool, None);
            }
            Self::inc(&mut self.stats.command_destroyed);
        }
    }
    pub(crate) fn return_command(&mut self, ctx: &Context, slot: CommandSlot, completed: bool) {
        if completed
            && ctx.check_health().is_ok()
            && self.commands.len() < self.config.max_idle_commands
        {
            // Fence has been observed as signalled. Reset both objects before
            // inserting; no async command buffer still references descriptors.
            let reset = unsafe {
                ctx.device
                    .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())
                    .and_then(|_| ctx.device.reset_fences(&[slot.fence]))
            };
            if reset.is_ok() {
                self.commands.push(slot);
                Self::inc(&mut self.stats.command_recycled);
                return;
            }
        }
        self.destroy_command(ctx, slot);
    }
    pub(crate) fn descriptor(&mut self, binding_count: u32) -> Option<vk::DescriptorPool> {
        let pos = self
            .descriptors
            .iter()
            .position(|(n, _)| *n == binding_count)?;
        let (_, pool) = self.descriptors.swap_remove(pos);
        Self::inc(&mut self.stats.descriptor_reused);
        Some(pool)
    }
    pub(crate) fn new_descriptor(&mut self) {
        Self::inc(&mut self.stats.descriptor_created);
    }
    fn destroy_descriptor(&mut self, ctx: &Context, pool: vk::DescriptorPool) {
        if ctx.may_destroy() {
            unsafe {
                ctx.device.destroy_descriptor_pool(pool, None);
            }
            Self::inc(&mut self.stats.descriptor_destroyed);
        }
    }
    pub(crate) fn return_descriptor(
        &mut self,
        ctx: &Context,
        count: u32,
        pool: vk::DescriptorPool,
    ) {
        if ctx.check_health().is_ok() && self.descriptors.len() < self.config.max_idle_descriptors {
            // Existing descriptor owners are dropped only after native
            // completion (or prior to submission). Reset frees every set.
            if unsafe {
                ctx.device
                    .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
            }
            .is_ok()
            {
                self.descriptors.push((count, pool));
                Self::inc(&mut self.stats.descriptor_recycled);
                return;
            }
        }
        self.destroy_descriptor(ctx, pool);
    }
    pub(crate) fn drain(&mut self, ctx: &Context) {
        while let Some(slot) = self.commands.pop() {
            self.destroy_command(ctx, slot);
        }
        while let Some((_, pool)) = self.descriptors.pop() {
            self.destroy_descriptor(ctx, pool);
        }
    }
}
