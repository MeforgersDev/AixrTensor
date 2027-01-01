//! Native device-clock copy observations, distinct from host submit/wait time.
use super::{add_counter, barrier, VulkanBackend};
use crate::{context::Context, AdapterKind, Error, GpuBuffer, Result, TransferBudget};
use ash::vk;
use std::{
    ops::Range,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimestampCapability {
    pub valid_bits: u32,
    pub period_ns: f64,
    pub queue_family: u32,
    pub supports_compute_graphics: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimestampObservation {
    pub device_uuid: [u8; 16],
    pub device_kind: AdapterKind,
    pub driver_version: u32,
    pub session_id: u64,
    pub unix_timestamp_ms: u64,
    pub capability: TimestampCapability,
    pub start_ticks: u64,
    pub end_ticks: u64,
    /// Modular counter difference. Intervals spanning >=1-full wrap are
    /// not uniquely observable, so this is not an unrestricted wall clock.
    pub elapsed_ticks: u64,
    pub elapsed_device_ns: f64,
    pub host_submit_wait_ns: u64,
    pub payload_bytes: u64,
}
pub(super) fn elapsed_ticks(start: u64, end: u64, bits: u32) -> Result<(u64, u64, u64)> {
    let mask = match bits {
        1..=63 => (1u64 << bits) - 1,
        64 => u64::MAX,
        _ => {
            return Err(Error::Unsupported(
                "native timestamp bits unavailable".into(),
            ))
        }
    };
    let start = start & mask;
    let end = end & mask;
    Ok((start, end, end.wrapping_sub(start) & mask))
}
struct QueryOwner {
    ctx: Arc<Context>,
    pool: vk::QueryPool,
}
impl Drop for QueryOwner {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe { self.ctx.device.destroy_query_pool(self.pool, None) }
        }
    }
}
impl VulkanBackend {
    /// Query the actual selected queue-family counter bits and driver
    /// timestamp period. Does not synthesize timestamps when unsupported.
    pub fn timestamp_capability(&self) -> Result<TimestampCapability> {
        self.check_health()?;
        let ctx = &self.ctx;
        let instance = ctx
            .instance
            .as_ref()
            .ok_or_else(|| Error::Internal("missing Vulkan instance".into()))?;
        let queue_family = ctx
            .info
            .compute_queue_family
            .ok_or_else(|| Error::Unsupported("no compute queue".into()))?;
        let family = unsafe {
            instance
                .instance
                .get_physical_device_queue_family_properties(ctx.physical)
        };
        let valid_bits = family
            .get(queue_family as usize)
            .ok_or_else(|| Error::Internal("selected family disappeared".into()))?
            .timestamp_valid_bits;
        let limits = unsafe {
            instance
                .instance
                .get_physical_device_properties(ctx.physical)
        }
        .limits;
        let period_ns = f64::from(limits.timestamp_period);
        if !(1..=64).contains(&valid_bits) || !period_ns.is_finite() || period_ns <= 0. {
            return Err(Error::Unsupported(
                "native timestamp counters not supported by selected queue".into(),
            ));
        }
        Ok(TimestampCapability {
            valid_bits,
            period_ns,
            queue_family,
            supports_compute_graphics: limits.timestamp_compute_and_graphics != 0,
        })
    }
    /// Measure actual queue timestamps around a checked same-session device
    /// copy. Query pool lifetime extends through fence completion; result
    /// unavailable/unsupported is an error. Includes transfer visibility
    /// barrier in the device interval, excludes host result readback.
    pub fn profile_device_copy(
        &self,
        input: &GpuBuffer,
        range: Range<usize>,
        budget: TransferBudget,
    ) -> Result<(GpuBuffer, TimestampObservation)> {
        self.check(input)?;
        let cap = self.timestamp_capability()?;
        let region = crate::transfer::TransferRegion::new(input.len(), range, budget)?;
        if region.bytes == 0 {
            return Err(Error::InvalidShape(
                "zero payload gives no actual copy observation".into(),
            ));
        }
        let ctx = self.ctx.clone();
        let output = self.empty_or_output(region.elements)?;
        let pool = unsafe {
            ctx.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateQueryPool timestamp", e))?;
        let queries = QueryOwner {
            ctx: ctx.clone(),
            pool,
        };
        let duration = ctx.submit(|cmd| unsafe {
            ctx.device.cmd_reset_query_pool(cmd, queries.pool, 0, 2);
            ctx.device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                queries.pool,
                0,
            );
            ctx.device.cmd_copy_buffer(
                cmd,
                input.allocation.buffer,
                output.allocation.buffer,
                &[vk::BufferCopy::default()
                    .src_offset(region.offset)
                    .size(region.bytes)],
            );
            barrier(
                &ctx,
                cmd,
                output.allocation.buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            );
            ctx.device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                queries.pool,
                1,
            );
        })?;
        // Copy completed, even if collecting driver query results fails.
        self.stats.completed(duration);
        add_counter(&self.stats.device_copy_bytes, region.bytes);
        let mut ticks = [0u64; 2];
        unsafe {
            ctx.device.get_query_pool_results(
                queries.pool,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64,
            )
        }
        .map_err(|e| Error::vk("vkGetQueryPoolResults timestamp", e))?;
        let (start_ticks, end_ticks, elapsed_ticks) =
            elapsed_ticks(ticks[0], ticks[1], cap.valid_bits)?;
        let elapsed_device_ns = elapsed_ticks as f64 * cap.period_ns;
        let host_submit_wait_ns = duration.as_nanos().min(u128::from(u64::MAX)) as u64;
        // If host fence-wait time already exceeds a full device timestamp
        // wrap, a modular duration could be ambiguous. Fail closed.
        let wrap_period_ns = 2f64.powi(cap.valid_bits as i32) * cap.period_ns;
        if !elapsed_device_ns.is_finite() || host_submit_wait_ns as f64 >= wrap_period_ns {
            return Err(Error::Unsupported(
                "ambiguous full device timestamp wrap interval".into(),
            ));
        }
        let unix_timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::Internal("wall clock before Unix epoch".into()))?
            .as_millis()
            .try_into()
            .map_err(|_| Error::Overflow)?;
        Ok((
            output,
            TimestampObservation {
                device_uuid: self.info().uuid,
                device_kind: self.info().kind,
                driver_version: self.info().driver_version,
                session_id: self.session_id(),
                unix_timestamp_ms,
                capability: cap,
                start_ticks,
                end_ticks,
                elapsed_ticks,
                elapsed_device_ns,
                host_submit_wait_ns,
                payload_bytes: region.bytes,
            },
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counter_width_and_modular_wrap_oracle() {
        assert!(elapsed_ticks(0, 0, 0).is_err());
        assert!(elapsed_ticks(0, 0, 65).is_err());
        for bits in 1..=12 {
            let modulus = 1u64 << bits;
            for start in 0..modulus {
                for delta in [0, 1, modulus / 2, modulus - 1] {
                    let end = (start + delta) % modulus;
                    assert_eq!(
                        elapsed_ticks(start | 0x8000_0000, end | 0x8000_0000, bits).unwrap(),
                        (start, end, delta)
                    );
                }
            }
        }
        assert_eq!(
            elapsed_ticks(u64::MAX - 2, 3, 64).unwrap(),
            (u64::MAX - 2, 3, 6)
        );
    }
}
