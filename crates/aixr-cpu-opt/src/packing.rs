//! Opt-in packing dispatch. No changes to existing direct GEMM defaults.
use crate::{Epilogue, GemmConfig, GemmOutcome, Result};
use aixr_core::Tensor;
use std::sync::atomic::{AtomicUsize, Ordering};
/// Maximum logically allocated packed buffer bytes per worker. Zero disables
/// packing. A task whose useful tile does not fit falls back to direct SIMD.
/// This budget excludes output, logical input materialization and allocator
/// headers/capacity; the caller may multiply it by the worker limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackingConfig {
    pub max_workspace_bytes_per_worker: usize,
}
impl Default for PackingConfig {
    fn default() -> Self {
        Self {
            max_workspace_bytes_per_worker: 512 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackingReport {
    /// Matrix/row-partition invocations actually executing packed microtiles.
    pub packed_invocations: usize,
    /// Highest logical packed buffer size in any one invocation.
    pub max_workspace_bytes_per_worker: usize,
}
#[derive(Debug)]
pub struct PackedOutcome {
    pub gemm: GemmOutcome,
    pub packing: PackingReport,
}
pub(crate) struct PackingState {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub budget: usize,
    invocations: AtomicUsize,
    peak: AtomicUsize,
}
impl PackingState {
    fn new(_cfg: PackingConfig) -> Self {
        Self {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            budget: _cfg.max_workspace_bytes_per_worker,
            invocations: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(crate) fn record(&self, bytes: usize) {
        self.invocations.fetch_add(1, Ordering::Relaxed);
        self.peak.fetch_max(bytes, Ordering::Relaxed);
    }
    fn report(&self) -> PackingReport {
        PackingReport {
            packed_invocations: self.invocations.load(Ordering::Relaxed),
            max_workspace_bytes_per_worker: self.peak.load(Ordering::Relaxed),
        }
    }
}
pub fn matmul_packed(
    a: &Tensor,
    b: &Tensor,
    config: GemmConfig,
    packing: PackingConfig,
) -> Result<Tensor> {
    Ok(
        matmul_packed_with_report(a, b, config, packing, Epilogue::default())?
            .gemm
            .tensor,
    )
}
pub fn matmul_packed_with_report(
    a: &Tensor,
    b: &Tensor,
    config: GemmConfig,
    packing: PackingConfig,
    epilogue: Epilogue<'_>,
) -> Result<PackedOutcome> {
    let state = PackingState::new(packing);
    let gemm = crate::gemm::matmul_dispatch(a, b, config, epilogue, Some(&state))?;
    Ok(PackedOutcome {
        gemm,
        packing: state.report(),
    })
}
