use crate::{CpuError, Result};

/// Auto selects AVX2 without FMA when supported, else portable scalar.
/// Requesting an unsupported explicit kernel fails instead of emulating it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KernelPolicy {
    #[default]
    Auto,
    Scalar,
    Avx2,
    Avx2Fma,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResolvedKernel {
    Scalar,
    Avx2,
    Avx2Fma,
}
impl ResolvedKernel {
    pub const fn uses_fma(self) -> bool {
        matches!(self, Self::Avx2Fma)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuCapabilities {
    pub avx2: bool,
    pub fma: bool,
    pub available_parallelism: usize,
}
impl CpuCapabilities {
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let (avx2, fma) = (
            std::is_x86_feature_detected!("avx2"),
            std::is_x86_feature_detected!("fma"),
        );
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let (avx2, fma) = (false, false);
        let available_parallelism = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            avx2,
            fma,
            available_parallelism,
        }
    }
    pub(crate) fn resolve(self, policy: KernelPolicy) -> Result<ResolvedKernel> {
        match policy {
            KernelPolicy::Auto => Ok(if self.avx2 {
                ResolvedKernel::Avx2
            } else {
                ResolvedKernel::Scalar
            }),
            KernelPolicy::Scalar => Ok(ResolvedKernel::Scalar),
            KernelPolicy::Avx2 if self.avx2 => Ok(ResolvedKernel::Avx2),
            KernelPolicy::Avx2Fma if self.avx2 && self.fma => Ok(ResolvedKernel::Avx2Fma),
            KernelPolicy::Avx2 => Err(CpuError::UnsupportedKernel(
                "AVX2 was requested but runtime detection rejected it".into(),
            )),
            KernelPolicy::Avx2Fma => Err(CpuError::UnsupportedKernel(
                "AVX2+FMA was requested but runtime detection rejected it".into(),
            )),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resolve_without_avx2_never_selects_intrinsics() {
        let fake = CpuCapabilities {
            avx2: false,
            fma: false,
            available_parallelism: 1,
        };
        assert_eq!(
            fake.resolve(KernelPolicy::Auto).unwrap(),
            ResolvedKernel::Scalar
        );
        assert!(fake.resolve(KernelPolicy::Avx2).is_err());
        assert!(fake.resolve(KernelPolicy::Avx2Fma).is_err());
    }
    #[test]
    fn resolve_without_fma_rejects_fused() {
        let fake = CpuCapabilities {
            avx2: true,
            fma: false,
            available_parallelism: 1,
        };
        assert_eq!(
            fake.resolve(KernelPolicy::Auto).unwrap(),
            ResolvedKernel::Avx2
        );
        assert!(fake.resolve(KernelPolicy::Avx2Fma).is_err());
    }
}
