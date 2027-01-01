//! Strict driver memory-priority policy, independent of allocation budget.
//! Priority is a hint to the Vulkan implementation, not an eviction guarantee.
use crate::{Error, Result};
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPriorityPolicy {
    pub tensor: f32,
    pub parameter: f32,
    pub staging: f32,
}
impl MemoryPriorityPolicy {
    pub(crate) fn validate(self) -> Result<()> {
        if [self.tensor, self.parameter, self.staging]
            .into_iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(&v))
        {
            Ok(())
        } else {
            Err(Error::InvalidShape(
                "memory priorities must be finite and within [0,1]".into(),
            ))
        }
    }
    pub(crate) fn value(self, category: crate::ledger::Category) -> f32 {
        match category {
            crate::ledger::Category::Tensor => self.tensor,
            crate::ledger::Category::Parameter => self.parameter,
            crate::ledger::Category::Staging => self.staging,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_priority_values() {
        for v in [0., 0.25, 0.5, 1.] {
            assert!(MemoryPriorityPolicy {
                tensor: v,
                parameter: 1.,
                staging: 0.
            }
            .validate()
            .is_ok());
        }
        for v in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.01, 1.01] {
            assert!(MemoryPriorityPolicy {
                tensor: 1.,
                parameter: v,
                staging: 0.
            }
            .validate()
            .is_err());
        }
    }
}
