//! Native IEEE F16/BF16 codecs, compact tensor storage, real CPU kernels and
//! caller-scoped precision calibration. No external tensor implementation,
//! no dense weight materialization during compact matmul, and no promise
//! that calibration transfers to unseen data or entire models.
mod attention;
mod calibration;
mod codec;
mod compact;
mod error;
mod matmul;
mod metrics;
mod reference;

pub use attention::{compact_attention_backward, compact_attention_forward};
pub use calibration::{
    calibrated_matmul, CalibrationAttempt, CalibrationReport, CalibrationResult, FallbackPolicy,
    PrecisionMode, Selection,
};
pub use codec::{Bf16, FloatClass, FloatFormat, F16};
pub use compact::{CompactStorage, CompactTensor};
pub use error::{PrecisionError, Result};
pub use matmul::{
    matmul, matmul_activation_only, matmul_compact, matmul_weight_only, MatmulConfig,
    MatmulOperand, MatmulOperandFormat, MatmulReport, MatmulResult,
};
pub use metrics::{compare_outputs, ErrorMetrics, NonfinitePolicy, Tolerance};
pub use reference::{reference_matmul_f32, reference_matmul_f64};
