//! Native differentiable convolution, pooling and recurrent sequences,
//! constructed from actual AixrTensor CPU tensor operations and reverse-mode
//! tape. Unfold is explicitly materialized and bounded. This is a correctness
//! baseline, not a fused convolution or optimized recurrent kernel.

mod recurrent;
mod resample;
mod spatial;
pub use resample::*;
mod training;
mod util;

pub use recurrent::{
    gru, lstm, GruParams, GruResult, LstmParams, LstmResult, RecurrentConfig, RecurrentLimits,
};
pub use spatial::{
    conv1d, conv2d, pool1d, pool2d, unfold2d, Conv1dConfig, Conv2dConfig, Pool1dConfig,
    Pool2dConfig, PoolKind, SpatialLimits, UnfoldResult, Window2d,
};
pub use training::{
    train_conv_fixture, train_gru_context, ConvTrainingReport, RecurrentTrainingReport,
};

mod transpose_conv;
pub use transpose_conv::{conv_transpose, ConvTransposeConfig, ConvTransposePlan};

mod nms;
pub use nms::{non_max_suppression, BoxEncoding, NmsConfig};
