//! Differentiable Transformer primitives using only native AixrTensor CPU
//! tensor operations and its reverse-mode tape. The implementation explicitly
//! assembles per-head rank-two operations; no GPU, flash-attention or large
//! language-model compatibility claims are made.

mod attention;
mod block;
mod loss;
mod mask;
mod norm;
mod primitives;
mod tiny;

pub use attention::{
    multi_head_attention, projected_self_attention, scaled_dot_product_attention, AllMaskedPolicy,
    AttentionConfig, AttentionInputs, AttentionResult, MultiHeadConfig, ProjectionParams,
};
pub use block::{
    feed_forward, transformer_block, FeedForwardParams, TransformerBlockConfig,
    TransformerBlockParams,
};
pub use loss::{
    binary_cross_entropy_logits, huber_loss, label_smoothed_cross_entropy, LossReduction,
};
pub use mask::AttentionMask;
pub use norm::{layer_norm, rms_norm, NormKind, NormParams};
pub use primitives::{embedding, linear_last_dim, LinearParams};
pub use tiny::{train_tiny_context, TinyContextReport};
