//! Native reverse-mode automatic differentiation over immutable AixrTensor
//! CPU tensors. The tape records executed operations, not external kernels.
//!
//! Every variable belongs to exactly one append-only [Tape]. Values are
//! immutable snapshots; a parameter update creates a new tensor, and
//! therefore cannot change values saved by an older backward pass.
//! [Gradients] stores one vector-Jacobian result per reachable variable, and
//! supports explicit accumulation across backward passes on the same tape.
//!
//! Only the documented operations in this crate have a VJP. Batched matmul
//! differentiation, higher derivatives, in-place mutation and device
//! differentiation are deliberately unsupported at this stage.

mod gradient;
mod optimizer;
mod tape;
mod vjp;

pub use gradient::{sum_to_shape, Gradients};
pub use optimizer::{sgd_step, AdamW, AdamWConfig, AdamWState, Sgd};
pub use tape::{Tape, Var};
