//! Compact-weight inference for the strict Aixr GGUF decoder dialect.
//! No dense linear weight expansion: all projections use borrowed GGUF matrices.
pub mod advanced;
pub mod bert;
mod execution;
mod fma_profile;
pub use fma_profile::{
    fixed_fma32_dot, fixed_fma32_softmax, fixed_fma32_swiglu, PrefillArithmetic,
};
pub mod hybrid;
#[cfg(feature = "vulkan-model")]
pub mod layer_offload;
mod load;
pub mod mla;
pub mod native_prompt;
mod pages;
mod prefix;
#[cfg(feature = "vulkan-model")]
pub mod recorded_decoder;
pub mod t5;
#[cfg(feature = "vulkan-model")]
pub mod vulkan_adapter;
#[cfg(feature = "vulkan-model")]
pub mod vulkan_model;
pub use execution::{
    rms_normalize, rotary_recurrent_f32, BatchLimits, BatchOutput, BatchStats, ContextShiftReport,
    LayerPrefillOptions, LayerPrefillOutput, RmsReduction, RotaryArithmetic, Session,
};
pub use load::{
    load, load_allow_text_metadata, load_gemma, load_llama, load_llama_safetensors, load_qwen2,
    load_qwen3, load_shards, Limits, Model, StandardFamily, WeightReport,
};
pub use pages::PageReport;
pub use prefix::{Prefill, PrefixLimits, PrefixSource, PrefixStats, PrefixStore};

#[derive(Debug)]
pub enum Error {
    Gguf(aixr_gguf::Error),
    Decoder(aixr_decoder::Error),
    Loader(aixr_model_loader::Error),
    Matrix(aixr_gguf_matmul::Error),
    Metadata(&'static str),
    UnknownMetadata(String),
    Tensor(String),
    Limit(&'static str),
    Overflow,
    Allocation,
    InvalidToken(usize),
    Nonfinite,
    Rewind,
    Cancelled,
    Snapshot(&'static str),
    Io(std::io::Error),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
impl From<aixr_gguf::Error> for Error {
    fn from(e: aixr_gguf::Error) -> Self {
        Self::Gguf(e)
    }
}
impl From<aixr_decoder::Error> for Error {
    fn from(e: aixr_decoder::Error) -> Self {
        Self::Decoder(e)
    }
}
impl From<aixr_model_loader::Error> for Error {
    fn from(e: aixr_model_loader::Error) -> Self {
        Self::Loader(e)
    }
}
impl From<aixr_gguf_matmul::Error> for Error {
    fn from(e: aixr_gguf_matmul::Error) -> Self {
        Self::Matrix(e)
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn zeros(n: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize(n, 0.);
    Ok(v)
}
fn finite(v: &[f32]) -> Result<()> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::Nonfinite)
    }
}
