//! Interoperable bounded Zarr v3 numeric arrays. Standard metadata names,
//! explicit row-major little-endian logical element representation, ordered
//! transpose/bytes/gzip/Zstd/Numcodecs LZ4/CRC32C codecs and sharding-indexed partial reads.
mod blosc;
mod filesystem;
mod gzip;
mod lz4;
mod metadata;
mod pipeline;
mod shard;
mod zstd;
pub use filesystem::FilesystemArray;
pub use gzip::zlib_decode;
pub use metadata::{ArrayMetadata, DataType, Endian, IndexLocation};
pub use pipeline::CodecPipeline;
pub use shard::{ShardCodec, ShardRead};
use std::{fmt, io};
#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Json(serde_json::Error),
    Invalid(&'static str),
    Unsupported(&'static str),
    Corrupt(&'static str),
    Limit(&'static str),
    Bounds,
    Backend(crate::kv::KvError),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
impl From<crate::kv::KvError> for Error {
    fn from(e: crate::kv::KvError) -> Self {
        Self::Backend(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_metadata_bytes: usize,
    pub max_rank: usize,
    pub max_decoded_bytes: usize,
    pub max_encoded_bytes: usize,
    pub max_inner_chunks: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_metadata_bytes: 1 << 20,
            max_rank: 16,
            max_decoded_bytes: 32 << 20,
            max_encoded_bytes: 64 << 20,
            max_inner_chunks: 65536,
        }
    }
}
impl Limits {
    fn validate(self) -> Result<Self> {
        if !(64..=8 << 20).contains(&self.max_metadata_bytes)
            || !(1..=16).contains(&self.max_rank)
            || !(1..=128 << 20).contains(&self.max_decoded_bytes)
            || !(1..=256 << 20).contains(&self.max_encoded_bytes)
            || !(1..=1 << 20).contains(&self.max_inner_chunks)
        {
            return Err(Error::Limit("Zarr limits"));
        }
        Ok(self)
    }
}
fn elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b).ok_or(Error::Limit("shape product"))
    })
}
fn bytes_len(shape: &[usize], dtype: DataType, limits: Limits) -> Result<usize> {
    let n = elements(shape)?
        .checked_mul(dtype.bytes())
        .ok_or(Error::Limit("decoded bytes"))?;
    if n > limits.max_decoded_bytes {
        return Err(Error::Limit("decoded bytes"));
    }
    Ok(n)
}
