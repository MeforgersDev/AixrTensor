use super::{
    gzip::{crc32, CRC32C},
    *,
};
use crate::kv::{ByteRange, Condition, Generation, KvStore, RequestContext};
use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Debug)]
pub struct ShardCodec {
    shape: Vec<usize>,
    inner_shape: Vec<usize>,
    grid: Vec<usize>,
    dtype: DataType,
    fill: Vec<u8>,
    inner: CodecPipeline,
    index_endian: Endian,
    index_crc: bool,
    location: IndexLocation,
    count: usize,
    index_size: usize,
    limits: Limits,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShardRead {
    pub bytes: Vec<u8>,
    pub present: bool,
    pub index_bytes: usize,
    pub payload_bytes: usize,
    pub generation: Option<Generation>,
}
#[derive(Clone, Copy, Debug)]
struct Span {
    offset: u64,
    len: usize,
}
impl ShardCodec {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        shape: &[usize],
        inner_shape: &[usize],
        dtype: DataType,
        fill: Vec<u8>,
        inner: CodecPipeline,
        index_endian: Endian,
        index_crc: bool,
        location: IndexLocation,
        limits: Limits,
    ) -> Result<Self> {
        if shape.len() != inner_shape.len()
            || inner_shape.contains(&0)
            || shape.iter().zip(inner_shape).any(|(&a, &b)| a % b != 0)
        {
            return Err(Error::Invalid("inner shape must divide shard shape"));
        }
        let grid = shape
            .iter()
            .zip(inner_shape)
            .map(|(a, b)| a / b)
            .collect::<Vec<_>>();
        let count = elements(&grid)?;
        if count > limits.max_inner_chunks || fill.len() != dtype.bytes() {
            return Err(Error::Limit("shard index count"));
        }
        bytes_len(inner_shape, dtype, limits)?;
        let index_size = count
            .checked_mul(16)
            .and_then(|n| n.checked_add(if index_crc { 4 } else { 0 }))
            .ok_or(Error::Limit("index size"))?;
        if index_size > limits.max_encoded_bytes {
            return Err(Error::Limit("index size"));
        }
        inner.validate(inner_shape)?;
        Ok(Self {
            shape: shape.to_vec(),
            inner_shape: inner_shape.to_vec(),
            grid,
            dtype,
            fill,
            inner,
            index_endian,
            index_crc,
            location,
            count,
            index_size,
            limits,
        })
    }
    pub fn shard_shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn inner_shape(&self) -> &[usize] {
        &self.inner_shape
    }
    pub fn grid_shape(&self) -> &[usize] {
        &self.grid
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn index_size(&self) -> usize {
        self.index_size
    }
    pub fn index_location(&self) -> IndexLocation {
        self.location
    }
    pub fn inner_index(&self, coordinates: &[usize]) -> Result<usize> {
        if coordinates.len() != self.grid.len() {
            return Err(Error::Bounds);
        }
        let mut result = 0usize;
        for (&coordinate, &size) in coordinates.iter().zip(&self.grid) {
            if coordinate >= size {
                return Err(Error::Bounds);
            }
            result = result
                .checked_mul(size)
                .and_then(|n| n.checked_add(coordinate))
                .ok_or(Error::Bounds)?;
        }
        Ok(result)
    }
    pub fn fill_inner(&self) -> Result<Vec<u8>> {
        Ok(self
            .fill
            .repeat(bytes_len(&self.inner_shape, self.dtype, self.limits)? / self.dtype.bytes()))
    }
    fn index_bounds(&self, size: u64) -> Result<(u64, u64, u64)> {
        if size > self.limits.max_encoded_bytes as u64 {
            return Err(Error::Limit("shard encoded bytes"));
        }
        let index_len = self.index_size as u64;
        if size < index_len {
            return Err(Error::Corrupt("truncated shard index"));
        }
        Ok(match self.location {
            IndexLocation::Start => (0, index_len, size),
            IndexLocation::End => (size - index_len, 0, size - index_len),
        })
    }
    fn parse_index(&self, index: &[u8], size: u64) -> Result<Vec<Option<Span>>> {
        let (_, payload_start, payload_end) = self.index_bounds(size)?;
        if index.len() != self.index_size {
            return Err(Error::Corrupt("index length"));
        }
        let pairs = &index[..self.count * 16];
        if self.index_crc {
            let expected = u32::from_le_bytes(index[self.count * 16..].try_into().unwrap());
            if crc32(pairs, CRC32C) != expected {
                return Err(Error::Corrupt("index CRC32C"));
            }
        }
        let mut spans = Vec::with_capacity(self.count);
        let mut used = Vec::new();
        for pair in pairs.as_chunks::<16>().0 {
            let number = |x: &[u8]| match self.index_endian {
                Endian::Little => u64::from_le_bytes(x.try_into().unwrap()),
                Endian::Big => u64::from_be_bytes(x.try_into().unwrap()),
            };
            let offset = number(&pair[..8]);
            let len = number(&pair[8..]);
            if offset == u64::MAX && len == u64::MAX {
                spans.push(None);
                continue;
            }
            if offset == u64::MAX
                || len == u64::MAX
                || len == 0
                || offset < payload_start
                || offset.checked_add(len).is_none_or(|end| end > payload_end)
            {
                return Err(Error::Corrupt("shard chunk range"));
            }
            let len_usize = usize::try_from(len).map_err(|_| Error::Limit("shard chunk size"))?;
            spans.push(Some(Span {
                offset,
                len: len_usize,
            }));
            used.push((offset, offset + len));
        }
        used.sort_unstable();
        if used.windows(2).any(|w| w[1].0 < w[0].1) {
            return Err(Error::Corrupt("overlapping shard chunks"));
        }
        Ok(spans)
    }
    /// Encode sharding-indexed bytes with chunk-major lexicographic index
    /// order. Missing chunks use the standard all-ones sentinel pair.
    pub fn encode(&self, chunks: &[Option<&[u8]>]) -> Result<Vec<u8>> {
        if chunks.len() != self.count {
            return Err(Error::Invalid("inner chunk count"));
        }
        let mut payload = Vec::new();
        let mut pairs = Vec::with_capacity(self.index_size);
        let base = if self.location == IndexLocation::Start {
            self.index_size
        } else {
            0
        };
        for chunk in chunks {
            let (offset, len) = if let Some(logical) = chunk {
                let encoded =
                    self.inner
                        .encode(&self.inner_shape, self.dtype, logical, self.limits)?;
                if encoded.len() > self.limits.max_encoded_bytes - self.index_size - payload.len() {
                    return Err(Error::Limit("shard encoded bytes"));
                }
                let offset = base + payload.len();
                let n = encoded.len();
                payload.extend_from_slice(&encoded);
                (offset as u64, n as u64)
            } else {
                (u64::MAX, u64::MAX)
            };
            for n in [offset, len] {
                match self.index_endian {
                    Endian::Little => pairs.extend_from_slice(&n.to_le_bytes()),
                    Endian::Big => pairs.extend_from_slice(&n.to_be_bytes()),
                }
            }
        }
        if self.index_crc {
            pairs.extend_from_slice(&crc32(&pairs, CRC32C).to_le_bytes());
        }
        if self.location == IndexLocation::Start {
            pairs.extend_from_slice(&payload);
            Ok(pairs)
        } else {
            payload.extend_from_slice(&pairs);
            Ok(payload)
        }
    }
    fn read_with(
        &self,
        size: u64,
        inner_index: usize,
        mut read: impl FnMut(u64, usize) -> Result<Vec<u8>>,
    ) -> Result<ShardRead> {
        if inner_index >= self.count {
            return Err(Error::Bounds);
        }
        let (index_start, _, _) = self.index_bounds(size)?;
        let index = read(index_start, self.index_size)?;
        let spans = self.parse_index(&index, size)?;
        match spans[inner_index] {
            None => Ok(ShardRead {
                bytes: self.fill_inner()?,
                present: false,
                index_bytes: self.index_size,
                payload_bytes: 0,
                generation: None,
            }),
            Some(span) => {
                let bytes = read(span.offset, span.len)?;
                if bytes.len() != span.len {
                    return Err(Error::Corrupt("short range read"));
                }
                let decoded =
                    self.inner
                        .decode(&self.inner_shape, self.dtype, &bytes, self.limits)?;
                Ok(ShardRead {
                    bytes: decoded,
                    present: true,
                    index_bytes: self.index_size,
                    payload_bytes: span.len,
                    generation: None,
                })
            }
        }
    }
    pub fn decode_inner(&self, shard: &[u8], inner_index: usize) -> Result<ShardRead> {
        self.read_with(shard.len() as u64, inner_index, |offset, len| {
            let start = usize::try_from(offset).map_err(|_| Error::Bounds)?;
            let end = start.checked_add(len).ok_or(Error::Bounds)?;
            shard
                .get(start..end)
                .map(|x| x.to_vec())
                .ok_or(Error::Bounds)
        })
    }
    pub fn read_inner_file(
        &self,
        file: &mut (impl Read + Seek),
        inner_index: usize,
    ) -> Result<ShardRead> {
        let size = file.seek(SeekFrom::End(0))?;
        self.read_with(size, inner_index, |offset, len| {
            file.seek(SeekFrom::Start(offset))?;
            let mut bytes = vec![0; len];
            file.read_exact(&mut bytes)?;
            Ok(bytes)
        })
    }
    /// Read only the index and selected encoded chunk via native KV range
    /// transfers. Strong generation condition prevents mixing revised index
    /// and payload if the shard changes between requests.
    pub fn read_inner_kv(
        &self,
        store: &dyn KvStore,
        key: &str,
        inner_index: usize,
        ctx: &RequestContext,
    ) -> Result<ShardRead> {
        let meta = store.stat(key, ctx)?;
        let mut result = self.read_with(meta.size, inner_index, |offset, len| {
            let r = store.read(
                key,
                ByteRange::Exact { offset, len },
                Condition::Match(meta.generation),
                ctx,
            )?;
            if r.meta != meta {
                return Err(Error::Corrupt("shard generation changed"));
            }
            Ok(r.bytes)
        })?;
        result.generation = Some(meta.generation);
        Ok(result)
    }
}
