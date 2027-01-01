use super::{
    gzip::{crc32, gzip_decode, gzip_encode, CRC32C},
    *,
};

/// Validated ordered pipeline: optional transpose, mandatory bytes,
/// optional gzip, Zstandard or Numcodecs LZ4, optional CRC32C. This subset rejects reordered, repeated
/// and unknown transforms instead of pretending compatible.
#[derive(Clone, Debug)]
pub struct CodecPipeline {
    pub(crate) transpose: Option<Vec<usize>>,
    pub(crate) endian: Endian,
    pub(crate) gzip: Option<u8>,
    pub(crate) zstd: Option<zstd::ZstdOptions>,
    pub(crate) lz4: Option<u32>,
    pub(crate) blosc: Option<blosc::Options>,
    pub(crate) crc: bool,
}
impl CodecPipeline {
    pub(crate) fn validate(&self, shape: &[usize]) -> Result<()> {
        if let Some(order) = &self.transpose {
            if order.len() != shape.len() {
                return Err(Error::Invalid("transpose rank"));
            }
            let mut seen = vec![false; shape.len()];
            for &axis in order {
                if axis >= shape.len() || seen[axis] {
                    return Err(Error::Invalid("transpose permutation"));
                }
                seen[axis] = true;
            }
        }
        if self.gzip.is_some_and(|level| level > 9) {
            return Err(Error::Invalid("gzip level"));
        }
        if let Some(zstd) = self.zstd {
            zstd.validate()?;
            if self.gzip.is_some() {
                return Err(Error::Invalid("multiple compression codecs"));
            }
        }
        if let Some(a) = self.lz4 {
            lz4::validate(a)?;
            if self.gzip.is_some() || self.zstd.is_some() {
                return Err(Error::Invalid("multiple compression codecs"));
            }
        }
        if let Some(b) = self.blosc {
            b.validate()?;
            if self.gzip.is_some() || self.zstd.is_some() || self.lz4.is_some() {
                return Err(Error::Invalid("multiple compression codecs"));
            }
        }
        Ok(())
    }
    pub fn encode(
        &self,
        shape: &[usize],
        dtype: DataType,
        logical: &[u8],
        limits: Limits,
    ) -> Result<Vec<u8>> {
        let limits = limits.validate()?;
        self.validate(shape)?;
        let n = bytes_len(shape, dtype, limits)?;
        if logical.len() != n {
            return Err(Error::Invalid("logical chunk bytes"));
        }
        if dtype == DataType::Bool && logical.iter().any(|b| *b > 1) {
            return Err(Error::Invalid("boolean representation"));
        }
        let mut out = match &self.transpose {
            Some(order) => transpose(shape, dtype.bytes(), order, logical, false)?,
            None => logical.to_vec(),
        };
        if self.endian == Endian::Big && dtype.bytes() > 1 {
            for x in out.chunks_exact_mut(dtype.bytes()) {
                x.reverse();
            }
        }
        let cap = limits
            .max_encoded_bytes
            .checked_sub(if self.crc { 4 } else { 0 })
            .ok_or(Error::Limit("encoded bytes"))?;
        if let Some(level) = self.gzip {
            out = gzip_encode(&out, level, cap)?;
        } else if let Some(zstd) = self.zstd {
            out = zstd::encode(&out, zstd, cap)?;
        } else if let Some(a) = self.lz4 {
            out = lz4::encode(&out, a, cap)?;
        } else if let Some(b) = self.blosc {
            out = blosc::encode(&out, b, cap)?;
        }
        if out.len() > cap {
            return Err(Error::Limit("encoded bytes"));
        }
        if self.crc {
            out.extend_from_slice(&crc32(&out, CRC32C).to_le_bytes());
        }
        Ok(out)
    }
    pub fn decode(
        &self,
        shape: &[usize],
        dtype: DataType,
        encoded: &[u8],
        limits: Limits,
    ) -> Result<Vec<u8>> {
        let limits = limits.validate()?;
        self.validate(shape)?;
        let n = bytes_len(shape, dtype, limits)?;
        if encoded.len() > limits.max_encoded_bytes {
            return Err(Error::Limit("encoded bytes"));
        }
        let bytes = if self.crc {
            let pos = encoded
                .len()
                .checked_sub(4)
                .ok_or(Error::Corrupt("CRC32C trailer"))?;
            let expected = u32::from_le_bytes(encoded[pos..].try_into().unwrap());
            if crc32(&encoded[..pos], CRC32C) != expected {
                return Err(Error::Corrupt("CRC32C checksum"));
            }
            &encoded[..pos]
        } else {
            encoded
        };
        let mut out = if self.gzip.is_some() {
            gzip_decode(bytes, n)?
        } else if let Some(zstd) = self.zstd {
            zstd::decode(bytes, n, zstd, limits.max_decoded_bytes)?
        } else if self.lz4.is_some() {
            lz4::decode(bytes, n)?
        } else if let Some(b) = self.blosc {
            blosc::decode(bytes, n, b, limits.max_decoded_bytes)?
        } else {
            if bytes.len() != n {
                return Err(Error::Corrupt("decoded chunk size"));
            }
            bytes.to_vec()
        };
        if out.len() != n {
            return Err(Error::Corrupt("decoded chunk size"));
        }
        if self.endian == Endian::Big && dtype.bytes() > 1 {
            for x in out.chunks_exact_mut(dtype.bytes()) {
                x.reverse();
            }
        }
        if let Some(order) = &self.transpose {
            out = transpose(shape, dtype.bytes(), order, &out, true)?;
        }
        if dtype == DataType::Bool && out.iter().any(|b| *b > 1) {
            return Err(Error::Corrupt("boolean representation"));
        }
        Ok(out)
    }
}
fn transpose(
    shape: &[usize],
    size: usize,
    order: &[usize],
    input: &[u8],
    inverse: bool,
) -> Result<Vec<u8>> {
    let count = elements(shape)?;
    let mut strides = vec![1; shape.len()];
    let mut stride = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = stride;
        stride = stride
            .checked_mul(shape[i])
            .ok_or(Error::Limit("transpose stride"))?;
    }
    let mut out = vec![0; input.len()];
    // Iterate transposed coordinates in lexicographic order then map to
    // original axes. Same mapping serves encode and inverse without extra
    // permutation buffers.
    for encoded_index in 0..count {
        let mut rest = encoded_index;
        let mut original_index = 0;
        for &axis in order.iter().rev() {
            let position = rest % shape[axis];
            rest /= shape[axis];
            original_index += position * strides[axis];
        }
        let (src, dst) = if inverse {
            (encoded_index, original_index)
        } else {
            (original_index, encoded_index)
        };
        out[dst * size..(dst + 1) * size].copy_from_slice(&input[src * size..(src + 1) * size]);
    }
    Ok(out)
}
