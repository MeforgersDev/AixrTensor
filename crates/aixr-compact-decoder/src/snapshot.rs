//! Strict data-only native F32 KV snapshots. SHA-256 integrity, not
//! authentication; accepting a snapshot means trusting its numerical state.
use super::{Cache, Session};
use crate::{add, finite, mul, Error, Model, Result};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"AIXRKV01";
const HEADER: usize = 8 + 32 + 8 * 3;
const HASH: usize = 32;
fn u64size(v: usize) -> Result<[u8; 8]> {
    Ok(u64::try_from(v).map_err(|_| Error::Overflow)?.to_le_bytes())
}
fn read_size(bytes: &[u8], pos: usize) -> Result<usize> {
    usize::try_from(u64::from_le_bytes(
        bytes[pos..pos + 8].try_into().expect("checked header"),
    ))
    .map_err(|_| Error::Overflow)
}
impl Session<'_, '_> {
    /// Serialize exactly the committed native KV payload, not token history.
    /// No model recomputation. Weights are identified by full input-byte hash.
    pub fn snapshot(&self, max_bytes: usize) -> Result<Vec<u8>> {
        let size = add(add(HEADER, self.cache_bytes()?)?, HASH)?;
        if size > max_bytes {
            return Err(Error::Limit("KV snapshot bytes"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        out.extend(MAGIC);
        out.extend(self.model.fingerprint);
        out.extend(u64size(self.position)?);
        out.extend(u64size(self.cache.len())?);
        let width = self.model.kv_width()?;
        out.extend(u64size(width)?);
        for cache in &self.cache {
            if cache.visible() != self.position {
                return Err(Error::Snapshot("cache size"));
            }
            for row in cache.keys(width).chain(cache.values(width)) {
                finite(row)?;
                for &x in row {
                    out.extend(x.to_le_bytes());
                }
            }
        }
        let hash = Sha256::digest(&out);
        out.extend(hash);
        debug_assert_eq!(out.len(), size);
        Ok(out)
    }
}
impl<'a> Model<'a> {
    /// Validate identity and lengths before allocations; restore directly into
    /// new owned per-layer F32 native cache, without any projection work.
    pub fn restore_snapshot(&self, bytes: &[u8], max_bytes: usize) -> Result<Session<'_, 'a>> {
        if bytes.len() > max_bytes {
            return Err(Error::Limit("KV snapshot bytes"));
        }
        if bytes.len() < HEADER + HASH || &bytes[..8] != MAGIC {
            return Err(Error::Snapshot("header"));
        }
        if bytes[8..40] != self.fingerprint {
            return Err(Error::Snapshot("model identity"));
        }
        let position = read_size(bytes, 40)?;
        let layers = read_size(bytes, 48)?;
        let width = read_size(bytes, 56)?;
        if position > self.config.max_sequence
            || layers != self.config.layers
            || width != self.kv_width()?
        {
            return Err(Error::Snapshot("geometry"));
        }
        let per = mul(position, width)?;
        let payload = mul(mul(mul(per, layers)?, 2)?, 4)?;
        let size = add(add(HEADER, payload)?, HASH)?;
        if bytes.len() != size || payload > self.weight_report().max_cache_bytes {
            return Err(Error::Snapshot("payload size"));
        }
        let expected = Sha256::digest(&bytes[..size - HASH]);
        if expected[..] != bytes[size - HASH..] {
            return Err(Error::Snapshot("checksum"));
        }
        let mut cache = Vec::new();
        cache
            .try_reserve_exact(layers)
            .map_err(|_| Error::Allocation)?;
        let mut cursor = HEADER;
        let plane_bytes = mul(per, 4)?;
        let row_bytes = mul(width, 4)?;
        for _ in 0..layers {
            let keys = &bytes[cursor..add(cursor, plane_bytes)?];
            cursor = add(cursor, plane_bytes)?;
            let values = &bytes[cursor..add(cursor, plane_bytes)?];
            cursor = add(cursor, plane_bytes)?;
            let mut layer = Cache::empty();
            layer.reserve_tokens(position)?;
            let mut krow = crate::zeros(width)?;
            let mut vrow = crate::zeros(width)?;
            for (k, v) in keys
                .chunks_exact(row_bytes)
                .zip(values.chunks_exact(row_bytes))
            {
                for (value, word) in krow.iter_mut().zip(k.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*word);
                }
                for (value, word) in vrow.iter_mut().zip(v.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*word);
                }
                finite(&krow)?;
                finite(&vrow)?;
                layer.append(&krow, &vrow, width, self.config.max_sequence)?;
            }
            cache.push(layer);
        }
        Ok(Session {
            model: self,
            cache,
            position,
        })
    }
}
