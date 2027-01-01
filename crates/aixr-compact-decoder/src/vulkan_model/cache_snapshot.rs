//! Native model KV snapshot. Explicit packed-word transfer only, no hidden
//! dequantization/recomputation. SHA-256 validates integrity, not authenticity.
use super::*;
const MAGIC: &[u8; 8] = b"AIXRVK02";
const HEADER: usize = 8 + 32 + 32 + 8 * 4 + 2;
const HASH: usize = 32;
fn size_bytes(n: usize) -> Result<[u8; 8]> {
    Ok(u64::try_from(n).map_err(|_| Error::Overflow)?.to_le_bytes())
}
fn read_size(data: &[u8], offset: usize) -> Result<usize> {
    usize::try_from(u64::from_le_bytes(
        data[offset..offset + 8].try_into().expect("checked header"),
    ))
    .map_err(|_| Error::Overflow)
}
fn tag(format: CacheFormat) -> u8 {
    match format {
        CacheFormat::F32 => 0,
        CacheFormat::Packed(PackedKvFormat::Q8) => 1,
        CacheFormat::Packed(PackedKvFormat::Q4) => 2,
    }
}
impl Session<'_> {
    /// Explicit checkpoint transfer bounded by caller budget. Packed cache
    /// snapshots contain only native scale/code words, no expanded KV.
    pub fn snapshot_cache(&self, max_bytes: usize) -> Result<Vec<u8>> {
        let payload = self.cache_payload_bytes()?;
        let expected = checked_add(checked_add(HEADER, payload)?, HASH)?;
        if expected > max_bytes {
            return Err(Error::Limit("native cache snapshot budget"));
        }
        let mut out = reserve(expected)?;
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.model.identity());
        let identity = self.adapter_identity();
        out.extend_from_slice(&identity.unwrap_or([0; 32]));
        out.extend_from_slice(&size_bytes(self.position)?);
        out.extend_from_slice(&size_bytes(self.model.config.layers)?);
        out.extend_from_slice(&size_bytes(self.model.config.kv_heads)?);
        out.extend_from_slice(&size_bytes(self.model.hd)?);
        out.push(tag(self.cache_format));
        out.push(u8::from(identity.is_some()));
        for head in self.cache.iter().flatten().flatten() {
            match head {
                HeadCache::F32 { key, value } => {
                    for buf in [key, value] {
                        for v in self.model.gpu.download(buf)? {
                            if !v.is_finite() {
                                return Err(Error::NonFinite("snapshot resident KV"));
                            }
                            out.extend_from_slice(&v.to_bits().to_le_bytes());
                        }
                    }
                }
                HeadCache::Arena(a) => a.snapshot(&self.model.gpu, &mut out)?,
                HeadCache::Packed { key, value } => {
                    for buf in [key, value] {
                        out.extend(self.model.gpu.download_paged_kv_bytes(buf)?);
                    }
                }
            }
        }
        if out.len() != expected - HASH {
            return Err(Error::Invalid("snapshot cache payload"));
        }
        let checksum = Sha256::digest(&out);
        out.extend_from_slice(&checksum);
        Ok(out)
    }

    /// Validate every header, payload, code and checksum before any upload.
    /// Model and request adapter identities must match exactly. Candidate
    /// state is published only after all native uploads succeed.
    pub fn restore_cache(&mut self, bytes: &[u8], max_bytes: usize) -> Result<()> {
        if bytes.len() > max_bytes {
            return Err(Error::Limit("native cache snapshot budget"));
        }
        if bytes.len() < HEADER + HASH || &bytes[..8] != MAGIC {
            return Err(Error::Invalid("native snapshot header"));
        }
        let identity = self.adapter_identity();
        if bytes[8..40] != self.model.identity()
            || bytes[40..72] != identity.unwrap_or([0; 32])
            || bytes[105] != u8::from(identity.is_some())
            || bytes[104] != tag(self.cache_format)
        {
            return Err(Error::Invalid("native snapshot model/adapter/cache format"));
        }
        let position = read_size(bytes, 72)?;
        let layers = read_size(bytes, 80)?;
        let heads = read_size(bytes, 88)?;
        let width = read_size(bytes, 96)?;
        if position > self.model.config.max_sequence
            || layers != self.model.config.layers
            || heads != self.model.config.kv_heads
            || width != self.model.hd
        {
            return Err(Error::Invalid("native snapshot geometry"));
        }
        let payload = self.cache_format.payload_bytes(self.model, position)?;
        if payload > self.model.limits.max_cache_bytes
            || checked_add(checked_add(HEADER, payload)?, HASH)? != bytes.len()
        {
            return Err(Error::Invalid("native snapshot payload length"));
        }
        let body = &bytes[..bytes.len() - HASH];
        if Sha256::digest(body)[..] != bytes[body.len()..] {
            return Err(Error::Invalid("native snapshot checksum"));
        }
        if position == 0 {
            self.reset();
            return Ok(());
        }
        let plane_bytes = match self.cache_format {
            CacheFormat::F32 => checked_mul(checked_mul(position, width)?, 4)?,
            CacheFormat::Packed(fmt) => checked_mul(position, fmt.row_bytes(width)?)?,
        };
        let planes = body[HEADER..].chunks_exact(plane_bytes);
        for plane in planes.clone() {
            match self.cache_format {
                CacheFormat::F32 => {
                    if plane
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|v| !f32::from_le_bytes(*v).is_finite())
                    {
                        return Err(Error::NonFinite("native snapshot data"));
                    }
                }
                CacheFormat::Packed(fmt) => {
                    aixr_vulkan::validate_packed_kv_bytes(plane, position, width, fmt)?
                }
            }
        }
        let mut planes = planes;
        let mut candidate = self
            .model
            .session_with_cache_format(self.cache_format)?
            .cache;
        for head in candidate.iter_mut().flatten() {
            let k = planes
                .next()
                .ok_or(Error::Invalid("native snapshot missing K"))?;
            let v = planes
                .next()
                .ok_or(Error::Invalid("native snapshot missing V"))?;
            *head = Some(match self.cache_format {
                CacheFormat::F32 => {
                    let upload = |p: &[u8]| -> Result<GpuBuffer> {
                        let mut f = reserve(p.len() / 4)?;
                        f.extend(p.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)));
                        Ok(self.model.gpu.upload(&f)?)
                    };
                    HeadCache::F32 {
                        key: upload(k)?,
                        value: upload(v)?,
                    }
                }
                CacheFormat::Packed(_) if self.arena.is_some() => {
                    HeadCache::Arena(ArenaHead::restore(
                        &self.model.gpu,
                        self.arena.as_ref().unwrap(),
                        k,
                        v,
                        position,
                    )?)
                }
                CacheFormat::Packed(fmt) => HeadCache::Packed {
                    key: self.model.gpu.upload_paged_kv_bytes(
                        k,
                        position,
                        width,
                        fmt,
                        NATIVE_PACKED_PAGE_ROWS,
                    )?,
                    value: self.model.gpu.upload_paged_kv_bytes(
                        v,
                        position,
                        width,
                        fmt,
                        NATIVE_PACKED_PAGE_ROWS,
                    )?,
                },
            });
        }
        if planes.next().is_some() {
            return Err(Error::Invalid("native snapshot unexpected planes"));
        }
        self.cache = candidate;
        self.position = position;
        self.report = DecodeReport::default();
        Ok(())
    }
}
