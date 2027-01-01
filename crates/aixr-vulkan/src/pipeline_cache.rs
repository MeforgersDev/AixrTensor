//! Opt-in persisted native VkPipelineCache, distinct from the process-local
//! pipeline-object map. Only accept files produced by a trusted application.
use crate::{context::Context, pipeline::Kernel, Error, Result};
use ash::vk;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAGIC: &[u8; 8] = b"AXVKPC01";
const HEADER: usize = 8 + 32 + 8 + 32;
const NATIVE_HEADER: usize = 32;
const MAX_CACHE: usize = 128 * 1024 * 1024;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineCacheInfo {
    pub key: [u8; 32],
    pub pipeline_cache_uuid: [u8; 16],
    pub initial_native_bytes: usize,
    pub max_native_bytes: usize,
}
pub(crate) struct NativePipelineCache {
    pub handle: vk::PipelineCache,
    info: PipelineCacheInfo,
}
fn io_error(err: std::io::Error) -> Error {
    Error::Internal(format!("pipeline cache I/O: {err}"))
}
fn invalid(why: &str) -> Error {
    Error::InvalidShader(format!("pipeline cache: {why}"))
}
fn checked_limit(max: usize) -> Result<()> {
    if !(NATIVE_HEADER..=MAX_CACHE).contains(&max) {
        Err(invalid("invalid cache size ceiling"))
    } else {
        Ok(())
    }
}
fn decode<'a>(bytes: &'a [u8], key: &[u8; 32], max: usize) -> Result<&'a [u8]> {
    checked_limit(max)?;
    if bytes.len() < HEADER || &bytes[..8] != MAGIC || bytes[8..40] != key[..] {
        return Err(invalid("version or compatibility key mismatch"));
    }
    let len = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into().unwrap()))
        .map_err(|_| Error::Overflow)?;
    if len > max || (len != 0 && len < NATIVE_HEADER) || bytes.len() - HEADER != len {
        return Err(invalid("invalid payload length"));
    }
    let payload = &bytes[HEADER..];
    if Sha256::digest(payload)[..] != bytes[48..80] {
        return Err(invalid("payload checksum mismatch"));
    }
    Ok(payload)
}
fn encode(payload: &[u8], key: &[u8; 32], max: usize) -> Result<Vec<u8>> {
    checked_limit(max)?;
    if payload.len() > max || (!payload.is_empty() && payload.len() < NATIVE_HEADER) {
        return Err(invalid(
            "driver payload exceeds size ceiling or lacks header",
        ));
    }
    let mut bytes = Vec::with_capacity(HEADER + payload.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(key);
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&Sha256::digest(payload));
    bytes.extend_from_slice(payload);
    Ok(bytes)
}
fn native_header(payload: &[u8], vendor: u32, device: u32, uuid: &[u8; 16]) -> Result<()> {
    if payload.is_empty() {
        return Ok(());
    }
    if payload.len() < NATIVE_HEADER {
        return Err(invalid(&format!(
            "truncated driver header ({} nonzero bytes)",
            payload.len()
        )));
    }
    let word = |i| u32::from_le_bytes(payload[i..i + 4].try_into().unwrap());
    if word(0) != 32
        || word(4) != 1
        || word(8) != vendor
        || word(12) != device
        || &payload[16..32] != uuid
    {
        return Err(invalid("driver data header mismatch"));
    }
    Ok(())
}

impl NativePipelineCache {
    pub(crate) fn create(ctx: &Context, initial: Option<&[u8]>, max: usize) -> Result<Self> {
        checked_limit(max)?;
        let properties = unsafe {
            ctx.instance
                .as_ref()
                .ok_or_else(|| invalid("missing instance"))?
                .instance
                .get_physical_device_properties(ctx.physical)
        };
        let mut h = Sha256::new();
        h.update(b"aixr-vulkan-compute-layout-v1");
        h.update(ctx.info.uuid);
        h.update(properties.pipeline_cache_uuid);
        for n in [
            ctx.info.vendor_id,
            ctx.info.device_id,
            ctx.info.driver_version,
            ctx.info.api_version,
            ctx.info.compute_queue_family.unwrap_or(u32::MAX),
        ] {
            h.update(n.to_le_bytes());
        }
        h.update([
            u8::from(ctx.info.shader_int64),
            u8::from(ctx.info.shader_float64),
            u8::from(ctx.buffer_address_extension),
            u8::from(ctx.external_memory_fd),
            u8::from(ctx.memory_budget_extension),
            u8::from(ctx.memory_priority.is_some()),
        ]);
        Kernel::cache_signature(&mut h);
        let key: [u8; 32] = h.finalize().into();
        let payload = if let Some(b) = initial {
            let p = decode(b, &key, max)?;
            native_header(
                p,
                ctx.info.vendor_id,
                ctx.info.device_id,
                &properties.pipeline_cache_uuid,
            )?;
            p
        } else {
            &[]
        };
        let handle = unsafe {
            ctx.device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(payload),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreatePipelineCache", e))?;
        Ok(Self {
            handle,
            info: PipelineCacheInfo {
                key,
                pipeline_cache_uuid: properties.pipeline_cache_uuid,
                initial_native_bytes: payload.len(),
                max_native_bytes: max,
            },
        })
    }
    pub(crate) fn info(&self) -> PipelineCacheInfo {
        self.info
    }
    pub(crate) fn data(&self, ctx: &Context) -> Result<Vec<u8>> {
        // Query size first. ash convenience get_pipeline_cache_data allocates
        // unchecked; use the actual Vulkan entry point with our own cap.
        let mut size = 0usize;
        let fp = ctx.device.fp_v1_0().get_pipeline_cache_data;
        let status = unsafe {
            fp(
                ctx.device.handle(),
                self.handle,
                &mut size,
                std::ptr::null_mut(),
            )
        };
        if status != vk::Result::SUCCESS {
            return Err(Error::vk("vkGetPipelineCacheData size", status));
        }
        if size > self.info.max_native_bytes || (size != 0 && size < NATIVE_HEADER) {
            return Err(invalid(&format!(
                "driver size {size} outside header or cache ceiling {}",
                self.info.max_native_bytes
            )));
        }
        // The driver may report an empty binary cache. Persist a checked
        // empty envelope; initialDataSize=0 is a valid fresh native cache.
        // Never fabricate header bytes; malformed nonempty data still rejects.
        if size == 0 {
            return encode(&[], &self.info.key, self.info.max_native_bytes);
        }
        let mut data = vec![0u8; size];
        let status = unsafe {
            fp(
                ctx.device.handle(),
                self.handle,
                &mut size,
                data.as_mut_ptr().cast(),
            )
        };
        if status != vk::Result::SUCCESS {
            return Err(Error::vk("vkGetPipelineCacheData payload", status));
        }
        if size > data.len() {
            return Err(invalid("driver size changed beyond allocation"));
        }
        data.truncate(size);
        native_header(
            &data,
            ctx.info.vendor_id,
            ctx.info.device_id,
            &self.info.pipeline_cache_uuid,
        )?;
        encode(&data, &self.info.key, self.info.max_native_bytes)
    }
}
pub(crate) fn read_file(path: &Path, max: usize) -> Result<Vec<u8>> {
    checked_limit(max)?;
    let f = File::open(path).map_err(io_error)?;
    let limit = (max + HEADER) as u64;
    let mut bytes = Vec::new();
    f.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 > limit {
        return Err(invalid("file exceeds cache ceiling"));
    }
    Ok(bytes)
}
struct StagingFile(PathBuf);
impl Drop for StagingFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
/// Publish a complete file atomically, without replacing another writer's
/// existing cache. The caller chooses a new path for each generation.
pub(crate) fn write_new(path: &Path, data: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".aixr-vkcache-{}-{id}.tmp", std::process::id()));
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(io_error)?;
    let staging = StagingFile(tmp);
    out.write_all(data)
        .and_then(|_| out.sync_all())
        .map_err(io_error)?;
    drop(out);
    // Hard link is atomic no-clobber publication on the same filesystem.
    fs::hard_link(&staging.0, path).map_err(io_error)?;
    #[cfg(unix)]
    File::open(parent)
        .and_then(|d| d.sync_all())
        .map_err(io_error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_native_payload_has_checked_envelope_but_no_fabricated_header() {
        let key = [5; 32];
        let packet = encode(&[], &key, 128).unwrap();
        assert_eq!(packet.len(), HEADER);
        assert!(decode(&packet, &key, 128).unwrap().is_empty());
        assert!(native_header(&[], 1, 2, &[0; 16]).is_ok());
        for len in 1..NATIVE_HEADER {
            assert!(encode(&vec![0; len], &key, 128).is_err());
            assert!(native_header(&vec![0; len], 1, 2, &[0; 16]).is_err());
        }
        let mut corrupt = packet;
        corrupt[48] ^= 1;
        assert!(decode(&corrupt, &key, 128).is_err());
    }
    #[test]
    fn bounded_envelope_detects_every_single_bit_flip() {
        let key = [7; 32];
        let payload = (0..127).map(|v| v as u8).collect::<Vec<_>>();
        let packet = encode(&payload, &key, 128).unwrap();
        assert_eq!(decode(&packet, &key, 128).unwrap(), payload);
        for i in 0..packet.len() {
            for bit in 0..8 {
                let mut corrupted = packet.clone();
                corrupted[i] ^= 1 << bit;
                assert!(decode(&corrupted, &key, 128).is_err());
            }
        }
        for i in 0..packet.len() {
            assert!(decode(&packet[..i], &key, 128).is_err());
        }
        assert!(decode(&packet, &key, 126).is_err());
        assert!(decode(&packet, &[8; 32], 128).is_err());
    }
}
