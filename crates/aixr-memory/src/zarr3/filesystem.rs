use super::*;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
static TEMP_ID: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
/// Zarr file-system layout with actual zarr.json and regular chunk-key
/// paths. Root must be trusted against concurrent uncoordinated renames.
/// Publication is create-if-absent and atomically visible; no implicit overwrite.
pub struct FilesystemArray {
    root: PathBuf,
    metadata: ArrayMetadata,
}
impl FilesystemArray {
    pub fn create_new(root: impl AsRef<Path>, metadata: ArrayMetadata) -> Result<Self> {
        fs::create_dir_all(root.as_ref())?;
        let root = fs::canonicalize(root.as_ref())?;
        if fs::read_dir(&root)?.next().is_some() {
            return Err(Error::Invalid("nonempty Zarr root"));
        }
        write_new(&root.join("zarr.json"), &metadata.to_json()?)?;
        Ok(Self { root, metadata })
    }
    pub fn open(root: impl AsRef<Path>, limits: Limits) -> Result<Self> {
        let limits = limits.validate()?;
        let root = fs::canonicalize(root.as_ref())?;
        let file = root.join("zarr.json");
        let bytes = read_bounded(&file, limits.max_metadata_bytes)?;
        Ok(Self {
            root,
            metadata: ArrayMetadata::from_json(&bytes, limits)?,
        })
    }
    pub fn metadata(&self) -> &ArrayMetadata {
        &self.metadata
    }
    fn path(&self, coordinates: &[usize], create_parents: bool) -> Result<PathBuf> {
        let key = self.metadata.chunk_key(coordinates)?;
        let mut path = self.root.clone();
        let mut parts = key.split('/').peekable();
        while let Some(part) = parts.next() {
            path.push(part);
            match fs::symlink_metadata(&path) {
                Ok(m) if parts.peek().is_some() && m.file_type().is_dir() => {}
                Ok(m) if parts.peek().is_none() && m.file_type().is_file() => {}
                Ok(_) => return Err(Error::Corrupt("chunk path type")),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    if create_parents && parts.peek().is_some() {
                        match fs::create_dir(&path) {
                            Ok(()) => {}
                            Err(e)
                                if e.kind() == io::ErrorKind::AlreadyExists
                                    && fs::symlink_metadata(&path)?.file_type().is_dir() => {}
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
        Ok(path)
    }
    pub fn write_chunk_new(&self, coordinates: &[usize], logical: &[u8]) -> Result<()> {
        let encoded = self.metadata.encode_chunk(logical)?;
        write_new(&self.path(coordinates, true)?, &encoded)
    }
    pub fn read_chunk(&self, coordinates: &[usize]) -> Result<Vec<u8>> {
        if self.metadata.pipeline().is_none() {
            return Err(Error::Unsupported("use shard inner read"));
        }
        let path = self.path(coordinates, false)?;
        match read_bounded(&path, self.metadata.limits().max_encoded_bytes) {
            Ok(bytes) => self.metadata.decode_chunk(&bytes),
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => self.metadata.fill_chunk(),
            Err(e) => Err(e),
        }
    }
    pub fn write_shard_new(&self, coordinates: &[usize], chunks: &[Option<&[u8]>]) -> Result<()> {
        let encoded = self
            .metadata
            .shard_codec()
            .ok_or(Error::Invalid("not sharded"))?
            .encode(chunks)?;
        write_new(&self.path(coordinates, true)?, &encoded)
    }
    pub fn read_shard_inner(&self, coordinates: &[usize], inner_index: usize) -> Result<ShardRead> {
        let codec = self
            .metadata
            .shard_codec()
            .ok_or(Error::Invalid("not sharded"))?;
        if inner_index >= codec.count() {
            return Err(Error::Bounds);
        }
        let path = self.path(coordinates, false)?;
        match File::open(path) {
            Ok(mut file) => codec.read_inner_file(&mut file, inner_index),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(ShardRead {
                bytes: codec.fill_inner()?,
                present: false,
                index_bytes: 0,
                payload_bytes: 0,
                generation: None,
            }),
            Err(e) => Err(e.into()),
        }
    }
}
fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    if !fs::symlink_metadata(path)?.file_type().is_file() {
        return Err(Error::Corrupt("file type"));
    }
    let f = File::open(path)?;
    let mut bytes = Vec::new();
    f.take(max as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err(Error::Limit("file bytes"));
    }
    Ok(bytes)
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().ok_or(Error::Invalid("chunk parent"))?;
    let temp = parent.join(format!(
        ".aixr-zarr-{}-{}.tmp",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let temp = Temp(temp);
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::hard_link(&temp.0, path)?;
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(())
}
