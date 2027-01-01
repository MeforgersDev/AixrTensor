use super::*;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
const MAGIC: &[u8; 8] = b"AIXRKV01";
const HEADER: u64 = 25;
static TEMP: AtomicU64 = AtomicU64::new(0);

/// Native local file backend. All generations immutable; atomic no-clobber
/// publication via hard-link. No lock or mutable head pointer is required
/// across separately opened handles. Root must be a trusted private directory
/// (no concurrent untrusted filesystem renames). Sync uncertainty is explicit.
#[derive(Debug)]
pub struct LocalStore {
    root: PathBuf,
    limits: KvLimits,
}
struct Record {
    meta: ObjectMeta,
    deleted: bool,
    path: PathBuf,
}
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl LocalStore {
    pub fn open(root: impl AsRef<Path>, limits: KvLimits) -> Result<Self> {
        let limits = limits.validate()?;
        fs::create_dir_all(root.as_ref())?;
        let root = fs::canonicalize(root.as_ref())?;
        if !root.is_dir() {
            return Err(KvError::Invalid("root"));
        }
        Ok(Self { root, limits })
    }
    fn key_path(&self, key: &str) -> Result<PathBuf> {
        key_valid(key, false)?;
        Ok(self.root.join(key))
    }
    fn generation_path(dir: &Path, g: u64) -> PathBuf {
        dir.join(format!("{g:020}.obj"))
    }
    fn read_record(&self, path: PathBuf, g: u64) -> Result<Record> {
        if !fs::symlink_metadata(&path)?.file_type().is_file() {
            return Err(KvError::Corrupt("object file type"));
        }
        let mut file = File::open(&path)?;
        let mut header = [0u8; HEADER as usize];
        file.read_exact(&mut header)?;
        let size = u64::from_le_bytes(header[17..25].try_into().unwrap());
        let deleted = match header[16] {
            0 => false,
            1 => true,
            _ => return Err(KvError::Corrupt("tombstone")),
        };
        if &header[..8] != MAGIC
            || u64::from_le_bytes(header[8..16].try_into().unwrap()) != g
            || size > self.limits.max_object_bytes as u64
            || (deleted && size != 0)
            || file.metadata()?.len() != HEADER + size
        {
            return Err(KvError::Corrupt("object header"));
        }
        Ok(Record {
            meta: ObjectMeta {
                generation: Generation(g),
                size,
            },
            deleted,
            path,
        })
    }
    fn latest(&self, dir: &Path, ctx: &RequestContext) -> Result<Option<Record>> {
        ctx.check()?;
        match fs::symlink_metadata(dir) {
            Ok(m) if m.file_type().is_dir() => {}
            Ok(_) => return Err(KvError::Corrupt("key directory")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        }
        // Generations start at 1 and publish contiguously; latest observed is
        // immutable, so a range read remains a snapshot under concurrent writes.
        let mut g = 0;
        for i in 1..=self.limits.max_generations_per_key {
            ctx.check()?;
            match fs::symlink_metadata(Self::generation_path(dir, i)) {
                Ok(m) if m.file_type().is_file() => g = i,
                Ok(_) => return Err(KvError::Corrupt("object file type")),
                Err(e) if e.kind() == io::ErrorKind::NotFound => break,
                Err(e) => return Err(e.into()),
            }
        }
        if g == self.limits.max_generations_per_key {
            match fs::symlink_metadata(Self::generation_path(dir, g + 1)) {
                Ok(_) => return Err(KvError::Limit("generation count")),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        if g == 0 {
            Ok(None)
        } else {
            self.read_record(Self::generation_path(dir, g), g).map(Some)
        }
    }
    fn ensure_dir(&self, dir: &Path, ctx: &RequestContext) -> Result<()> {
        match fs::symlink_metadata(dir) {
            Ok(m) if m.file_type().is_dir() => return Ok(()),
            Ok(_) => return Err(KvError::Corrupt("key directory")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        // Serialize key-count admission across handles within this backend
        // root via create_new lock. A crash can leave lock file; fail at deadline,
        // never silently steal a possibly active writer's lock.
        let lock_path = self.root.join(".key-admission");
        let lock = loop {
            ctx.check()?;
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(_) => break Temp(lock_path.clone()),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    std::thread::sleep(Duration::from_millis(2))
                }
                Err(e) => return Err(e.into()),
            }
        };
        if !dir.exists() {
            let mut count = 0;
            for entry in fs::read_dir(&self.root)? {
                ctx.check()?;
                let entry = entry?;
                if entry.file_type()?.is_dir() {
                    count += 1;
                }
                if count >= self.limits.max_keys {
                    return Err(KvError::Limit("key count"));
                }
            }
            fs::create_dir(dir)?;
            sync_dir(&self.root)?;
        }
        drop(lock);
        Ok(())
    }
    fn mutate(
        &self,
        key: &str,
        data: &[u8],
        deleted: bool,
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectMeta> {
        if data.len() > self.limits.max_object_bytes {
            return Err(KvError::Limit("object size"));
        }
        let dir = self.key_path(key)?;
        loop {
            let previous = self.latest(&dir, ctx)?;
            let actual = previous
                .as_ref()
                .filter(|r| !r.deleted)
                .map(|r| r.meta.generation);
            condition_check(condition, actual)?;
            if deleted && actual.is_none() {
                return Err(KvError::Missing);
            }
            let next = previous.as_ref().map_or(1, |r| r.meta.generation.0 + 1);
            if next > self.limits.max_generations_per_key {
                return Err(KvError::Limit("generation count"));
            }
            self.ensure_dir(&dir, ctx)?;
            let temp_path = dir.join(format!(
                ".tmp-{}-{}",
                std::process::id(),
                TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)?;
            let temp = Temp(temp_path);
            file.write_all(MAGIC)?;
            file.write_all(&next.to_le_bytes())?;
            file.write_all(&[u8::from(deleted)])?;
            file.write_all(&(data.len() as u64).to_le_bytes())?;
            for chunk in data.chunks(65536) {
                ctx.check()?;
                file.write_all(chunk)?;
            }
            file.sync_all()?;
            drop(file);
            ctx.check()?;
            match fs::hard_link(&temp.0, Self::generation_path(&dir, next)) {
                Ok(()) => {
                    sync_dir(&dir).map_err(|_| KvError::OutcomeUnknown)?;
                    return Ok(ObjectMeta {
                        generation: Generation(next),
                        size: data.len() as u64,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
}
#[cfg(unix)]
fn sync_dir(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}
#[cfg(not(unix))]
fn sync_dir(_path: &Path) -> io::Result<()> {
    Ok(())
}
impl KvStore for LocalStore {
    fn limits(&self) -> KvLimits {
        self.limits
    }
    fn stat(&self, key: &str, ctx: &RequestContext) -> Result<ObjectMeta> {
        self.latest(&self.key_path(key)?, ctx)?
            .filter(|r| !r.deleted)
            .map(|r| r.meta)
            .ok_or(KvError::Missing)
    }
    fn read(
        &self,
        key: &str,
        range: ByteRange,
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectRead> {
        let r = self
            .latest(&self.key_path(key)?, ctx)?
            .filter(|r| !r.deleted);
        condition_check(condition, r.as_ref().map(|r| r.meta.generation))?;
        let r = r.ok_or(KvError::Missing)?;
        let (offset, len) = range_checked(range, r.meta.size, self.limits.max_read_bytes)?;
        let mut file = File::open(r.path)?;
        file.seek(SeekFrom::Start(HEADER + offset))?;
        let mut bytes = vec![0; len];
        for chunk in bytes.chunks_mut(65536) {
            ctx.check()?;
            file.read_exact(chunk)?;
        }
        ctx.check()?;
        Ok(ObjectRead {
            meta: r.meta,
            bytes,
        })
    }
    fn put(
        &self,
        key: &str,
        data: &[u8],
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectMeta> {
        self.mutate(key, data, false, condition, ctx)
    }
    fn delete(&self, key: &str, condition: Condition, ctx: &RequestContext) -> Result<Generation> {
        self.mutate(key, &[], true, condition, ctx)
            .map(|r| r.generation)
    }
    fn list(&self, prefix: &str, ctx: &RequestContext) -> Result<Vec<ListedObject>> {
        key_valid(prefix, true)?;
        let mut keys = vec![];
        let mut scanned = 0;
        let mut bytes = 0usize;
        for e in fs::read_dir(&self.root)? {
            ctx.check()?;
            let e = e?;
            if !e.file_type()?.is_dir() {
                continue;
            }
            scanned += 1;
            if scanned > self.limits.max_keys {
                return Err(KvError::Limit("key count"));
            }
            let key = e
                .file_name()
                .into_string()
                .map_err(|_| KvError::Corrupt("key encoding"))?;
            key_valid(&key, false)?;
            if key.starts_with(prefix) {
                if let Some(r) = self.latest(&e.path(), ctx)?.filter(|r| !r.deleted) {
                    bytes = bytes
                        .checked_add(key.len() + 42)
                        .ok_or(KvError::Limit("list bytes"))?;
                    if bytes > self.limits.max_list_bytes {
                        return Err(KvError::Limit("list bytes"));
                    }
                    keys.push(ListedObject { key, meta: r.meta });
                }
            }
        }
        keys.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(keys)
    }
}
