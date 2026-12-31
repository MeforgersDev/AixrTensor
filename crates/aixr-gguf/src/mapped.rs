//! Bounded immutable file mappings for callers that own the backing files.
//! No implicit mmap of arbitrary changing files.
use memmap2::{Mmap, MmapOptions};
use std::{fs::File, io, path::PathBuf};

pub struct MappedFiles {
    maps: Vec<Mmap>,
    byte_len: usize,
}
impl MappedFiles {
    /// Map the exact caller-supplied files read-only after aggregate preflight.
    ///
    /// # Safety
    /// The caller guarantees the mapped files cannot be modified, truncated,
    /// or rewritten by any process for the lifetime of this object and every
    /// derived view. Renaming an immutable file is fine. File locks alone
    /// don't prove this for uncooperative processes. The safe owned-reader
    /// path is preferred for untrusted or mutable files.
    pub unsafe fn open_immutable(
        paths: &[PathBuf],
        max_files: usize,
        max_bytes: usize,
    ) -> io::Result<Self> {
        let invalid = |msg| io::Error::new(io::ErrorKind::InvalidData, msg);
        if paths.is_empty() || paths.len() > max_files {
            return Err(invalid("file count"));
        }
        let mut maps = Vec::new();
        maps.try_reserve_exact(paths.len())
            .map_err(|_| io::Error::other("map allocation"))?;
        let mut byte_len = 0usize;
        for path in paths {
            let file = File::open(path)?;
            let m = file.metadata()?;
            if !m.is_file() {
                return Err(invalid("regular file required"));
            }
            let len = usize::try_from(m.len()).map_err(|_| invalid("file byte overflow"))?;
            byte_len = byte_len
                .checked_add(len)
                .ok_or_else(|| invalid("total byte overflow"))?;
            if len == 0 || byte_len > max_bytes {
                return Err(invalid("file byte limit"));
            }
            // SAFETY: caller's immutable-file requirement covers the mapping
            // and all slices returned from as_slices, including other processes.
            let map = unsafe { MmapOptions::new().len(len).map(&file)? };
            maps.push(map);
        }
        Ok(Self { maps, byte_len })
    }
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
    pub fn as_slices(&self) -> Vec<&[u8]> {
        self.maps.iter().map(|m| &m[..]).collect()
    }
}
