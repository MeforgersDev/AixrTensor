//! Explicit opt-in external ONNX initializer loading. The ordinary byte API
//! stays filesystem-free. On Linux every path component is opened relative to
//! an already-open directory descriptor with O_NOFOLLOW; no canonicalize-then-
//! open race. Windows uses single-component relative NT file opens and
//! checks the same returned handle. Unsupported OSes fail closed.
use crate::wire::Wire;
#[cfg(any(target_os = "linux", windows))]
use crate::wire::{once, required, Reader};
use crate::{invalid, Result, TypedOnnxModel};
use aixr_typed_graph::Limits;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct ExternalLimits {
    /// Sum of actual loaded initializer ranges, including repeated reads.
    pub max_external_bytes: usize,
    pub max_external_tensors: usize,
    /// Maximum cumulative full-file checksum reads (separate from ranges).
    pub max_checksum_bytes: u64,
    pub max_path_bytes: usize,
}
impl Default for ExternalLimits {
    fn default() -> Self {
        Self {
            max_external_bytes: 64 * 1024 * 1024,
            max_external_tensors: 1024,
            max_checksum_bytes: 256 * 1024 * 1024,
            max_path_bytes: 4096,
        }
    }
}

/// Load a model relative to a caller-selected trusted directory. External
/// locations are relative to the model's containing directory, never cwd.
/// The root itself is caller-trusted; after opening it, no directory traversal
/// escapes the descriptor hierarchy. Exact dtype/shape byte length and all
/// regular typed ONNX checks still apply. Does not invoke an external runtime.
/// Linux and bounded local NTFS Windows path implementations are provided;
/// other platforms return explicit unsupported.
pub fn load_typed_external(
    root: &Path,
    relative_model: &str,
    limits: &Limits,
    external: ExternalLimits,
) -> Result<TypedOnnxModel> {
    #[cfg(any(target_os = "linux", windows))]
    {
        native::load(root, relative_model, limits, external)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (root, relative_model, limits, external);
        Err(invalid(
            "secure external initializer loading unsupported on this OS",
        ))
    }
}

fn var(mut value: u64, out: &mut Vec<u8>) {
    while value >= 128 {
        out.push((value as u8) | 128);
        value >>= 7;
    }
    out.push(value as u8);
}
pub(crate) fn emit(field: u32, wire: Wire<'_>, out: &mut Vec<u8>) {
    let ty = match wire {
        Wire::Var(_) => 0,
        Wire::F64(_) => 1,
        Wire::Bytes(_) => 2,
        Wire::F32(_) => 5,
    };
    var((u64::from(field) << 3) | ty, out);
    match wire {
        Wire::Var(v) => var(v, out),
        Wire::F64(b) => out.extend_from_slice(&b),
        Wire::F32(b) => out.extend_from_slice(&b),
        Wire::Bytes(b) => {
            var(b.len() as u64, out);
            out.extend_from_slice(b);
        }
    }
}

#[cfg(windows)]
mod windows_paths;

#[cfg(any(target_os = "linux", windows))]
mod native {
    use super::*;
    use std::{
        collections::BTreeMap,
        fs::File,
        io::{Read, Seek, SeekFrom},
    };
    fn io_error(e: std::io::Error) -> crate::ImportError {
        invalid(format!("secure ONNX I/O: {e}"))
    }
    fn components(path: &str, limit: usize) -> Result<Vec<&str>> {
        if path.is_empty() || path.len() > limit || path.contains(['\\', ':', '\0']) {
            return Err(invalid("invalid external path"));
        }
        let c: Vec<_> = path.split('/').collect();
        if c.iter()
            .any(|x| x.is_empty() || *x == "." || *x == ".." || x.len() > 255)
            || c.len() > 64
        {
            return Err(invalid("external path traversal or component limit"));
        }
        Ok(c)
    }
    #[cfg(target_os = "linux")]
    fn child(parent: &File, name: &str, dir: bool) -> Result<File> {
        use std::{
            ffi::CString,
            os::{
                fd::{AsRawFd, FromRawFd},
                unix::fs::MetadataExt,
            },
        };
        let name = CString::new(name).map_err(|_| invalid("external path NUL"))?;
        let flags = libc::O_RDONLY
            | libc::O_CLOEXEC
            | libc::O_NOFOLLOW
            | libc::O_NONBLOCK
            | if dir { libc::O_DIRECTORY } else { 0 };
        // SAFETY: live descriptor and NUL-terminated component; openat does not
        // consume the parent. A successful fd is exclusively adopted.
        let fd = unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), flags) };
        if fd < 0 {
            return Err(io_error(std::io::Error::last_os_error()));
        }
        let f = unsafe { File::from_raw_fd(fd) };
        let m = f.metadata().map_err(io_error)?;
        if (dir && !m.is_dir()) || (!dir && (!m.is_file() || m.nlink() != 1)) {
            return Err(invalid(
                "external path must refer to an unaliased regular file",
            ));
        }
        Ok(f)
    }
    #[cfg(windows)]
    fn child(parent: &File, name: &str, dir: bool) -> Result<File> {
        super::windows_paths::open_child(parent, name, dir)
    }
    #[cfg(target_os = "linux")]
    fn open_root(root: &Path) -> Result<File> {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(root)
            .map_err(io_error)
    }
    #[cfg(windows)]
    fn open_root(root: &Path) -> Result<File> {
        super::windows_paths::open_root(root)
    }
    fn parent_file(root: &File, parts: &[&str]) -> Result<File> {
        let mut dir = root.try_clone().map_err(io_error)?;
        for p in parts {
            dir = child(&dir, p, true)?;
        }
        Ok(dir)
    }
    #[derive(Debug, PartialEq, Eq, Clone, Copy)]
    pub(super) struct Identity(
        pub(super) u64,
        pub(super) u64,
        pub(super) u64,
        pub(super) i64,
        pub(super) i64,
        pub(super) i64,
        pub(super) i64,
        pub(super) u64,
    );
    #[cfg(target_os = "linux")]
    fn identity(file: &File) -> Result<Identity> {
        use std::os::unix::fs::MetadataExt;
        let m = file.metadata().map_err(io_error)?;
        Ok(Identity(
            m.dev(),
            m.ino(),
            m.size(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
            m.nlink(),
        ))
    }
    #[cfg(windows)]
    fn identity(file: &File) -> Result<Identity> {
        super::windows_paths::identity(file)
    }
    fn stable_range(
        mut f: File,
        offset: u64,
        len: usize,
        require_eof: bool,
    ) -> Result<(Vec<u8>, Identity)> {
        let a = identity(&f)?;
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| invalid("external offset overflow"))?;
        if end > a.2 || (require_eof && end != a.2) {
            return Err(invalid(
                "external tensor range outside file or wrong omitted length",
            ));
        }
        f.seek(SeekFrom::Start(offset)).map_err(io_error)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| invalid("external allocation failed"))?;
        data.resize(len, 0);
        f.read_exact(&mut data).map_err(io_error)?;
        let b = identity(&f)?;
        if a != b {
            return Err(invalid("external file modified during read"));
        }
        Ok((data, a))
    }
    fn decimal(s: &str) -> Result<u64> {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid("invalid external decimal offset/length"));
        }
        s.parse().map_err(|_| invalid("external decimal overflow"))
    }
    fn entry(bytes: &[u8]) -> Result<(&str, &str)> {
        let mut r = Reader::new(bytes);
        let (mut k, mut v) = (None, None);
        while let Some((f, w)) = r.next()? {
            match f {
                1 => once(&mut k, w.text()?)?,
                2 => once(&mut v, w.text()?)?,
                _ => return Err(invalid("external data entry field")),
            }
        }
        Ok((
            required(k, "external data key")?,
            required(v, "external data value")?,
        ))
    }
    fn parse_checksum(hex: &str) -> Result<[u8; 20]> {
        if hex.len() != 40 || !hex.as_bytes().iter().all(u8::is_ascii_hexdigit) {
            return Err(invalid(
                "external checksum must be 40 hexadecimal SHA1 digits",
            ));
        }
        let mut digest = [0u8; 20];
        for (i, b) in digest.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
                .map_err(|_| invalid("invalid external checksum"))?;
        }
        Ok(digest)
    }
    struct Loader<'a> {
        parent: File,
        limits: &'a Limits,
        external: ExternalLimits,
        bytes: usize,
        tensors: usize,
        identities: BTreeMap<String, Identity>,
        objects: BTreeMap<(u64, u64), Identity>,
        checksum_bytes: u64,
        checksums: BTreeMap<String, (Identity, [u8; 20])>,
    }
    impl Loader<'_> {
        fn verify_checksum(
            &mut self,
            location: &str,
            file: &mut File,
            initial: Identity,
            expected: [u8; 20],
        ) -> Result<()> {
            use sha1::{Digest, Sha1};
            if let Some((old, hash)) = self.checksums.get(location) {
                if *old != initial || *hash != expected {
                    return Err(invalid(
                        "external checksum or cached file identity mismatch",
                    ));
                }
                return Ok(());
            }
            let total = self
                .checksum_bytes
                .checked_add(initial.2)
                .ok_or_else(|| invalid("external checksum read overflow"))?;
            if total > self.external.max_checksum_bytes {
                return Err(invalid("external checksum read cap"));
            }
            file.seek(SeekFrom::Start(0)).map_err(io_error)?;
            let mut remaining = initial.2;
            let mut hash = Sha1::new();
            let mut buf = [0u8; 8192];
            while remaining != 0 {
                let n = remaining.min(buf.len() as u64) as usize;
                file.read_exact(&mut buf[..n]).map_err(io_error)?;
                hash.update(&buf[..n]);
                remaining -= n as u64;
            }
            if identity(file)? != initial {
                return Err(invalid("external file changed during checksum"));
            }
            let digest: [u8; 20] = hash.finalize().into();
            if digest != expected {
                return Err(invalid("external SHA1 checksum mismatch"));
            }
            self.checksum_bytes = total;
            self.checksums
                .insert(location.to_owned(), (initial, digest));
            Ok(())
        }
        fn tensor(&mut self, b: &[u8]) -> Result<Vec<u8>> {
            let mut r = Reader::new(b);
            let mut data_location = None;
            let mut attrs = BTreeMap::new();
            let mut out = Vec::new();
            let mut dim = vec![];
            let mut dt = None;
            let mut inline = false;
            while let Some((f, w)) = r.next()? {
                match f {
                    1 => w.ints(&mut dim, self.limits.max_rank)?,
                    2 => once(&mut dt, crate::typed_proto::dtype(w.integer()?)?)?,
                    4 | 5 | 6 | 7 | 9 | 10 | 11 => inline = true,
                    13 => {
                        let (k, v) = entry(w.bytes()?)?;
                        if attrs.len() >= 4 || attrs.insert(k, v).is_some() {
                            return Err(invalid("external metadata duplicate/limit"));
                        }
                        continue;
                    }
                    14 => {
                        once(&mut data_location, w.integer()?)?;
                        continue;
                    }
                    _ => {}
                }
                emit(f, w, &mut out);
            }
            match data_location.unwrap_or(0) {
                0 if attrs.is_empty() => return Ok(out),
                1 if !inline => {}
                _ => return Err(invalid("external tensor location or mixed inline payload")),
            }
            let dtype = required(dt, "external dtype")?;
            let shape = dim
                .into_iter()
                .map(|d| usize::try_from(d).map_err(|_| invalid("external dimension")))
                .collect::<Result<Vec<_>>>()?;
            let info = aixr_typed_graph::native_value_info(shape, dtype, self.limits)
                .map_err(|e| invalid(e.to_string()))?;
            let len = info.logical_bytes;
            let location = attrs
                .remove("location")
                .ok_or_else(|| invalid("missing external location"))?;
            let offset = attrs
                .remove("offset")
                .map(decimal)
                .transpose()?
                .unwrap_or(0);
            let length = attrs.remove("length").map(decimal).transpose()?;
            let checksum = attrs.remove("checksum").map(parse_checksum).transpose()?;
            if !attrs.is_empty() || length.is_some_and(|x| x != len as u64) {
                return Err(invalid("unsupported external metadata or length mismatch"));
            }
            self.bytes = self
                .bytes
                .checked_add(len)
                .ok_or_else(|| invalid("external bytes overflow"))?;
            self.tensors = self
                .tensors
                .checked_add(1)
                .ok_or_else(|| invalid("external tensor count overflow"))?;
            if self.bytes
                > self
                    .external
                    .max_external_bytes
                    .min(self.limits.max_logical_bytes)
                    .min(self.limits.max_file_bytes)
                || self.tensors > self.external.max_external_tensors
            {
                return Err(invalid("external aggregate limit"));
            }
            let parts = components(location, self.external.max_path_bytes)?;
            let dir = parent_file(&self.parent, &parts[..parts.len() - 1])?;
            let mut file = child(&dir, parts[parts.len() - 1], false)?;
            let initial = identity(&file)?;
            if let Some(expected) = checksum {
                self.verify_checksum(location, &mut file, initial, expected)?;
            }
            let (data, final_identity) = stable_range(file, offset, len, length.is_none())?;
            if initial != final_identity {
                return Err(invalid(
                    "external file changed between verification and range read",
                ));
            }
            if self
                .identities
                .insert(location.to_owned(), final_identity)
                .is_some_and(|x| x != final_identity)
            {
                return Err(invalid(
                    "external file identity changed between tensor reads",
                ));
            }
            if self
                .objects
                .insert((final_identity.0, final_identity.1), final_identity)
                .is_some_and(|old| old != final_identity)
            {
                return Err(invalid("external object changed between aliased locations"));
            }
            emit(9, Wire::Bytes(&data), &mut out);
            Ok(out)
        }
        fn graph(&mut self, b: &[u8], depth: usize) -> Result<Vec<u8>> {
            if depth > 8 {
                return Err(invalid("external nested graph depth cap"));
            }
            let mut out = Vec::new();
            let mut r = Reader::new(b);
            while let Some((f, w)) = r.next()? {
                match f {
                    5 => {
                        let t = self.tensor(w.bytes()?)?;
                        emit(f, Wire::Bytes(&t), &mut out);
                    }
                    1 => {
                        let node = self.node(w.bytes()?, depth)?;
                        emit(f, Wire::Bytes(&node), &mut out);
                    }
                    _ => emit(f, w, &mut out),
                }
                if out.len() > self.limits.max_file_bytes {
                    return Err(invalid("expanded ONNX model byte cap"));
                }
            }
            Ok(out)
        }
        fn node(&mut self, b: &[u8], depth: usize) -> Result<Vec<u8>> {
            let mut out = Vec::new();
            let mut r = Reader::new(b);
            while let Some((f, w)) = r.next()? {
                if f == 5 {
                    let mut att = Vec::new();
                    let mut a = Reader::new(w.bytes()?);
                    while let Some((af, aw)) = a.next()? {
                        if af == 6 {
                            let sub = self.graph(aw.bytes()?, depth + 1)?;
                            emit(af, Wire::Bytes(&sub), &mut att);
                        } else {
                            emit(af, aw, &mut att);
                        }
                        if att.len() > self.limits.max_file_bytes {
                            return Err(invalid("expanded ONNX attribute cap"));
                        }
                    }
                    emit(f, Wire::Bytes(&att), &mut out);
                } else {
                    emit(f, w, &mut out);
                }
                if out.len() > self.limits.max_file_bytes {
                    return Err(invalid("expanded ONNX node cap"));
                }
            }
            Ok(out)
        }
    }
    pub(super) fn load(
        root: &Path,
        relative: &str,
        limits: &Limits,
        external: ExternalLimits,
    ) -> Result<TypedOnnxModel> {
        let parts = components(relative, external.max_path_bytes)?;
        let root = open_root(root)?;
        let parent = parent_file(&root, &parts[..parts.len() - 1])?;
        let model = child(&parent, parts[parts.len() - 1], false)?;
        let size = usize::try_from(model.metadata().map_err(io_error)?.len())
            .map_err(|_| invalid("model size overflow"))?;
        if size > limits.max_file_bytes {
            return Err(invalid("model byte cap"));
        }
        let (b, _) = stable_range(model, 0, size, true)?;
        let mut loader = Loader {
            parent,
            limits,
            external,
            bytes: 0,
            tensors: 0,
            identities: BTreeMap::new(),
            objects: BTreeMap::new(),
            checksum_bytes: 0,
            checksums: BTreeMap::new(),
        };
        let mut r = Reader::new(&b);
        let mut out = Vec::new();
        while let Some((f, w)) = r.next()? {
            if f == 7 {
                let g = loader.graph(w.bytes()?, 0)?;
                emit(f, Wire::Bytes(&g), &mut out);
            } else {
                emit(f, w, &mut out);
            }
            if out.len() > limits.max_file_bytes {
                return Err(invalid("expanded ONNX model byte cap"));
            }
        }
        crate::import_typed(&out, limits)
    }
}
