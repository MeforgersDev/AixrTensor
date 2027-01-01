//! Local NTFS external initializer handle traversal.
//! Every child open uses exactly one relative component of a held directory
//! handle; final-component reparse processing is disabled, and the resulting
//! handle is inspected before use. No canonicalize-then-open fallback.
//! Windows physical qualification is separate from the compile gate.
use super::native::Identity;
use crate::{invalid, Result};
use std::{
    ffi::c_void,
    fs::{File, OpenOptions},
    os::windows::{
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle, RawHandle},
    },
    path::Path,
    ptr,
};

type Handle = *mut c_void;
const ATTR_DIRECTORY: u32 = 0x10;
const ATTR_REPARSE: u32 = 0x400;
const FLAG_BACKUP_SEMANTICS: u32 = 0x02000000;
const FLAG_OPEN_REPARSE_POINT: u32 = 0x00200000;
const SYNCHRONIZE: u32 = 0x00100000;
const READ_ATTRIBUTES: u32 = 0x80;
// FILE_READ_DATA for an ordinary file, FILE_LIST_DIRECTORY for a directory.
const READ_DATA_OR_LIST: u32 = 1;
const SHARE_READ: u32 = 1;
const SHARE_WRITE: u32 = 2;
const FILE_OPEN: u32 = 1;
const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x20;
const FILE_OPEN_REPARSE_POINT: u32 = 0x00200000;
const OBJ_CASE_INSENSITIVE: u32 = 0x40;

#[repr(C)]
struct UnicodeString {
    length: u16,
    maximum_length: u16,
    buffer: *mut u16,
}

#[repr(C)]
struct ObjectAttributes {
    length: u32,
    root_directory: Handle,
    object_name: *mut UnicodeString,
    attributes: u32,
    security_descriptor: *mut c_void,
    security_qos: *mut c_void,
}

#[repr(C)]
struct IoStatusBlock {
    status_or_pointer: usize,
    information: usize,
}

#[repr(C)]
#[derive(Default)]
struct FileTime {
    low: u32,
    high: u32,
}

#[repr(C)]
#[derive(Default)]
struct HandleInformation {
    attributes: u32,
    creation: FileTime,
    access: FileTime,
    write: FileTime,
    volume: u32,
    size_high: u32,
    size_low: u32,
    links: u32,
    index_high: u32,
    index_low: u32,
}

#[repr(C)]
#[derive(Default)]
struct FileBasicInformation {
    creation: i64,
    access: i64,
    write: i64,
    change: i64,
    attributes: u32,
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtCreateFile(
        file: *mut Handle,
        desired_access: u32,
        attributes: *mut ObjectAttributes,
        io: *mut IoStatusBlock,
        allocation_size: *mut i64,
        file_attributes: u32,
        share: u32,
        disposition: u32,
        options: u32,
        ea_buffer: *mut c_void,
        ea_length: u32,
    ) -> i32;
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileType(file: Handle) -> u32;
    fn GetFileInformationByHandle(file: Handle, info: *mut HandleInformation) -> i32;
    fn GetFileInformationByHandleEx(file: Handle, class: u32, info: *mut c_void, size: u32) -> i32;
    fn GetFinalPathNameByHandleW(file: Handle, path: *mut u16, len: u32, flags: u32) -> u32;
    fn GetDriveTypeW(root_path: *const u16) -> u32;
    fn GetVolumeInformationByHandleW(
        file: Handle,
        volume_name: *mut u16,
        volume_name_len: u32,
        serial: *mut u32,
        max_component: *mut u32,
        flags: *mut u32,
        filesystem: *mut u16,
        filesystem_len: u32,
    ) -> i32;
}

fn error(message: &str) -> crate::ImportError {
    invalid(format!(
        "secure Windows ONNX {message}: {}",
        std::io::Error::last_os_error()
    ))
}

fn checked_info(file: &File, dir: bool) -> Result<HandleInformation> {
    let mut info = HandleInformation::default();
    let handle = file.as_raw_handle();
    // SAFETY: live owned file handle and writable ABI-correct output.
    if unsafe { GetFileType(handle) } != 1
        || unsafe { GetFileInformationByHandle(handle, &mut info) } == 0
    {
        return Err(error("file information"));
    }
    if info.attributes & ATTR_REPARSE != 0
        || (info.attributes & ATTR_DIRECTORY != 0) != dir
        || (!dir && info.links != 1)
    {
        return Err(invalid(
            "external path must be an unaliased non-reparse disk object of the expected kind",
        ));
    }
    Ok(info)
}

fn local_ntfs(root: &File) -> Result<()> {
    let mut filesystem = [0u16; 32];
    // SAFETY: the filesystem-name buffer is sized in UTF-16 code units;
    // all unused optional outputs are null with length zero.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            root.as_raw_handle(),
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            filesystem.as_mut_ptr(),
            filesystem.len() as u32,
        )
    };
    let fs = filesystem.split(|&c| c == 0).next().unwrap_or_default();
    if ok == 0 || fs != [78, 84, 70, 83] {
        return Err(invalid("secure Windows external loading requires NTFS"));
    }
    // Only admit a local fixed DOS drive path. This pathname is NOT used for
    // opening any child, and the root remains the existing held file handle.
    let mut path = vec![0u16; 32768];
    let len = unsafe {
        GetFinalPathNameByHandleW(
            root.as_raw_handle(),
            path.as_mut_ptr(),
            path.len() as u32,
            0,
        )
    } as usize;
    if len < 7
        || len >= path.len()
        || path[..4] != [92, 92, 63, 92]
        || !matches!(path[4], 65..=90 | 97..=122)
        || path[5..7] != [58, 92]
    {
        return Err(invalid(
            "secure Windows external loading requires a local fixed drive",
        ));
    }
    let drive = [path[4], 58, 92, 0];
    if unsafe { GetDriveTypeW(drive.as_ptr()) } != 3 {
        return Err(invalid(
            "secure Windows external loading refuses remote or removable drives",
        ));
    }
    Ok(())
}

pub(super) fn open_root(root: &Path) -> Result<File> {
    // Caller explicitly chooses this trusted root. Open the final object
    // without following its reparse point and deny delete sharing.
    let f = OpenOptions::new()
        .read(true)
        .access_mode(READ_DATA_OR_LIST | READ_ATTRIBUTES | SYNCHRONIZE)
        .share_mode(SHARE_READ | SHARE_WRITE)
        .custom_flags(FLAG_BACKUP_SEMANTICS | FLAG_OPEN_REPARSE_POINT)
        .open(root)
        .map_err(|e| invalid(format!("secure Windows ONNX root: {e}")))?;
    checked_info(&f, true)?;
    local_ntfs(&f)?;
    Ok(f)
}

fn component(name: &str) -> Result<Vec<u16>> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.ends_with([' ', '.'])
        || name.chars().any(|c| {
            c.is_control() || matches!(c, '/' | '\\' | ':' | '<' | '>' | '|' | '?' | '*' | '"')
        })
    {
        return Err(invalid("invalid Windows external path component"));
    }
    // Reject DOS reserved base names independent of extension, including
    // names accepted as literal components by some NT namespace APIs.
    let base = name
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    if ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"].contains(&base.as_str())
        || ((base.starts_with("COM") || base.starts_with("LPT"))
            && base[3..].chars().count() == 1
            && base[3..]
                .chars()
                .all(|c| matches!(c, '1'..='9' | '¹' | '²' | '³')))
    {
        return Err(invalid("reserved Windows external path component"));
    }
    let utf16: Vec<_> = name.encode_utf16().collect();
    if utf16.len() > 255 {
        return Err(invalid("Windows path component UTF-16 cap"));
    }
    Ok(utf16)
}

pub(super) fn open_child(parent: &File, name: &str, dir: bool) -> Result<File> {
    let parent_info = checked_info(parent, true)?;
    let mut component = component(name)?;
    let bytes =
        u16::try_from(component.len() * 2).map_err(|_| invalid("Windows component bytes"))?;
    let mut unicode = UnicodeString {
        length: bytes,
        maximum_length: bytes,
        buffer: component.as_mut_ptr(),
    };
    let mut attrs = ObjectAttributes {
        length: std::mem::size_of::<ObjectAttributes>() as u32,
        root_directory: parent.as_raw_handle(),
        object_name: &mut unicode,
        attributes: OBJ_CASE_INSENSITIVE,
        security_descriptor: ptr::null_mut(),
        security_qos: ptr::null_mut(),
    };
    let mut handle: Handle = ptr::null_mut();
    let mut status = IoStatusBlock {
        status_or_pointer: 0,
        information: 0,
    };
    // SAFETY: all descriptor pointers live for the synchronous call, the
    // supplied name is a single validated relative component, and the
    // parent is a held directory handle. Do not use normal reparse traversal.
    // Deny write/delete sharing for files so pre-existing ordinary writers
    // block admission; directories remain protected against normal rename.
    let rc = unsafe {
        NtCreateFile(
            &mut handle,
            READ_DATA_OR_LIST | READ_ATTRIBUTES | SYNCHRONIZE,
            &mut attrs,
            &mut status,
            ptr::null_mut(),
            0,
            if dir {
                SHARE_READ | SHARE_WRITE
            } else {
                SHARE_READ
            },
            FILE_OPEN,
            FILE_SYNCHRONOUS_IO_NONALERT | FILE_OPEN_REPARSE_POINT,
            ptr::null_mut(),
            0,
        )
    };
    if rc < 0 || handle.is_null() || handle as isize == -1 {
        return Err(invalid(format!(
            "secure relative Windows open failed (NTSTATUS 0x{:08x})",
            rc as u32
        )));
    }
    // SAFETY: successful kernel handle is adopted once; RAII closes it even
    // if the following checks reject the object.
    let child = unsafe { File::from_raw_handle(handle as RawHandle) };
    if rc != 0 {
        return Err(invalid("non-final Windows relative open refused"));
    }
    let info = checked_info(&child, dir)?;
    if info.volume != parent_info.volume {
        return Err(invalid("external Windows path crossed a volume boundary"));
    }
    Ok(child)
}

pub(super) fn identity(file: &File) -> Result<Identity> {
    let info = checked_info(file, false)?;
    let mut basic = FileBasicInformation::default();
    // FileBasicInfo is class zero. The change/write times are checked on the
    // same open file rather than a pathname, excluding access time.
    if unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            0,
            (&mut basic as *mut FileBasicInformation).cast(),
            std::mem::size_of::<FileBasicInformation>() as u32,
        )
    } == 0
    {
        return Err(error("basic file information"));
    }
    if basic.attributes & (ATTR_REPARSE | ATTR_DIRECTORY) != 0 {
        return Err(invalid("external file kind changed"));
    }
    Ok(Identity(
        u64::from(info.volume),
        (u64::from(info.index_high) << 32) | u64::from(info.index_low),
        (u64::from(info.size_high) << 32) | u64::from(info.size_low),
        basic.write,
        basic.change,
        basic.creation,
        i64::from(info.attributes),
        u64::from(info.links),
    ))
}

#[cfg(test)]
mod tests {
    use super::component;
    #[test]
    fn windows_component_admission() {
        for name in ["weights.bin", "Ağırlık-01.safetensors"] {
            assert!(component(name).is_ok());
        }
        for name in [
            ".", "..", "", "a:b", "a\\b", "a/b", "a ", "a.", "NUL.bin", "COM¹", "Lpt9.txt", "a?b",
        ] {
            assert!(component(name).is_err(), "{name}");
        }
    }
}
