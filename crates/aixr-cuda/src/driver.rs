// SPDX-License-Identifier: AGPL-3.0-only
//! Narrow CUDA Driver API binding. Symbols are resolved dynamically; CUDA
//! libraries and a CUDA development SDK are not build-time dependencies.
use crate::{Error, Result};
use libloading::Library;
use std::ffi::{c_char, c_void};
use std::ptr;

pub(crate) type Context = *mut c_void;
pub(crate) type Module = *mut c_void;
pub(crate) type Function = *mut c_void;
pub(crate) type Device = i32;
pub(crate) type DevicePtr = u64;

pub(crate) struct Kernels {
    pub module: Module,
    pub binary: Function,
    pub matmul: Function,
    pub attention: Function,
    pub finite: Function,
    pub summary: Function,
    pub gradient: Function,
}

fn load_library() -> Result<Library> {
    if usize::BITS != 64 {
        return Err(Error::Unsupported(
            "CUDA driver backend requires a 64-bit process",
        ));
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: resolve the installed CUDA Driver ABI by its SONAME.
        unsafe { Library::new("libcuda.so.1") }.map_err(|e| Error::DriverUnavailable(e.to_string()))
    }
    #[cfg(target_os = "windows")]
    {
        use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_SYSTEM32};
        // NVIDIA's Windows driver is a system DLL; avoid working-directory
        // DLL search paths.
        unsafe { WinLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .map(Library::from)
            .map_err(|e| Error::DriverUnavailable(e.to_string()))
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Err(Error::Unsupported(
            "CUDA driver backend requires 64-bit Linux or Windows",
        ))
    }
}

macro_rules! functions {
    ($($field:ident: $symbol:literal => ($($arg:ty),*) ),* $(,)?) => {
        pub(crate) struct Driver {
            $(pub(crate) $field: unsafe extern "system" fn($($arg),*) -> i32,)*
            _library: Library,
        }
        impl Driver {
            pub(crate) fn load() -> Result<Self> {
                let library=load_library()?;
                $(
                    let $field = unsafe {
                        *library.get::<unsafe extern "system" fn($($arg),*) -> i32>(concat!($symbol,"\0").as_bytes())
                            .map_err(|_| Error::MissingSymbol($symbol))?
                    };
                )*
                let driver=Self{$($field,)* _library:library};
                check("cuInit",unsafe {(driver.init)(0)})?;
                Ok(driver)
            }
        }
    };
}
functions! {
    init:"cuInit" => (u32),
    version:"cuDriverGetVersion" => (*mut i32),
    count:"cuDeviceGetCount" => (*mut i32),
    device:"cuDeviceGet" => (*mut Device,i32),
    name:"cuDeviceGetName" => (*mut c_char,i32,Device),
    memory:"cuDeviceTotalMem_v2" => (*mut usize,Device),
    attr:"cuDeviceGetAttribute" => (*mut i32,i32,Device),
    create:"cuCtxCreate_v2" => (*mut Context,u32,Device),
    destroy:"cuCtxDestroy_v2" => (Context),
    push:"cuCtxPushCurrent_v2" => (Context),
    pop:"cuCtxPopCurrent_v2" => (*mut Context),
    synchronize:"cuCtxSynchronize" => (),
    module_load:"cuModuleLoadData" => (*mut Module,*const c_void),
    function:"cuModuleGetFunction" => (*mut Function,Module,*const c_char),
    alloc:"cuMemAlloc_v2" => (*mut DevicePtr,usize),
    free:"cuMemFree_v2" => (DevicePtr),
    upload:"cuMemcpyHtoD_v2" => (DevicePtr,*const c_void,usize),
    download:"cuMemcpyDtoH_v2" => (*mut c_void,DevicePtr,usize),
    copy_device:"cuMemcpyDtoD_v2" => (DevicePtr,DevicePtr,usize),
    pointer_attr:"cuPointerGetAttribute" => (*mut c_void,i32,DevicePtr),
    address_range:"cuMemGetAddressRange_v2" => (*mut DevicePtr,*mut usize,DevicePtr),
    launch:"cuLaunchKernel" => (Function,u32,u32,u32,u32,u32,u32,u32,*mut c_void,*mut *mut c_void,*mut *mut c_void),
}
pub(crate) fn check(operation: &'static str, status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Driver { operation, status })
    }
}
impl Driver {
    pub(crate) fn device_info(&self, ordinal: i32) -> Result<(Device, crate::DeviceInfo)> {
        let mut d = 0;
        check("cuDeviceGet", unsafe { (self.device)(&mut d, ordinal) })?;
        let mut name = [0u8; 256];
        let mut total_memory = 0;
        check("cuDeviceGetName", unsafe {
            (self.name)(name.as_mut_ptr().cast(), 256, d)
        })?;
        check("cuDeviceTotalMem_v2", unsafe {
            (self.memory)(&mut total_memory, d)
        })?;
        let attr = |attribute| {
            let mut v = 0;
            check("cuDeviceGetAttribute", unsafe {
                (self.attr)(&mut v, attribute, d)
            })?;
            u32::try_from(v).map_err(|_| Error::Invalid("negative CUDA device attribute"))
        };
        let mut driver_version = 0;
        check("cuDriverGetVersion", unsafe {
            (self.version)(&mut driver_version)
        })?;
        let used = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        let info = crate::DeviceInfo {
            ordinal,
            name: String::from_utf8_lossy(&name[..used]).into_owned(),
            total_memory_bytes: total_memory,
            driver_version,
            compute_major: attr(75)?,
            compute_minor: attr(76)?,
            max_threads_per_block: attr(1)?,
            max_block_x: attr(2)?,
            max_grid_x: attr(5)?,
        };
        Ok((d, info))
    }
    pub(crate) fn load_kernel_module(&self) -> Result<Kernels> {
        let mut module = ptr::null_mut();
        // Module loading consumes NUL-terminated PTX data during the call.
        let ptx = concat!(include_str!("../kernels/native.ptx"), "\0");
        check("cuModuleLoadData", unsafe {
            (self.module_load)(&mut module, ptx.as_ptr().cast())
        })?;
        let function = |symbol: &'static std::ffi::CStr| {
            let mut f = ptr::null_mut();
            check("cuModuleGetFunction", unsafe {
                (self.function)(&mut f, module, symbol.as_ptr())
            })?;
            if f.is_null() {
                return Err(Error::Invalid("driver returned null function"));
            }
            Ok(f)
        };
        // A failed function lookup is cleaned up when its owning context drops.
        Ok(Kernels {
            module,
            binary: function(c"aixr_binary_f32")?,
            matmul: function(c"aixr_matmul_f32")?,
            attention: function(c"aixr_attention_f32")?,
            finite: function(c"aixr_check_finite_f32")?,
            summary: function(c"aixr_attention_summary_f32")?,
            gradient: function(c"aixr_attention_gradient_f32")?,
        })
    }
}
