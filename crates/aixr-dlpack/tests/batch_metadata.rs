use aixr_dlpack::{
    abi::*, aixr_dlpack_import_versioned_batch, aixr_dlpack_inspect_versioned_batch,
    aixr_dlpack_release_batch, aixr_dlpack_tensor_read_i64, DlHandle, ManagedDescriptorInfo,
};
use std::{ffi::c_void, mem::MaybeUninit, ptr};
fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
    *s >> 32
}
// Independent recursive coordinates, not the library's affine extrema code.
fn offsets(shape: &[i64], strides: &[i64], base: i128) -> Vec<i128> {
    fn rec(out: &mut Vec<i128>, shape: &[i64], strides: &[i64], value: i128) {
        match shape.split_first() {
            None => out.push(value),
            Some((&n, tail)) => {
                for i in 0..n {
                    rec(
                        out,
                        tail,
                        &strides[1..],
                        value + i128::from(i) * i128::from(strides[0]) * 8,
                    );
                }
            }
        }
    }
    let mut result = Vec::new();
    rec(&mut result, shape, strides, base);
    result
}
fn descriptor(
    shape: &mut [i64],
    strides: &mut [i64],
    data: &mut [i64],
    base: u64,
) -> DLManagedTensorVersioned {
    DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 4 },
        manager_ctx: ptr::null_mut(),
        deleter: None,
        flags: FLAG_READ_ONLY,
        dl_tensor: DLTensor {
            data: data.as_mut_ptr().cast(),
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: shape.len() as i32,
            dtype: DLDataType {
                code: K_DL_INT,
                bits: 64,
                lanes: 1,
            },
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            byte_offset: base,
        },
    }
}
#[test]
fn metadata_and_native_payload_randomized_coordinate_oracle() {
    let mut state = 91u64;
    let mut valid = 0;
    let mut invalid = 0;
    let mut compared = 0;
    let mut data = (0..128).map(|i| i * 197 - 7684).collect::<Vec<i64>>();
    for _ in 0..8192 {
        let rank = (next(&mut state) % 5) as usize;
        let mut shape = (0..rank)
            .map(|_| (next(&mut state) % 5) as i64)
            .collect::<Vec<_>>();
        let mut strides = (0..rank)
            .map(|_| (next(&mut state) % 19) as i64 - 9)
            .collect::<Vec<_>>();
        let base = (next(&mut state) % 129) * 8;
        let expected = offsets(&shape, &strides, base as i128);
        let admissible = expected.iter().all(|&x| x >= 0 && x + 8 <= 1024);
        let mut managed = descriptor(&mut shape, &mut strides, &mut data, base);
        let mut source = &mut managed as *mut DLManagedTensorVersioned;
        let extent = 1024usize;
        let mut info = MaybeUninit::<ManagedDescriptorInfo>::uninit();
        let status =
            unsafe { aixr_dlpack_inspect_versioned_batch(&source, &extent, 1, info.as_mut_ptr()) };
        assert_eq!(status == 0, admissible);
        let mut output = DlHandle { token: 123 };
        let imported =
            unsafe { aixr_dlpack_import_versioned_batch(&mut source, &extent, 1, &mut output) };
        assert!(source.is_null());
        assert_eq!(imported == 0, admissible);
        if admissible {
            let info = unsafe { info.assume_init() };
            assert_eq!(info.rank, rank as u32);
            assert_eq!(&info.shape[..rank], shape.as_slice());
            assert_eq!(&info.strides[..rank], strides.as_slice());
            assert_eq!(info.elements, expected.len() as u64);
            let min = expected.iter().min().copied().unwrap_or(base as i128);
            let end = expected.iter().max().map_or(base as i128, |x| x + 8);
            assert_eq!((info.min_byte, info.max_end), (min as u64, end as u64));
            let mut result = vec![0i64; expected.len()];
            let mut got = 0usize;
            assert_eq!(
                unsafe {
                    aixr_dlpack_tensor_read_i64(output, result.as_mut_ptr(), result.len(), &mut got)
                },
                0
            );
            assert_eq!(got, expected.len());
            for (actual, &offset) in result.iter().zip(&expected) {
                assert_eq!(*actual, data[(offset / 8) as usize]);
                compared += 1;
            }
            assert_eq!(unsafe { aixr_dlpack_release_batch(&output, 1) }, 0);
            valid += 1;
        } else {
            assert_eq!(output.token, 123);
            invalid += 1;
        }
    }
    println!("W21 descriptor coordinate corpus 8192 cases: {valid} accepted {invalid} rejected {compared} exact native values");
}
#[repr(C)]
struct StablePrefix {
    version: DLPackVersion,
    ctx: *mut c_void,
    deleter: Option<VersionedDeleter>,
}
#[test]
fn inspect_unknown_major_only_reads_stable_prefix() {
    let mut p = StablePrefix {
        version: DLPackVersion {
            major: 92,
            minor: 11,
        },
        ctx: ptr::null_mut(),
        deleter: None,
    };
    let mut source = (&mut p as *mut StablePrefix).cast::<DLManagedTensorVersioned>();
    let extent = 0usize;
    let mut info = MaybeUninit::<ManagedDescriptorInfo>::uninit();
    assert_ne!(
        unsafe { aixr_dlpack_inspect_versioned_batch(&source, &extent, 1, info.as_mut_ptr()) },
        0
    );
    assert!(!source.is_null());
    let mut output = DlHandle { token: 456 };
    assert_ne!(
        unsafe { aixr_dlpack_import_versioned_batch(&mut source, &extent, 1, &mut output) },
        0
    );
    assert!(source.is_null());
    assert_eq!(output.token, 456);
}
