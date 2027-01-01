use aixr_dlpack::{abi::*, *};
use aixr_integer::I64Tensor;
use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
    thread,
};
struct Producer {
    desc: DLManagedTensorVersioned,
    data: Vec<i64>,
    shape: [i64; 2],
    strides: [i64; 2],
    observed: Arc<Mutex<Vec<i64>>>,
}
unsafe extern "C" fn finish(p: *mut DLManagedTensorVersioned) {
    let owner = unsafe { Box::from_raw((*p).manager_ctx.cast::<Producer>()) };
    *owner.observed.lock().unwrap() = owner.data.clone();
}
fn producer(observed: Arc<Mutex<Vec<i64>>>) -> *mut DLManagedTensorVersioned {
    let mut p = Box::new(Producer {
        desc: DLManagedTensorVersioned {
            version: DLPackVersion { major: 1, minor: 4 },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(finish),
            flags: 0,
            dl_tensor: DLTensor {
                data: std::ptr::null_mut(),
                device: DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                ndim: 2,
                dtype: DLPackDType::I64.abi(),
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 24,
            },
        },
        data: (0..32).map(|i| i + 9_007_199_254_740_993).collect(),
        shape: [2, 2],
        strides: [6, -2],
        observed,
    });
    p.desc.dl_tensor.data = p.data.as_mut_ptr().cast::<c_void>();
    p.desc.dl_tensor.shape = p.shape.as_mut_ptr();
    p.desc.dl_tensor.strides = p.strides.as_mut_ptr();
    let p = Box::into_raw(p);
    unsafe {
        (*p).desc.manager_ctx = p.cast();
        std::ptr::addr_of_mut!((*p).desc)
    }
}
#[test]
fn versioned_rebind_and_shared_retained_owner() {
    let observed = Arc::new(Mutex::new(Vec::new()));
    let owner = unsafe { VersionedOwner::take(producer(observed.clone())) }.unwrap();
    let l = ImportLimits::default();
    let binding = unsafe { RetainedMutable::adopt(owner, 256, l) }.unwrap();
    let other = binding.clone();
    let source: NativeTensor = I64Tensor::from_vec(vec![-4, 8, i64::MIN, i64::MAX], &[2, 2])
        .unwrap()
        .into();
    let alias = thread::spawn(move || other.write(1, &source, l).unwrap());
    assert_eq!(alias.join().unwrap(), 2);
    assert_eq!(
        binding.snapshot(1, l).unwrap_err().kind,
        ErrorKind::InvalidHandle
    );
    let NativeTensor::I64(snapshot) = binding.snapshot(2, l).unwrap() else {
        panic!()
    };
    assert_eq!(snapshot.to_vec().unwrap(), [-4, 8, i64::MIN, i64::MAX]);
    let mut accepted = 0;
    let mut rejected = 0;
    let mut v = 2;
    let mut gold = (0..32)
        .map(|i| i + 9_007_199_254_740_993)
        .collect::<Vec<_>>();
    gold[3] = -4;
    gold[1] = 8;
    gold[9] = i64::MIN;
    gold[7] = i64::MAX;
    for r in -5..=5 {
        for c in -5..=5 {
            for start in 0..32 {
                let offsets = [start, start + c, start + r, start + r + c];
                let valid = offsets.iter().all(|x| (0..32).contains(x))
                    && (0..4).all(|i| (0..i).all(|j| offsets[i] != offsets[j]));
                let x = binding.rebind(v, &[2, 2], &[r, c], (start * 8) as u64, l);
                assert_eq!(x.is_ok(), valid);
                if valid {
                    v = x.unwrap();
                    accepted += 1;
                    let NativeTensor::I64(t) = binding.snapshot(v, l).unwrap() else {
                        panic!()
                    };
                    assert_eq!(t.to_vec().unwrap(), offsets.map(|i| gold[i as usize]));
                } else {
                    rejected += 1;
                    assert_eq!(binding.version().unwrap(), v);
                }
            }
        }
    }
    assert!(observed.lock().unwrap().is_empty());
    drop(binding);
    assert_eq!(*observed.lock().unwrap(), gold);
    println!("retained differential {accepted} accepted / {rejected} rejected geometries");
}
#[test]
fn true_native_identity_and_contiguous_slice() {
    let t = I64Tensor::from_vec((0..24).collect(), &[4, 6]).unwrap();
    let sliced = t.slice(0, 1, 3, 1).unwrap();
    let source: NativeTensor = sliced.clone().into();
    unsafe {
        with_native_loan(&source, |d| {
            assert_eq!(
                d.data,
                sliced.as_slice().unwrap().as_ptr().cast_mut().cast()
            );
            let v = std::slice::from_raw_parts(d.data.cast::<i64>(), 12);
            assert_eq!(v, (6..18).collect::<Vec<_>>());
        })
    }
    .unwrap();
    let transposed: NativeTensor = t.permute(&[1, 0]).unwrap().into();
    assert_eq!(
        unsafe { with_native_loan::<()>(&transposed, |_| panic!("no callback")) }
            .unwrap_err()
            .kind,
        ErrorKind::CopyRequired
    );
}

struct MappedProducer {
    desc: DLManagedTensorVersioned,
    map: memmap2::MmapMut,
    shape: [i64; 1],
    strides: [i64; 1],
}
unsafe extern "C" fn finish_mapped(p: *mut DLManagedTensorVersioned) {
    let owner = unsafe { Box::from_raw((*p).manager_ctx.cast::<MappedProducer>()) };
    owner.map.flush().unwrap();
}
#[test]
fn retained_real_mapping_rebind_writes_original_file() {
    use std::io::{Read, Seek, SeekFrom};
    let path = std::env::temp_dir().join(format!("aixr-retained-map-{}", std::process::id()));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.set_len(128).unwrap();
    let map = unsafe { memmap2::MmapMut::map_mut(&file) }.unwrap();
    let mut p = Box::new(MappedProducer {
        desc: DLManagedTensorVersioned {
            version: DLPackVersion { major: 1, minor: 4 },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(finish_mapped),
            flags: 0,
            dl_tensor: DLTensor {
                data: std::ptr::null_mut(),
                device: DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                ndim: 1,
                dtype: DLPackDType::I64.abi(),
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
        },
        map,
        shape: [4],
        strides: [1],
    });
    p.desc.dl_tensor.data = p.map.as_mut_ptr().cast();
    p.desc.dl_tensor.shape = p.shape.as_mut_ptr();
    p.desc.dl_tensor.strides = p.strides.as_mut_ptr();
    let p = Box::into_raw(p);
    let owner = unsafe {
        (*p).desc.manager_ctx = p.cast();
        VersionedOwner::take(std::ptr::addr_of_mut!((*p).desc))
    }
    .unwrap();
    let l = ImportLimits::default();
    let retained = unsafe { RetainedMutable::adopt(owner, 128, l) }.unwrap();
    let v = retained.rebind(1, &[4], &[-3], 96, l).unwrap();
    let expected = [i64::MIN, 9_007_199_254_740_993, -8, i64::MAX];
    let source: I64Tensor = I64Tensor::from_vec(expected.to_vec(), &[4]).unwrap();
    retained.write(v, &source.into(), l).unwrap();
    drop(retained);
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    let mut gold = vec![0; 128];
    for (i, v) in expected.iter().enumerate() {
        let offset = 96 - 24 * i;
        gold[offset..offset + 8].copy_from_slice(&v.to_ne_bytes());
    }
    assert_eq!(bytes, gold);
    drop(file);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn request_c_api_threaded_ownership_and_cancellation() {
    let mut successes = 0;
    let mut cancellations = 0;
    for iteration in 0..64 {
        let input_observed = Arc::new(Mutex::new(Vec::new()));
        let output_observed = Arc::new(Mutex::new(Vec::new()));
        let mut input_ptr = producer(input_observed.clone());
        let mut output_ptr = producer(output_observed.clone());
        let mut input = DlHandle::default();
        let mut output = DlHandle::default();
        unsafe {
            (*input_ptr).flags = FLAG_READ_ONLY;
            assert_eq!(
                aixr_dlpack_import_versioned(&mut input_ptr, 256, 2, &mut input),
                0
            );
            assert_eq!(
                aixr_dlpack_retained_adopt(&mut output_ptr, 256, &mut output),
                0
            );
        }
        let mask = [1u8, 0, 1, 0];
        let nil = std::ptr::null();
        let args = [
            CallArg {
                tag: ARG_TENSOR,
                reserved: 0,
                bits: input.token,
                bytes: nil,
                length: 0,
            },
            CallArg {
                tag: ARG_I64,
                reserved: 0,
                bits: 2,
                bytes: nil,
                length: 0,
            },
            CallArg {
                tag: ARG_I64,
                reserved: 0,
                bits: 3,
                bytes: nil,
                length: 0,
            },
            CallArg {
                tag: ARG_BYTES,
                reserved: 0,
                bits: 0,
                bytes: mask.as_ptr(),
                length: 4,
            },
        ];
        let ports = args
            .into_iter()
            .enumerate()
            .map(|(port, arg)| PortArg {
                port: port as u32,
                reserved: 0,
                arg,
            })
            .collect::<Vec<_>>();
        let shape = [2usize, 2];
        let strides = [4i64, 1];
        let target = OutputPort {
            handle: output,
            version: 1,
            shape: shape.as_ptr(),
            strides: strides.as_ptr(),
            rank: 2,
            offset: 128,
        };
        let mut job = DlHandle::default();
        assert_eq!(
            unsafe {
                aixr_dlpack_request_prepare(
                    CALL_I64_MASKED_AFFINE,
                    ports.as_ptr(),
                    4,
                    &target,
                    &mut job,
                )
            },
            0
        );
        assert_eq!(aixr_dlpack_tensor_release(input), 0);
        assert!(input_observed.lock().unwrap().is_empty());
        if iteration % 2 == 0 {
            assert_eq!(aixr_dlpack_request_cancel(job), 0);
        } else {
            assert_eq!(aixr_dlpack_request_start(job), 0);
            let status = thread::spawn(move || aixr_dlpack_request_cancel(job))
                .join()
                .unwrap();
            assert!(status == 0 || status == ErrorKind::InvalidHandle as i32);
        }
        let mut info = RequestInfo {
            phase: 0,
            error: 0,
            output_version: 0,
        };
        assert_eq!(
            unsafe { aixr_dlpack_request_wait(job, 30000, &mut info) },
            0
        );
        assert_eq!(aixr_dlpack_request_release(job), 0);
        assert_eq!(input_observed.lock().unwrap().len(), 32);
        let mut gold = (0..32)
            .map(|i| i + 9_007_199_254_740_993)
            .collect::<Vec<_>>();
        match info.phase {
            SUCCEEDED => {
                successes += 1;
                assert_eq!(info.output_version, 2);
                gold[16] = gold[3] * 2 + 3;
                gold[17] = gold[1];
                gold[20] = gold[9] * 2 + 3;
                gold[21] = gold[7];
            }
            CANCELLED => {
                cancellations += 1;
                assert_eq!(info.output_version, 0);
            }
            _ => panic!("unexpected request phase {info:?}"),
        }
        assert_eq!(aixr_dlpack_retained_release(output), 0);
        assert_eq!(*output_observed.lock().unwrap(), gold);
    }
    println!("native concurrent cancel requests {successes} succeeded / {cancellations} cancelled");
}

#[test]
fn actual_foreign_backing_replacement_advances_all_aliases() {
    let first = Arc::new(Mutex::new(Vec::new()));
    let second = Arc::new(Mutex::new(Vec::new()));
    let third = Arc::new(Mutex::new(Vec::new()));
    let l = ImportLimits::default();
    let binding = unsafe {
        RetainedMutable::adopt(
            VersionedOwner::take(producer(first.clone())).unwrap(),
            256,
            l,
        )
    }
    .unwrap();
    let clone = binding.clone();
    let v = unsafe {
        binding.replace(
            1,
            VersionedOwner::take(producer(second.clone())).unwrap(),
            256,
            l,
        )
    }
    .unwrap();
    assert_eq!(v, 2);
    assert_eq!(first.lock().unwrap().len(), 32);
    assert!(second.lock().unwrap().is_empty());
    assert_eq!(clone.version().unwrap(), 2);
    assert_eq!(
        clone.snapshot(1, l).unwrap_err().kind,
        ErrorKind::InvalidHandle
    );
    assert_eq!(
        unsafe {
            binding.replace(
                1,
                VersionedOwner::take(producer(third.clone())).unwrap(),
                256,
                l,
            )
        }
        .unwrap_err()
        .kind,
        ErrorKind::InvalidHandle
    );
    assert_eq!(third.lock().unwrap().len(), 32);
    assert!(second.lock().unwrap().is_empty());
    drop(binding);
    assert!(second.lock().unwrap().is_empty());
    drop(clone);
    assert_eq!(second.lock().unwrap().len(), 32);
}
