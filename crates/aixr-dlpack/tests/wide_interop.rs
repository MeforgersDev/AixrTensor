use aixr_dlpack::{abi::*, *};
use aixr_integer::{Arithmetic, OverflowPolicy};
use aixr_precision::FloatFormat;
use std::ptr;

const DTYPES: [DLPackDType; 17] = [
    DLPackDType::I8,
    DLPackDType::I16,
    DLPackDType::I32,
    DLPackDType::I64,
    DLPackDType::U8,
    DLPackDType::U16,
    DLPackDType::U32,
    DLPackDType::U64,
    DLPackDType::Bool,
    DLPackDType::F16,
    DLPackDType::BF16,
    DLPackDType::F32,
    DLPackDType::F64,
    DLPackDType::Complex32,
    DLPackDType::BComplex32,
    DLPackDType::Complex64,
    DLPackDType::Complex128,
];

fn next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
fn data_for(dtype: DLPackDType, bytes: usize, rng: &mut u64) -> Vec<u8> {
    (0..bytes)
        .map(|_| {
            let b = next(rng) as u8;
            if dtype == DLPackDType::Bool {
                b & 1
            } else {
                b
            }
        })
        .collect()
}
fn export_payload(t: &NativeTensor) -> Vec<u8> {
    let owner = export_versioned_native_copy(t, ImportLimits::default()).unwrap();
    let desc = unsafe { &(*owner.as_ptr()).dl_tensor };
    if t.numel() == 0 {
        assert!(desc.data.is_null());
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(desc.data.cast::<u8>(), t.logical_bytes().unwrap()) }
        .to_vec()
}

#[test]
fn exact_backed_extent_signed_stride_differential_all_scalar_dtypes() {
    // Enumerate actual addresses independently of ViewPlan. Arbitrary unaligned
    // offsets and positive/negative/zero strides, actual backing sizes.
    let mut rng = 0x1557a9913ef401b2u64;
    let (mut good, mut rejected, mut exact) = (0, 0, 0);
    for dtype in DTYPES {
        let width = dtype.size_bytes();
        for _ in 0..1536 {
            let shape = [(next(&mut rng) % 5) as usize, (next(&mut rng) % 5) as usize];
            let stride = [
                (next(&mut rng) % 13) as i64 - 6,
                (next(&mut rng) % 13) as i64 - 6,
            ];
            let data = data_for(dtype, (next(&mut rng) % 160) as usize * width + 3, &mut rng);
            let offset = next(&mut rng) % (data.len() as u64 + 16);
            let mut golden = Vec::new();
            let mut valid = offset <= data.len() as u64;
            for i in 0..shape[0] {
                for j in 0..shape[1] {
                    let address = offset as i64
                        + (i as i64 * stride[0] + j as i64 * stride[1]) * width as i64;
                    if address < 0 || address + width as i64 > data.len() as i64 {
                        valid = false;
                        continue;
                    }
                    golden.extend_from_slice(&data[address as usize..address as usize + width]);
                }
            }
            let candidate = CpuBackedView::new(
                &data,
                &shape,
                &stride,
                dtype,
                offset,
                ImportLimits::default(),
            );
            if valid {
                let view = candidate.unwrap();
                let tensor = view.materialize(ImportLimits::default()).unwrap();
                assert_eq!(tensor.dtype(), dtype);
                assert_eq!(tensor.shape(), shape);
                assert_eq!(tensor.logical_bytes().unwrap(), golden.len());
                assert_eq!(export_payload(&tensor), golden);
                for (idx, word) in golden.chunks_exact(width).enumerate() {
                    assert_eq!(view.scalar_bytes(idx).unwrap(), word);
                    exact += 1;
                }
                assert!(view.scalar_bytes(tensor.numel()).is_err());
                good += 1;
            } else {
                assert_eq!(candidate.unwrap_err().kind, ErrorKind::Bounds);
                rejected += 1;
            }
        }
    }
    assert_eq!(good + rejected, 1536 * DTYPES.len());
    eprintln!("actual slice spans: {good} accepted, {rejected} rejected, {exact} exact native scalar payloads");
}

#[test]
fn compact_float_all_words_roundtrip_and_native_mixed_matmul() {
    let words: Vec<u16> = (0..=u16::MAX).collect();
    let source: Vec<u8> = words.iter().flat_map(|x| x.to_ne_bytes()).collect();
    for dtype in [DLPackDType::F16, DLPackDType::BF16] {
        let t = CpuBackedView::new(
            &source,
            &[256, 256],
            &[256, 1],
            dtype,
            0,
            ImportLimits::default(),
        )
        .unwrap()
        .materialize(ImportLimits::default())
        .unwrap();
        let NativeTensor::Compact(c) = &t else {
            panic!("not compact backing")
        };
        assert_eq!(c.bits(), words);
        assert_eq!(c.payload_bytes(), 2 * 65536);
        assert_eq!(export_payload(&t), source);
        let reversed = CpuBackedView::new(
            &source,
            &[65536],
            &[-1],
            dtype,
            (2 * 65535) as u64,
            ImportLimits::default(),
        )
        .unwrap()
        .materialize(ImportLimits::default())
        .unwrap();
        let NativeTensor::Compact(c) = reversed else {
            panic!("not compact")
        };
        assert!(c.bits().iter().copied().eq(words.iter().rev().copied()));
    }
    let a = [0x3c00u16, 0x4000, 0xc200, 0x4400]; // [1,2,-3,4]
    let b = [0x3f80u16, 0x4000, 0x4040, 0x4080]; // [1,2,3,4]
    let a_bytes = a.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>();
    let b_bytes = b.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>();
    let a = CpuBackedView::new(
        &a_bytes,
        &[2, 2],
        &[2, 1],
        DLPackDType::F16,
        0,
        ImportLimits::default(),
    )
    .unwrap()
    .materialize(ImportLimits::default())
    .unwrap();
    let b = CpuBackedView::new(
        &b_bytes,
        &[2, 2],
        &[2, 1],
        DLPackDType::BF16,
        0,
        ImportLimits::default(),
    )
    .unwrap()
    .materialize(ImportLimits::default())
    .unwrap();
    assert_eq!(
        a.compact_matmul(&b, ImportLimits::default(), 8)
            .unwrap()
            .as_float()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![7., 10., 9., 10.]
    );
    assert_eq!(
        a.compact_matmul(&b, ImportLimits::default(), 7)
            .unwrap_err()
            .kind,
        ErrorKind::Limit
    );
    let NativeTensor::Compact(a) = a else {
        panic!()
    };
    assert_eq!(a.format(), FloatFormat::F16);
}

#[test]
fn complex_raw_bits_and_arithmetic() {
    let data = [
        0x7ff0_0000_0000_0123u64,
        0x8000_0000_0000_0000,
        0xfff8_1234_5678_9012,
        0x7ff0_0000_0000_0000,
    ];
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let t = CpuBackedView::new(
        &bytes,
        &[2],
        &[-1],
        DLPackDType::Complex128,
        16,
        ImportLimits::default(),
    )
    .unwrap()
    .materialize(ImportLimits::default())
    .unwrap();
    let NativeTensor::Complex128(c) = &t else {
        panic!()
    };
    assert_eq!(c.as_slice()[0].re.to_bits(), data[2]);
    assert_eq!(c.as_slice()[1].im.to_bits(), data[1]);
    assert_eq!(export_payload(&t), [&bytes[16..], &bytes[..16]].concat());
    let a = ComplexTensor::from_vec(
        vec![Complex32 { re: 2., im: 3. }, Complex32 { re: -2., im: 1. }],
        &[2],
    )
    .unwrap();
    let b = ComplexTensor::from_vec(vec![Complex32 { re: 4., im: -5. }], &[]).unwrap();
    let result = NativeTensor::from(a)
        .complex_binary(&b.into(), ComplexOp::Mul, ImportLimits::default())
        .unwrap();
    let NativeTensor::Complex64(result) = result else {
        panic!()
    };
    assert_eq!(
        result.as_slice(),
        &[
            Complex32 { re: 23., im: 2. },
            Complex32 { re: -3., im: 14. }
        ]
    );
}

#[test]
fn allocation_negotiation_and_handle_generation() {
    let api = aixr_dlpack_native_exchange(
        1,
        0,
        std::mem::size_of::<NativeExchangeApi>(),
        CAP_CPU_ALLOCATOR | CAP_NATIVE_INTEGER,
    );
    assert!(!api.is_null());
    assert!(aixr_dlpack_native_exchange(2, 0, 0, 0).is_null());
    assert!(aixr_dlpack_native_exchange(1, 1, 0, 0).is_null());
    assert!(aixr_dlpack_native_exchange(1, 0, 0, CAP_GPU).is_null());
    assert!(aixr_dlpack_native_exchange(1, 0, 0, CAP_PYTHON_EXCHANGE).is_null());
    let api = unsafe { &*api };
    let mut old = DlHandle { token: 0 };
    for d in DTYPES {
        let cpu = DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        };
        assert_eq!((api.dtype_supported)(cpu, d.abi()), 1);
        let mut p = allocate_versioned_cpu(&[2, 3], d, ImportLimits::default())
            .unwrap()
            .into_raw();
        let mut handle = DlHandle::default();
        unsafe {
            assert_eq!((*p).flags, 0);
            assert_eq!(
                (api.import_versioned)(&mut p, 6 * d.size_bytes(), 0, &mut handle),
                0
            );
            assert!(p.is_null());
            assert_ne!(old.token, handle.token);
            assert_eq!((api.release_tensor)(old), ErrorKind::InvalidHandle as i32);
            assert_eq!((api.export_versioned)(handle, 0, &mut p), 0);
            assert_eq!((*p).flags, FLAG_IS_COPIED);
            assert_eq!((*p).dl_tensor.dtype, d.abi());
            assert!(std::slice::from_raw_parts(
                (*p).dl_tensor.data.cast::<u8>(),
                6 * d.size_bytes()
            )
            .iter()
            .all(|&x| x == 0));
            assert_eq!((api.release_managed)(&mut p), 0);
            assert!(p.is_null());
            assert_eq!((api.release_tensor)(handle), 0);
        }
        old = handle;
    }
    assert_eq!(
        aixr_dlpack_tensor_release(old),
        ErrorKind::InvalidHandle as i32
    );
    assert_eq!(
        aixr_dlpack_tensor_release(DlHandle { token: 1 }),
        ErrorKind::InvalidHandle as i32
    );
    let mut stream = ptr::dangling_mut::<std::ffi::c_void>();
    unsafe {
        assert_eq!((api.current_work_stream)(K_DL_CPU, 0, &mut stream), 0);
    }
    assert!(stream.is_null());
}

#[test]
fn native_width_broadcast_preflight_limit() {
    let a: NativeTensor = aixr_integer::U16Tensor::from_vec(vec![1, 2, 3], &[3, 1])
        .unwrap()
        .into();
    let b: NativeTensor = aixr_integer::U16Tensor::from_vec(vec![4, 5, 6], &[1, 3])
        .unwrap()
        .into();
    assert_eq!(
        a.integer_binary(
            &b,
            Arithmetic::Mul,
            OverflowPolicy::Checked,
            ImportLimits {
                max_elements: 8,
                ..Default::default()
            }
        )
        .unwrap_err()
        .kind,
        ErrorKind::Limit
    );
    let NativeTensor::U16(result) = a
        .integer_binary(
            &b,
            Arithmetic::Mul,
            OverflowPolicy::Checked,
            ImportLimits::default(),
        )
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(
        result.to_vec().unwrap(),
        vec![4, 5, 6, 8, 10, 12, 12, 15, 18]
    );
}

#[test]
fn actual_readonly_file_mapping_backed_extents() {
    use std::{
        fs::{remove_file, OpenOptions},
        io::{Seek, SeekFrom, Write},
    };
    let path = std::env::temp_dir().join(format!("aixr-dlpack-map-{}-w18.dat", std::process::id()));
    struct Guard(std::path::PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = remove_file(&self.0);
        }
    }
    let guard = Guard(path);
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&guard.0)
        .unwrap();
    let bytes: Vec<u8> = (0..4096).map(|i| ((i * 31 + 17) % 256) as u8).collect();
    file.write_all(&bytes).unwrap();
    file.sync_all().unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    drop(file);
    let file = OpenOptions::new().read(true).open(&guard.0).unwrap();
    // SAFETY: unique private fixture is not changed for lifetime of read-only mapping.
    let map = unsafe { memmap2::MmapOptions::new().map(&file) }.unwrap();
    drop(file);
    for dtype in DTYPES {
        // BOOL bytes are not guaranteed canonical in this fixture.
        if dtype == DLPackDType::Bool {
            continue;
        }
        let width = dtype.size_bytes();
        let offset = 37 + 2 * width;
        let view = CpuBackedView::new(
            &map,
            &[2, 3],
            &[7, -1],
            dtype,
            offset as u64,
            Default::default(),
        )
        .unwrap();
        let mut expected = Vec::new();
        for i in 0..2 {
            for j in 0..3 {
                let start = offset + 7 * i * width - j * width;
                expected.extend_from_slice(&bytes[start..start + width]);
            }
        }
        assert_eq!(
            export_payload(&view.materialize(Default::default()).unwrap()),
            expected
        );
        assert_eq!(
            CpuBackedView::new(
                &map,
                &[2],
                &[1],
                dtype,
                (4096 - width) as u64,
                Default::default()
            )
            .unwrap_err()
            .kind,
            ErrorKind::Bounds
        );
        assert_eq!(
            CpuBackedView::new(&map, &[2], &[-1], dtype, 0, Default::default())
                .unwrap_err()
                .kind,
            ErrorKind::Bounds
        );
    }
    drop(map);
}

#[test]
fn allocator_reads_only_required_prototype_fields() {
    use std::{mem::MaybeUninit, ptr::addr_of_mut};
    let mut descriptor = MaybeUninit::<DLTensor>::uninit();
    let p = descriptor.as_mut_ptr();
    let mut shape = [2i64, 3];
    let mut out = ptr::null_mut();
    unsafe {
        // Intentionally leave data, strides, byte_offset uninitialized.
        addr_of_mut!((*p).device).write(DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        });
        addr_of_mut!((*p).dtype).write(DLPackDType::U16.abi());
        addr_of_mut!((*p).ndim).write(2);
        addr_of_mut!((*p).shape).write(shape.as_mut_ptr());
        assert_eq!(
            aixr_dlpack_allocate_managed(p, &mut out, ptr::null_mut(), None),
            0
        );
        assert!(!out.is_null());
        assert_eq!((*out).dl_tensor.strides.read(), 3);
        assert_eq!((*out).dl_tensor.strides.add(1).read(), 1);
        assert_eq!((*out).dl_tensor.byte_offset, 0);
        assert_eq!(aixr_dlpack_release_versioned(&mut out), 0);
    }
}

#[test]
fn self_allocated_extent_provenance_and_original_deleter() {
    let limits = ImportLimits::default();
    let mut source = allocate_versioned_cpu(&[2, 2], DLPackDType::U64, limits)
        .unwrap()
        .into_raw();
    let mut h = DlHandle::default();
    unsafe {
        let data = (*source).dl_tensor.data.cast::<u64>();
        data.copy_from_nonoverlapping([11, 22, 33, 44].as_ptr(), 4);
        (*source).dl_tensor.strides.add(1).write(-1);
        (*source).dl_tensor.byte_offset = 8;
        // Known-backed import obtains actual producer extent and refuses
        // reinterpretation through any unregistered pointer.
        assert_eq!(aixr_dlpack_import_self_allocated(&mut source, 0, &mut h), 0);
        assert!(source.is_null());
        let mut got = [0u64; 4];
        let mut n = 0;
        assert_eq!(
            aixr_dlpack_tensor_read_u64(h, got.as_mut_ptr(), got.len(), &mut n),
            0
        );
        assert_eq!(got, [22, 11, 44, 33]);
        assert_eq!(aixr_dlpack_tensor_release(h), 0);
    }

    // Each mutation targets actual allocated pointer slots. The invalid
    // metadata cannot trick the importer into reading arbitrary backing.
    for fault in 0..6 {
        source = allocate_versioned_cpu(&[2, 2], DLPackDType::U64, limits)
            .unwrap()
            .into_raw();
        let mut fake_shape = [2i64, 2];
        let mut fake_data = [0u64; 4];
        h = DlHandle { token: 77 };
        unsafe {
            match fault {
                0 => (*source).dl_tensor.ndim = 3,
                1 => (*source).dl_tensor.shape = fake_shape.as_mut_ptr(),
                2 => (*source).dl_tensor.data = fake_data.as_mut_ptr().cast(),
                3 => (*source).manager_ctx = ptr::null_mut(),
                4 => (*source).deleter = None,
                _ => (*source).dl_tensor.dtype = DLPackDType::I64.abi(),
            }
            assert_ne!(aixr_dlpack_import_self_allocated(&mut source, 0, &mut h), 0);
        }
        assert!(source.is_null());
        assert_eq!(h.token, 77);
    }

    source = allocate_versioned_cpu(&[2], DLPackDType::U16, limits)
        .unwrap()
        .into_raw();
    unsafe {
        // The legacy caller-extent route also may not overclaim our backing.
        (*source).dl_tensor.shape.write(3);
        assert_eq!(
            aixr_dlpack_import_versioned_copy(&mut source, 6, &mut h),
            ErrorKind::Bounds as i32
        );
    }
    assert!(source.is_null());
    assert_eq!(h.token, 77);

    // Explicit known-only route rejects a valid foreign descriptor without
    // consuming it or inspecting its manager callback.
    let mut foreign = DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 4 },
        manager_ctx: ptr::null_mut(),
        deleter: None,
        flags: 0,
        dl_tensor: DLTensor {
            data: ptr::null_mut(),
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: 0,
            dtype: DLPackDType::U64.abi(),
            shape: ptr::null_mut(),
            strides: ptr::null_mut(),
            byte_offset: 0,
        },
    };
    let mut foreign_slot = &mut foreign as *mut DLManagedTensorVersioned;
    let original = foreign_slot;
    unsafe {
        assert_eq!(
            aixr_dlpack_import_self_allocated(&mut foreign_slot, 0, &mut h),
            ErrorKind::Bounds as i32
        );
    }
    assert_eq!(foreign_slot, original);
    assert_eq!(h.token, 77);
}

#[test]
fn packed_complex_half_and_bfloat_exact_words() {
    // Cover every possible component encoding twice per compact complex dtype.
    // Second component is the inverse raw bit pattern, NOT a converted float.
    let words: Vec<u16> = (0..=u16::MAX).flat_map(|x| [x, !x]).collect();
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_ne_bytes()).collect();
    for d in [DLPackDType::Complex32, DLPackDType::BComplex32] {
        let t = CpuBackedView::new(&bytes, &[65536], &[1], d, 0, Default::default())
            .unwrap()
            .materialize(Default::default())
            .unwrap();
        assert_eq!(t.logical_bytes().unwrap(), 65536 * 4);
        assert_eq!(export_payload(&t), bytes);
        match t {
            NativeTensor::Complex32(t) => {
                assert_eq!(t.payload_bytes(), 65536 * 4);
                let conjugated = t.conj().unwrap();
                for (i, pair) in conjugated.as_slice().iter().enumerate() {
                    assert_eq!(pair.re_bits, i as u16);
                    assert_eq!(pair.im_bits, (!(i as u16)) ^ 0x8000);
                }
            }
            NativeTensor::BComplex32(t) => {
                let conjugated = t.conj().unwrap();
                for (i, pair) in conjugated.as_slice().iter().enumerate() {
                    assert_eq!(pair.re_bits, i as u16);
                    assert_eq!(pair.im_bits, (!(i as u16)) ^ 0x8000);
                }
            }
            _ => panic!(),
        }
    }
    // Independent hand-calculated components: (2+3i)*(4-5i)=23+2i
    let a = ComplexTensor::from_vec(
        vec![ComplexHalf {
            re_bits: 0x4000,
            im_bits: 0x4200,
        }],
        &[],
    )
    .unwrap();
    let b = ComplexTensor::from_vec(
        vec![ComplexHalf {
            re_bits: 0x4400,
            im_bits: 0xc500,
        }],
        &[],
    )
    .unwrap();
    assert_eq!(
        a.arithmetic(&b, ComplexOp::Mul).unwrap().as_slice(),
        &[ComplexHalf {
            re_bits: 0x4dc0,
            im_bits: 0x4000
        }]
    );
    let a = ComplexTensor::from_vec(
        vec![ComplexBFloat {
            re_bits: 0x4000,
            im_bits: 0x4040,
        }],
        &[],
    )
    .unwrap();
    let b = ComplexTensor::from_vec(
        vec![ComplexBFloat {
            re_bits: 0x4080,
            im_bits: 0xc0a0,
        }],
        &[],
    )
    .unwrap();
    assert_eq!(
        a.arithmetic(&b, ComplexOp::Mul).unwrap().as_slice(),
        &[ComplexBFloat {
            re_bits: 0x41b8,
            im_bits: 0x4000
        }]
    );
}
