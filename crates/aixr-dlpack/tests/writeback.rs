use aixr_dlpack::{CpuBackedMut, DLPackDType, ErrorKind, ImportLimits, NativeTensor};
use std::io::{Read, Seek, SeekFrom};

const ALL: [DLPackDType; 17] = [
    DLPackDType::F32,
    DLPackDType::F64,
    DLPackDType::I8,
    DLPackDType::I16,
    DLPackDType::I32,
    DLPackDType::I64,
    DLPackDType::U8,
    DLPackDType::U16,
    DLPackDType::U32,
    DLPackDType::U64,
    DLPackDType::F16,
    DLPackDType::BF16,
    DLPackDType::Complex32,
    DLPackDType::BComplex32,
    DLPackDType::Complex64,
    DLPackDType::Complex128,
    DLPackDType::Bool,
];

#[test]
fn independent_writable_affine_occupancy_all_scalar_representations() {
    // Exact independent byte-occupancy oracle: no use of native ViewPlan.
    let mut accepted = 0;
    let mut rejected = 0;
    let mut scalars = 0;
    for dtype in ALL {
        let width = dtype.size_bytes();
        for shape in [[0, 3], [1, 2], [2, 2], [2, 3], [3, 2], [3, 3]] {
            let n = shape[0] * shape[1];
            for r in -4i64..=4 {
                for c in -4i64..=4 {
                    for offset in [0u64, 1, 31, 63] {
                        let src = (0..n * width)
                            .map(|i| {
                                if dtype == DLPackDType::Bool {
                                    (i % 2) as u8
                                } else {
                                    ((i * 51 + 7) % 256) as u8
                                }
                            })
                            .collect::<Vec<_>>();
                        let mut expected = [0xA5u8; 128];
                        let mut used = [false; 128];
                        let mut valid = true;
                        for y in 0..shape[0] {
                            for x in 0..shape[1] {
                                let base = offset as i128
                                    + (y as i128 * r as i128 + x as i128 * c as i128)
                                        * width as i128;
                                if base < 0 || base + width as i128 > 128 {
                                    valid = false;
                                    continue;
                                }
                                for b in 0..width {
                                    let dst = base as usize + b;
                                    if used[dst] {
                                        valid = false;
                                    }
                                    used[dst] = true;
                                    expected[dst] = src[(y * shape[1] + x) * width + b];
                                }
                            }
                        }
                        let mut actual = [0xA5u8; 128];
                        let view = CpuBackedMut::new(
                            &mut actual,
                            &shape,
                            &[r, c],
                            dtype,
                            offset,
                            ImportLimits::default(),
                        );
                        if valid {
                            let mut writable = view.expect("oracle accepts injective range");
                            writable.copy_from_bytes(&src).unwrap();
                            assert_eq!(actual, expected);
                            accepted += 1;
                            scalars += n;
                        } else {
                            assert!(view.is_err());
                            drop(view);
                            assert_eq!(actual, [0xA5; 128]);
                            rejected += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(accepted + rejected, 17 * 6 * 9 * 9 * 4);
    assert!(accepted > 0 && rejected > 0);
    println!(
        "Writable affine oracle: {accepted} accepted, {rejected} rejected, {scalars} exact scalars"
    );
}

#[test]
fn invalid_bytes_and_budget_leave_storage_unchanged() {
    let mut data = [0xAB; 8];
    let mut v = CpuBackedMut::new(
        &mut data,
        &[2],
        &[3],
        DLPackDType::Bool,
        1,
        ImportLimits::default(),
    )
    .unwrap();
    assert_eq!(
        v.copy_from_bytes(&[1, 2]).unwrap_err().kind,
        ErrorKind::InvalidData
    );
    assert_eq!(v.copy_from_bytes(&[1]).unwrap_err().kind, ErrorKind::Bounds);
    drop(v);
    assert_eq!(data, [0xAB; 8]);
    let count = 32 * 1024 * 1024 / std::mem::size_of::<(usize, usize)>() + 1;
    let mut large = vec![0u8; count];
    assert!(
        matches!(CpuBackedMut::new(&mut large,&[count],&[1],DLPackDType::U8,0,ImportLimits::default()),
        Err(e) if e.kind==ErrorKind::Limit)
    );
    assert!(large.iter().all(|&b| b == 0));
}

#[test]
fn real_mapped_output_from_native_retains_padding_and_origin() {
    let mut parent = std::env::temp_dir();
    parent.push(format!("aixr-writeback-{}-W19", std::process::id()));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&parent)
        .unwrap();
    use std::io::Write;
    file.write_all(&[0xD5u8; 96]).unwrap();
    let mut mapped = unsafe { memmap2::MmapOptions::new().map_mut(&file) }.unwrap();
    let a = NativeTensor::from(
        aixr_integer::I64Tensor::from_vec(
            vec![i64::MIN, 9_007_199_254_740_993, -4, i64::MAX],
            &[2, 2],
        )
        .unwrap(),
    );
    {
        let mut output = CpuBackedMut::new(
            &mut mapped,
            &[2, 2],
            &[-4, 2],
            DLPackDType::I64,
            35,
            ImportLimits::default(),
        )
        .unwrap();
        output
            .copy_from_native(&a, ImportLimits::default())
            .unwrap();
    }
    mapped.flush().unwrap();
    drop(mapped);
    let mut observed = [0u8; 96];
    file.seek(SeekFrom::Start(0)).unwrap();
    file.read_exact(&mut observed).unwrap();
    drop(file);
    std::fs::remove_file(parent).unwrap();
    let mut expected = [0xD5; 96];
    for (offset, value) in [
        (35, i64::MIN),
        (51, 9_007_199_254_740_993),
        (3, -4),
        (19, i64::MAX),
    ] {
        expected[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
    }
    assert_eq!(observed, expected);
    assert!(
        matches!(a,NativeTensor::I64(t) if t.to_vec().unwrap()==[i64::MIN,9_007_199_254_740_993,-4,i64::MAX])
    );
}
