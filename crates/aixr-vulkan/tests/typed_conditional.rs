use aixr_vulkan::{
    enumerate_devices, AdapterPolicy, TypedCompare as C, TypedHostData as H, TypedValues as V,
    VulkanBackend,
};
fn backend() -> VulkanBackend {
    let d = enumerate_devices().unwrap().remove(0);
    let g = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(g.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    g
}
#[test]
#[ignore = "actual Vulkan ICD"]
fn ieee_compare_broadcast_exact_bits_select_and_join() {
    let g = backend();
    let mut count = 0;
    // Every pair of independent native Rust IEEE comparisons, including NaN
    // payloads, infinities, normal/subnormal limits, signed zero and tails.
    macro_rules! ieee {
        ($kind:ident,$float:ty,$vec:expr) => {{
            let bits = $vec;
            let n = bits.len();
            let a = g.upload_typed(H::$kind(&bits), &[n, 1]).unwrap();
            let b = g.upload_typed(H::$kind(&bits), &[1, n]).unwrap();
            for op in [C::Eq, C::Ne, C::Lt, C::Le, C::Gt, C::Ge] {
                let before = g.stats();
                let out = g.typed_compare(op, &a, &b).unwrap();
                let after = g.stats();
                assert_eq!(before.tensor_upload_bytes, after.tensor_upload_bytes);
                assert_eq!(before.download_bytes, after.download_bytes);
                assert_eq!(after.dispatches - before.dispatches, 1);
                let mut want = Vec::new();
                for &x in &bits {
                    for &y in &bits {
                        let x = <$float>::from_bits(x);
                        let y = <$float>::from_bits(y);
                        want.push(match op {
                            C::Eq => x == y,
                            C::Ne => x != y,
                            C::Lt => x < y,
                            C::Le => x <= y,
                            C::Gt => x > y,
                            C::Ge => x >= y,
                        });
                    }
                }
                assert_eq!(g.download_typed(&out).unwrap(), V::Bool(want));
                count += n * n;
            }
            let mask: Vec<_> = (0..n * n).map(|i| i % 3 == 0).collect();
            let m = g.upload_typed(H::Bool(&mask), &[n, n]).unwrap();
            let before = g.stats();
            let selected = g.typed_select(&m, &a, &b).unwrap();
            let after = g.stats();
            assert_eq!(after.dispatches - before.dispatches, 1);
            assert_eq!(before.download_bytes, after.download_bytes);
            let mut want = Vec::new();
            for r in 0..n {
                for c in 0..n {
                    want.push(if mask[r * n + c] { bits[r] } else { bits[c] });
                }
            }
            assert_eq!(g.download_typed(&selected).unwrap(), V::$kind(want));
            count += n * n;
            let row = g.typed_reshape(&a, &[1, n]).unwrap();
            let joined = g.typed_concat_pair(&row, &b, 1).unwrap();
            let mut want = bits.clone();
            want.extend(&bits);
            assert_eq!(g.download_typed(&joined).unwrap(), V::$kind(want));
            count += 2 * n;
        }};
    }
    ieee!(
        F32Bits,
        f32,
        vec![
            0x00000000, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
            0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc12345,
            0xff800001, 0x7f800001
        ]
    );
    ieee!(
        F64Bits,
        f64,
        vec![
            0,
            0x8000000000000000,
            1,
            0x8000000000000001,
            0x000fffffffffffff,
            0x800fffffffffffff,
            0x0010000000000000,
            0x8010000000000000,
            0x3ff0000000000000,
            0xbff0000000000000,
            0x7fefffffffffffff,
            0xffefffffffffffff,
            0x7ff0000000000000,
            0xfff0000000000000,
            0x7ff8123456789abc,
            0xfff0000000000001,
            0x7ff0000000000001
        ]
    );
    // Packed byte output at odd row boundaries; no widening or overlap.
    let a = g.upload_typed(H::U8(&[1, 2, 3, 4, 5, 6]), &[2, 3]).unwrap();
    let b = g.upload_typed(H::U8(&[99, 98, 97, 96]), &[2, 2]).unwrap();
    let joined = g.typed_concat_pair(&a, &b, 1).unwrap();
    assert_eq!(
        g.download_typed(&joined).unwrap(),
        V::U8(vec![1, 2, 3, 99, 98, 4, 5, 6, 97, 96])
    );
    let mask = g
        .upload_typed(H::Bool(&[true, false, true, false, true]), &[1, 5])
        .unwrap();
    let z = g.upload_typed(H::U8(&[0]), &[]).unwrap();
    assert_eq!(
        g.download_typed(&g.typed_select(&mask, &joined, &z).unwrap())
            .unwrap(),
        V::U8(vec![1, 0, 3, 0, 98, 4, 0, 6, 0, 96])
    );
    let empty = g.upload_typed(H::U8(&[]), &[2, 0]).unwrap();
    assert!(g
        .typed_concat_pair(&empty, &a, 1)
        .unwrap()
        .shares_storage(&a));
    let before = g.stats();
    assert!(g.typed_concat_pair(&a, &b, 0).is_err());
    assert!(g.typed_select(&a, &a, &a).is_err());
    assert_eq!(g.stats(), before);
    println!("Independent IEEE comparisons, exact payload selection and joins: {count} checked scalars; odd packed byte join/select.");
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn dynamic_triangular_and_prefix_scan_resident_arithmetic() {
    use aixr_vulkan::TypedOverflow as O;
    let g = backend();
    let shape = [2, 3, 5];
    let raw: Vec<i64> = (0..30).map(|i| 9_007_199_254_740_993 + i as i64).collect();
    let input = g.upload_typed(H::I64(&raw), &shape).unwrap();
    let mut checked = 0;
    for k in [i64::MIN, -5, -1, 0, 1, 5, i64::MAX] {
        let diagonal = g.upload_typed(H::I64(&[k]), &[]).unwrap();
        for upper in [false, true] {
            let before = g.stats();
            let out = g.typed_triangular(&input, &diagonal, upper).unwrap();
            let after = g.stats();
            assert_eq!(after.dispatches - before.dispatches, 1);
            assert_eq!(after.download_bytes, before.download_bytes);
            let expected: Vec<_> = raw
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let d = (i % 5) as i64 - ((i / 5) % 3) as i64;
                    if if upper { d >= k } else { d <= k } {
                        v
                    } else {
                        0
                    }
                })
                .collect();
            assert_eq!(g.download_typed(&out).unwrap(), V::I64(expected));
            checked += raw.len();
        }
    }
    for axis in [-3_i64, -2, -1, 0, 1, 2] {
        let control = g.upload_typed(H::I64(&[axis]), &[]).unwrap();
        let axis = axis.rem_euclid(3) as usize;
        for reverse in [false, true] {
            for exclusive in [false, true] {
                let before = g.stats();
                let out = g
                    .typed_cumulative_sum(&input, &control, 0, exclusive, reverse, O::Checked)
                    .unwrap();
                let after = g.stats();
                assert_eq!(after.dispatches - before.dispatches, 1);
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                assert_eq!(after.download_bytes - before.download_bytes, 4);
                let expected: Vec<i64> = (0..30)
                    .map(|i| {
                        let c = [i / 15, (i / 5) % 3, i % 5];
                        (0..shape[axis])
                            .filter(|&j| {
                                if reverse {
                                    j > c[axis] || (!exclusive && j == c[axis])
                                } else {
                                    j < c[axis] || (!exclusive && j == c[axis])
                                }
                            })
                            .map(|j| {
                                let mut z = c;
                                z[axis] = j;
                                raw[z[0] * 15 + z[1] * 5 + z[2]]
                            })
                            .sum()
                    })
                    .collect();
                assert_eq!(g.download_typed(&out).unwrap(), V::I64(expected));
                checked += raw.len();
            }
        }
    }
    let zero = g.upload_typed(H::I32(&[0]), &[]).unwrap();
    let byte = g.upload_typed(H::U8(&[255, 1, 2, 4, 5]), &[5]).unwrap();
    assert!(g
        .typed_cumulative_sum(&byte, &zero, 0, false, false, O::Checked)
        .is_err());
    let sat = g
        .typed_cumulative_sum(&byte, &zero, 0, false, false, O::Saturating)
        .unwrap();
    assert_eq!(g.download_typed(&sat).unwrap(), V::U8(vec![255; 5]));
    let wrap = g
        .typed_cumulative_sum(&byte, &zero, 0, false, false, O::Wrapping)
        .unwrap();
    assert_eq!(
        g.download_typed(&wrap).unwrap(),
        V::U8(vec![255, 0, 2, 6, 11])
    );
    let max = g.upload_typed(H::I64(&[i64::MAX, 1]), &[2]).unwrap();
    assert!(g
        .typed_cumulative_sum(&max, &zero, 0, false, false, O::Checked)
        .is_err());
    let out = g
        .typed_cumulative_sum(&max, &zero, 0, true, false, O::Checked)
        .unwrap();
    assert_eq!(g.download_typed(&out).unwrap(), V::I64(vec![0, i64::MAX]));
    let f = g
        .upload_typed(
            H::F32Bits(&[1f32.to_bits(), (-2f32).to_bits(), 3f32.to_bits()]),
            &[3],
        )
        .unwrap();
    let out = g
        .typed_cumulative_sum(&f, &zero, 0, false, false, O::Checked)
        .unwrap();
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::F32Bits(vec![1f32.to_bits(), (-1f32).to_bits(), 2f32.to_bits()])
    );
    for invalid in [i64::MIN, -4, 3, i64::MAX] {
        let a = g.upload_typed(H::I64(&[invalid]), &[]).unwrap();
        assert!(g
            .typed_cumulative_sum(&input, &a, 0, false, false, O::Checked)
            .is_err());
    }
    assert!(g
        .typed_cumulative_sum(&input, &zero, 3, false, false, O::Checked)
        .is_err());
    let diag = g.upload_typed(H::I64(&[0]), &[]).unwrap();
    let packed = g.upload_typed(H::U8(&[1, 2, 3, 4, 5, 6]), &[2, 3]).unwrap();
    let out = g.typed_triangular(&packed, &diag, true).unwrap();
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::U8(vec![1, 2, 3, 0, 5, 6])
    );
    let raw_bits = [
        0x7ff8123412345678u64,
        0x8000000000000000,
        1,
        0xffffffffffffffff,
    ];
    let bits = g.upload_typed(H::F64Bits(&raw_bits), &[2, 2]).unwrap();
    let out = g.typed_triangular(&bits, &diag, true).unwrap();
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::F64Bits(vec![raw_bits[0], raw_bits[1], 0, raw_bits[3]])
    );
    if g.info().shader_float64 {
        let data = [9_007_199_254_740_992f64, 2., 4., -1.].map(f64::to_bits);
        let x = g.upload_typed(H::F64Bits(&data), &[2, 2]).unwrap();
        let axis = g.upload_typed(H::I64(&[-1]), &[]).unwrap();
        let out = g
            .typed_cumulative_sum(&x, &axis, 1, false, false, O::Checked)
            .unwrap();
        assert_eq!(
            g.download_typed(&out).unwrap(),
            V::F64Bits(vec![
                data[0],
                (9_007_199_254_740_994f64).to_bits(),
                4f64.to_bits(),
                3f64.to_bits()
            ])
        );
    }
    let empty = g.upload_typed(H::I32(&[]), &[2, 0, 3]).unwrap();
    let neg = g.upload_typed(H::I64(&[-1]), &[]).unwrap();
    let before = g.stats();
    let out = g
        .typed_cumulative_sum(&empty, &neg, 0, false, false, O::Checked)
        .unwrap();
    let after = g.stats();
    assert_eq!(after.dispatches - before.dispatches, 1);
    assert_eq!(out.shape(), &[2, 0, 3]);
    assert_eq!(g.download_typed(&out).unwrap(), V::I32(vec![]));
    let invalid = g.upload_typed(H::I64(&[3]), &[]).unwrap();
    assert!(g
        .typed_cumulative_sum(&empty, &invalid, 0, false, false, O::Checked)
        .is_err());
    println!("{checked} exact independent resident mask/scan values");
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn resident_one_hot_all_axes_and_raw_payload() {
    let g = backend();
    let idx = [i64::MIN, -4, -3, -1, 0, 2, 3, i64::MAX, -2, 1, 0, 2];
    let input = g.upload_typed(H::I64(&idx), &[3, 4]).unwrap();
    let payload = g
        .upload_typed(H::F32Bits(&[0x7fc12345, 0x80000000]), &[2])
        .unwrap();
    let mut checks = 0;
    for axis in 0..=2 {
        for depth in [1, 3, 7] {
            let before = g.stats();
            let out = g.typed_one_hot(&input, &payload, depth, axis).unwrap();
            let after = g.stats();
            assert_eq!(after.dispatches - before.dispatches, 1);
            assert_eq!(after.download_bytes, before.download_bytes);
            assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
            let mut shape = vec![3, 4];
            shape.insert(axis, depth);
            assert_eq!(out.shape(), shape);
            let expect: Vec<_> = (0..12 * depth)
                .map(|i| {
                    let c = [
                        i / (shape[1] * shape[2]),
                        i / shape[2] % shape[1],
                        i % shape[2],
                    ];
                    let ix: Vec<_> = c
                        .into_iter()
                        .enumerate()
                        .filter_map(|(j, v)| (j != axis).then_some(v))
                        .collect();
                    let label = idx[ix[0] * 4 + ix[1]];
                    if label == c[axis] as i64 || label == c[axis] as i64 - depth as i64 {
                        0x80000000
                    } else {
                        0x7fc12345
                    }
                })
                .collect();
            assert_eq!(g.download_typed(&out).unwrap(), V::F32Bits(expect));
            checks += 12 * depth;
        }
    }
    let i32x = g
        .upload_typed(H::I32(&[-3, -1, 2, i32::MIN]), &[4])
        .unwrap();
    let payload = g.upload_typed(H::Bool(&[false, true]), &[2]).unwrap();
    let out = g.typed_one_hot(&i32x, &payload, 3, 1).unwrap();
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::Bool(vec![
            true, false, false, false, false, true, false, false, true, false, false, false
        ])
    );
    let u8x = g.upload_typed(H::U8(&[0, 2, 255]), &[3]).unwrap();
    let values = g.upload_typed(H::I64(&[i64::MIN, i64::MAX]), &[2]).unwrap();
    let out = g.typed_one_hot(&u8x, &values, 3, 1).unwrap();
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::I64(vec![
            i64::MAX,
            i64::MIN,
            i64::MIN,
            i64::MIN,
            i64::MIN,
            i64::MAX,
            i64::MIN,
            i64::MIN,
            i64::MIN
        ])
    );
    let empty = g.upload_typed(H::I32(&[]), &[0, 2]).unwrap();
    let out = g.typed_one_hot(&empty, &values, 3, 0).unwrap();
    assert_eq!(out.shape(), &[3, 0, 2]);
    assert_eq!(g.download_typed(&out).unwrap(), V::I64(vec![]));
    assert!(g.typed_one_hot(&input, &values, 0, 0).is_err());
    println!("{checks} native one-hot bit-exact independent output values");
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn resident_integer_range_exact_extremes_and_length_guard() {
    let gpu = backend();
    for (a, b, d, want) in [
        (3, 9, 3, vec![3, 6]),
        (10, 4, -2, vec![10, 8, 6]),
        (
            i64::MIN,
            i64::MAX,
            i64::MAX,
            vec![i64::MIN, -1, i64::MAX - 1],
        ),
        (i64::MAX, i64::MIN, i64::MIN, vec![i64::MAX, -1]),
        (0, 2, 1, vec![0, 1]),
        (4, 4, 1, vec![]),
        (4, 2, 1, vec![]),
        (2, 4, -1, vec![]),
    ] {
        let x = gpu.upload_typed(H::I64(&[a]), &[]).unwrap();
        let y = gpu.upload_typed(H::I64(&[b]), &[]).unwrap();
        let step = gpu.upload_typed(H::I64(&[d]), &[]).unwrap();
        let before = gpu.stats();
        let out = gpu.typed_integer_range(&x, &y, &step, want.len()).unwrap();
        let after = gpu.stats();
        assert_eq!(after.dispatches - before.dispatches, 1);
        assert_eq!(after.download_bytes - before.download_bytes, 4);
        assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
        assert_eq!(gpu.download_typed(&out).unwrap(), V::I64(want.clone()));
        assert!(gpu
            .typed_integer_range(&x, &y, &step, want.len() + 1)
            .is_err());
        if !want.is_empty() {
            assert!(gpu
                .typed_integer_range(&x, &y, &step, want.len() - 1)
                .is_err());
        }
    }
    let a = gpu.upload_typed(H::I32(&[i32::MIN]), &[]).unwrap();
    let b = gpu.upload_typed(H::I32(&[i32::MAX]), &[]).unwrap();
    let step = gpu.upload_typed(H::I32(&[i32::MAX]), &[]).unwrap();
    let out = gpu.typed_integer_range(&a, &b, &step, 3).unwrap();
    assert_eq!(
        gpu.download_typed(&out).unwrap(),
        V::I32(vec![i32::MIN, -1, i32::MAX - 1])
    );
    let zero = gpu.upload_typed(H::I32(&[0]), &[]).unwrap();
    assert!(gpu.typed_integer_range(&a, &b, &zero, 0).is_err());
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn resident_float_range_shape_guard_and_ordered_add() {
    let gpu = backend();
    let (a, b, d) = (0.1f32, 1.1f32, 0.1f32);
    let bits = [a, b, d].map(|v| u64::from(v.to_bits()));
    let len = aixr_core::ops::f32_range_len(a, b, d, 100).unwrap();
    let x = gpu.upload_typed(H::F32Bits(&[a.to_bits()]), &[]).unwrap();
    let y = gpu.upload_typed(H::F32Bits(&[b.to_bits()]), &[]).unwrap();
    let step = gpu.upload_typed(H::F32Bits(&[d.to_bits()]), &[]).unwrap();
    let expect = aixr_core::ops::f32_range(a, b, d, 100)
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let out = gpu.typed_float_range(&x, &y, &step, len, bits).unwrap();
    assert_eq!(gpu.download_typed(&out).unwrap(), V::F32Bits(expect));
    assert!(gpu.typed_float_range(&x, &y, &step, len + 1, bits).is_err());
    let changed = gpu
        .upload_typed(H::F32Bits(&[0.2f32.to_bits()]), &[])
        .unwrap();
    assert!(gpu
        .typed_float_range(&changed, &y, &step, len, bits)
        .is_err());
    if gpu.info().shader_float64 {
        let (a, b, d) = (0.1f64, 1.1f64, 0.1f64);
        let bits = [a, b, d].map(f64::to_bits);
        let len = aixr_core::ops::f64_range_len(a, b, d, 100).unwrap();
        let x = gpu.upload_typed(H::F64Bits(&[bits[0]]), &[]).unwrap();
        let y = gpu.upload_typed(H::F64Bits(&[bits[1]]), &[]).unwrap();
        let step = gpu.upload_typed(H::F64Bits(&[bits[2]]), &[]).unwrap();
        let expected = aixr_core::ops::f64_range(a, b, d, 100)
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        let out = gpu.typed_float_range(&x, &y, &step, len, bits).unwrap();
        assert_eq!(gpu.download_typed(&out).unwrap(), V::F64Bits(expected));
        let changed = gpu
            .upload_typed(H::F64Bits(&[0.2f64.to_bits()]), &[])
            .unwrap();
        assert!(gpu
            .typed_float_range(&changed, &y, &step, len, bits)
            .is_err());
    }
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn native_dynamic_selection_resident_count_and_payload() {
    let g = backend();
    let bits = [
        0u32,
        0x8000_0000,
        0x7f80_0001,
        0xff80_0000,
        1,
        0,
        0x3f80_0000,
        0x7fc1_2345,
        0,
        0,
        0x8000_0001,
        0x8000_0000,
    ];
    let x = g.upload_typed(H::F32Bits(&bits), &[2, 2, 3]).unwrap();
    let before = g.stats();
    let out = g.typed_nonzero(&x, 100).unwrap();
    let after = g.stats();
    assert_eq!(after.dispatches - before.dispatches, 2);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(after.download_bytes - before.download_bytes, 4);
    assert_eq!(
        after.validation_download_bytes - before.validation_download_bytes,
        4
    );
    assert_eq!(out.shape(), &[3, 6]);
    let selected = [2, 3, 4, 6, 7, 10];
    let expected: Vec<i64> = [6, 3, 1]
        .into_iter()
        .zip([2, 2, 3])
        .flat_map(|(stride, dim)| selected.map(|i| (i / stride % dim) as i64))
        .collect();
    assert_eq!(g.download_typed(&out).unwrap(), V::I64(expected));
    assert!(g.typed_nonzero(&x, 17).is_err());
    let mask = g
        .upload_typed(H::Bool(&[false, true, true, true]), &[4])
        .unwrap();
    let before = g.stats();
    let out = g.typed_compress(&x, &mask, Some(2), 8).unwrap();
    let after = g.stats();
    assert_eq!(after.dispatches - before.dispatches, 2);
    assert_eq!(after.download_bytes - before.download_bytes, 4);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(out.shape(), &[2, 2, 2]);
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::F32Bits(
            bits.as_chunks::<3>()
                .0
                .iter()
                .flat_map(|row| [row[1], row[2]])
                .collect()
        )
    );
    let packed = g
        .upload_typed(H::U8(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), &[2, 5])
        .unwrap();
    let mask = g
        .upload_typed(H::Bool(&[true, false, true, false, true]), &[5])
        .unwrap();
    let out = g.typed_compress(&packed, &mask, Some(1), 6).unwrap();
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::U8(vec![1, 3, 5, 6, 8, 10])
    );
    let empty = g.upload_typed(H::I32(&[]), &[0, 5]).unwrap();
    let out = g.typed_compress(&empty, &mask, Some(1), 0).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    let out = g.typed_nonzero(&empty, 0).unwrap();
    assert_eq!(out.shape(), &[2, 0]);
    let scalar = g.upload_typed(H::I64(&[i64::MIN]), &[]).unwrap();
    assert_eq!(g.typed_nonzero(&scalar, 0).unwrap().shape(), &[0, 1]);
}
