use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, Error, TypedArithmetic as A, TypedCompare as C,
    TypedDType as D, TypedHostData as H, TypedOverflow as P, TypedReduction as R,
    TypedReductionLimits, TypedUnary as U, TypedValues as V, VulkanBackend,
};
fn gpu() -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let i = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let g = VulkanBackend::new_expected_uuid(i, devices[i].uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(g.info().kind, AdapterKind::SoftwareCpu);
    }
    g
}
#[test]
#[ignore = "actual Vulkan ICD required"]
fn packed_byte_tail_alignment_and_resident_counters_are_exact() {
    let g = gpu();
    let start = g.stats();
    let mut total = 0;
    let mut payload = 0;
    for count in [0usize, 1, 2, 3, 4, 5, 63, 64, 65, 127, 129, 1025, 4099] {
        let values: Vec<u8> = (0..count)
            .map(|i| (i.wrapping_mul(37).wrapping_add(213)) as u8)
            .collect();
        let x = g.upload_typed(H::U8(&values), &[count]).unwrap();
        let nbytes = count.div_ceil(4) as u64 * 4;
        assert_eq!(D::U8.resident_bytes_for(count).unwrap(), nbytes);
        assert_eq!(x.logical_bytes(), count as u64);
        assert_eq!(x.resident_bytes(), nbytes);
        assert!(x.allocation_bytes() >= nbytes);
        assert_eq!(g.download_typed(&x).unwrap(), V::U8(values.clone()));
        let b = g.upload_typed(H::U8(&[255]), &[]).unwrap();
        let out = g.typed_arithmetic(A::Add, P::Wrapping, &x, &b).unwrap();
        let alias = g.typed_reshape(&out, &[1, count]).unwrap();
        let mask = g
            .typed_compare(C::Lt, &alias, &g.typed_broadcast(&b, &[1, count]).unwrap())
            .unwrap();
        assert_eq!(out.resident_bytes(), nbytes);
        assert_eq!(mask.resident_bytes(), nbytes);
        let gold: Vec<_> = values.iter().map(|x| x.wrapping_sub(1)).collect();
        assert_eq!(g.download_typed(&out).unwrap(), V::U8(gold.clone()));
        assert_eq!(
            g.download_typed(&mask).unwrap(),
            V::Bool(gold.iter().map(|&n| n < 255).collect())
        );
        assert_eq!(g.download_typed(&x).unwrap(), V::U8(values));
        total += count;
        payload += nbytes + 4;
    }
    let end = g.stats();
    assert_eq!(end.tensor_upload_bytes - start.tensor_upload_bytes, payload);
    assert_eq!(
        end.download_bytes - start.download_bytes,
        (payload - 13 * 4) * 4
    );
    assert_eq!(g.memory_usage().total.live_bytes, 0);
    println!("packed tail/workgroup tests: {total} byte scalars and mask values; actual upload={payload}B, 4 ordinary downloads per fixture, no widened backing");
}
#[test]
#[ignore = "actual shaderInt64 Vulkan ICD required"]
fn unsigned_u64_native_extrema_and_policy_oracle() {
    let g = gpu();
    assert!(g.info().shader_int64);
    let edges = [
        0,
        1,
        2,
        3,
        255,
        256,
        1 << 31,
        1 << 32,
        (1u64 << 53) + 1,
        (1u64 << 63) - 1,
        1 << 63,
        (1u64 << 63) + 1,
        u64::MAX - 1,
        u64::MAX,
    ];
    let mut pairs: Vec<_> = edges
        .iter()
        .flat_map(|&a| edges.iter().map(move |&b| (a, b)))
        .collect();
    let mut seed = 0x87de_31ab_1275_5cca_u64;
    for j in 0..1200 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let a = seed;
        seed = seed.rotate_left(17) ^ 0x9e3779b97f4a7c15;
        let b = if j % 3 == 0 { seed & 0xff } else { seed };
        pairs.push((a, b));
    }
    let mut count = 0;
    for op in [A::Add, A::Sub, A::Mul, A::Div, A::Rem, A::Min, A::Max] {
        for policy in [P::Checked, P::Saturating, P::Wrapping] {
            let select = |a: u64, b: u64| -> Option<u64> {
                let c = match op {
                    A::Add => a.checked_add(b),
                    A::Sub => a.checked_sub(b),
                    A::Mul => a.checked_mul(b),
                    A::Div => a.checked_div(b),
                    A::Rem => a.checked_rem(b),
                    A::Min => Some(a.min(b)),
                    A::Max => Some(a.max(b)),
                };
                if c.is_some() || policy == P::Checked || (b == 0 && matches!(op, A::Div | A::Rem))
                {
                    return c;
                }
                Some(match (op, policy) {
                    (A::Add, P::Wrapping) => {
                        ((u128::from(a) + u128::from(b)) & u128::from(u64::MAX)) as u64
                    }
                    (A::Sub, P::Wrapping) => a.wrapping_sub(b),
                    (A::Mul, P::Wrapping) => {
                        ((u128::from(a) * u128::from(b)) & u128::from(u64::MAX)) as u64
                    }
                    (A::Sub, P::Saturating) => 0,
                    _ => u64::MAX,
                })
            };
            let mut valid = vec![];
            let mut over = vec![];
            let mut zero = vec![];
            for &(a, b) in &pairs {
                if let Some(w) = select(a, b) {
                    valid.push((a, b, w));
                } else if b == 0 && matches!(op, A::Div | A::Rem) {
                    zero.push((a, b));
                } else {
                    over.push((a, b));
                }
            }
            let a: Vec<_> = valid.iter().map(|x| x.0).collect();
            let b: Vec<_> = valid.iter().map(|x| x.1).collect();
            let x = g.upload_typed(H::U64(&a), &[a.len()]).unwrap();
            let y = g.upload_typed(H::U64(&b), &[b.len()]).unwrap();
            let z = g.typed_arithmetic(op, policy, &x, &y).unwrap();
            assert_eq!(
                g.download_typed(&z).unwrap(),
                V::U64(valid.iter().map(|x| x.2).collect()),
                "{op:?}/{policy:?}"
            );
            count += valid.len();
            for (bad, divzero) in [(&over, false), (&zero, true)] {
                if bad.is_empty() {
                    continue;
                }
                let a: Vec<_> = bad.iter().map(|x| x.0).collect();
                let b: Vec<_> = bad.iter().map(|x| x.1).collect();
                let x = g.upload_typed(H::U64(&a), &[a.len()]).unwrap();
                let y = g.upload_typed(H::U64(&b), &[b.len()]).unwrap();
                let error = g.typed_arithmetic(op, policy, &x, &y).unwrap_err();
                if divzero {
                    assert!(matches!(error, Error::TypedZeroDivisor));
                } else {
                    assert!(matches!(error, Error::TypedIntegerOverflow));
                }
                count += bad.len();
            }
        }
    }
    let x = g.upload_typed(H::U64(&edges), &[edges.len(), 1]).unwrap();
    let y = g.upload_typed(H::U64(&edges), &[1, edges.len()]).unwrap();
    let z = g.typed_compare(C::Lt, &x, &y).unwrap();
    assert_eq!(
        g.download_typed(&z).unwrap(),
        V::Bool(
            edges
                .iter()
                .flat_map(|&a| edges.iter().map(move |&b| a < b))
                .collect()
        )
    );
    let x = g.upload_typed(H::U64(&[u64::MAX, 2, 3]), &[3]).unwrap();
    assert!(matches!(
        g.typed_unary(U::Neg, P::Checked, &x),
        Err(Error::TypedIntegerOverflow)
    ));
    assert_eq!(
        g.download_typed(&g.typed_unary(U::Neg, P::Saturating, &x).unwrap())
            .unwrap(),
        V::U64(vec![0; 3])
    );
    assert_eq!(
        g.download_typed(
            &g.typed_reduce_axes(
                &x,
                &[0],
                false,
                R::Sum,
                P::Wrapping,
                TypedReductionLimits::default()
            )
            .unwrap()
        )
        .unwrap(),
        V::U64(vec![4])
    );
    let a = g
        .upload_typed(H::U64(&[u64::MAX, 3, 1, 2]), &[2, 2])
        .unwrap();
    let b = g.upload_typed(H::U64(&[2, 1, 3, 4]), &[2, 2]).unwrap();
    let c = g
        .typed_matmul(&a, &b, P::Wrapping, TypedReductionLimits::default())
        .unwrap();
    assert_eq!(g.download_typed(&c).unwrap(), V::U64(vec![7, 11, 8, 9]));
    let sat = g.typed_cast_integer(&x, D::I64, P::Saturating).unwrap();
    assert_eq!(
        g.download_typed(&sat).unwrap(),
        V::I64(vec![i64::MAX, 2, 3])
    );
    let signed = g.upload_typed(H::I64(&[-1, i64::MIN, 7]), &[3]).unwrap();
    assert_eq!(
        g.download_typed(&g.typed_cast_integer(&signed, D::U64, P::Wrapping).unwrap())
            .unwrap(),
        V::U64(vec![u64::MAX, 1 << 63, 7])
    );
    println!("U64 actual native independent checked/wrapping/saturating candidates={count}; compare/matmul/reduction/unary/cast high bits exact");
}
#[test]
#[ignore = "actual shaderInt64 Vulkan ICD required"]
fn ieee_native_rounding_and_exact_boundaries() {
    let g = gpu();
    assert!(g.info().shader_int64);
    // Exhaust high/low exponent boundary groups, subnormal/tie patterns and
    // deterministic arbitrary bit patterns; compare with host IEEE casts
    // only as independent post-dispatch reference.
    let mut bits64 = vec![
        0,
        1,
        0x8000000000000000,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7ff0123456789abc,
    ];
    for exponent in 0..2048u64 {
        for fraction in [
            0,
            1,
            0x0007ffffffffffff,
            0x000fffffffffffff,
            0x0000000010000000,
        ] {
            bits64.push((exponent << 52) | fraction);
            bits64.push((1 << 63) | (exponent << 52) | fraction);
        }
    }
    let mut seed = 0xc67178f233498d1au64;
    for _ in 0..4096 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        bits64.push(seed);
    }
    let x = g
        .upload_typed(H::F64Bits(&bits64), &[bits64.len()])
        .unwrap();
    let z = g.typed_cast_float(&x, D::F32, true).unwrap();
    let V::F32Bits(actual) = g.download_typed(&z).unwrap() else {
        panic!()
    };
    for (&a, &b) in bits64.iter().zip(&actual) {
        let expected = f64::from_bits(a) as f32;
        if expected.is_nan() {
            assert!(f32::from_bits(b).is_nan());
            assert_eq!(b >> 31, (a >> 63) as u32);
        } else {
            assert_eq!(b, expected.to_bits(), "{a:016x}");
        }
    }
    let bits32: Vec<_> = (0..256u32)
        .flat_map(|e| {
            [0, 1, 0x003fffff, 0x007fffff]
                .into_iter()
                .flat_map(move |m| [(e << 23) | m, 0x80000000 | (e << 23) | m])
        })
        .chain(bits64.iter().map(|x| *x as u32))
        .collect();
    let x = g
        .upload_typed(H::F32Bits(&bits32), &[bits32.len()])
        .unwrap();
    let z = g.typed_cast_float(&x, D::F64, true).unwrap();
    let V::F64Bits(actual) = g.download_typed(&z).unwrap() else {
        panic!()
    };
    for (&a, &b) in bits32.iter().zip(&actual) {
        let expected = f64::from(f32::from_bits(a));
        if expected.is_nan() {
            assert!(f64::from_bits(b).is_nan());
            assert_eq!(b >> 63, u64::from(a >> 31));
        } else {
            assert_eq!(b, expected.to_bits(), "{a:08x}");
        }
    }
    let vals = [
        0,
        -1,
        1,
        -(1i64 << 53),
        1i64 << 53,
        i64::MIN,
        i64::MAX - 1023,
        1i64 << 62,
    ];
    let x = g.upload_typed(H::I64(&vals), &[vals.len()]).unwrap();
    let z = g.typed_cast_float(&x, D::F64, false).unwrap();
    assert_eq!(
        g.download_typed(&z).unwrap(),
        V::F64Bits(vals.iter().map(|&v| (v as f64).to_bits()).collect())
    );
    assert_eq!(
        g.download_typed(&g.typed_cast_float(&z, D::I64, false).unwrap())
            .unwrap(),
        V::I64(vals.to_vec())
    );
    let bad = [(1i64 << 53) + 1, i64::MAX, -((1i64 << 53) + 1)];
    let x = g.upload_typed(H::I64(&bad), &[bad.len()]).unwrap();
    assert!(matches!(
        g.typed_cast_float(&x, D::F64, false),
        Err(Error::TypedIntegerOverflow)
    ));
    let x = g
        .upload_typed(H::I32(&[16777217, -16777217]), &[2])
        .unwrap();
    assert!(matches!(
        g.typed_cast_float(&x, D::F32, false),
        Err(Error::TypedIntegerOverflow)
    ));
    let x = g.upload_typed(H::U64(&[1 << 63, 1 << 53]), &[2]).unwrap();
    let z = g.typed_cast_float(&x, D::F64, false).unwrap();
    assert_eq!(
        g.download_typed(&g.typed_cast_float(&z, D::U64, false).unwrap())
            .unwrap(),
        V::U64(vec![1 << 63, 1 << 53])
    );
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.5,
        (-1e-20),
        i64::MAX as f64,
        f64::from_bits(1),
    ] {
        let x = g.upload_typed(H::F64Bits(&[bad.to_bits()]), &[]).unwrap();
        assert!(matches!(
            g.typed_cast_float(&x, D::I64, false),
            Err(Error::TypedIntegerOverflow)
        ));
    }
    let x = g
        .upload_typed(H::F32Bits(&[(-0.0f32).to_bits(), 0u32]), &[2])
        .unwrap();
    assert_eq!(
        g.download_typed(&g.typed_cast_float(&x, D::I32, false).unwrap())
            .unwrap(),
        V::I32(vec![0, 0])
    );
    println!("native IEEE width conversions {} F64->F32 and {} F32->F64 bit comparisons plus exact integer boundaries",bits64.len(),bits32.len());
}

#[test]
#[ignore = "actual shaderInt64 Vulkan ICD required"]
fn deterministic_same_rank_and_batched_nd_scatter_duplicate_order_and_bounds() {
    use aixr_vulkan::TypedScatter as S;
    let g = gpu();
    let limits = TypedReductionLimits::default();
    let base = [i32::MAX - 1, -4, 7, 19, 2, i32::MIN + 1];
    let ids = [0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 0, 0, 1, 1, 1];
    let updates = [10, -9, 1, 50, 6, 8, -20, 40, -10, 8, -5, 1, 3, -10, 2, 5];
    let b = g.upload_typed(H::I32(&base), &[2, 3]).unwrap();
    let ix = g.upload_typed(H::I64(&ids), &[2, 8]).unwrap();
    let u = g.upload_typed(H::I32(&updates), &[2, 8]).unwrap();
    for op in [S::Set, S::Add(P::Saturating), S::Add(P::Wrapping)] {
        let mut expected = base;
        for i in 0..ids.len() {
            let dest = (i / 8) * 3 + ids[i] as usize;
            expected[dest] = match op {
                S::Set => updates[i],
                S::Add(P::Saturating) => expected[dest].saturating_add(updates[i]),
                S::Add(P::Wrapping) => expected[dest].wrapping_add(updates[i]),
                _ => unreachable!(),
            };
        }
        let z = g.typed_scatter(&b, &ix, &u, 1, op, limits).unwrap();
        assert_eq!(g.download_typed(&z).unwrap(), V::I32(expected.to_vec()));
    }
    assert!(matches!(
        g.typed_scatter(&b, &ix, &u, 1, S::Add(P::Checked), limits),
        Err(Error::TypedIntegerOverflow)
    ));
    assert_eq!(
        g.download_typed(&b).unwrap(),
        V::I32(base.to_vec()),
        "immutable source"
    );
    // ND with one batch dimension, duplicate tuple and nontrivial suffix.
    let base: Vec<_> = (0..2 * 3 * 5).map(|i| (i * 13) as u8).collect();
    let ids = [2, 0, 2, 1, 1, 1, 0, 1];
    let update: Vec<_> = (0..2 * 4 * 5).map(|i| (i * 31 + 7) as u8).collect();
    let b = g.upload_typed(H::U8(&base), &[2, 3, 5]).unwrap();
    let ix = g.upload_typed(H::I64(&ids), &[2, 4, 1]).unwrap();
    let u = g.upload_typed(H::U8(&update), &[2, 4, 5]).unwrap();
    for op in [S::Set, S::Add(P::Saturating), S::Add(P::Wrapping)] {
        let mut expected = base.clone();
        for (q, &id) in ids.iter().enumerate() {
            for suffix in 0..5 {
                let dst = (q / 4 * 3 + id as usize) * 5 + suffix;
                let v = update[q * 5 + suffix];
                expected[dst] = match op {
                    S::Set => v,
                    S::Add(P::Saturating) => expected[dst].saturating_add(v),
                    S::Add(P::Wrapping) => expected[dst].wrapping_add(v),
                    _ => unreachable!(),
                };
            }
        }
        let z = g.typed_scatter_nd(&b, &ix, &u, 1, op, limits).unwrap();
        assert_eq!(z.resident_bytes(), 32);
        assert_eq!(g.download_typed(&z).unwrap(), V::U8(expected));
    }
    // Bool set with duplicate IDs and shared packed output word; no arithmetic.
    let b = g
        .upload_typed(H::Bool(&[false, true, false, true, false]), &[5])
        .unwrap();
    let ix = g.upload_typed(H::I64(&[2, 2, 4, 2, 0]), &[5]).unwrap();
    let u = g
        .upload_typed(H::Bool(&[false, true, true, false, true]), &[5])
        .unwrap();
    let z = g.typed_scatter(&b, &ix, &u, 0, S::Set, limits).unwrap();
    assert_eq!(
        g.download_typed(&z).unwrap(),
        V::Bool(vec![true, true, false, true, true])
    );
    let bad = g.upload_typed(H::I64(&[-1, 1, 2, 3, 4]), &[5]).unwrap();
    assert!(matches!(
        g.typed_scatter(&b, &bad, &u, 0, S::Set, limits),
        Err(Error::InvalidShape(_))
    ));
    let bad = g
        .upload_typed(H::I64(&[9007199254740993, 1, 2, 3, 4]), &[5])
        .unwrap();
    assert!(matches!(
        g.typed_scatter(&b, &bad, &u, 0, S::Set, limits),
        Err(Error::InvalidShape(_))
    ));
    assert!(g
        .typed_scatter(&b, &ix, &u, 0, S::Add(P::Checked), limits)
        .is_err());

    // Empty suffix still validates every tuple with actual device status.
    let empty = g.upload_typed(H::I64(&[]), &[2, 0]).unwrap();
    let updates = g.upload_typed(H::I64(&[]), &[3, 0]).unwrap();
    let valid = g.upload_typed(H::I64(&[1, 0, 1]), &[3, 1]).unwrap();
    let before = g.stats();
    let out = g
        .typed_scatter_nd(&empty, &valid, &updates, 0, S::Set, limits)
        .unwrap();
    assert_eq!(out.shape(), &[2, 0]);
    assert_eq!(
        g.stats().validation_download_bytes - before.validation_download_bytes,
        4
    );
    let invalid = g.upload_typed(H::I64(&[1, 2, 1]), &[3, 1]).unwrap();
    assert!(matches!(
        g.typed_scatter_nd(&empty, &invalid, &updates, 0, S::Set, limits),
        Err(Error::InvalidShape(_))
    ));
    // Empty destination axis but nonempty same-rank updates: native reject.
    let empty = g.upload_typed(H::I32(&[]), &[0]).unwrap();
    let ix = g.upload_typed(H::I64(&[0]), &[1]).unwrap();
    let u = g.upload_typed(H::I32(&[3]), &[1]).unwrap();
    assert!(g.typed_scatter(&empty, &ix, &u, 0, S::Set, limits).is_err());

    let before = g.stats();
    assert!(g
        .validate_typed_scatter(
            &[4096],
            &[4096],
            &[4096],
            0,
            D::I32,
            S::Set,
            TypedReductionLimits {
                max_terms_per_lane: 32,
                max_total_terms: 128
            }
        )
        .is_err());
    assert_eq!(g.stats(), before);
    println!("native scatter exact duplicate row-major Set/Add, packed U8/Bool, checked/sat/wrap, I64 index extrema, empty suffix validation and work caps");
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn owned_layout_descriptors_materialize_padded_blocked_broadcast_and_alias_views() {
    use aixr_vulkan::TypedLayout;
    let g = gpu();
    let base: Vec<u8> = (0..48).map(|i| i as u8 ^ 0x83).collect();
    let b = g.upload_typed(H::U8(&base), &[48]).unwrap();
    let before = g.stats();
    let view = g
        .typed_view(
            &b,
            TypedLayout::Blocked {
                shape: vec![2, 5, 3],
                outer_strides: vec![24, 12, 4],
                offset: 0,
                block_axis: 1,
                block: 4,
                inner_stride: 1,
            },
        )
        .unwrap();
    assert_eq!(g.stats(), before);
    let d = view.descriptor();
    assert_eq!(d.device_uuid, g.info().uuid);
    assert_eq!(d.session_id, g.session_id());
    assert_eq!(d.dtype, D::U8);
    assert_eq!(d.logical_elements, 30);
    assert_eq!(d.storage_resident_bytes, 48);
    assert_eq!(d.logical_byte_span, 0..45);
    assert_eq!(d.aligned_word_byte_span, 0..48);
    // Dropping the source does not drop the backing while the owned alias lives.
    drop(b);
    assert_eq!(g.memory_usage().tensor.live_allocations, 1);
    let z = g.materialize_typed_view(&view).unwrap();
    let expected: Vec<_> = (0..2)
        .flat_map(|n| {
            (0..5).flat_map(move |c| (0..3).map(move |w| n * 24 + (c / 4) * 12 + w * 4 + c % 4))
        })
        .map(|p| base[p])
        .collect();
    assert_eq!(g.download_typed(&z).unwrap(), V::U8(expected));
    assert_eq!(z.resident_bytes(), 32);
    let data: Vec<i64> = (0..48).map(|i| 9007199254740993 + i).collect();
    let wide = g.upload_typed(H::I64(&data), &[48]).unwrap();
    let wide_view = g
        .typed_view(&wide, view.descriptor().layout.clone())
        .unwrap();
    assert_eq!(wide_view.descriptor().logical_byte_span, 0..360);
    let out = g.materialize_typed_view(&wide_view).unwrap();
    let expected: Vec<_> = (0..2)
        .flat_map(|n| {
            (0..5).flat_map(move |c| (0..3).map(move |w| n * 24 + (c / 4) * 12 + w * 4 + c % 4))
        })
        .map(|p| data[p])
        .collect();
    assert_eq!(g.download_typed(&out).unwrap(), V::I64(expected));
    let b = g.upload_typed(H::U8(&base), &[48]).unwrap();
    let padded = g
        .typed_view(
            &b,
            TypedLayout::Affine {
                shape: vec![3, 4],
                strides: vec![7, 1],
                offset: 3,
            },
        )
        .unwrap();
    assert_eq!(padded.descriptor().logical_byte_span, 3..21);
    assert_eq!(padded.descriptor().aligned_word_byte_span, 0..24);
    let got = g.materialize_typed_view(&padded).unwrap();
    let expected: Vec<_> = (0..3)
        .flat_map(|i| (0..4).map(move |j| 3 + i * 7 + j))
        .map(|p| base[p])
        .collect();
    assert_eq!(g.download_typed(&got).unwrap(), V::U8(expected));
    let broadcast = g
        .typed_view(
            &b,
            TypedLayout::Affine {
                shape: vec![4, 3],
                strides: vec![0, 1],
                offset: 5,
            },
        )
        .unwrap();
    assert_eq!(broadcast.descriptor().logical_byte_span, 5..8);
    assert_eq!(broadcast.descriptor().aligned_word_byte_span, 4..8);
    assert_eq!(
        g.download_typed(&g.materialize_typed_view(&broadcast).unwrap())
            .unwrap(),
        V::U8(base[5..8].repeat(4))
    );
    let dense = g
        .typed_view(
            &b,
            TypedLayout::Affine {
                shape: vec![4, 12],
                strides: vec![12, 1],
                offset: 0,
            },
        )
        .unwrap();
    let before = g.stats();
    let alias = g.materialize_typed_view(&dense).unwrap();
    assert_eq!(g.stats(), before);
    assert_eq!(alias.shape(), &[4, 12]);
    let foreign = gpu();
    assert!(matches!(
        foreign.materialize_typed_view(&dense),
        Err(Error::ForeignBuffer)
    ));
    let before = g.stats();
    assert!(g
        .typed_view(
            &b,
            TypedLayout::Blocked {
                shape: vec![5],
                outer_strides: vec![1],
                offset: 32,
                block_axis: 0,
                block: 4,
                inner_stride: 10
            }
        )
        .is_err());
    assert!(g
        .typed_view(
            &b,
            TypedLayout::Affine {
                shape: vec![2, 3],
                strides: vec![usize::MAX, 1],
                offset: 0
            }
        )
        .is_err());
    assert_eq!(g.stats(), before);
    println!("owned device layout materialized 30 packed +30 exact I64 blocked, 12 padded and 12 broadcast values; aligned spans and alias/foreign rejection");
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn packed_word_strategy_and_unique_owned_backing_safe_reuse() {
    use aixr_vulkan::{TypedLayout, TypedPackedStrategy as Strategy, TypedReuse};
    let g = gpu();
    let count = 65_539usize;
    let xs: Vec<u8> = (0..count).map(|i| (i * 17 + 251) as u8).collect();
    let ys: Vec<u8> = (0..count).map(|i| (i * 79 + 33) as u8).collect();
    let y = g.upload_typed(H::U8(&ys), &[count]).unwrap();
    let x = g.upload_typed(H::U8(&xs), &[count]).unwrap();
    for policy in [P::Saturating, P::Wrapping] {
        let wanted: Vec<_> = xs
            .iter()
            .zip(&ys)
            .map(|(&a, &b)| {
                if policy == P::Wrapping {
                    a.wrapping_add(b)
                } else {
                    a.saturating_add(b)
                }
            })
            .collect();
        for strategy in [Strategy::LaneAtomic, Strategy::WordOwned] {
            let r = g
                .typed_arithmetic_strategy(A::Add, policy, &x, &y, strategy)
                .unwrap();
            assert_eq!(g.download_typed(&r).unwrap(), V::U8(wanted.clone()));
        }
    }
    let xs_over = g.upload_typed(H::U8(&[255]), &[]).unwrap();
    let ys_over = g.upload_typed(H::U8(&[1]), &[]).unwrap();
    assert!(matches!(
        g.typed_arithmetic_strategy(A::Add, P::Checked, &xs_over, &ys_over, Strategy::WordOwned),
        Err(Error::TypedIntegerOverflow)
    ));
    let (r, reuse) = g
        .typed_arithmetic_owned(A::Add, P::Wrapping, x, &y)
        .unwrap();
    assert_eq!(reuse, TypedReuse::UniqueOwned);
    let expected: Vec<_> = xs
        .iter()
        .zip(&ys)
        .map(|(&a, &b)| a.wrapping_add(b))
        .collect();
    assert_eq!(g.download_typed(&r).unwrap(), V::U8(expected));
    // Retained views and explicit clones prevent reuse, even though logical
    // shape is exact; they must keep every prior byte unchanged.
    let x = g.upload_typed(H::U8(&xs), &[count]).unwrap();
    let held = g
        .typed_view(
            &x,
            TypedLayout::Affine {
                shape: vec![count],
                strides: vec![1],
                offset: 0,
            },
        )
        .unwrap();
    let (out, reuse) = g
        .typed_arithmetic_owned(A::Add, P::Saturating, x, &y)
        .unwrap();
    assert_eq!(reuse, TypedReuse::DistinctOutput);
    assert_eq!(
        g.download_typed(&g.materialize_typed_view(&held).unwrap())
            .unwrap(),
        V::U8(xs.clone())
    );
    assert_eq!(out.len(), count);
    let x = g.upload_typed(H::I32(&[i32::MAX, -5, 7]), &[3]).unwrap();
    let y2 = g.upload_typed(H::I32(&[1]), &[]).unwrap();
    let (out, reuse) = g
        .typed_arithmetic_owned(A::Add, P::Wrapping, x, &y2)
        .unwrap();
    assert_eq!(reuse, TypedReuse::UniqueOwned);
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::I32(vec![i32::MIN, -4, 8])
    );
    let x = g
        .upload_typed(H::I64(&[9007199254740993, i64::MAX]), &[2])
        .unwrap();
    let y3 = g.upload_typed(H::I64(&[1]), &[]).unwrap();
    let (out, reuse) = g
        .typed_arithmetic_owned(A::Add, P::Wrapping, x, &y3)
        .unwrap();
    assert_eq!(reuse, TypedReuse::UniqueOwned);
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::I64(vec![9007199254740994, i64::MIN])
    );
    let x = g.upload_typed(H::I32(&[1]), &[]).unwrap();
    let y4 = g.upload_typed(H::I32(&[1, 2, 3]), &[3]).unwrap();
    let (out, reuse) = g
        .typed_arithmetic_owned(A::Add, P::Wrapping, x, &y4)
        .unwrap();
    assert_eq!(reuse, TypedReuse::DistinctOutput);
    assert_eq!(g.download_typed(&out).unwrap(), V::I32(vec![2, 3, 4]));
    let x = g.upload_typed(H::I32(&[1, 2, 3]), &[3]).unwrap();
    let y4 = x.clone();
    let (out, reuse) = g
        .typed_arithmetic_owned(A::Add, P::Wrapping, x, &y4)
        .unwrap();
    assert_eq!(reuse, TypedReuse::DistinctOutput);
    assert_eq!(g.download_typed(&y4).unwrap(), V::I32(vec![1, 2, 3]));
    assert_eq!(g.download_typed(&out).unwrap(), V::I32(vec![2, 4, 6]));
    let x = g.upload_typed(H::I32(&[1, 2, 3]), &[3]).unwrap();
    let (_, reuse) = g
        .typed_arithmetic_owned(A::Add, P::Checked, x, &y4)
        .unwrap();
    assert_eq!(reuse, TypedReuse::DistinctOutput);

    // Same-process alternated warm native measurements; each timed call
    // returns a completed native submission and includes ordinary API costs.
    let x = g.upload_typed(H::U8(&xs), &[count]).unwrap();
    let wanted: Vec<_> = xs
        .iter()
        .zip(&ys)
        .map(|(&a, &b)| a.wrapping_add(b))
        .collect();
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..17 {
        for i in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
            let strategy = [Strategy::LaneAtomic, Strategy::WordOwned][i];
            let time = std::time::Instant::now();
            let output = g
                .typed_arithmetic_strategy(A::Add, P::Wrapping, &x, &y, strategy)
                .unwrap();
            let elapsed = time.elapsed().as_nanos();
            if round >= 2 {
                samples[i].push(elapsed);
            }
            assert_eq!(g.download_typed(&output).unwrap(), V::U8(wanted.clone()));
        }
    }
    for i in 0..2 {
        samples[i].sort_unstable();
        let med = samples[i][7];
        let p95 = samples[i][14];
        println!("packed strategy {:?}, {count} scalars, 15 warm native calls median={med}ns p95={p95}ns raw={:?}",[Strategy::LaneAtomic,Strategy::WordOwned][i],samples[i]);
    }
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn native_extended_integer_widths_storage_math_cast_and_materialization() {
    let g = gpu();
    let mut cases = 0usize;
    macro_rules! width {
        ($ty:ty,$host:ident,$dtype:ident,$bits:expr) => {{
            let lo = <$ty>::MIN as i128;
            let hi = <$ty>::MAX as i128;
            let range = hi - lo + 1;
            let edges: [i128; 12] = [
                lo,
                lo + 1,
                lo + 2,
                (-1i128).clamp(lo, hi),
                0,
                1,
                2,
                7,
                hi / 2,
                hi - 2,
                hi - 1,
                hi,
            ];
            let edges: Vec<_> = edges.into_iter().map(|x| x.clamp(lo, hi)).collect();
            let mut pairs: Vec<_> = edges
                .iter()
                .flat_map(|&a| edges.iter().map(move |&b| (a, b)))
                .collect();
            let mut seed = 0x541ab77f6d09c3ffu64;
            for _ in 0..317 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let a = lo + i128::from(seed) % range;
                seed = seed.rotate_left(17) ^ 0x97efadb0f8e3bca1;
                let b = lo + i128::from(seed) % range;
                pairs.push((a, b));
            }
            for op in [A::Add, A::Sub, A::Mul, A::Div, A::Rem, A::Min, A::Max] {
                for policy in [P::Checked, P::Saturating, P::Wrapping] {
                    let mut valid = vec![];
                    let mut invalid = vec![];
                    let mut zero = vec![];
                    for &(a, b) in &pairs {
                        if b == 0 && matches!(op, A::Div | A::Rem) {
                            zero.push((a, b));
                            continue;
                        }
                        let v = match op {
                            A::Add => a + b,
                            A::Sub => a - b,
                            A::Mul => a * b,
                            A::Div => a / b,
                            A::Rem => a % b,
                            A::Min => a.min(b),
                            A::Max => a.max(b),
                        };
                        let v = match policy {
                            P::Checked if v < lo || v > hi => {
                                invalid.push((a, b));
                                continue;
                            }
                            P::Checked => v,
                            P::Saturating => v.clamp(lo, hi),
                            P::Wrapping => lo + (v - lo).rem_euclid(range),
                        };
                        valid.push((a, b, v));
                    }
                    let a: Vec<_> = valid.iter().map(|v| v.0 as $ty).collect();
                    let b: Vec<_> = valid.iter().map(|v| v.1 as $ty).collect();
                    let expected: Vec<_> = valid.iter().map(|v| v.2 as $ty).collect();
                    let x = g.upload_typed(H::$host(&a), &[a.len()]).unwrap();
                    let y = g.upload_typed(H::$host(&b), &[b.len()]).unwrap();
                    assert_eq!(
                        x.resident_bytes(),
                        (a.len() * ($bits / 8)).div_ceil(4) as u64 * 4
                    );
                    let out = g.typed_arithmetic(op, policy, &x, &y).unwrap();
                    assert_eq!(
                        g.download_typed(&out).unwrap(),
                        V::$host(expected),
                        "{:?} {op:?}/{policy:?}",
                        D::$dtype
                    );
                    for (bad, divzero) in [(&invalid, false), (&zero, true)] {
                        if bad.is_empty() {
                            continue;
                        }
                        let a: Vec<_> = bad.iter().map(|v| v.0 as $ty).collect();
                        let b: Vec<_> = bad.iter().map(|v| v.1 as $ty).collect();
                        let x = g.upload_typed(H::$host(&a), &[a.len()]).unwrap();
                        let y = g.upload_typed(H::$host(&b), &[b.len()]).unwrap();
                        let e = g.typed_arithmetic(op, policy, &x, &y).unwrap_err();
                        if divzero {
                            assert!(matches!(e, Error::TypedZeroDivisor));
                        } else {
                            assert!(matches!(e, Error::TypedIntegerOverflow));
                        }
                    }
                    cases += pairs.len();
                }
            }
            let values: Vec<_> = edges.iter().map(|&v| v as $ty).collect();
            let a = g
                .upload_typed(H::$host(&values), &[values.len(), 1])
                .unwrap();
            let b = g
                .upload_typed(H::$host(&values), &[1, values.len()])
                .unwrap();
            let cmp = g.typed_compare(C::Lt, &a, &b).unwrap();
            assert_eq!(
                g.download_typed(&cmp).unwrap(),
                V::Bool(
                    values
                        .iter()
                        .flat_map(|&a| values.iter().map(move |&b| a < b))
                        .collect()
                )
            );
            let left = g.upload_typed(H::$host(&[2, 3, 4, 5]), &[2, 2]).unwrap();
            let right = g.upload_typed(H::$host(&[1, 2, 3, 4]), &[2, 2]).unwrap();
            let out = g
                .typed_matmul(&left, &right, P::Checked, TypedReductionLimits::default())
                .unwrap();
            assert_eq!(
                g.download_typed(&out).unwrap(),
                V::$host(vec![11, 16, 19, 28])
            );
            let sum = g
                .typed_reduce_axes(
                    &out,
                    &[0, 1],
                    false,
                    R::Sum,
                    P::Checked,
                    TypedReductionLimits::default(),
                )
                .unwrap();
            assert_eq!(g.download_typed(&sum).unwrap(), V::$host(vec![74]));
            let ix = g.upload_typed(H::I64(&[1, 0]), &[2]).unwrap();
            let gathered = g
                .typed_gather_axis(&out, &ix, 0, TypedReductionLimits::default())
                .unwrap();
            assert_eq!(
                g.download_typed(&gathered).unwrap(),
                V::$host(vec![19, 28, 11, 16])
            );
            let wide = g.typed_cast_integer(&out, D::I64, P::Checked).unwrap();
            assert_eq!(
                g.download_typed(&wide).unwrap(),
                V::I64(vec![11, 16, 19, 28])
            );
            let roundtrip = g.typed_cast_integer(&wide, D::$dtype, P::Checked).unwrap();
            assert_eq!(
                g.download_typed(&roundtrip).unwrap(),
                V::$host(vec![11, 16, 19, 28])
            );
            let view = g.typed_permute(&out, &[1, 0]).unwrap();
            assert_eq!(
                g.download_typed(&view).unwrap(),
                V::$host(vec![11, 19, 16, 28])
            );
            let f = g.typed_cast_float(&out, D::F32, false).unwrap();
            assert_eq!(
                g.download_typed(&g.typed_cast_float(&f, D::$dtype, false).unwrap())
                    .unwrap(),
                V::$host(vec![11, 16, 19, 28])
            );
        }};
    }
    width!(i8, I8, I8, 8);
    width!(i16, I16, I16, 16);
    width!(u16, U16, U16, 16);
    width!(u32, U32, U32, 32);
    // Signed packed narrowing boundaries, sign extension, saturating and
    // wrapping conversions remain exact at all newly introduced widths.
    let raw = [
        -129i64, -128, -1, 0, 127, 128, 255, 256, 65535, 65536, 4294967295, 4294967296,
    ];
    let x = g.upload_typed(H::I64(&raw), &[raw.len()]).unwrap();
    for policy in [P::Saturating, P::Wrapping] {
        let out = g.typed_cast_integer(&x, D::I8, policy).unwrap();
        let gold: Vec<_> = raw
            .iter()
            .map(|&v| {
                if policy == P::Saturating {
                    v.clamp(i8::MIN as i64, i8::MAX as i64) as i8
                } else {
                    v as i8
                }
            })
            .collect();
        assert_eq!(g.download_typed(&out).unwrap(), V::I8(gold.clone()));
        let wide = g.typed_cast_integer(&out, D::I64, P::Checked).unwrap();
        assert_eq!(
            g.download_typed(&wide).unwrap(),
            V::I64(gold.iter().map(|&v| i64::from(v)).collect())
        );
    }
    assert!(matches!(
        g.typed_cast_integer(&x, D::I8, P::Checked),
        Err(Error::TypedIntegerOverflow)
    ));
    let a = g.upload_typed(H::I16(&[-32768, -1, 32767]), &[3]).unwrap();
    let f = g.typed_cast_float(&a, D::F32, false).unwrap();
    assert_eq!(
        g.download_typed(&f).unwrap(),
        V::F32Bits(vec![
            (-32768f32).to_bits(),
            (-1f32).to_bits(),
            32767f32.to_bits()
        ])
    );
    assert_eq!(
        g.download_typed(&g.typed_cast_float(&f, D::I16, false).unwrap())
            .unwrap(),
        V::I16(vec![-32768, -1, 32767])
    );
    let u = g.upload_typed(H::U32(&[u32::MAX]), &[]).unwrap();
    assert!(matches!(
        g.typed_cast_float(&u, D::F32, false),
        Err(Error::TypedIntegerOverflow)
    ));
    let f = g.typed_cast_float(&u, D::F64, false).unwrap();
    assert_eq!(
        g.download_typed(&g.typed_cast_float(&f, D::U32, false).unwrap())
            .unwrap(),
        V::U32(vec![u32::MAX])
    );
    let a = g.upload_typed(H::I16(&[32767, -32768, 0]), &[3]).unwrap();
    let b = g.upload_typed(H::I16(&[1]), &[]).unwrap();
    let (out, reuse) = g
        .typed_arithmetic_owned(A::Add, P::Wrapping, a, &b)
        .unwrap();
    assert_eq!(reuse, aixr_vulkan::TypedReuse::UniqueOwned);
    assert_eq!(
        g.download_typed(&out).unwrap(),
        V::I16(vec![-32768, -32767, 1])
    );
    assert_eq!(out.resident_bytes(), 8);
    println!("extended native integer widths I8/I16/U16/U32: {cases} arithmetic candidate comparisons; exact packed/word backing, compare, matrix/reduce/gather/cast and unique reuse");
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn consuming_unique_path_reduces_native_peak_tensor_allocations() {
    use aixr_vulkan::TypedReuse;
    let x = vec![31u8; 65_539];
    let y = vec![7u8; 65_539];
    let mut peaks = vec![];
    for reuse in [false, true] {
        let g = gpu();
        let a = g.upload_typed(H::U8(&x), &[x.len()]).unwrap();
        let b = g.upload_typed(H::U8(&y), &[y.len()]).unwrap();
        let alloc = a.allocation_bytes();
        let out = if reuse {
            let (z, evidence) = g
                .typed_arithmetic_owned(A::Add, P::Wrapping, a, &b)
                .unwrap();
            assert_eq!(evidence, TypedReuse::UniqueOwned);
            z
        } else {
            g.typed_arithmetic_strategy(
                A::Add,
                P::Wrapping,
                &a,
                &b,
                aixr_vulkan::TypedPackedStrategy::WordOwned,
            )
            .unwrap()
        };
        assert_eq!(g.download_typed(&out).unwrap(), V::U8(vec![38; x.len()]));
        let peak = g.memory_usage().tensor;
        peaks.push((peak.peak_live_allocations, peak.peak_live_bytes, alloc));
    }
    assert_eq!(peaks[0].0, peaks[1].0 + 1);
    assert_eq!(peaks[0].1 - peaks[1].1, peaks[1].2);
    println!("native consuming unique reuse: distinct {} tensor allocations/{}B vs unique {} allocations/{}B, exact allocation avoided={}B",peaks[0].0,peaks[0].1,peaks[1].0,peaks[1].1,peaks[1].2);
}
