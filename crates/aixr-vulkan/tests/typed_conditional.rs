use aixr_vulkan::{
    enumerate_devices, AdapterPolicy, TypedCompare as C, TypedHostData as H, TypedValues as V,
    VulkanBackend,
};
fn backend() -> VulkanBackend {
    let d = enumerate_devices().unwrap().remove(0);
    VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap()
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
