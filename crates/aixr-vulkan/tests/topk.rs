use aixr_vulkan::*;
use std::cmp::Ordering;
fn backend() -> VulkanBackend {
    let adapters = enumerate_devices().unwrap();
    let device = &adapters[0];
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(device.kind, AdapterKind::SoftwareCpu);
    }
    VulkanBackend::new_expected_uuid(0, device.uuid, AdapterPolicy::AnyVulkan).unwrap()
}
fn oracle<T: Copy>(
    x: &[T],
    shape: &[usize],
    axis: usize,
    k: usize,
    largest: bool,
    cmp: impl Fn(T, T, bool) -> Ordering,
) -> (Vec<T>, Vec<i64>) {
    let n = shape[axis];
    let stride = shape[axis + 1..].iter().product::<usize>();
    let o = shape[..axis].iter().product::<usize>();
    let mut pairs = vec![];
    for row in 0..o {
        let mut per = vec![];
        for inner in 0..stride {
            let base = row * n * stride + inner;
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by(|a, b| {
                cmp(x[base + a * stride], x[base + b * stride], largest).then(a.cmp(b))
            });
            per.push(order);
        }
        let mut ranks = per.iter().map(|order| order.iter()).collect::<Vec<_>>();
        for _ in 0..k {
            for (inner, rank) in ranks.iter_mut().enumerate() {
                let idx = *rank.next().expect("oracle top-k bound");
                pairs.push((x[row * n * stride + idx * stride + inner], idx as i64));
            }
        }
    }
    pairs.into_iter().unzip()
}
fn float_cmp(a: f64, b: f64, largest: bool) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => {
            if largest {
                b.partial_cmp(&a).unwrap()
            } else {
                a.partial_cmp(&b).unwrap()
            }
        }
    }
}
#[test]
#[ignore = "actual Vulkan ICD"]
fn all_numeric_types_stable_native_topk() {
    let gpu = backend();
    let mut cases = 0;
    let mut scalars = 0;
    macro_rules! check {
        ($values:expr,$variant:ident,$cmp:expr,$shape:expr) => {{
            let data = $values;
            let shape = $shape;
            let input = gpu
                .upload_typed(TypedHostData::$variant(&data), &shape)
                .unwrap();
            for axis in 0..shape.len() {
                for k in [1, shape[axis].min(3), shape[axis]] {
                    for largest in [false, true] {
                        let (vals, ids) = oracle(&data, &shape, axis, k, largest, $cmp);
                        let before = gpu.stats();
                        let actual = gpu.typed_topk(&input, axis, k, largest, 1 << 20).unwrap();
                        let after = gpu.stats();
                        assert_eq!(before.tensor_upload_bytes, after.tensor_upload_bytes);
                        assert_eq!(before.download_bytes, after.download_bytes);
                        let mut out = shape.to_vec();
                        out[axis] = k;
                        assert_eq!(actual.values.shape(), out);
                        assert_eq!(actual.indices.shape(), out);
                        assert_eq!(
                            gpu.download_typed(&actual.values).unwrap(),
                            TypedValues::$variant(vals)
                        );
                        assert_eq!(
                            gpu.download_typed(&actual.indices).unwrap(),
                            TypedValues::I64(ids)
                        );
                        cases += 1;
                        scalars += out.iter().product::<usize>() * 2;
                    }
                }
            }
        }};
    }
    macro_rules! integers {
        ($t:ty,$variant:ident) => {{
            let values = (0..30)
                .map(|i| match i % 7 {
                    0 => <$t>::MIN,
                    1 => <$t>::MAX,
                    2 => 0,
                    3 => 1,
                    _ => (i * 11 % 31) as $t,
                })
                .collect::<Vec<$t>>();
            check!(
                values,
                $variant,
                |a: $t, b: $t, largest| if largest { b.cmp(&a) } else { a.cmp(&b) },
                [2, 5, 3]
            );
        }};
    }
    integers!(i8, I8);
    integers!(u8, U8);
    integers!(i16, I16);
    integers!(u16, U16);
    integers!(i32, I32);
    integers!(u32, U32);
    integers!(i64, I64);
    integers!(u64, U64);
    let bits32 = [
        0u32, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00001, 0xffc10005, 1, 0x80000001,
    ];
    check!(
        (0..30).map(|i| bits32[i % 8]).collect::<Vec<_>>(),
        F32Bits,
        |a, b, l| float_cmp(
            f64::from(f32::from_bits(a)),
            f64::from(f32::from_bits(b)),
            l
        ),
        [2, 5, 3]
    );
    let bits64 = [
        0u64,
        0x8000000000000000,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7ff8000000000001,
        0xfff8000000000011,
        1,
        0x8000000000000001,
    ];
    check!(
        (0..30).map(|i| bits64[i % 8]).collect::<Vec<_>>(),
        F64Bits,
        |a, b, l| float_cmp(f64::from_bits(a), f64::from_bits(b), l),
        [2, 5, 3]
    );
    let empty = gpu
        .upload_typed(TypedHostData::F32Bits(&[]), &[0, 5, 3])
        .unwrap();
    let before = gpu.stats();
    let out = gpu.typed_topk(&empty, 1, 2, true, 0).unwrap();
    assert_eq!(out.values.shape(), [0, 2, 3]);
    assert_eq!(before, gpu.stats());
    let x = gpu
        .upload_typed(TypedHostData::I64(&[i64::MAX, i64::MIN, 1]), &[3])
        .unwrap();
    let before = gpu.stats();
    assert!(gpu.typed_topk(&x, 0, 0, true, 1024).is_err());
    assert!(gpu.typed_topk(&x, 0, 4, true, 1024).is_err());
    assert!(gpu.typed_topk(&x, 0, 1, true, 23).is_err());
    assert_eq!(before, gpu.stats());
    println!("Native numeric TopK: {cases} cases, {scalars} exact value/index scalars");
}
