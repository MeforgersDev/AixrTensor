use aixr_vulkan::*;

fn open() -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(devices[index].kind, AdapterKind::SoftwareCpu);
    }
    VulkanBackend::new_expected_uuid(index, devices[index].uuid, AdapterPolicy::AnyVulkan).unwrap()
}
fn oracle(bits: &[u32], shape: &[usize], axis: usize, desc: bool) -> Vec<u32> {
    let n = shape[axis];
    let stride = shape[axis + 1..].iter().product::<usize>();
    let outer = shape[..axis].iter().product::<usize>();
    let mut result = vec![0; bits.len()];
    for o in 0..outer {
        for s in 0..stride {
            let base = o * n * stride + s;
            let mut ordered: Vec<_> = (0..n).collect();
            ordered.sort_by(|a, b| {
                let left = f32::from_bits(bits[base + a * stride]);
                let right = f32::from_bits(bits[base + b * stride]);
                match (left.is_nan(), right.is_nan()) {
                    (true, true) => a.cmp(b),
                    (true, false) => std::cmp::Ordering::Greater,
                    (false, true) => std::cmp::Ordering::Less,
                    _ => if desc {
                        right.total_cmp(&left)
                    } else {
                        left.total_cmp(&right)
                    }
                    .then(a.cmp(b)),
                }
            });
            for (j, i) in ordered.iter().enumerate() {
                result[base + j * stride] = *i as u32;
            }
        }
    }
    result
}

#[test]
#[ignore = "actual native Vulkan"]
fn actual_stable_axis_argsort_native_ragged_nan_zero_inf() {
    let backend = open();
    let specials = [
        0u32, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc10005, 1, 0x80000001,
    ];
    let mut cases = 0;
    let mut exact = 0;
    for shape in [
        vec![0],
        vec![1],
        vec![3, 0, 5],
        vec![2, 1, 3],
        vec![3, 17],
        vec![2, 5, 7],
        vec![65, 3],
        vec![2, 129, 3],
        vec![4097],
        vec![7, 33, 5, 2],
    ] {
        let n = shape.iter().product();
        let bits = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    specials[i % specials.len()]
                } else {
                    (((i * 17 % 23) as i32 - 11) as f32 * 0.25).to_bits()
                }
            })
            .collect::<Vec<_>>();
        let input = backend
            .upload_typed(TypedHostData::F32Bits(&bits), &shape)
            .unwrap();
        for axis in 0..shape.len() {
            for desc in [false, true] {
                let expected = oracle(&bits, &shape, axis, desc);
                let before = backend.stats();
                let got = backend
                    .f32_argsort(&input, axis, desc, (n * 4) as u64)
                    .unwrap();
                let after = backend.stats();
                assert_eq!(after.download_bytes, before.download_bytes);
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                assert_eq!(
                    after.dispatches - before.dispatches,
                    if n == 0 {
                        0
                    } else {
                        1 + got.plan.merge_passes as u64
                    }
                );
                assert_eq!(
                    got.plan.scratch_bytes,
                    if n == 0 || shape[axis] <= 1 {
                        0
                    } else {
                        (n * 4) as u64
                    }
                );
                assert_eq!(got.indices.shape(), shape);
                assert_eq!(
                    backend.download_typed(&got.indices).unwrap(),
                    TypedValues::U32(expected)
                );
                cases += 1;
                exact += n;
            }
        }
    }
    println!("actual stable arbitrary-axis argsort {cases} cases {exact} exact U32 indices; no host sort or data readback");
}

#[test]
#[ignore = "actual native Vulkan"]
fn actual_argsort_preflight_rejections_no_submissions() {
    let backend = open();
    let other = open();
    let x = backend
        .upload_typed(TypedHostData::F32Bits(&[0, 0, 0]), &[3])
        .unwrap();
    let y = backend
        .upload_typed(TypedHostData::U32(&[1, 2, 3]), &[3])
        .unwrap();
    let z = other
        .upload_typed(TypedHostData::F32Bits(&[0, 0, 0]), &[3])
        .unwrap();
    let before = backend.stats();
    assert!(backend.f32_argsort(&x, 1, false, 100).is_err());
    assert!(backend.f32_argsort(&x, 0, false, 11).is_err());
    assert!(backend.f32_argsort(&y, 0, false, 100).is_err());
    assert!(backend.f32_argsort(&z, 0, false, 100).is_err());
    assert_eq!(before, backend.stats());
}
