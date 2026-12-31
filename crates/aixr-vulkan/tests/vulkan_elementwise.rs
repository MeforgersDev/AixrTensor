//! Actual native Vulkan F32 comparison, min/max, SiLU and clamp.
use aixr_core::{ops, Tensor};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, BinaryOp, Error, UnaryOp, VulkanBackend,
};
fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let dev = &devices[index];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, dev.uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "native adapter {} {:?} uuid={:02x?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().uuid
    );
    gpu
}
fn bit_category(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "index {i} expected NaN, got {a}");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "index {i}: {a} vs {e}");
        }
    }
}
fn tensor(values: &[f32]) -> Tensor {
    Tensor::from_f32(values.to_vec(), &[values.len()]).unwrap()
}
fn edge_values() -> Vec<f32> {
    [
        0, 0x80000000, 1, 2, 3, 0x80000001, 0x80000003, 0x007fffff, 0x807fffff, 0x00800000,
        0x80800000, 0x00ffffff, 0x80ffffff, 0x01000000, 0x81000000, 0x3f800000, 0xbf800000,
        0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00001, 0xffc12345, 0x7f800001,
    ]
    .into_iter()
    .map(f32::from_bits)
    .collect()
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn max_min_and_ordered_masks_edge_cross_product_matches_core() {
    let gpu = backend();
    let edges = edge_values();
    let mut a = vec![];
    let mut b = vec![];
    for &x in &edges {
        for &y in &edges {
            a.push(x);
            b.push(y);
        }
    }
    let ag = gpu.upload(&a).unwrap();
    let bg = gpu.upload(&b).unwrap();
    let at = tensor(&a);
    let bt = tensor(&b);
    for (op, expected) in [
        (BinaryOp::Maximum, ops::maximum(&at, &bt).unwrap()),
        (BinaryOp::Minimum, ops::minimum(&at, &bt).unwrap()),
        (BinaryOp::Equal, ops::equal(&at, &bt).unwrap()),
        (BinaryOp::Greater, ops::greater(&at, &bt).unwrap()),
    ] {
        let output = gpu.binary_buffers(op, &ag, &bg).unwrap();
        let actual = gpu.download(&output).unwrap();
        bit_category(&actual, &expected.to_vec_f32().unwrap());
    }
    assert_eq!(
        gpu.binary(BinaryOp::Maximum, &[-0., 0.], &[0., -0.])
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        [0, 0]
    );
    assert_eq!(
        gpu.binary(BinaryOp::Minimum, &[-0., 0.], &[0., -0.])
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        [0x80000000; 2]
    );
    assert_eq!(
        gpu.binary(BinaryOp::Equal, &[-0., f32::NAN], &[0., f32::NAN])
            .unwrap(),
        [1., 0.]
    );
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn silu_stable_nonfinite_signed_zero_and_tiny_values() {
    let gpu = backend();
    let mut values = edge_values();
    values.extend([
        -1000., -105., -100., -80., -40., -10., -3., -1., -0.01, 0.01, 1., 3., 10., 40., 80., 100.,
        1000.,
    ]);
    values.extend((0..1027).map(|i| (i as f32 - 513.) / 32.));
    let input = gpu.upload(&values).unwrap();
    let actual = gpu
        .download(&gpu.unary_buffer(UnaryOp::Silu, &input).unwrap())
        .unwrap();
    let expected = ops::silu(&tensor(&values)).unwrap().to_vec_f32().unwrap();
    for (i, ((&x, &a), &e)) in values.iter().zip(&actual).zip(&expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "index {i}: expected NaN");
        } else if e.is_infinite() || e == 0. || x.to_bits() & 0x7fffffff < 0x01000000 {
            assert_eq!(a.to_bits(), e.to_bits(), "index {i}, x={x}: {a} vs {e}");
        } else {
            let err = (f64::from(a) - f64::from(e)).abs();
            assert!(
                a.is_finite() && err <= 2e-7 + 4e-6 * f64::from(e).abs(),
                "index {i}, x={x}: {a} vs {e}, err {err}"
            );
            if a != 0. {
                assert_eq!(a.is_sign_negative(), e.is_sign_negative());
            }
        }
    }
    let relu = gpu
        .download(&gpu.unary_buffer(UnaryOp::Relu, &input).unwrap())
        .unwrap();
    bit_category(
        &relu,
        &ops::relu(&tensor(&values)).unwrap().to_vec_f32().unwrap(),
    );
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn clamp_f64_bounds_rounding_infinities_and_signed_zero() {
    let gpu = backend();
    let mut values = edge_values();
    values.extend([-7., -1.1, -0.5, 0.2, 1.0, 1.1, 7.]);
    let input = gpu.upload(&values).unwrap();
    let cpu = tensor(&values);
    for (lo, hi) in [
        (-1.1, 1.1),
        (-0., 0.),
        (0., -0.),
        (-0., -0.),
        (0., 0.),
        (f64::NEG_INFINITY, f64::INFINITY),
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
        (f64::from(f32::from_bits(1)), f64::from(f32::from_bits(3))),
        (1e39, 1e40),
        (-1e40, -1e39),
        (0.1, 0.100000001),
    ] {
        let actual = gpu
            .download(&gpu.clamp_buffer(&input, lo, hi).unwrap())
            .unwrap();
        let expected = ops::clamp(&cpu, lo, hi).unwrap().to_vec_f32().unwrap();
        bit_category(&actual, &expected);
    }
    let before = gpu.stats();
    let tiny_reversed = (1.0000000001, 1.0);
    for (lo, hi) in [(f64::NAN, 1.), (-1., f64::NAN), (2., 1.), tiny_reversed] {
        assert!(matches!(
            gpu.clamp_buffer(&input, lo, hi),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            gpu.clamp(&[], lo, hi),
            Err(Error::InvalidShape(_))
        ));
    }
    assert_eq!(before, gpu.stats());
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn resident_chain_no_intermediate_transfer_and_shape_errors() {
    let gpu = backend();
    let a = gpu.upload(&[-3., -1., 0., 2., 5.]).unwrap();
    let b = gpu.upload(&[-2., 2., 1., 1., 4.]).unwrap();
    let before = gpu.stats();
    let max = gpu.binary_buffers(BinaryOp::Maximum, &a, &b).unwrap();
    let clamp = gpu.clamp_buffer(&max, -1., 2.).unwrap();
    let mask = gpu.binary_buffers(BinaryOp::Greater, &clamp, &a).unwrap();
    let silu = gpu.unary_buffer(UnaryOp::Silu, &mask).unwrap();
    let after = gpu.stats();
    assert_eq!(after.dispatches - before.dispatches, 4);
    assert_eq!(
        after.parameter_upload_bytes - before.parameter_upload_bytes,
        64
    );
    assert_eq!(after.download_bytes, before.download_bytes);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    let output = gpu.download(&silu).unwrap();
    let v = 1f32 / (1. + (-1f32).exp());
    for (&x, &e) in output.iter().zip([v, v, v, 0., 0.].iter()) {
        assert!((x - e).abs() < 1e-6);
    }
    let empty = gpu.upload(&[]).unwrap();
    assert!(gpu.clamp_buffer(&empty, 0., 1.).unwrap().is_empty());
    assert!(gpu.unary_buffer(UnaryOp::Silu, &empty).unwrap().is_empty());
    assert!(gpu
        .binary_buffers(BinaryOp::Equal, &empty, &empty)
        .unwrap()
        .is_empty());
    assert!(matches!(
        gpu.binary_buffers(BinaryOp::Greater, &a, &empty),
        Err(Error::InvalidShape(_))
    ));
    let other = backend();
    assert!(matches!(
        other.clamp_buffer(&a, 0., 1.),
        Err(Error::ForeignBuffer)
    ));
}
