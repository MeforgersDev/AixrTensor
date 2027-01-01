use aixr_precision::{FloatClass, FloatFormat};
use aixr_vulkan::{AdapterPolicy, VulkanBackend};
#[test]
#[ignore = "requires actual Vulkan compute device"]
fn exhaustive_finite_compact_roundtrip_and_boundaries() {
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(0, |s| s.parse().unwrap());
    let gpu = VulkanBackend::new(index, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let mut total = 0;
    for fmt in [FloatFormat::F16, FloatFormat::Bf16] {
        let vals = (0..=u16::MAX)
            .filter(|&b| {
                let c = fmt.classify(b);
                !matches!(
                    c,
                    FloatClass::Infinite | FloatClass::QuietNan | FloatClass::SignalingNan
                ) && !(fmt == FloatFormat::Bf16 && c == FloatClass::Subnormal)
            })
            .map(|b| fmt.decode_f32(b))
            .collect::<Vec<_>>();
        for chunk in vals.chunks(1023) {
            let source = gpu.upload(chunk).unwrap();
            let before = gpu.stats();
            let compact = gpu.compact_from_f32(&source, &[chunk.len()], fmt).unwrap();
            let out = gpu.f32_from_compact(&compact).unwrap();
            assert_eq!(gpu.stats().tensor_upload_bytes, before.tensor_upload_bytes);
            assert_eq!(
                compact.packed_word_bytes(),
                chunk.len().div_ceil(2) as u64 * 4
            );
            let observed = gpu.download(&out).unwrap();
            assert!(observed
                .iter()
                .zip(chunk)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            total += chunk.len();
        }
        let vals = (0..1025)
            .map(|i| ((i * 13 % 257) as f32 - 128.) / 37.)
            .collect::<Vec<_>>();
        let packed = gpu
            .compact_from_f32(&gpu.upload(&vals).unwrap(), &[vals.len()], fmt)
            .unwrap();
        let read = gpu
            .download(&gpu.f32_from_compact(&packed).unwrap())
            .unwrap();
        for (r, v) in read.iter().zip(vals) {
            assert_eq!(r.to_bits(), fmt.decode_f32(fmt.encode_f32(v)).to_bits());
            total += 1;
        }
    }
    assert!(gpu
        .compact_from_f32(&gpu.upload(&[1e10]).unwrap(), &[1], FloatFormat::F16)
        .is_err());
    assert!(gpu
        .compact_from_f32(&gpu.upload(&[1e-40]).unwrap(), &[1], FloatFormat::Bf16)
        .is_err());
    assert!(gpu
        .compact_from_f32(&gpu.upload(&[1.]).unwrap(), &[2], FloatFormat::F16)
        .is_err());
    eprintln!("native compact cast exact roundtrip and RNE reference words={total}");
}
