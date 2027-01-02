//! Native direct packed attention numerical and transfer checks.
use aixr_precision::{CompactTensor, FloatFormat};
use aixr_vulkan::{
    AdapterKind, AdapterPolicy, AttentionMask, AttentionMaskLayout, AttentionOptions,
    AttentionShape, GpuCompactOperand, VulkanBackend,
};

fn values(t: &CompactTensor) -> Vec<f64> {
    let (f, bias) = match t.format() {
        FloatFormat::F16 => (10, 15),
        FloatFormat::Bf16 => (7, 127),
    };
    t.bits()
        .iter()
        .map(|&x| {
            let sign = if x & 0x8000 != 0 { -1. } else { 1. };
            let frac = f64::from(x & ((1 << f) - 1));
            let exp = i32::from((x & 0x7fff) >> f);
            if exp == 0 {
                sign * frac * 2f64.powi(1 - bias - f)
            } else {
                sign * (1. + frac * 2f64.powi(-f)) * 2f64.powi(exp - bias)
            }
        })
        .collect()
}
fn input(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 19 + seed * 13) % 127) as f32 - 63.) / 43.)
        .collect()
}
#[allow(clippy::too_many_arguments)]
fn oracle(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    s: AttentionShape,
    kv: usize,
    causal: bool,
    mask: &[bool],
    per: bool,
) -> Vec<f64> {
    let mut out = vec![0.; s.batches * s.query_rows * s.value_width];
    let scale = f64::from((1. / (s.head_width as f64).sqrt()) as f32);
    for b in 0..s.batches {
        for i in 0..s.query_rows {
            let kb = b / (s.batches / kv);
            let logits: Vec<_> = (0..s.key_rows)
                .filter(|&j| {
                    (!causal || j <= i)
                        && mask[(if per { b * s.query_rows + i } else { i }) * s.key_rows + j]
                })
                .map(|j| {
                    let dot = (0..s.head_width)
                        .map(|d| {
                            q[(b * s.query_rows + i) * s.head_width + d]
                                * k[(kb * s.key_rows + j) * s.head_width + d]
                        })
                        .sum::<f64>()
                        * scale;
                    (j, dot)
                })
                .collect();
            if logits.is_empty() {
                continue;
            }
            let max = logits.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
            let denom: f64 = logits.iter().map(|x| (x.1 - max).exp()).sum();
            for c in 0..s.value_width {
                out[(b * s.query_rows + i) * s.value_width + c] = logits
                    .iter()
                    .map(|&(j, x)| {
                        (x - max).exp() * v[(kb * s.key_rows + j) * s.value_width + c] / denom
                    })
                    .sum();
            }
        }
    }
    out
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn direct_packed_attention_matches_f64_without_tensor_transfers() {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(0);
    let gpu = VulkanBackend::new(
        index,
        if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
            AdapterPolicy::PhysicalGpuOnly
        } else {
            AdapterPolicy::AnyVulkan
        },
    )
    .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let mut checked = 0;
    for (bh, kv, m, n, d, w) in [
        (1, 1, 1, 1, 1, 1),
        (4, 2, 3, 5, 7, 3),
        (6, 2, 4, 7, 65, 67),
        (2, 1, 2, 0, 3, 5),
    ] {
        let shape = AttentionShape {
            batches: bh,
            query_rows: m,
            key_rows: n,
            head_width: d,
            value_width: w,
        };
        let qdata = input(bh * m * d, 1);
        let kdata = input(kv * n * d, 2);
        let vdata = input(kv * n * w, 3);
        let short = if d > 64 {
            FloatFormat::Bf16
        } else {
            FloatFormat::F16
        };
        let other = if d > 64 {
            FloatFormat::F16
        } else {
            FloatFormat::Bf16
        };
        let q = CompactTensor::from_f32(short, &[bh * m, d], &qdata).unwrap();
        let k = CompactTensor::from_f32(other, &[kv * n, d], &kdata).unwrap();
        let v = CompactTensor::from_f32(short, &[kv * n, w], &vdata).unwrap();
        let dq = gpu.upload_compact_tensor(&q).unwrap();
        let dk = gpu.upload_compact_tensor(&k).unwrap();
        let dv = gpu.upload_compact_tensor(&v).unwrap();
        let f32v = gpu.upload(&vdata).unwrap();
        let f32q = gpu.upload(&qdata).unwrap();
        for (causal, per, masked) in [
            (false, false, false),
            (false, false, true),
            (true, true, true),
        ] {
            let mask = (0..if per { bh * m * n } else { m * n })
                .map(|i| !masked || (i % 5 != 0 && i >= n))
                .collect::<Vec<_>>();
            let gm = gpu.upload_attention_mask(&mask).unwrap();
            let options = AttentionOptions {
                causal,
                mask: masked.then_some(AttentionMask {
                    buffer: &gm,
                    layout: if per {
                        AttentionMaskLayout::PerBatch
                    } else {
                        AttentionMaskLayout::Shared
                    },
                }),
                scale: None,
            };
            for (qo, vo, qref, vref) in [
                (
                    GpuCompactOperand::Compact(&dq),
                    GpuCompactOperand::Compact(&dv),
                    values(&q),
                    values(&v),
                ),
                (
                    GpuCompactOperand::F32(&f32q),
                    GpuCompactOperand::F32(&f32v),
                    qdata.iter().map(|&x| f64::from(x)).collect(),
                    vdata.iter().map(|&x| f64::from(x)).collect(),
                ),
            ] {
                let before = gpu.stats();
                let out = gpu
                    .compact_attention_buffers(
                        qo,
                        GpuCompactOperand::Compact(&dk),
                        vo,
                        shape,
                        kv,
                        options,
                    )
                    .unwrap();
                let after = gpu.stats();
                assert_eq!(after.dispatches - before.dispatches, 1);
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                assert_eq!(after.download_bytes, before.download_bytes);
                assert_eq!(
                    after.parameter_upload_bytes - before.parameter_upload_bytes,
                    32
                );
                let got = gpu.download(&out).unwrap();
                let expect = oracle(&qref, &values(&k), &vref, shape, kv, causal, &mask, per);
                assert_eq!(got.len(), expect.len());
                for (a, b) in got.into_iter().zip(expect) {
                    assert!(
                        (f64::from(a) - b).abs() < 3e-5 + 3e-5 * b.abs(),
                        "{a} != {b}"
                    );
                    checked += 1;
                }
            }
            assert!(gpu
                .compact_attention_buffers(
                    GpuCompactOperand::Compact(&dq),
                    GpuCompactOperand::Compact(&dk),
                    GpuCompactOperand::Compact(&dv),
                    shape,
                    bh + 1,
                    options
                )
                .is_err());
        }
    }
    println!(
        "software or physical adapter {:?}: {checked} F64 scalar comparisons",
        gpu.info().kind
    );
}

#[allow(clippy::too_many_arguments)]
fn backward_reference(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    dy: &[f64],
    s: AttentionShape,
    kv: usize,
    causal: bool,
    mask: &[bool],
) -> [Vec<f64>; 3] {
    let mut dq = vec![0.; q.len()];
    let mut dk = vec![0.; k.len()];
    let mut dv = vec![0.; v.len()];
    let scale = f64::from((1. / (s.head_width as f64).sqrt()) as f32);
    for b in 0..s.batches {
        for i in 0..s.query_rows {
            let qi = b * s.query_rows + i;
            let allowed = (0..s.key_rows)
                .filter(|&j| (!causal || j <= i) && mask[qi * s.key_rows + j])
                .collect::<Vec<_>>();
            let krow = |j: usize| (b / (s.batches / kv)) * s.key_rows + j;
            if allowed.is_empty() {
                continue;
            }
            let logits = allowed
                .iter()
                .map(|&j| {
                    scale
                        * (0..s.head_width)
                            .map(|d| q[qi * s.head_width + d] * k[krow(j) * s.head_width + d])
                            .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let den = logits.iter().map(|&x| (x - max).exp()).sum::<f64>();
            let probs = logits
                .iter()
                .map(|&x| (x - max).exp() / den)
                .collect::<Vec<_>>();
            let dp = allowed
                .iter()
                .map(|&j| {
                    (0..s.value_width)
                        .map(|c| dy[qi * s.value_width + c] * v[krow(j) * s.value_width + c])
                        .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let delta = probs.iter().zip(&dp).map(|(a, b)| a * b).sum::<f64>();
            for ((&j, &p), &g) in allowed.iter().zip(&probs).zip(&dp) {
                let r = krow(j);
                for d in 0..s.head_width {
                    dq[qi * s.head_width + d] += scale * p * (g - delta) * k[r * s.head_width + d];
                    dk[r * s.head_width + d] += scale * p * (g - delta) * q[qi * s.head_width + d];
                }
                for c in 0..s.value_width {
                    dv[r * s.value_width + c] += p * dy[qi * s.value_width + c];
                }
            }
        }
    }
    [dq, dk, dv]
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn native_backward_gqa_packed_and_dense_with_bounded_scratch() {
    use aixr_vulkan::AttentionBackwardLimits;
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let mut checked = 0;
    for (b, kv, m, n, d, w) in [
        (4, 2, 3, 5, 7, 3),
        (2, 1, 5, 3, 13, 5),
        (2, 1, 0, 3, 2, 1),
        (2, 1, 3, 0, 2, 1),
    ] {
        let s = AttentionShape {
            batches: b,
            query_rows: m,
            key_rows: n,
            head_width: d,
            value_width: w,
        };
        let q = input(b * m * d, 1);
        let k = input(kv * n * d, 2);
        let v = input(kv * n * w, 3);
        let dy = input(b * m * w, 4);
        let cq = CompactTensor::from_f32(FloatFormat::F16, &[b * m, d], &q).unwrap();
        let ck = CompactTensor::from_f32(FloatFormat::Bf16, &[kv * n, d], &k).unwrap();
        let cv = CompactTensor::from_f32(FloatFormat::Bf16, &[kv * n, w], &v).unwrap();
        let gq = gpu.upload_compact_tensor(&cq).unwrap();
        let gk = gpu.upload_compact_tensor(&ck).unwrap();
        let gv = gpu.upload_compact_tensor(&cv).unwrap();
        let fq = gpu.upload(&q).unwrap();
        let fk = gpu.upload(&k).unwrap();
        let fv = gpu.upload(&v).unwrap();
        let go = gpu.upload(&dy).unwrap();
        let mask = (0..b * m * n)
            .map(|i| i >= n && i % 3 != 0)
            .collect::<Vec<_>>();
        let gm = gpu.upload_attention_mask(&mask).unwrap();
        let opts = AttentionOptions {
            causal: true,
            mask: Some(AttentionMask {
                buffer: &gm,
                layout: AttentionMaskLayout::PerBatch,
            }),
            scale: None,
        };
        let limits = AttentionBackwardLimits {
            max_work_terms: 10_000_000,
            max_scratch_bytes: 12 * b as u64 * m as u64,
        };
        let to64 = |x: &[f32]| x.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        for (qa, ka, va, qr, kr, vr) in [
            (
                GpuCompactOperand::Compact(&gq),
                GpuCompactOperand::Compact(&gk),
                GpuCompactOperand::Compact(&gv),
                values(&cq),
                values(&ck),
                values(&cv),
            ),
            (
                GpuCompactOperand::F32(&fq),
                GpuCompactOperand::F32(&fk),
                GpuCompactOperand::F32(&fv),
                to64(&q),
                to64(&k),
                to64(&v),
            ),
            (
                GpuCompactOperand::F32(&fq),
                GpuCompactOperand::Compact(&gk),
                GpuCompactOperand::Compact(&gv),
                to64(&q),
                values(&ck),
                values(&cv),
            ),
        ] {
            let before = gpu.stats();
            let a = gpu
                .attention_backward_buffers(qa, ka, va, &go, s, kv, opts, limits)
                .unwrap();
            let after = gpu.stats();
            assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
            assert_eq!(
                after.download_bytes - before.download_bytes,
                after.validation_download_bytes - before.validation_download_bytes
            );
            assert_eq!(a.scratch_bytes, 12 * (b * m) as u64);
            let expected = backward_reference(&qr, &kr, &vr, &to64(&dy), s, kv, true, &mask);
            for (buf, reference) in [&a.dq, &a.dk, &a.dv].into_iter().zip(expected) {
                let result = gpu.download(buf).unwrap();
                assert_eq!(result.len(), reference.len());
                for (&x, y) in result.iter().zip(reference) {
                    assert!(
                        (f64::from(x) - y).abs() < 4e-5 + 4e-5 * y.abs(),
                        "{x} != {y}"
                    );
                    checked += 1;
                }
            }
            if m > 0 {
                let before = gpu.stats();
                assert!(gpu
                    .attention_backward_buffers(
                        qa,
                        ka,
                        va,
                        &go,
                        s,
                        kv,
                        opts,
                        AttentionBackwardLimits {
                            max_scratch_bytes: 0,
                            ..limits
                        }
                    )
                    .is_err());
                assert_eq!(gpu.stats(), before);
            }
        }
    }
    println!("{checked} GPU backward F64 scalar comparisons");
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn checked_compact_and_typed_aliases_have_exact_payloads() {
    use aixr_vulkan::{TypedHostData, TypedValues};
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    let raw = [0x00000001, 0x80000000, 0x7fc01234];
    let typed = gpu
        .upload_typed(TypedHostData::F32Bits(&raw), &[3])
        .unwrap();
    let before = gpu.stats();
    let buffer = gpu.typed_f32_buffer(&typed).unwrap();
    let reshaped = gpu.typed_f32_from_buffer(&buffer, &[1, 3]).unwrap();
    assert!(reshaped.shares_storage(&typed));
    assert_eq!(before, gpu.stats());
    assert!(gpu.typed_f32_from_buffer(&buffer, &[2, 2]).is_err());
    match gpu.download_typed(&reshaped).unwrap() {
        TypedValues::F32Bits(bits) => assert_eq!(bits, raw),
        _ => panic!("wrong dtype"),
    }
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        let bits = vec![0x8000, 0x3c00, 0x3f80];
        let host = CompactTensor::from_bits(format, &[3], bits.clone()).unwrap();
        let compact = gpu.upload_compact_tensor(&host).unwrap();
        let before = gpu.stats();
        let r = gpu.compact_reshape(&compact, &[1, 3]).unwrap();
        assert!(r.shares_storage(&compact));
        assert_eq!(before, gpu.stats());
        assert!(gpu.compact_reshape(&compact, &[2, 2]).is_err());
        let copy = gpu.copy_compact_tensor(&r).unwrap();
        assert!(!copy.shares_storage(&r));
        let read = gpu.download_compact_tensor(&copy).unwrap();
        assert_eq!(read.bits(), bits);
        assert_eq!(read.shape(), &[1, 3]);
    }
}
