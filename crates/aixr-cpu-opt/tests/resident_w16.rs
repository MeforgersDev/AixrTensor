use aixr_core::DType;
use aixr_cpu_opt::{
    CompressedLeft, KernelPolicy, ResidentAlgorithm, ResidentCompressedRhs, ResidentRhs,
    ResidentTuneConfig, ResidentTuner,
};
use aixr_precision::FloatFormat;
use aixr_quant::{Granularity, PackedWeights, QuantFormat};

fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((x >> 33) % 4097) as f64 / 1024. - 2.
        })
        .collect()
}
fn bytes(values: &[f64], dt: DType) -> Vec<u8> {
    match dt {
        DType::F32 => values
            .iter()
            .flat_map(|x| (*x as f32).to_le_bytes())
            .collect(),
        DType::F64 => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn oracle(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, dt: DType) -> Vec<u8> {
    let mut result = Vec::new();
    for row in 0..m {
        for col in 0..n {
            match dt {
                DType::F32 => {
                    let mut accum = 0f32;
                    for p in 0..k {
                        accum += a[row * k + p] as f32 * b[p * n + col] as f32;
                    }
                    result.extend_from_slice(&accum.to_le_bytes());
                }
                DType::F64 => {
                    let mut accum = 0f64;
                    for p in 0..k {
                        accum += a[row * k + p] * b[p * n + col];
                    }
                    result.extend_from_slice(&accum.to_le_bytes());
                }
            }
        }
    }
    result
}

#[test]
fn blocked_every_tile_boundary_and_panel_preserves_native_order() {
    let mut outputs = 0;
    for dt in [DType::F32, DType::F64] {
        for policy in [KernelPolicy::Auto, KernelPolicy::Scalar] {
            for (m, k, n) in [
                (1, 1, 1),
                (0, 7, 8),
                (3, 0, 19),
                (4, 13, 0),
                (7, 65, 19),
                (9, 129, 17),
                (5, 32, 8),
                (6, 7, 4),
            ] {
                let a = values(m * k, 5);
                let b = values(k * n, 7);
                let expected = oracle(&a, &b, m, k, n, dt);
                let lhs = bytes(&a, dt);
                let rhs = ResidentRhs::new(dt, k, n, b.iter().copied(), 1 << 20, policy).unwrap();
                for block_k in [1, 3, 32, 64, 127, 256] {
                    for tile in [1, 3, 7, 13, 32, 127, m * n + 1] {
                        for start in (0..m * n).step_by(tile) {
                            let end = (start + tile).min(m * n);
                            let mut out = vec![0xcc; (end - start) * dt.size_bytes()];
                            let stats = rhs
                                .multiply_tile_algorithm(
                                    m,
                                    &lhs,
                                    start..end,
                                    &mut out,
                                    || false,
                                    ResidentAlgorithm::Blocked { block_k },
                                )
                                .unwrap();
                            assert_eq!(
                                out,
                                expected[start * dt.size_bytes()..end * dt.size_bytes()],
                                "{dt:?} {policy:?} {m} {k} {n}, {block_k}, {start}..{end}"
                            );
                            assert_eq!(stats.k_panels == 0, k == 0);
                            outputs += end - start;
                        }
                    }
                }
            }
        }
    }
    println!("independent strict blocked comparisons={outputs}");
}

#[test]
fn blocked_invalid_and_cancelled_tiles_not_publishable() {
    let rhs = ResidentRhs::new(
        DType::F32,
        64,
        9,
        values(64 * 9, 9).into_iter(),
        100_000,
        KernelPolicy::Auto,
    )
    .unwrap();
    let a = bytes(&values(5 * 64, 11), DType::F32);
    let mut out = vec![0u8; 5 * 9 * 4];
    assert!(rhs
        .multiply_tile_algorithm(
            5,
            &a,
            0..45,
            &mut out,
            || false,
            ResidentAlgorithm::Blocked { block_k: 0 }
        )
        .is_err());
    let mut calls = 0;
    assert!(matches!(
        rhs.multiply_tile_algorithm(
            5,
            &a,
            0..45,
            &mut out,
            || {
                calls += 1;
                calls > 3
            },
            ResidentAlgorithm::Blocked { block_k: 16 }
        ),
        Err(aixr_cpu_opt::CpuError::Cancelled)
    ));
    assert!(rhs
        .multiply_tile_algorithm(
            5,
            &a[..a.len() - 1],
            0..45,
            &mut out,
            || false,
            ResidentAlgorithm::Blocked { block_k: 1 }
        )
        .is_err());
    let mut expected = vec![0; out.len()];
    rhs.reference_tile(5, &a, 0..45, &mut expected, || false)
        .unwrap();
    rhs.multiply_tile_algorithm(
        5,
        &a,
        0..45,
        &mut out,
        || false,
        ResidentAlgorithm::Blocked { block_k: 16 },
    )
    .unwrap();
    assert_eq!(out, expected);
}

#[test]
fn tuner_actual_candidates_cache_bounds_invalidate_and_cancel() {
    let rhs = ResidentRhs::new(
        DType::F32,
        33,
        19,
        values(33 * 19, 9).into_iter(),
        100_000,
        KernelPolicy::Auto,
    )
    .unwrap();
    let a = bytes(&values(9 * 33, 11), DType::F32);
    let mut t = ResidentTuner::new(ResidentTuneConfig {
        max_entries: 2,
        max_tuning_scalar_terms: 1_000_000,
        max_trial_scratch_bytes: 4096,
        warmups: 1,
        samples: 3,
    })
    .unwrap();
    let r = t.select(&rhs, 9, &a, 0..171, || false).unwrap();
    assert!(!r.cache_hit);
    assert_eq!(r.qualified_values, 171);
    assert_eq!(r.candidates.len(), 6);
    assert!(r
        .candidates
        .iter()
        .all(|c| c.samples_ns.len() == 3 && c.p95_ns >= c.median_ns));
    assert_eq!(
        r.selected,
        r.candidates
            .iter()
            .min_by_key(|c| (c.median_ns, c.p95_ns))
            .unwrap()
            .algorithm
    );
    let hit = t.select(&rhs, 9, &a, 0..171, || false).unwrap();
    assert!(hit.cache_hit);
    assert_eq!(r.selected, hit.selected);
    assert_eq!(r.candidates[0].samples_ns, hit.candidates[0].samples_ns);
    for end in [99, 81] {
        assert!(!t.select(&rhs, 9, &a, 0..end, || false).unwrap().cache_hit);
    }
    assert_eq!(t.stats().entries, 2);
    assert_eq!(t.stats().evictions, 1);
    assert!(t.select(&rhs, 9, &a, 0..171, || true).is_err());
    assert_eq!(t.stats().misses, 3);
    t.invalidate();
    assert_eq!(t.stats().entries, 0);
    assert!(!t.select(&rhs, 9, &a, 0..171, || false).unwrap().cache_hit);
    assert!(t.select(&rhs, 9, &a[..12], 0..171, || false).is_err());
    let mut limited = ResidentTuner::new(ResidentTuneConfig {
        max_tuning_scalar_terms: 1,
        ..ResidentTuneConfig::default()
    })
    .unwrap();
    assert!(limited.select(&rhs, 9, &a, 0..171, || false).is_err());
    assert_eq!(limited.stats().entries, 0);
    assert!(ResidentTuner::new(ResidentTuneConfig {
        samples: 4,
        ..ResidentTuneConfig::default()
    })
    .is_err());
}

// Independent finite binary16/bfloat decoding, not the runtime codec.
fn decode(word: u16, format: FloatFormat) -> f64 {
    let sign = if word & 0x8000 == 0 { 1. } else { -1. };
    let (bits, bias) = match format {
        FloatFormat::F16 => (10, 15),
        FloatFormat::Bf16 => (7, 127),
    };
    let frac = u32::from(word) & ((1 << bits) - 1);
    let exponent = (i32::from(word) >> bits) & if bits == 10 { 31 } else { 255 };
    if exponent == 0 {
        sign * f64::from(frac) * 2f64.powi(1 - bias - bits)
    } else if exponent == if bits == 10 { 31 } else { 255 } {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1. + f64::from(frac) * 2f64.powi(-bits)) * 2f64.powi(exponent - bias)
    }
}

#[test]
fn compact_mixed_inputs_no_dense_expansion_and_raw_edge_words() {
    let mut exact = 0;
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        for (m, k, n) in [(7, 33, 19), (2, 1, 8), (3, 0, 12), (0, 8, 17), (3, 11, 0)] {
            let a = values(m * k, 17);
            let b = values(k * n, 19);
            let bits: Vec<_> = b.iter().map(|&v| format.encode_f64(v)).collect();
            let decoded: Vec<_> = bits.iter().map(|&w| decode(w, format)).collect();
            let lhs = bytes(&a, DType::F32);
            let a_words: Vec<_> = a.iter().map(|&x| format.encode_f64(x)).collect();
            let a_compact: Vec<_> = a_words.iter().map(|&w| decode(w, format)).collect();
            for policy in [KernelPolicy::Auto, KernelPolicy::Scalar] {
                let r = ResidentCompressedRhs::from_compact(k, n, format, &bits, 100_000, policy)
                    .unwrap();
                assert_eq!(r.capacity_bytes(), n.div_ceil(8) * k * 8 * 2);
                for (left, expected) in [
                    (
                        CompressedLeft::F32(&lhs),
                        oracle(&a, &decoded, m, k, n, DType::F32),
                    ),
                    (
                        CompressedLeft::Words {
                            format,
                            bits: &a_words,
                        },
                        oracle(&a_compact, &decoded, m, k, n, DType::F32),
                    ),
                ] {
                    for tile in [1, 8, 17, 1000] {
                        for start in (0..m * n).step_by(tile) {
                            let end = (start + tile).min(m * n);
                            let mut out = vec![0; (end - start) * 4];
                            let stats = r
                                .multiply_tile(m, left, start..end, &mut out, || false)
                                .unwrap();
                            assert_eq!(out, expected[start * 4..end * 4]);
                            assert_eq!(stats.dense_conversion_bytes, 0);
                            assert_eq!(
                                stats.decoded_weight_values + stats.multirow_blocks * 3 * 8 * k,
                                (end - start) * k
                            );
                            exact += end - start;
                        }
                    }
                }
            }
        }
        // Full-vector raw subnormals, sign, max finite, infinities and NaN.
        let words = match format {
            FloatFormat::F16 => [1, 0x8001, 0x3c00, 0x7bff, 0x0000, 0x8000, 0x7c00, 0x7e15],
            FloatFormat::Bf16 => [1, 0x8001, 0x3f80, 0x7f7f, 0x0000, 0x8000, 0x7f80, 0x7fc5],
        };
        let r = ResidentCompressedRhs::from_compact(1, 8, format, &words, 16, KernelPolicy::Auto)
            .unwrap();
        let mut out = [0; 32];
        r.multiply_tile(
            1,
            CompressedLeft::F32(&1f32.to_le_bytes()),
            0..8,
            &mut out,
            || false,
        )
        .unwrap();
        for (i, word) in words.into_iter().enumerate() {
            let expected = 0f32 + decode(word, format) as f32;
            let actual = f32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
    println!("independent compact exact outputs={exact}");
}

#[test]
fn canonical_q4_q8_grouped_repack_and_decode_f32_parity() {
    let (m, k, n) = (7, 37, 21);
    let a = values(m * k, 3);
    let lhs = bytes(&a, DType::F32);
    let source = values(n * k, 7);
    let mut exact = 0;
    for format in [QuantFormat::Q4, QuantFormat::Q8] {
        for block_size in [1, 3, 16, 32, 64] {
            let raw = PackedWeights::quantize_f64(
                &source,
                &[n, k],
                format,
                Granularity::PerBlock { block_size },
            )
            .unwrap();
            // Independent original canonical packed bytes parser: blocks
            // byte-aligned, Q4 low nibble first, raw F32 scales.
            let mut b = vec![0f64; k * n];
            let mut byte = 0;
            for col in 0..n {
                for block in 0..k.div_ceil(block_size) {
                    let len = block_size.min(k - block * block_size);
                    let scale = raw.scales()[col * k.div_ceil(block_size) + block];
                    let block_bytes = if format == QuantFormat::Q8 {
                        len
                    } else {
                        len.div_ceil(2)
                    };
                    for local in 0..len {
                        let q = if format == QuantFormat::Q8 {
                            raw.packed_bytes()[byte + local] as i8
                        } else {
                            let nib =
                                (raw.packed_bytes()[byte + local / 2] >> (4 * (local % 2))) & 15;
                            if nib >= 8 {
                                nib as i8 - 16
                            } else {
                                nib as i8
                            }
                        };
                        b[(block * block_size + local) * n + col] = f64::from(scale * f32::from(q));
                    }
                    byte += block_bytes;
                }
            }
            assert_eq!(byte, raw.packed_bytes().len());
            let expected = oracle(&a, &b, m, k, n, DType::F32);
            for policy in [KernelPolicy::Scalar, KernelPolicy::Auto] {
                let rhs = ResidentCompressedRhs::from_quantized(&raw, 100_000, policy).unwrap();
                let code_bytes = n.div_ceil(8) * k * if format == QuantFormat::Q8 { 8 } else { 4 };
                assert_eq!(
                    rhs.capacity_bytes(),
                    code_bytes + n.div_ceil(8) * k.div_ceil(block_size) * 8 * 4
                );
                assert!(ResidentCompressedRhs::from_quantized(
                    &raw,
                    rhs.capacity_bytes() - 1,
                    policy
                )
                .is_err());
                for tile in [1, 9, 41, 123, 1000] {
                    for start in (0..m * n).step_by(tile) {
                        let end = (start + tile).min(m * n);
                        let mut out = vec![0; (end - start) * 4];
                        let stats = rhs
                            .multiply_tile(
                                m,
                                CompressedLeft::F32(&lhs),
                                start..end,
                                &mut out,
                                || false,
                            )
                            .unwrap();
                        assert_eq!(out, expected[start * 4..end * 4]);
                        assert_eq!(
                            stats.decoded_weight_values + stats.multirow_blocks * 3 * 8 * k,
                            (end - start) * k
                        );
                        exact += end - start;
                    }
                }
            }
        }
    }
    println!("independent packed Q exact outputs={exact}");
}

#[test]
fn direct_strided_lhs_rhs_views_without_materialization() {
    use aixr_core::Tensor;
    let mut total = 0;
    for dt in [DType::F32, DType::F64] {
        let (m, k, n) = (5, 7, 9);
        let a = values(k * m * 2, 8);
        let b = values(n * k * 2, 4);
        let tensor = |v: Vec<f64>, shape: &[usize]| match dt {
            DType::F32 => {
                Tensor::from_f32(v.into_iter().map(|x| x as f32).collect(), shape).unwrap()
            }
            DType::F64 => Tensor::from_f64(v, shape).unwrap(),
        };
        let av = tensor(a.clone(), &[k, m * 2]);
        let av = av.slice(1, 1, m * 2, 2).unwrap().transpose(0, 1).unwrap();
        let bv = tensor(b.clone(), &[n, k * 2]);
        let bv = bv.slice(1, 1, k * 2, 2).unwrap().transpose(0, 1).unwrap();
        assert!(!av.is_contiguous() && !bv.is_contiguous());
        let lhs: Vec<_> = (0..m)
            .flat_map(|i| {
                let a = &a;
                (0..k).map(move |p| a[p * (m * 2) + 2 * i + 1])
            })
            .collect();
        let rhs: Vec<_> = (0..k)
            .flat_map(|p| {
                let b = &b;
                (0..n).map(move |j| b[j * (k * 2) + 2 * p + 1])
            })
            .collect();
        let packed = ResidentRhs::from_tensor_view(&bv, 100_000, KernelPolicy::Auto).unwrap();
        let expected = oracle(&lhs, &rhs, m, k, n, dt);
        for tile in [1, 8, 17, 100] {
            for start in (0..m * n).step_by(tile) {
                let end = (start + tile).min(m * n);
                let mut out = vec![0; (end - start) * dt.size_bytes()];
                let report = packed
                    .multiply_strided_tile(&av, start..end, &mut out, || false)
                    .unwrap();
                assert_eq!(
                    out,
                    expected[start * dt.size_bytes()..end * dt.size_bytes()]
                );
                assert!(!report.lhs_contiguous);
                assert_eq!(report.dense_materialization_bytes, 0);
                assert_eq!(report.scalar_reads, (end - start) * k);
                assert_eq!(report.lhs_storage_bytes, m * k * 2 * dt.size_bytes());
                total += end - start;
            }
        }
        let v = tensor(lhs[..k].to_vec(), &[1, k]);
        let broad = v.broadcast_to(&[3, 2, k]).unwrap();
        let mut out = vec![0; 3 * 2 * n * dt.size_bytes()];
        packed
            .multiply_strided_tile(&broad, 0..6 * n, &mut out, || false)
            .unwrap();
        let expected = oracle(&lhs[..k].repeat(6), &rhs, 6, k, n, dt);
        assert_eq!(out, expected);
        total += 6 * n;
        assert!(ResidentRhs::from_tensor_view(
            &bv,
            packed.capacity_bytes() - 1,
            KernelPolicy::Auto
        )
        .is_err());
    }
    println!("independent direct strided comparisons={total}");
}
