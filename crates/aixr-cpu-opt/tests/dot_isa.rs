use aixr_cpu_opt::{
    Bf16DotRhs, ByteDotLhs, CompactDotCapabilities, CompactDotKernel as K,
    CompactDotLimits as Limits, VnniDotRhs,
};
fn rng(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 32) as u32
}
fn int_oracle(a: ByteDotLhs<'_>, b: &[i8], m: usize, k: usize, n: usize) -> Vec<i64> {
    let mut out = vec![0; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                let av = match a {
                    ByteDotLhs::Unsigned(x) => i64::from(x[i * k + p]),
                    ByteDotLhs::Signed(x) => i64::from(x[i * k + p]),
                };
                out[i * n + j] += av * i64::from(b[p * n + j]);
            }
        }
    }
    out
}
#[test]
fn actual_vnni_unsigned_signed_odd_shapes_and_widened_chunks() {
    let capability = CompactDotCapabilities::detect();
    let mut seed = 0x27ab45d382;
    let mut vals = 0;
    let mut terms = 0u64;
    let mut instructions = 0u64;
    for (m, k, n) in [
        (0, 5, 7),
        (3, 0, 19),
        (3, 1, 17),
        (5, 3, 31),
        (7, 4, 16),
        (8, 5, 33),
        (9, 127, 65),
        (3, 257, 49),
        (2, 65537, 17),
    ] {
        let a = (0..m * k).map(|_| rng(&mut seed) as u8).collect::<Vec<_>>();
        let signed = a.iter().map(|v| *v as i8).collect::<Vec<_>>();
        let b = (0..k * n).map(|_| rng(&mut seed) as i8).collect::<Vec<_>>();
        let pack = VnniDotRhs::pack(&b, k, n, Limits::default()).unwrap();
        for lhs in [ByteDotLhs::Unsigned(&a), ByteDotLhs::Signed(&signed)] {
            let expected = int_oracle(lhs, &b, m, k, n);
            let scalar = pack
                .multiply(lhs, m, Limits::default(), K::ScalarReference)
                .unwrap();
            assert_eq!(scalar.values, expected);
            assert_eq!(scalar.report.native_instructions, 0);
            let result = pack.multiply(lhs, m, Limits::default(), K::Avx512Vnni);
            if !capability.avx512_vnni {
                assert!(result.is_err());
                continue;
            }
            let result = result.unwrap();
            assert_eq!(result.values, expected, "{m}x{k}x{n}");
            assert_eq!(
                result.report.native_instructions,
                (m * n.div_ceil(16) * k.div_ceil(4)) as u64
            );
            assert_eq!(result.report.logical_products, (m * k * n) as u64);
            assert_eq!(
                result.report.native_lane_products,
                result.report.native_instructions * 64
            );
            assert_eq!(result.report.packed_bytes, pack.packed_bytes());
            assert_eq!(result.report.output_bytes, m * n * 8);
            if k == 65537 {
                assert_eq!(
                    result.report.widened_accumulator_chunks,
                    (m * n.div_ceil(16) * 3) as u64
                );
            }
            vals += expected.len();
            terms += result.report.logical_products;
            instructions += result.report.native_instructions;
        }
    }
    println!("actual VNNI support={}, exact widened output scalars={vals}, logical dot terms={terms}, native VPDPBUSD instructions={instructions}",capability.avx512_vnni);
    if std::env::var_os("AIXR_TEST_REQUIRE_VNNI").is_some() {
        assert!(capability.avx512_vnni && vals > 0 && instructions > 0);
    }
}
#[test]
fn vnni_accumulates_beyond_i32_without_wrap_or_saturation() {
    let k = 100_003;
    let b = vec![-128i8; k * 3];
    let a = vec![255u8; k];
    let signed = vec![-128i8; k];
    let pack = VnniDotRhs::pack(&b, k, 3, Limits::default()).unwrap();
    let expected = -32640i64 * k as i64;
    assert!(expected < i64::from(i32::MIN));
    let reference = pack
        .multiply(
            ByteDotLhs::Unsigned(&a),
            1,
            Limits::default(),
            K::ScalarReference,
        )
        .unwrap();
    assert_eq!(reference.values, vec![expected; 3]);
    if CompactDotCapabilities::detect().avx512_vnni {
        let u = pack
            .multiply(
                ByteDotLhs::Unsigned(&a),
                1,
                Limits::default(),
                K::Avx512Vnni,
            )
            .unwrap();
        let s = pack
            .multiply(
                ByteDotLhs::Signed(&signed),
                1,
                Limits::default(),
                K::Avx512Vnni,
            )
            .unwrap();
        assert_eq!(u.values, vec![expected; 3]);
        assert_eq!(s.values, vec![16384i64 * k as i64; 3]);
        assert_eq!(u.report.widened_accumulator_chunks, 4);
        assert!(s.report.signed_offset_correction);
    }
}
fn bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}
fn as_f64(b: u16) -> f64 {
    f32::from_bits(u32::from(b) << 16) as f64
}
fn bf_oracle(a: &[u16], b: &[u16], m: usize, k: usize, n: usize) -> Vec<(f64, f64)> {
    let mut out = vec![(0., 0.); m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                let v = as_f64(a[i * k + p]) * as_f64(b[p * n + j]);
                out[i * n + j].0 += v;
                out[i * n + j].1 += v.abs();
            }
        }
    }
    out
}
#[test]
fn actual_bf16_pairs_odd_tail_independent_f64_and_native_counts() {
    let caps = CompactDotCapabilities::detect();
    let mut seed = 18;
    let mut exact = 0;
    let mut approximate = 0;
    let mut max_error = 0f64;
    let mut instructions = 0u64;
    for (m, k, n) in [
        (0, 7, 16),
        (2, 0, 19),
        (1, 1, 1),
        (3, 3, 17),
        (5, 31, 29),
        (8, 64, 33),
        (7, 129, 65),
        (5, 257, 49),
    ] {
        for diverse in [false, true] {
            let mut make = |len| {
                (0..len)
                    .map(|_| {
                        let x = rng(&mut seed);
                        if diverse {
                            ((x >> 16) as u16 & 0x807f) | (((110 + x % 30) as u16) << 7)
                        } else {
                            bits(((x % 65) as f32 - 32.) / 16.)
                        }
                    })
                    .collect::<Vec<_>>()
            };
            let a = make(m * k);
            let b = make(k * n);
            let expected = bf_oracle(&a, &b, m, k, n);
            let packed = Bf16DotRhs::pack(&b, k, n, Limits::default()).unwrap();
            let scalar = packed
                .multiply(&a, m, Limits::default(), K::ScalarReference)
                .unwrap();
            for ((sum, _), value) in expected.iter().zip(scalar.values) {
                assert_eq!((*sum as f32).to_bits(), value.to_bits());
            }
            let result = packed.multiply(&a, m, Limits::default(), K::Avx512Bf16);
            if !caps.avx512_bf16 {
                assert!(result.is_err());
                continue;
            }
            let result = result.unwrap();
            assert_eq!(
                result.report.native_instructions,
                (m * n.div_ceil(16) * k.div_ceil(2)) as u64
            );
            assert_eq!(
                result.report.native_lane_products,
                result.report.native_instructions * 32
            );
            for ((sum, abs), &v) in expected.iter().zip(&result.values) {
                if !diverse {
                    assert_eq!((*sum as f32).to_bits(), v.to_bits());
                    exact += 1;
                } else {
                    let error = (f64::from(v) - sum).abs();
                    let bound = (*abs * f64::from(f32::EPSILON) * (k as f64 + 2.)).max(1e-30);
                    assert!(
                        error <= bound,
                        "expected {sum}, got {v}, error {error}, bound {bound}"
                    );
                    max_error = max_error.max(error);
                    approximate += 1;
                }
            }
            instructions += result.report.native_instructions;
        }
    }
    println!("actual BF16 support={}, exact dyadic={exact}, F64 tolerance={approximate}, max abs={max_error:e}, native VDPBF16PS instructions={instructions}",caps.avx512_bf16);
    if std::env::var_os("AIXR_TEST_REQUIRE_BF16").is_some() {
        assert!(caps.avx512_bf16 && exact > 0 && approximate > 0 && instructions > 0);
    }
}
#[test]
fn strict_admission_dtypes_limits_and_nonfinite_reject() {
    let tiny = Limits {
        max_pack_bytes: 1,
        ..Default::default()
    };
    assert!(VnniDotRhs::pack(&[1], 1, 1, tiny).is_err());
    assert!(Bf16DotRhs::pack(&[bits(1.)], 1, 1, tiny).is_err());
    assert!(VnniDotRhs::pack(&[], usize::MAX, 4, Limits::default()).is_err());
    assert!(Bf16DotRhs::pack(&[], usize::MAX, 4, Limits::default()).is_err());
    let p = VnniDotRhs::pack(&[2, 3, 4], 3, 1, Limits::default()).unwrap();
    let a = [1u8, 2, 3];
    assert!(p
        .multiply(
            ByteDotLhs::Unsigned(&a[..2]),
            1,
            Limits::default(),
            K::ScalarReference
        )
        .is_err());
    assert!(p
        .multiply(
            ByteDotLhs::Unsigned(&a),
            1,
            Limits::default(),
            K::Avx512Bf16
        )
        .is_err());
    assert!(p
        .multiply(
            ByteDotLhs::Unsigned(&a),
            1,
            Limits {
                max_output_bytes: 7,
                ..Default::default()
            },
            K::ScalarReference
        )
        .is_err());
    assert!(p
        .multiply(
            ByteDotLhs::Unsigned(&a),
            1,
            Limits {
                max_logical_products: 2,
                ..Default::default()
            },
            K::ScalarReference
        )
        .is_err());
    assert!(p
        .multiply(
            ByteDotLhs::Unsigned(&a),
            1,
            Limits {
                max_native_lane_products: 63,
                ..Default::default()
            },
            K::Avx512Vnni
        )
        .is_err());
    for bad in [0x0001, 0x8001, 0x7f80, 0xff80, 0x7fc0] {
        assert!(Bf16DotRhs::pack(&[bad], 1, 1, Limits::default()).is_err());
    }
    let q = Bf16DotRhs::pack(&[bits(1.)], 1, 1, Limits::default()).unwrap();
    assert!(q
        .multiply(&[0x0001], 1, Limits::default(), K::ScalarReference)
        .is_err());
    assert!(q
        .multiply(&[bits(1.)], 1, Limits::default(), K::Avx512Vnni)
        .is_err());
    let large = Bf16DotRhs::pack(&[0x7f7f], 1, 1, Limits::default()).unwrap();
    assert!(large
        .multiply(&[0x7f7f], 1, Limits::default(), K::ScalarReference)
        .is_err());
    if CompactDotCapabilities::detect().avx512_bf16 {
        assert!(large
            .multiply(&[0x7f7f], 1, Limits::default(), K::Avx512Bf16)
            .is_err());
    }
}
#[test]
fn actual_cli_tensor_request_and_strict_kernel() {
    use std::{fs, process::Command};
    let bin = env!("CARGO_BIN_EXE_aixr-dot-isa");
    let caps = CompactDotCapabilities::detect();
    let path = std::env::temp_dir().join(format!("aixr-dot-isa-{}.json", std::process::id()));
    struct Guard(std::path::PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _guard = Guard(path.clone());
    let mut request = serde_json::json!({"format":"i8i8","rows":2,"inner":3,"cols":2,
        "kernel":if caps.avx512_vnni{"vnni"}else{"scalar"},"left":[1,-2,3,-4,5,-6],"right":[2,-3,4,-5,6,-7]});
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let result = Command::new(bin).arg(&path).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let data: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(data["values"], serde_json::json!([12, -14, -24, 29]));
    assert_eq!(data["dtype"], "i64");
    assert_eq!(data["evidence"]["logical_products"], 12);
    if caps.avx512_vnni {
        assert_eq!(data["evidence"]["native_instructions"], 2);
    }
    request["kernel"] = "bf16".into();
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let rejected = Command::new(bin).arg(&path).output().unwrap();
    assert!(!rejected.status.success() && rejected.stdout.is_empty());
    let request = serde_json::json!({"format":"bf16","rows":1,"inner":3,"cols":1,"kernel":if caps.avx512_bf16{"bf16"}else{"scalar"},"left":[bits(1.),bits(2.),bits(3.)],"right":[bits(4.),bits(5.),bits(6.)]});
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let result = Command::new(bin).arg(&path).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let data: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(data["values"][0].as_f64(), Some(32.));
}
#[test]
fn actual_affine_vnni_per_row_channel_zero_point_compensation() {
    use aixr_cpu_opt::{AffineDotRhs, AffineWeights};
    let mut seed = 0xda7bcf;
    let mut exact = 0;
    let mut instructions = 0;
    let caps = CompactDotCapabilities::detect();
    for (m, k, n) in [
        (2, 0, 17),
        (5, 1, 19),
        (7, 3, 33),
        (3, 37, 31),
        (4, 257, 65),
        (1, 100003, 3),
    ] {
        let scales_a = (0..m)
            .map(|i| ((i % 8 + 1) as f32) / 16.)
            .collect::<Vec<_>>();
        let scales_b = (0..n)
            .map(|i| ((i % 11 + 1) as f32) / 32.)
            .collect::<Vec<_>>();
        let za = (0..m)
            .map(|i| match i % 4 {
                0 => 0,
                1 => 255,
                2 => 128,
                _ => rng(&mut seed) as u8,
            })
            .collect::<Vec<_>>();
        let zb = (0..n)
            .map(|i| match i % 4 {
                0 => 255,
                1 => 0,
                2 => 128,
                _ => rng(&mut seed) as u8,
            })
            .collect::<Vec<_>>();
        let a = (0..m * k).map(|_| rng(&mut seed) as u8).collect::<Vec<_>>();
        let b = (0..n * k).map(|_| rng(&mut seed) as u8).collect::<Vec<_>>();
        let act = AffineWeights::from_parts(m, k, scales_a.clone(), za.clone(), a.clone(), 1 << 24)
            .unwrap();
        let w = AffineWeights::from_parts(n, k, scales_b.clone(), zb.clone(), b.clone(), 1 << 24)
            .unwrap();
        let packed = AffineDotRhs::from_weights(&w, Limits::default()).unwrap();
        let mut expected = vec![0i64; m * n];
        let mut float = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                for p in 0..k {
                    expected[i * n + j] += (i64::from(a[i * k + p]) - i64::from(za[i]))
                        * (i64::from(b[j * k + p]) - i64::from(zb[j]));
                }
                float[i * n + j] = (expected[i * n + j] as f64
                    * f64::from(scales_a[i])
                    * f64::from(scales_b[j])) as f32;
            }
        }
        for route in [K::ScalarReference, K::Avx512Vnni] {
            let result = packed.multiply(&act, Limits::default(), route);
            if route == K::Avx512Vnni && !caps.avx512_vnni {
                assert!(result.is_err());
                continue;
            }
            let result = result.unwrap();
            assert_eq!(result.integer_accumulators, expected);
            assert_eq!(result.values, float);
            assert_eq!(result.report.packed_bytes, packed.packed_bytes());
            assert_eq!(result.report.output_bytes, m * n * 12);
            assert_eq!(result.parameter_bytes, n * 5);
            if route == K::Avx512Vnni {
                exact += expected.len();
                instructions += result.report.native_instructions;
            }
        }
        if m * n > 0 {
            assert!(packed
                .multiply(
                    &act,
                    Limits {
                        max_output_bytes: m * n * 12 - 1,
                        ..Default::default()
                    },
                    K::ScalarReference
                )
                .is_err());
        }
    }
    println!("actual affine VNNI centered and scaled exact independently: {exact} outputs, {instructions} native instructions");
    if std::env::var_os("AIXR_TEST_REQUIRE_VNNI").is_some() {
        assert!(exact > 0 && instructions > 0);
    }
}

#[test]
#[ignore = "actual matched-input native CPU timing, machine dependent"]
fn profile_native_compact_matrix_same_input() {
    use std::time::Instant;
    let (m, k, n) = (32usize, 257usize, 129usize);
    let mut seed = 42;
    let a = (0..m * k).map(|_| rng(&mut seed) as u8).collect::<Vec<_>>();
    let b = (0..k * n).map(|_| rng(&mut seed) as i8).collect::<Vec<_>>();
    let packed = VnniDotRhs::pack(&b, k, n, Limits::default()).unwrap();
    let expected = int_oracle(ByteDotLhs::Unsigned(&a), &b, m, k, n);
    let caps = CompactDotCapabilities::detect();
    if caps.avx512_vnni {
        let mut native = Vec::new();
        let mut scalar = Vec::new();
        for i in 0..7 {
            let routes = if i % 2 == 0 {
                [K::ScalarReference, K::Avx512Vnni]
            } else {
                [K::Avx512Vnni, K::ScalarReference]
            };
            for route in routes {
                let start = Instant::now();
                let actual = std::hint::black_box(
                    packed
                        .multiply(ByteDotLhs::Unsigned(&a), m, Limits::default(), route)
                        .unwrap(),
                );
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(actual.values, expected);
                if route == K::Avx512Vnni {
                    native.push(elapsed);
                } else {
                    scalar.push(elapsed);
                }
            }
        }
        native.sort_unstable();
        scalar.sort_unstable();
        println!("VNNI exact {} outputs each of 14 timed calls, retained={}B, med native={}ns med scalar={}ns, native raw sorted {:?}, scalar {:?}",expected.len(),packed.packed_bytes(),native[3],scalar[3],native,scalar);
    }
    let a = (0..m * k)
        .map(|_| bits(((rng(&mut seed) % 65) as f32 - 32.) / 16.))
        .collect::<Vec<_>>();
    let b = (0..k * n)
        .map(|_| bits(((rng(&mut seed) % 65) as f32 - 32.) / 16.))
        .collect::<Vec<_>>();
    let packed = Bf16DotRhs::pack(&b, k, n, Limits::default()).unwrap();
    let expected = bf_oracle(&a, &b, m, k, n)
        .into_iter()
        .map(|(v, _)| v as f32)
        .collect::<Vec<_>>();
    if caps.avx512_bf16 {
        let mut native = Vec::new();
        let mut scalar = Vec::new();
        for i in 0..7 {
            let routes = if i % 2 == 0 {
                [K::ScalarReference, K::Avx512Bf16]
            } else {
                [K::Avx512Bf16, K::ScalarReference]
            };
            for route in routes {
                let start = Instant::now();
                let actual =
                    std::hint::black_box(packed.multiply(&a, m, Limits::default(), route).unwrap());
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(actual.values, expected);
                if route == K::Avx512Bf16 {
                    native.push(elapsed);
                } else {
                    scalar.push(elapsed);
                }
            }
        }
        native.sort_unstable();
        scalar.sort_unstable();
        println!("BF16 dyadic exact {} outputs each of 14 timed calls, retained={}B, med native={}ns med F64 scalar oracle={}ns, native raw sorted {:?}, scalar {:?}",expected.len(),packed.packed_bytes(),native[3],scalar[3],native,scalar);
    }
}
#[test]
fn actual_canonical_q4_q8_block_scaled_vnni_parity() {
    use aixr_cpu_opt::{BlockDotLimits, BlockDotRhs};
    use aixr_quant::{Granularity, PackedWeights, QuantFormat};
    let mut seed = 0x7120;
    let caps = CompactDotCapabilities::detect();
    let mut exact = 0usize;
    let mut instructions = 0u64;
    let mut max_abs = 0f64;
    for (m, k, n, block) in [
        (2, 0, 17, 5),
        (3, 1, 17, 1),
        (4, 7, 19, 3),
        (5, 37, 33, 7),
        (7, 129, 65, 32),
        (3, 257, 49, 31),
    ] {
        let a = (0..m * k)
            .map(|_| (rng(&mut seed) % 513) as f64 / 128. - 2.)
            .collect::<Vec<_>>();
        let b = (0..n * k)
            .map(|_| (rng(&mut seed) % 513) as f64 / 128. - 2.)
            .collect::<Vec<_>>();
        for format in [QuantFormat::Q4, QuantFormat::Q8] {
            for af in [QuantFormat::Q4, QuantFormat::Q8] {
                let granularity = Granularity::PerBlock { block_size: block };
                let activation = PackedWeights::quantize_f64(&a, &[m, k], af, granularity).unwrap();
                let weights =
                    PackedWeights::quantize_f64(&b, &[n, k], format, granularity).unwrap();
                let packed = BlockDotRhs::pack(&weights, Default::default()).unwrap();
                let mut expected = vec![0f64; m * n];
                let mut expanded = vec![0f64; m * n];
                for i in 0..m {
                    for j in 0..n {
                        for x in 0..weights.blocks_per_row() {
                            let aa = activation.block(i, x).unwrap();
                            let bb = weights.block(j, x).unwrap();
                            let dot = (0..aa.len())
                                .map(|p| {
                                    i64::from(aa.code(p).unwrap()) * i64::from(bb.code(p).unwrap())
                                })
                                .sum::<i64>();
                            expected[i * n + j] +=
                                dot as f64 * f64::from(aa.scale()) * f64::from(bb.scale());
                        }
                        for p in 0..k {
                            expanded[i * n + j] += activation.value_f64(i, p).unwrap()
                                * weights.value_f64(j, p).unwrap();
                        }
                    }
                }
                for route in [K::ScalarReference, K::Avx512Vnni] {
                    let result = packed.multiply(&activation, Default::default(), route);
                    if route == K::Avx512Vnni && !caps.avx512_vnni {
                        assert!(result.is_err());
                        continue;
                    }
                    let result = result.unwrap();
                    assert_eq!(result.values_f64, expected);
                    assert_eq!(
                        result.values_f32,
                        expected.iter().map(|v| *v as f32).collect::<Vec<_>>()
                    );
                    for (&v, &x) in result.values_f64.iter().zip(&expanded) {
                        let e = (v - x).abs();
                        assert!(e <= 1e-10 * (1. + x.abs()));
                        max_abs = max_abs.max(e);
                    }
                    assert_eq!(result.report.dimensions, [m, k, n]);
                    assert_eq!(result.report.logical_products, (m * k * n) as u64);
                    if route == K::Avx512Vnni {
                        exact += expected.len();
                        instructions += result.report.native_instructions;
                    }
                }
                if k > 0 && m * n > 0 {
                    assert!(packed
                        .multiply(
                            &activation,
                            BlockDotLimits {
                                max_scratch_bytes: 1,
                                ..Default::default()
                            },
                            K::ScalarReference
                        )
                        .is_err());
                    let different = PackedWeights::quantize_f64(
                        &a,
                        &[m, k],
                        af,
                        Granularity::PerBlock {
                            block_size: block + 1,
                        },
                    )
                    .unwrap();
                    assert!(packed
                        .multiply(&different, Default::default(), K::ScalarReference)
                        .is_err());
                }
            }
        }
    }
    println!("actual canonical Q4/Q8 native block dot: {exact} exact blockwise outputs, {instructions} native instructions, expanded F64 max_abs={max_abs:e}");
    if std::env::var_os("AIXR_TEST_REQUIRE_VNNI").is_some() {
        assert!(exact > 0 && instructions > 0);
    }
}
