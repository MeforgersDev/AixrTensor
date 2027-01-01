use aixr_gguf::{
    encoder::{decode_block, encode_block, EncodeType},
    LowBitBlock, Type,
};
use aixr_gguf_matmul::{Config, Error, Limits, Matrix};
const FORMATS: [EncodeType; 5] = [
    EncodeType::Tq1_0,
    EncodeType::Tq2_0,
    EncodeType::Ptq1_0,
    EncodeType::Iq4Nl,
    EncodeType::Iq4Xs,
];
const LEVELS: [f64; 16] = [
    -127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.,
];

fn independent(dtype: Type, bytes: &[u8], scale: f64) -> Vec<f32> {
    // Independently reconstruct complete block from wire planes. The
    // ternary intervals are rational fractional base-3 digits rather than
    // calling the production indexed scalar reader.
    let mut result = Vec::new();
    let digits = |q: u8, n: usize| {
        let t = (f64::from(q) * 3f64.powi(n as i32) / 256.).fract();
        ((3. * t).floor() - 1.) * scale
    };
    match dtype {
        Type::Tq1_0 | Type::Ptq1_0 => {
            let widths = if dtype == Type::Tq1_0 {
                [32, 16, 4]
            } else {
                [16, 8, 2]
            };
            let mut cursor = 0;
            for (g, w) in widths.into_iter().enumerate() {
                for p in 0..if g == 2 { 4 } else { 5 } {
                    result.extend(
                        bytes[cursor..cursor + w]
                            .iter()
                            .map(|&q| digits(q, p) as f32),
                    );
                }
                cursor += w;
            }
        }
        Type::Tq2_0 => {
            for plane_bytes in bytes[..64].as_chunks::<32>().0.iter() {
                for digit in 0..4 {
                    let radix = 4u8.pow(digit);
                    for &v in plane_bytes {
                        result.push((scale * (f64::from((v / radix) % 4) - 1.)) as f32);
                    }
                }
            }
        }
        Type::Iq4Nl => {
            for p in 0..2 {
                for &q in &bytes[2..18] {
                    let l = if p == 0 { q % 16 } else { q / 16 };
                    result.push((scale * LEVELS[l as usize]) as f32);
                }
            }
        }
        Type::Iq4Xs => {
            let hi = u16::from_le_bytes([bytes[2], bytes[3]]);
            for (group, chunk) in bytes[8..].as_chunks::<16>().0.iter().enumerate() {
                let high = (hi / 4u16.pow(group as u32)) % 4;
                let low = (bytes[4 + group / 2] / 16u8.pow((group % 2) as u32)) % 16;
                let d = scale * (f64::from(high) * 16. + f64::from(low) - 32.);
                for p in 0..2 {
                    for &q in chunk {
                        let l = if p == 0 { q % 16 } else { q / 16 };
                        result.push((d * LEVELS[l as usize]) as f32);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    result
}

#[test]
fn all_lowbit_wire_planes_and_direct_scalar_products_independently_checked() {
    let mut count = 0;
    let mut products = 0;
    let mut rng = 0x43b9a90fu32;
    for format in FORMATS {
        let dtype = format.dtype();
        let (n, b) = dtype.block();
        let mut storage = Vec::new();
        let mut oracle = Vec::new();
        for k in 0..256 {
            let mut bytes = vec![0; b];
            for x in &mut bytes {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = (rng >> 24) as u8;
            }
            // Across blocks exercise every wire byte in at least one lane.
            bytes[if matches!(dtype, Type::Iq4Nl | Type::Iq4Xs) {
                b - 1
            } else {
                0
            }] = k as u8;
            let (h, scale) = if k % 3 == 0 {
                (0xb800u16, -0.5f64)
            } else {
                (0x3400, 0.25)
            };
            let off = if matches!(dtype, Type::Iq4Nl | Type::Iq4Xs) {
                0
            } else {
                b - 2
            };
            bytes[off..off + 2].copy_from_slice(&h.to_le_bytes());
            let independent = independent(dtype, &bytes, scale);
            let parsed = LowBitBlock::new(dtype, &bytes).unwrap();
            assert_eq!(
                parsed.values().map(f32::to_bits).collect::<Vec<_>>(),
                independent.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            count += n;
            storage.extend(bytes);
            oracle.extend(independent);
        }
        let rows = 16;
        let cols = 16 * n;
        let matrix = Matrix::new(dtype, rows, cols, &storage, Limits::default()).unwrap();
        for r in 0..rows {
            assert_eq!(matrix.row(r).unwrap(), oracle[r * cols..(r + 1) * cols]);
        }
        let a: Vec<f32> = (0..3 * cols)
            .map(|i| ((i * 17 + 3 * i / 71) % 61) as f32 / 32. - 1.)
            .collect();
        for tile in [1, 2, 8] {
            let result = matrix
                .matmul(
                    &a,
                    3,
                    Config {
                        activation_tile: tile,
                        ..Default::default()
                    },
                )
                .unwrap();
            for k in 0..3 {
                for r in 0..rows {
                    let w = &oracle[r * cols..(r + 1) * cols];
                    let x = &a[k * cols..(k + 1) * cols];
                    let expected = w
                        .iter()
                        .zip(x)
                        .map(|(w, x)| f64::from(*w) * f64::from(*x))
                        .sum::<f64>();
                    let acc = w.iter().zip(x).fold(0f32, |s, (w, x)| s + w * x);
                    assert_eq!(result.values[k * rows + r].to_bits(), acc.to_bits());
                    assert!((result.values[k * rows + r] as f64 - expected).abs() < 1e-3);
                    products += 1;
                }
            }
            assert_eq!(result.stats.weight_payload_bytes, 256 * b);
            assert_eq!(result.stats.dense_f32_weight_equivalent_bytes, 256 * n * 4);
        }
    }
    eprintln!("{count} independent raw wire bits and {products} actual native products");
}
#[test]
fn native_encoded_lowbit_and_checked_invalid_domains() {
    let mut count = 0;
    for format in FORMATS {
        let (n, b) = format.dtype().block();
        let mut encoded = vec![0; b];
        for p in 0..16 {
            let x: Vec<_> = (0..n)
                .map(|i| (((i * 53 + p * 7) % 211) as f32 / 105. - 1.) * 2f32.powi(p as i32 - 8))
                .collect();
            let w: Vec<_> = (0..n)
                .map(|i| if i % 11 == 0 { 0.125 } else { 1. })
                .collect();
            encode_block(format, &x, &w, &mut encoded).unwrap();
            let first = encoded.clone();
            encode_block(format, &x, &w, &mut encoded).unwrap();
            assert_eq!(first, encoded);
            let mut decoded = vec![0.; n];
            decode_block(format.dtype(), &encoded, &mut decoded).unwrap();
            assert!(decoded.iter().all(|v| v.is_finite()));
            let relative = (x
                .iter()
                .zip(&decoded)
                .map(|(x, y)| f64::from(x - y).powi(2))
                .sum::<f64>()
                / x.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>())
            .sqrt();
            let bound = if matches!(format, EncodeType::Iq4Nl | EncodeType::Iq4Xs) {
                0.15
            } else {
                0.55
            };
            assert!(relative < bound, "{format:?} relative={relative}");
            if format == EncodeType::Tq2_0 {
                assert!(encoded[..b - 2]
                    .iter()
                    .all(|&x| (0..4).all(|i| (x >> (i * 2)) & 3 != 3)));
            }
            count += n;
        }
        assert!(LowBitBlock::new(format.dtype(), &encoded[..b - 1]).is_err());
        assert!(Matrix::new(format.dtype(), 1, n - 1, &encoded, Limits::default()).is_err());
        let off = if matches!(format, EncodeType::Iq4Nl | EncodeType::Iq4Xs) {
            0
        } else {
            b - 2
        };
        encoded[off..off + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(matches!(
            Matrix::new(format.dtype(), 1, n, &encoded, Limits::default()),
            Err(Error::NonfiniteWeight)
        ));
        let mut invalid = vec![0.; n];
        invalid[0] = f32::NAN;
        assert!(encode_block(format, &invalid, &vec![1.; n], &mut encoded).is_err());
    }
    eprintln!("{count} deterministically encoded values and malformed-domain cases");
}
