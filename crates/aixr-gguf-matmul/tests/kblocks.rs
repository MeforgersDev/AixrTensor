use aixr_gguf::{KBlock, Type};
use aixr_gguf_matmul::{Config, Limits, Matrix};

const FORMATS: [Type; 6] = [
    Type::Q2K,
    Type::Q3K,
    Type::Q4K,
    Type::Q5K,
    Type::Q6K,
    Type::Q8K,
];

/// Produce a block from independently generated logical scales and quant
/// codes, and compute its mathematical value in F64 before any packing.
fn make(dtype: Type, seed: usize) -> (Vec<u8>, Vec<f64>) {
    let mut block = vec![0; dtype.block().1];
    let z = |i: usize| ((i * 13 + (i / 7) * 5 + seed * 11) % 251) as i32;
    let d = if seed.is_multiple_of(2) {
        0.125
    } else {
        -0.125
    };
    let min = 0.03125;
    let db = if d > 0. { 0x3000u16 } else { 0xb000 }.to_le_bytes();
    let mb = 0x2800u16.to_le_bytes();
    let mut values = Vec::new();
    match dtype {
        Type::Q2K => {
            block[80..82].copy_from_slice(&db);
            block[82..84].copy_from_slice(&mb);
            for g in 0..16 {
                let sc = (z(g) % 16) as u8;
                let m = (z(g + 23) % 16) as u8;
                block[g] = sc | (m << 4);
                for l in 0..16 {
                    let quant = (z(g * 16 + l + 39) % 4) as u8;
                    block[16 + (g / 8) * 32 + (g % 2) * 16 + l] |= quant << ((g % 8) / 2 * 2);
                    values.push(d * f64::from(sc) * f64::from(quant) - min * f64::from(m));
                }
            }
        }
        Type::Q3K => {
            block[108..].copy_from_slice(&db);
            for g in 0..16 {
                let sc = (z(g + 16) % 64) as u8;
                block[96 + g % 8] |= (sc & 15) << (g / 8 * 4);
                block[104 + g % 4] |= (sc >> 4) << (g / 4 * 2);
                for l in 0..16 {
                    let v = (z(g * 16 + l + 61) % 8) as u8;
                    let slot = (g % 2) * 16 + l;
                    block[32 + (g / 8) * 32 + slot] |= (v % 4) << ((g % 8) / 2 * 2);
                    if v >= 4 {
                        block[slot] |= 1 << (g / 2);
                    }
                    values.push(d * (f64::from(sc) - 32.) * (f64::from(v) - 4.));
                }
            }
        }
        Type::Q4K | Type::Q5K => {
            block[..2].copy_from_slice(&db);
            block[2..4].copy_from_slice(&mb);
            let bits = if dtype == Type::Q4K { 4 } else { 5 };
            let offset = if bits == 4 { 16 } else { 48 };
            for g in 0..8 {
                let sc = (z(g + 19) % 64) as u8;
                let m = (z(g + 31) % 64) as u8;
                if g < 4 {
                    block[4 + g] |= sc;
                    block[8 + g] |= m;
                } else {
                    block[4 + g - 4] |= (sc >> 4) << 6;
                    block[8 + g - 4] |= (m >> 4) << 6;
                    block[12 + g - 4] = (m & 15) << 4 | sc & 15;
                }
                for l in 0..32 {
                    let v = (z(g * 32 + l + 51) % (1 << bits)) as u8;
                    block[offset + g / 2 * 32 + l] |= (v & 15) << (g % 2 * 4);
                    if bits == 5 && v >= 16 {
                        block[16 + l] |= 1 << g;
                    }
                    values.push(d * f64::from(sc) * f64::from(v) - min * f64::from(m));
                }
            }
        }
        Type::Q6K => {
            block[208..].copy_from_slice(&db);
            for g in 0..16 {
                let scale = (z(g + 71) - 125) as i8;
                block[192 + g] = scale as u8;
                for l in 0..16 {
                    let logical = g * 16 + l;
                    let v = (z(logical + 19) % 64) as u8;
                    let page = logical / 128;
                    let quarter = (logical % 128) / 32;
                    let lane = logical % 32;
                    block[page * 64 + quarter % 2 * 32 + lane] |= (v & 15) << (quarter / 2 * 4);
                    block[128 + page * 32 + lane] |= (v >> 4) << (quarter * 2);
                    values.push(d * f64::from(scale) * (f64::from(v) - 32.));
                }
            }
        }
        Type::Q8K => {
            block[..4].copy_from_slice(&(d as f32).to_le_bytes());
            for g in 0..16 {
                let mut sum = 0i16;
                for l in 0..16 {
                    let val = (z(g * 16 + l + 97) - 125) as i8;
                    block[4 + g * 16 + l] = val as u8;
                    sum += i16::from(val);
                    values.push(d * f64::from(val));
                }
                block[260 + g * 2..262 + g * 2].copy_from_slice(&sum.to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
    (block, values)
}

#[test]
fn logical_codes_matmul_and_selected_rows() {
    let mut count = 0;
    let mut products = 0;
    for dtype in FORMATS {
        for rows in [1, 3, 7] {
            for cols in [256, 512, 768] {
                let mut bytes = Vec::new();
                let mut expected = Vec::new();
                for b in 0..rows * cols / 256 {
                    let (raw, values) = make(dtype, b + rows + cols);
                    let v = KBlock::new(dtype, &raw).unwrap();
                    assert!(v.has_finite_scales());
                    assert_eq!(v.value(256), None);
                    for (a, e) in v.values().zip(&values) {
                        assert_eq!(f64::from(a), *e);
                        count += 1;
                    }
                    bytes.extend(raw);
                    expected.extend(values);
                }
                let matrix = Matrix::new(dtype, rows, cols, &bytes, Limits::default()).unwrap();
                for r in 0..rows {
                    assert_eq!(
                        matrix.row(r).unwrap(),
                        expected[r * cols..(r + 1) * cols]
                            .iter()
                            .map(|x| *x as f32)
                            .collect::<Vec<_>>()
                    );
                }
                assert!(matrix.row(rows).is_err());
                for batch in [1, 2, 11] {
                    let x: Vec<_> = (0..batch * cols)
                        .map(|i| ((i * 11 % 43) as f32 - 21.) / 64.)
                        .collect();
                    let mut oracle = Vec::new();
                    for b in 0..batch {
                        for r in 0..rows {
                            oracle.push(
                                (0..cols)
                                    .map(|i| f64::from(x[b * cols + i]) * expected[r * cols + i])
                                    .sum::<f64>(),
                            );
                        }
                    }
                    let ordinary = matrix.matmul(&x, batch, Config::default()).unwrap();
                    let tiled = matrix
                        .matmul(
                            &x,
                            batch,
                            Config {
                                activation_tile: 3,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    assert_eq!(ordinary.values, tiled.values);
                    for (&a, &e) in ordinary.values.iter().zip(&oracle) {
                        // Exact decoded weights; accumulation has ordinary
                        // increasing-index FP32 rounding (not F64).
                        let bound = 0.025 + 2e-6 * e.abs();
                        assert!((f64::from(a) - e).abs() <= bound, "{dtype:?} {a} {e}");
                        products += 1;
                    }
                    assert_eq!(ordinary.stats.weight_payload_bytes, bytes.len());
                    assert_eq!(
                        ordinary.stats.dense_f32_weight_equivalent_bytes,
                        rows * cols * 4
                    );
                }
            }
        }
    }
    println!("K packed logical wire scalar checks={count}; independent F64 products={products}");
}

#[test]
fn reject_incomplete_blocks_nonfinite_scales_and_limits() {
    for dtype in FORMATS {
        let (mut bytes, _) = make(dtype, 17);
        assert!(KBlock::new(dtype, &bytes[..bytes.len() - 1]).is_err());
        assert!(Matrix::new(dtype, 1, 255, &bytes, Limits::default()).is_err());
        assert!(Matrix::new(dtype, 2, 256, &bytes, Limits::default()).is_err());
        assert!(Matrix::new(
            dtype,
            1,
            256,
            &bytes,
            Limits {
                max_weight_elements: 255,
                ..Limits::default()
            }
        )
        .is_err());
        if dtype == Type::Q8K {
            let mut bad = bytes.clone();
            bad[260] ^= 1;
            assert!(KBlock::new(dtype, &bad).is_err());
            assert!(matches!(
                Matrix::new(dtype, 1, 256, &bad, Limits::default()),
                Err(aixr_gguf_matmul::Error::InvalidPackedMetadata)
            ));
            bad[..4].fill(0);
            bad[4..260].fill(0);
            assert!(KBlock::new(dtype, &bad).unwrap().values().all(|v| v == 0.));
            bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(!KBlock::new(dtype, &bytes).unwrap().has_finite_scales());
            assert!(Matrix::new(dtype, 1, 256, &bytes, Limits::default()).is_err());
            continue;
        }
        let scale_offset = match dtype {
            Type::Q2K => 80,
            Type::Q3K => 108,
            Type::Q4K | Type::Q5K => 0,
            Type::Q6K => 208,
            _ => unreachable!(),
        };
        bytes[scale_offset..scale_offset + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(!KBlock::new(dtype, &bytes).unwrap().has_finite_scales());
        assert!(matches!(
            Matrix::new(dtype, 1, 256, &bytes, Limits::default()),
            Err(aixr_gguf_matmul::Error::NonfiniteWeight)
        ));
    }
}
