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

#[path = "support/kblock_fixture.rs"]
mod kblock_fixture;
use kblock_fixture::make;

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
