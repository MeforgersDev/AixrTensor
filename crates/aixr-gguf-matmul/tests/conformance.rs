use aixr_gguf::Type;
use aixr_gguf_matmul::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
}
fn half(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1. } else { 1. };
    let exp = (bits >> 10) & 31;
    let mant = bits & 1023;
    if exp == 0 {
        sign * (mant as f64) * 2f64.powi(-24)
    } else {
        sign * (1. + mant as f64 / 1024.) * 2f64.powi(exp as i32 - 15)
    }
}
fn bfloat(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1. } else { 1. };
    let exp = (bits >> 7) & 255;
    let mant = bits & 127;
    if exp == 0 {
        sign * (mant as f64) * 2f64.powi(-133)
    } else {
        sign * (1. + mant as f64 / 128.) * 2f64.powi(exp as i32 - 127)
    }
}
fn generate(dtype: Type, rows: usize, cols: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::new();
    let mut dense = Vec::new();
    let halves = [
        0x0001u16, 0x8000, 0x3c01, 0xbc00, 0x3800, 0x4000, 0x3555, 0x8001, 0x0400,
    ];
    let bhalves = [
        0x0001u16, 0x8000, 0x3f81, 0xbf80, 0x3f00, 0x4000, 0x3eab, 0x8001, 0x0080,
    ];
    for _ in 0..rows {
        match dtype {
            Type::Q4_0 | Type::Q8_0 => {
                for _ in 0..cols / 32 {
                    let bits = halves[(rng.next() as usize) % halves.len()];
                    bytes.extend(bits.to_le_bytes());
                    let scale = half(bits);
                    let values: Vec<u8> = (0..if dtype == Type::Q4_0 { 16 } else { 32 })
                        .map(|_| rng.next() as u8)
                        .collect();
                    if dtype == Type::Q4_0 {
                        for &n in &values {
                            dense.push(scale * (i32::from(n % 16) - 8) as f64);
                        }
                        for &n in &values {
                            dense.push(scale * (i32::from(n / 16) - 8) as f64);
                        }
                    } else {
                        for &n in &values {
                            dense.push(scale * (n as i8) as f64);
                        }
                    }
                    bytes.extend(values);
                }
            }
            Type::F16 | Type::Bf16 => {
                for _ in 0..cols {
                    let i = (rng.next() as usize) % halves.len();
                    let bits = if dtype == Type::F16 {
                        halves[i]
                    } else {
                        bhalves[i]
                    };
                    bytes.extend(bits.to_le_bytes());
                    dense.push(if dtype == Type::F16 {
                        half(bits)
                    } else {
                        bfloat(bits)
                    });
                }
            }
            Type::Q2K | Type::Q3K | Type::Q4K | Type::Q5K | Type::Q6K | Type::Q8K => {
                unreachable!("K fixtures have separate tests")
            }
            Type::Tq1_0
            | Type::Tq2_0
            | Type::Ptq1_0
            | Type::Iq4Nl
            | Type::Iq4Xs
            | Type::Iq2Xxs
            | Type::Iq2Xs
            | Type::Iq3Xxs
            | Type::Iq1S
            | Type::Iq3S
            | Type::Iq2S
            | Type::Iq1M => {
                unreachable!("lowbit fixture has separate native test")
            }
            Type::F32 => {
                for _ in 0..cols {
                    let x = (rng.next() as i32 as f32) / (i32::MAX as f32);
                    bytes.extend(x.to_le_bytes());
                    dense.push(f64::from(x));
                }
            }
        }
    }
    (bytes, dense)
}
fn oracle(w: &[f64], x: &[f32], rows: usize, cols: usize, batch: usize) -> (Vec<f64>, Vec<f64>) {
    let mut result = vec![0.; rows * batch];
    let mut abs = vec![0.; rows * batch];
    for j in 0..cols {
        for i in 0..batch {
            for r in 0..rows {
                let term = w[r * cols + j] * f64::from(x[i * cols + j]);
                result[i * rows + r] += term;
                abs[i * rows + r] += term.abs();
            }
        }
    }
    (result, abs)
}
#[test]
fn random_independent_f64_and_tile_invariance() {
    let mut rng = Rng(432);
    for dtype in [Type::Q4_0, Type::Q8_0, Type::F16, Type::Bf16, Type::F32] {
        for rows in [1, 3, 7] {
            for cols in if matches!(dtype, Type::Q4_0 | Type::Q8_0) {
                [32, 64, 96]
            } else {
                [1, 17, 33]
            } {
                for batch in [1, 2, 5, 9] {
                    let (w, dense) = generate(dtype, rows, cols, &mut rng);
                    let x: Vec<_> = (0..batch * cols)
                        .map(|_| rng.next() as i32 as f32 / (i32::MAX as f32))
                        .collect();
                    let matrix = Matrix::new(dtype, rows, cols, &w, Limits::default()).unwrap();
                    let (expected, abs) = oracle(&dense, &x, rows, cols, batch);
                    assert_eq!(matrix.bytes().as_ptr(), w.as_ptr());
                    let a = matrix
                        .matmul(
                            &x,
                            batch,
                            Config {
                                activation_tile: 1,
                                ..Config::default()
                            },
                        )
                        .unwrap();
                    for tile in [2, 3, 8, usize::MAX] {
                        let b = matrix
                            .matmul(
                                &x,
                                batch,
                                Config {
                                    activation_tile: tile,
                                    ..Config::default()
                                },
                            )
                            .unwrap();
                        assert_eq!(a.values, b.values);
                        assert_eq!(
                            b.stats.scalar_weight_decodes,
                            rows * cols * batch.div_ceil(tile)
                        );
                    }
                    let eps = f64::from(f32::EPSILON) / 2.;
                    // Standard gamma bound for rounded F32 products and accumulation,
                    // plus absolute allowance for subnormal arithmetic.
                    let n = (2 * cols) as f64;
                    let gamma = n * eps / (1. - n * eps);
                    for ((actual, e), s) in a.values.iter().zip(expected).zip(abs) {
                        assert!(
                            (f64::from(*actual) - e).abs() <= gamma * s + 1e-35,
                            "{dtype:?} {actual} {e}"
                        );
                    }
                    assert_eq!(a.stats.multiply_adds, rows * cols * batch);
                    assert_eq!(a.stats.weight_payload_bytes, w.len());
                }
            }
        }
    }
}
fn upstream_weights(dtype: Type) -> Vec<u8> {
    let mut bytes = Vec::new();
    for row in 0..2 {
        for k in 0..2 {
            bytes.extend(
                (if (row + k) % 2 == 0 {
                    0x3800u16
                } else {
                    0xbc00
                })
                .to_le_bytes(),
            );
            if dtype == Type::Q4_0 {
                for j in 0..16u8 {
                    bytes.push(((j + row + k) % 16) | (((15 - j + row + 2 * k) % 16) << 4));
                }
            } else {
                for j in 0..32i32 {
                    bytes.push(
                        (((j * 7 + i32::from(row) * 3 + i32::from(k) * 11) % 127) - 63) as i8 as u8,
                    );
                }
            }
        }
    }
    bytes
}
#[test]
fn upstream_exact_grid_dot_and_off_grid_difference() {
    let observed: Vec<Vec<u32>> = include_str!("upstream-dot-bits.txt")
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|s| u32::from_str_radix(s, 16).unwrap())
                .collect()
        })
        .collect();
    let x: Vec<_> = (0..3)
        .flat_map(|batch| {
            (0..2).flat_map(move |k| {
                (0..32).map(move |j| {
                    (((j * 3 + batch * 5 + k * 7) % 31) - 15) as f32
                        * if k == 0 { 0.5 } else { 2.0 }
                })
            })
        })
        .collect();
    for (index, dtype) in [Type::Q4_0, Type::Q8_0].into_iter().enumerate() {
        let w = upstream_weights(dtype);
        let matrix = Matrix::new(dtype, 2, 64, &w, Limits::default()).unwrap();
        let y = matrix.matmul(&x, 3, Config::default()).unwrap();
        for (b, line) in observed[..3].iter().enumerate() {
            for r in 0..2 {
                assert_eq!(y.values[b * 2 + r].to_bits(), line[r * 2 + index]);
            }
        }
    }
    let mut w = 0x3800u16.to_le_bytes().to_vec();
    for j in 0..16u8 {
        w.push(j | ((15 - j) << 4));
    }
    let x: Vec<_> = (0..32).map(|j| (j - 11) as f32 / 13.).collect();
    let product = Matrix::new(Type::Q4_0, 1, 32, &w, Limits::default())
        .unwrap()
        .matvec(&x, Config::default())
        .unwrap();
    // Same unquantized activation matches upstream scalar dequantized dot bits,
    // whereas actual GGML Q8 quantizer + quantized integer dot differs.
    assert_eq!(product.values[0].to_bits(), observed[3][0]);
    assert_ne!(product.values[0].to_bits(), observed[3][1]);
}
fn gguf_fixture() -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend(1u64.to_le_bytes());
    v.extend(0u64.to_le_bytes());
    v.extend(6u64.to_le_bytes());
    v.extend(b"matrix");
    v.extend(2u32.to_le_bytes());
    v.extend(64u64.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    v.extend(2u32.to_le_bytes());
    v.extend(0u64.to_le_bytes());
    v.resize(v.len().div_ceil(32) * 32, 0);
    v.extend(upstream_weights(Type::Q4_0));
    v.resize(v.len().div_ceil(32) * 32, 0);
    v
}
#[test]
fn actual_container_borrowed_matvec() {
    let bytes = gguf_fixture();
    let parsed = aixr_gguf::parse(&bytes, &aixr_gguf::Limits::default()).unwrap();
    let data = parsed.tensor("matrix").unwrap();
    let w = Matrix::from_tensor(&data, Limits::default()).unwrap();
    assert_eq!(w.shape(), [2, 64]);
    assert_eq!(data.bytes().as_ptr(), w.bytes().as_ptr());
    let x = vec![1.; 64];
    let y = w.matvec(&x, Config::default()).unwrap();
    let dense = data.decode().unwrap();
    for (r, row) in dense.as_chunks::<64>().0.iter().enumerate() {
        assert_eq!(y.values[r], row.iter().sum::<f32>());
    }
    assert_eq!(y.stats.weight_payload_bytes, 72);
    assert_eq!(y.stats.dense_f32_weight_equivalent_bytes, 512);
    assert_eq!(y.stats.activation_payload_bytes, 256);
    assert_eq!(y.stats.output_payload_bytes, 8);
}
#[test]
fn limits_and_empty_batch() {
    let raw = [0u8; 18];
    let w = Matrix::new(Type::Q4_0, 1, 32, &raw, Limits::default()).unwrap();
    let empty = w.matmul(&[], 0, Config::default()).unwrap();
    assert!(empty.values.is_empty());
    assert_eq!(empty.stats.scalar_weight_decodes, 0);
    let input = [1.; 32];
    for cfg in [
        Config {
            activation_tile: 0,
            ..Config::default()
        },
        Config {
            limits: Limits {
                max_weight_elements: 31,
                ..Limits::default()
            },
            ..Config::default()
        },
        Config {
            limits: Limits {
                max_activation_elements: 31,
                ..Limits::default()
            },
            ..Config::default()
        },
        Config {
            limits: Limits {
                max_output_elements: 0,
                ..Limits::default()
            },
            ..Config::default()
        },
        Config {
            limits: Limits {
                max_multiply_adds: 31,
                ..Limits::default()
            },
            ..Config::default()
        },
    ] {
        assert!(w.matvec(&input, cfg).is_err());
    }
    assert_eq!(
        w.matmul(&[], usize::MAX, Config::default()),
        Err(Error::Overflow)
    );
    assert_eq!(
        w.matvec(&input[..31], Config::default()),
        Err(Error::Length {
            expected: 32,
            actual: 31
        })
    );
    assert_eq!(
        w.matvec(&[f32::NAN; 32], Config::default()),
        Err(Error::NonfiniteActivation)
    );
    assert!(matches!(
        Matrix::new(Type::Q4_0, 1, 31, &raw, Limits::default()),
        Err(Error::Shape)
    ));
    assert!(matches!(
        Matrix::new(Type::Q4_0, 0, 32, &[], Limits::default()),
        Err(Error::Shape)
    ));
    assert!(matches!(
        Matrix::new(Type::Q8_0, usize::MAX, 32, &[], Limits::default()),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        Matrix::new(Type::Q4_0, 1, 32, &raw[..17], Limits::default()),
        Err(Error::Length { .. })
    ));
}
#[test]
fn reject_nonfinite_weights_and_output() {
    for (dtype, raw) in [
        (Type::F32, f32::NAN.to_le_bytes().to_vec()),
        (Type::F16, 0x7c00u16.to_le_bytes().to_vec()),
        (Type::Bf16, 0x7fc0u16.to_le_bytes().to_vec()),
    ] {
        assert!(matches!(
            Matrix::new(dtype, 1, 1, &raw, Limits::default()),
            Err(Error::NonfiniteWeight)
        ));
    }
    for (dtype, bytes) in [(Type::Q4_0, 18), (Type::Q8_0, 34)] {
        let mut raw = vec![0; bytes];
        raw[..2].copy_from_slice(&0xfc00u16.to_le_bytes());
        assert!(matches!(
            Matrix::new(dtype, 1, 32, &raw, Limits::default()),
            Err(Error::NonfiniteWeight)
        ));
    }
    let raw = f32::MAX.to_le_bytes();
    let w = Matrix::new(Type::F32, 1, 1, &raw, Limits::default()).unwrap();
    assert_eq!(
        w.matvec(&[2.], Config::default()),
        Err(Error::NonfiniteOutput)
    );
}
