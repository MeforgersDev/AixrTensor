//! Real upstream block encode/decode and actual native direct product.
use aixr_gguf::{
    encoder::{encode_block, EncodeType},
    IqGridBlock, Type,
};
use aixr_gguf_matmul::{Config, Matrix};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let exe = args.next().ok_or("actual reference executable")?;
    let folder = std::path::PathBuf::from(args.next().ok_or("scratch folder")?);
    std::fs::create_dir_all(&folder)?;
    let mut total = 0;
    let mut products = 0;
    for format in [
        Type::Iq2Xxs,
        Type::Iq2Xs,
        Type::Iq2S,
        Type::Iq3Xxs,
        Type::Iq3S,
        Type::Iq1S,
        Type::Iq1M,
    ] {
        let ty = format;
        let (n, b) = ty.block();
        let blocks = 64;
        let values: Vec<_> = (0..n * blocks)
            .map(|i| {
                let k = i / n;
                if k == 0 {
                    0.
                } else if k == 1 {
                    -0.
                } else {
                    (((i * 71 + k * 97 + (i / 13) * 19) % 509) as f32 / 254. - 1.)
                        * 2f32.powi((k % 11) as i32 - 6)
                }
            })
            .collect();
        let mut encoded = vec![0; blocks * b];
        let mut state = 0x9e3779b9u32;
        for chunk in encoded.chunks_exact_mut(b) {
            for byte in chunk.iter_mut() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                *byte = state as u8;
            }
            if ty == Type::Iq1M {
                // Assemble a known finite global scale without changing group fields.
                for (k, nibble) in [0, 0, 12, 3].into_iter().enumerate() {
                    chunk[49 + 2 * k] = (chunk[49 + 2 * k] & 15) | (nibble << 4);
                }
            } else {
                chunk[..2].copy_from_slice(&0x3800u16.to_le_bytes());
            }
        }
        let src = folder.join("source.f32");
        let native = folder.join("native.wire");
        let reference = folder.join("reference.wire");
        let decoded = folder.join("decoded.f32");
        std::fs::write(
            &src,
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        std::fs::write(&native, &encoded)?;
        for mode in ["decode", "encode", "native"] {
            let native_blocks = 8;
            let (count, raw_native) = if mode == "native" {
                let format = match ty {
                    Type::Iq2Xxs => EncodeType::Iq2Xxs,
                    Type::Iq2Xs => EncodeType::Iq2Xs,
                    Type::Iq2S => EncodeType::Iq2S,
                    Type::Iq3Xxs => EncodeType::Iq3Xxs,
                    Type::Iq3S => EncodeType::Iq3S,
                    Type::Iq1S => EncodeType::Iq1S,
                    Type::Iq1M => EncodeType::Iq1M,
                    _ => unreachable!(),
                };
                let mut packed = vec![0; native_blocks * b];
                for (values, block) in values[n * 2..n * (native_blocks + 2)]
                    .chunks_exact(n)
                    .zip(packed.chunks_exact_mut(b))
                {
                    encode_block(
                        format,
                        values,
                        &(0..n)
                            .map(|i| if i % 13 == 0 { 0.125 } else { 1. })
                            .collect::<Vec<_>>(),
                        block,
                    )?;
                    let decoded = IqGridBlock::new(ty, block)?.values().collect::<Vec<_>>();
                    let loss = values
                        .iter()
                        .zip(&decoded)
                        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                        .sum::<f64>();
                    let energy = values.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                    assert!(
                        loss < energy,
                        "{ty:?} native quantizer must beat zero: {loss} / {energy}"
                    );
                }
                std::fs::write(&native, &packed)?;
                (native_blocks * n, Some(packed))
            } else {
                (values.len(), None)
            };
            let input = if mode != "encode" { &native } else { &src };
            let status = std::process::Command::new(&exe)
                .args([
                    ty.wire_id().to_string(),
                    count.to_string(),
                    (if mode == "native" { "decode" } else { mode }).into(),
                ])
                .arg(input)
                .arg(&reference)
                .arg(&decoded)
                .status()?;
            if !status.success() {
                return Err(format!("reference {format:?} {mode} failed: {status}").into());
            }
            let raw = if let Some(raw) = raw_native {
                raw
            } else if mode == "decode" {
                encoded.clone()
            } else {
                std::fs::read(&reference)?
            };
            let expected = std::fs::read(&decoded)?;
            assert_eq!(expected.len(), count * 4);
            let result: Vec<_> = raw
                .chunks_exact(b)
                .flat_map(|x| {
                    IqGridBlock::new(ty, x)
                        .unwrap()
                        .values()
                        .collect::<Vec<_>>()
                })
                .collect();
            for (i, (r, d)) in expected.as_chunks::<4>().0.iter().zip(&result).enumerate() {
                assert_eq!(
                    u32::from_le_bytes(*r),
                    d.to_bits(),
                    "{format:?} {mode} bit {i}"
                );
            }
            total += result.len();
            let rows = 8;
            let cols = count / rows;
            let matrix = Matrix::new(ty, rows, cols, &raw, Default::default())?;
            let x: Vec<_> = (0..cols * 3)
                .map(|i| ((i * 13 + 7) % 113) as f32 / 128. - 0.5)
                .collect();
            let timer = std::time::Instant::now();
            let p = matrix.matmul(
                &x,
                3,
                Config {
                    activation_tile: 3,
                    ..Default::default()
                },
            )?;
            let elapsed = timer.elapsed();
            let mut max = 0f64;
            for t in 0..3 {
                for r in 0..rows {
                    let want = (0..cols)
                        .map(|c| f64::from(result[r * cols + c]) * f64::from(x[t * cols + c]))
                        .sum::<f64>();
                    let actual = f64::from(p.values[t * rows + r]);
                    let error = (want - actual).abs();
                    assert!(
                        error < 3e-4 + 3e-5 * want.abs(),
                        "{format:?} {mode} product {error}"
                    );
                    max = max.max(error);
                    products += 1;
                }
            }
            println!("{format:?} {mode}: {} exact decoded bits, 24 direct products max abs={max:.12e}; borrowed={} B vs dense={} B; call elapsed {:?} (single sample, no speed claim)",result.len(),p.stats.weight_payload_bytes,p.stats.dense_f32_weight_equivalent_bytes,elapsed);
        }
    }
    println!("actual GGML IQ grid encoded/decoded bits={total}; independent direct product values={products}");
    Ok(())
}
