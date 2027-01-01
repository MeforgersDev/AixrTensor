use aixr_gguf::encoder::{decode_block, encode_block, EncodeType};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let exe = std::env::args_os().nth(1).ok_or("reference executable")?;
    let folder = std::path::PathBuf::from(
        std::env::args_os()
            .nth(2)
            .ok_or("scratch output directory")?,
    );
    std::fs::create_dir_all(&folder)?;
    let mut total = 0;
    let mut max_rel = 0f64;
    for f in [
        EncodeType::F16,
        EncodeType::Bf16,
        EncodeType::Q4_0,
        EncodeType::Q8_0,
        EncodeType::Q2K,
        EncodeType::Q3K,
        EncodeType::Q4K,
        EncodeType::Q5K,
        EncodeType::Q6K,
    ] {
        let (n, b) = f.dtype().block();
        let blocks = if n == 1 { 4096 } else { 64 };
        let mut packed = vec![0; blocks * b];
        let mut expected = Vec::new();
        let mut source = Vec::new();
        for j in 0..blocks {
            let x: Vec<_> = (0..n)
                .map(|i| {
                    if j == 0 {
                        0.
                    } else if j == 1 {
                        -0.
                    } else if j == 2 {
                        0.125
                    } else if j == 3 {
                        -0.75
                    } else {
                        let v = ((i * 71 + j * 97 + i / 13 * 19) % 509) as f32 / 254. - 1.;
                        v * 2f32.powi((j % 13) as i32 - 7)
                    }
                })
                .collect();
            let w: Vec<_> = (0..n)
                .map(|i| if i % 13 == 0 { 0.0001 } else { 1. })
                .collect();
            let raw = &mut packed[j * b..(j + 1) * b];
            encode_block(f, &x, &w, raw)?;
            let mut decoded = vec![0.; n];
            decode_block(f.dtype(), raw, &mut decoded)?;
            expected.extend(decoded);
            source.extend(x);
        }
        let in_file = folder.join(format!("{}.packed", f.dtype().wire_id()));
        let out_file = folder.join(format!("{}.f32", f.dtype().wire_id()));
        std::fs::write(&in_file, &packed)?;
        let status = std::process::Command::new(&exe)
            .args([f.dtype().wire_id().to_string(), (n * blocks).to_string()])
            .arg(in_file)
            .arg(&out_file)
            .status()?;
        if !status.success() {
            return Err(format!("external decode {f:?}: {status}").into());
        }
        let ref_bytes = std::fs::read(out_file)?;
        assert_eq!(ref_bytes.len(), expected.len() * 4);
        for (i, (wire, &value)) in ref_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&expected)
            .enumerate()
        {
            assert_eq!(
                u32::from_le_bytes(*wire),
                value.to_bits(),
                "{f:?} decoded bits {i}"
            );
        }
        total += expected.len();
        let (err, base) = source
            .iter()
            .zip(&expected)
            .fold((0f64, 0f64), |(a, b), (&x, &y)| {
                let x = f64::from(x);
                let y = f64::from(y);
                (a + (x - y).powi(2), b + x * x)
            });
        let relative = (err / base).sqrt();
        let bound = match f {
            EncodeType::F16 => 0.001,
            EncodeType::Bf16 => 0.005,
            EncodeType::Q4_0 | EncodeType::Q4K => 0.2,
            EncodeType::Q8_0 => 0.02,
            EncodeType::Q2K => 0.5,
            EncodeType::Q3K => 0.35,
            EncodeType::Q5K => 0.12,
            EncodeType::Q6K => 0.07,
            _ => unreachable!(),
        };
        assert!(relative < bound, "{f:?} reconstruction {relative}");
        max_rel = max_rel.max(relative);
        println!("{f:?}: {} decoded F32 bits equal; independently measured relative L2={relative:.8e} (bound {bound})",expected.len());
    }
    println!("all actual upstream decoded {total} exact native-generated values; maximum format error={max_rel:.8e}");
    Ok(())
}
