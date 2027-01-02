use aixr_gguf::Type;
use aixr_gguf_matmul::{Config, Limits, Matrix, Q8ActivationPolicy};
use aixr_precision::F16;
#[test]
fn q8_activation_batched_policy_and_ggml() {
    let reference = std::env::var_os("AIXR_Q8_ACTIVATION_REFERENCE").map(|p| {
        let out = std::process::Command::new(p).output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    });
    let direct = std::env::var_os("AIXR_Q8_ACTIVATION_REFERENCE").map(|p| {
        let out = std::process::Command::new(p)
            .arg("direct")
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    });
    let mut direct_records = direct.as_ref().map(|s| s.lines());
    let mut direct_exact = 0;
    let mut records = reference.as_ref().map(|s| s.lines());
    let mut count = 0;
    let mut external = 0;
    let mut max_error = 0f64;
    for cols in [32usize, 64, 128] {
        for rows in [1usize, 5, 9] {
            for batch in [1usize, 4, 7] {
                let mut weights = vec![];
                for r in 0..rows {
                    for k in 0..cols / 32 {
                        weights.extend_from_slice(
                            &[0x3000u16, 0x3400, 0x3800, 0x3c00][(r + k) % 4].to_le_bytes(),
                        );
                        weights.extend(
                            (0..32).map(|j| {
                                (((r * 17 + k * 11 + j * 7) % 201) as i32 - 100) as i8 as u8
                            }),
                        );
                    }
                }
                let x = (0..batch)
                    .flat_map(|b| {
                        (0..cols).map(move |j| {
                            (((b * 23 + j * 19 + 5) % 257) as i32 - 128) as f32 / 128.
                        })
                    })
                    .collect::<Vec<_>>();
                let matrix =
                    Matrix::new(Type::Q8_0, rows, cols, &weights, Limits::default()).unwrap();
                let p = matrix
                    .matmul_q8_activation(&x, batch, Config::default())
                    .unwrap();
                let fused = matrix
                    .matmul_q8_activation_with_policy(
                        &x,
                        batch,
                        Config::default(),
                        Q8ActivationPolicy::FusedEightLaneNearestEven,
                    )
                    .unwrap();
                let portable = matrix
                    .matmul_q8_activation_with_policy(
                        &x,
                        batch,
                        Config::default(),
                        Q8ActivationPolicy::FusedEightLaneNearestEvenPortable,
                    )
                    .unwrap();
                assert_eq!(fused.values, portable.values);
                for tile in [1, 2, 3, 32] {
                    assert_eq!(
                        fused.values,
                        matrix
                            .matmul_q8_activation_with_policy(
                                &x,
                                batch,
                                Config {
                                    activation_tile: tile,
                                    ..Default::default()
                                },
                                Q8ActivationPolicy::FusedEightLaneNearestEven
                            )
                            .unwrap()
                            .values
                    );
                    let q = matrix
                        .matmul_q8_activation(
                            &x,
                            batch,
                            Config {
                                activation_tile: tile,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    assert_eq!(p.values, q.values);
                    assert_eq!(q.stats.multiply_adds, rows * cols * batch);
                }
                for b in 0..batch {
                    for r in 0..rows {
                        let mut sum = 0f64;
                        for k in 0..cols / 32 {
                            let a = &x[b * cols + k * 32..b * cols + (k + 1) * 32];
                            let d = a.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
                            let sd = f64::from(F16::from_f32(d).to_f32());
                            let w =
                                &weights[(r * cols / 32 + k) * 34..(r * cols / 32 + k + 1) * 34];
                            let sw = f64::from(
                                F16::from_bits(u16::from_le_bytes([w[0], w[1]])).to_f32(),
                            );
                            for (j, &v) in a.iter().enumerate() {
                                let q = if d == 0. {
                                    0.
                                } else {
                                    (v * (1. / d)).round().clamp(-127., 127.)
                                };
                                sum += (w[2 + j] as i8) as f64 * f64::from(q) * sw * sd;
                            }
                        }
                        let actual = f64::from(p.values[b * rows + r]);
                        let err = (sum - actual).abs();
                        max_error = max_error.max(err);
                        assert!(err <= 1e-4 + sum.abs() * 2e-6);
                        count += 1;
                    }
                }
                if let Some(lines) = direct_records.as_mut() {
                    let mut record = lines.next().unwrap().split_whitespace();
                    for n in [cols, rows, batch] {
                        assert_eq!(record.next().unwrap().parse::<usize>().unwrap(), n);
                    }
                    for &got in &fused.values {
                        let expected = record.next().unwrap().parse::<f32>().unwrap();
                        assert_eq!(
                            got.to_bits(),
                            expected.to_bits(),
                            "direct fused {cols}/{rows}/{batch}: {got} vs {expected}"
                        );
                        direct_exact += 1;
                    }
                    assert!(record.next().is_none());
                }
                if let Some(lines) = records.as_mut() {
                    let mut v = lines.next().unwrap().split_whitespace();
                    for n in [cols, rows, batch] {
                        assert_eq!(v.next().unwrap().parse::<usize>().unwrap(), n);
                    }
                    for &got in &p.values {
                        let expected = v.next().unwrap().parse::<f64>().unwrap();
                        let diff = (expected - f64::from(got)).abs();
                        assert!(
                            diff <= 1e-4 + expected.abs() * 2e-6,
                            "{cols}/{rows}/{batch}: {got} vs {expected}"
                        );
                        max_error = max_error.max(diff);
                        external += 1;
                    }
                    assert!(v.next().is_none());
                }
            }
        }
    }
    assert!(records.is_none_or(|mut r| r.next().is_none()));
    assert!(direct_records.is_none_or(|mut r| r.next().is_none()));
    println!("Fused eight-lane Q8 portable policy: {direct_exact} bit-exact actual AVX2 GGML direct dot results.");
    println!("Packed Q8 activation native 27 geometries, {count} independent F64 values, {external} actual GGML values, maximum error {max_error:e}");
}

#[test]
fn q4_weights_q8_activation_and_panel_exactness() {
    let rows = 11;
    let cols = 96;
    let batch = 9;
    let mut w = vec![];
    for r in 0..rows {
        for b in 0..cols / 32 {
            w.extend_from_slice(&[0x3000u16, 0x3400, 0x3800][(r + b) % 3].to_le_bytes());
            w.extend((0..16).map(|j| ((r * 13 + b * 31 + j * 51) % 256) as u8));
        }
    }
    let x: Vec<_> = (0..batch * cols)
        .map(|i| ((i * 37 % 503) as f32 - 251.) / 251.)
        .collect();
    let m = Matrix::new(Type::Q4_0, rows, cols, &w, Limits::default()).unwrap();
    let scalar = m
        .matmul_q8_activation(&x, batch, Config::default())
        .unwrap();
    let fused = m
        .matmul_q8_activation_with_policy(
            &x,
            batch,
            Config::default(),
            Q8ActivationPolicy::FusedEightLaneNearestEven,
        )
        .unwrap();
    let portable = m
        .matmul_q8_activation_with_policy(
            &x,
            batch,
            Config::default(),
            Q8ActivationPolicy::FusedEightLaneNearestEvenPortable,
        )
        .unwrap();
    assert_eq!(
        fused.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        portable
            .values
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    for b in 0..batch {
        for r in 0..rows {
            let mut expected = 0f32;
            for block in 0..cols / 32 {
                let a = &x[b * cols + block * 32..b * cols + (block + 1) * 32];
                let d = a.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
                let scale = F16::from_f32(d).to_f32();
                let w = &w[(r * cols / 32 + block) * 18..(r * cols / 32 + block + 1) * 18];
                let sw = F16::from_bits(u16::from_le_bytes([w[0], w[1]])).to_f32();
                let dot = a
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let weight =
                            i32::from((w[2 + i % 16] >> if i < 16 { 0 } else { 4 }) & 15) - 8;
                        let q = if scale == 0. {
                            0
                        } else {
                            (v * (1. / d)).round().clamp(-127., 127.) as i32
                        };
                        weight * q
                    })
                    .sum::<i32>();
                expected += (sw * scale) * dot as f32;
            }
            assert_eq!(scalar.values[b * rows + r].to_bits(), expected.to_bits());
        }
    }
    // Default F32 activation path preserves the reference scalar rounding
    // across the packed batch and its non-multiple tail.
    let a = m
        .matmul(
            &x,
            batch,
            Config {
                activation_tile: 1,
                ..Default::default()
            },
        )
        .unwrap();
    let b = m
        .matmul(
            &x,
            batch,
            Config {
                activation_tile: 8,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        a.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(b.stats.scalar_weight_decodes, rows * cols * 2);
}
