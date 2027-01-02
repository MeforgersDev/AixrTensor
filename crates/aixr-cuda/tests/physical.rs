// SPDX-License-Identifier: AGPL-3.0-only
//! Physical execution requires a real CUDA driver and device.
use aixr_cuda::{discover, Binary, Limits, Session};

#[test]
#[ignore = "requires physical NVIDIA CUDA device"]
fn native_f32_binary_and_matmul() {
    let info = discover().expect("CUDA driver");
    assert!(!info.is_empty(), "no NVIDIA device");
    let session = Session::new(
        info[0].ordinal,
        Limits {
            max_device_bytes: 1 << 20,
            max_buffer_elements: 10000,
            max_matmul_terms: 100000,
        },
    )
    .unwrap();
    for len in [0, 1, 255, 256, 257, 999] {
        let a = (0..len)
            .map(|i| (i as f32 - 500.) / 16.)
            .collect::<Vec<_>>();
        let b = (0..len)
            .map(|i| ((i % 17) as f32 - 8.) / 8.)
            .collect::<Vec<_>>();
        let ga = session.upload(&a).unwrap();
        let gb = session.upload(&b).unwrap();
        for op in [Binary::Add, Binary::Mul, Binary::Sub] {
            let actual = session
                .download(&session.binary(&ga, &gb, op).unwrap())
                .unwrap();
            let expected = a
                .iter()
                .zip(&b)
                .map(|(a, b)| match op {
                    Binary::Add => a + b,
                    Binary::Mul => a * b,
                    Binary::Sub => a - b,
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }
    }
    for (m, k, n) in [(0, 5, 3), (6, 0, 7), (1, 7, 19), (17, 9, 31)] {
        let a = (0..m * k)
            .map(|i| (i % 19) as f32 / 8. - 1.)
            .collect::<Vec<_>>();
        let b = (0..k * n)
            .map(|i| (i % 23) as f32 / 16. - 1.)
            .collect::<Vec<_>>();
        let ga = session.upload(&a).unwrap();
        let gb = session.upload(&b).unwrap();
        let out = session.matmul(&ga, &gb, m, k, n).unwrap();
        let actual = session.download(&out).unwrap();
        let expected = (0..m)
            .flat_map(|row| {
                let a = &a;
                let b = &b;
                (0..n).map(move |col| {
                    (0..k).fold(0.0f32, |sum, z| sum + a[row * k + z] * b[z * n + col])
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert!(session.matmul(&ga, &gb, m + 1, k, n + 1).is_err() || k == 0);
    }
    assert_eq!(session.live_device_bytes(), 0);
    assert!(session.upload(&vec![0.; 10001]).is_err());
    let src = session.upload(&[1., 2., 3., 4.]).unwrap();
    let address = unsafe { session.synchronized_device_address(&src).unwrap() };
    let copied = session.copy_buffer(&src).unwrap();
    assert_eq!(session.download(&copied).unwrap(), vec![1., 2., 3., 4.]);
    let imported = unsafe {
        session
            .copy_from_foreign_synchronized(address + 4, 2)
            .unwrap()
    };
    assert_eq!(session.download(&imported).unwrap(), vec![2., 3.]);
    assert!(unsafe { session.copy_from_foreign_synchronized(address + 4, 4) }.is_err());
    let other = Session::new(info[0].ordinal, Limits::default()).unwrap();
    let buffer = other.upload(&[1.]).unwrap();
    assert!(session.download(&buffer).is_err());
    assert!(session.dispatches() > 0);
}

#[test]
#[ignore = "requires physical NVIDIA CUDA device"]
fn resident_attention_against_dense_f64_oracle() {
    use aixr_cuda::{AttentionOptions, AttentionShape};
    let info = discover().expect("CUDA driver");
    let session = Session::new(info[0].ordinal, Limits::default()).unwrap();
    for (batch, qh, kh, ql, kl, d, dv, causal, qs, ks) in [
        (1, 1, 1, 1, 1, 3, 5, false, 0, 0),
        (2, 4, 2, 3, 7, 9, 5, false, 0, 0),
        (2, 6, 2, 5, 7, 3, 4, true, 2, 1),
        (1, 4, 1, 5, 7, 5, 6, true, 0, 8),
        (1, 2, 1, 5, 0, 7, 3, true, 0, 0),
        (1, 2, 1, 0, 5, 9, 4, true, 0, 0),
        (2, 4, 2, 5, 6, 3, 17, true, 10, 11),
    ] {
        let shape = AttentionShape {
            batch,
            query_heads: qh,
            kv_heads: kh,
            query_rows: ql,
            key_rows: kl,
            key_width: d,
            value_width: dv,
        };
        let options = AttentionOptions {
            causal,
            query_start: qs,
            key_start: ks,
            ..Default::default()
        };
        let q = (0..batch * qh * ql * d)
            .map(|i| (i % 19) as f32 / 8. - 1.)
            .collect::<Vec<_>>();
        let k = (0..batch * kh * kl * d)
            .map(|i| (i % 23) as f32 / 8. - 1.)
            .collect::<Vec<_>>();
        let v = (0..batch * kh * kl * dv)
            .map(|i| (i % 13) as f32 / 4. - 1.)
            .collect::<Vec<_>>();
        let gq = session.upload(&q).unwrap();
        let gk = session.upload(&k).unwrap();
        let gv = session.upload(&v).unwrap();
        let go = session
            .scaled_dot_product_attention(&gq, &gk, &gv, shape, options)
            .unwrap();
        let got = session.download(&go).unwrap();
        let mut expected = Vec::new();
        let scale = 1.0 / (d as f64).sqrt();
        for b in 0..batch {
            for h in 0..qh {
                for i in 0..ql {
                    let khead = b * kh + h / (qh / kh);
                    let mut scores = Vec::new();
                    for j in 0..kl {
                        if !causal || ks + j as u64 <= qs + i as u64 {
                            let dot = (0..d)
                                .map(|z| {
                                    q[((b * qh + h) * ql + i) * d + z] as f64
                                        * k[(khead * kl + j) * d + z] as f64
                                })
                                .sum::<f64>();
                            scores.push((j, dot * scale));
                        }
                    }
                    let max = scores
                        .iter()
                        .map(|(_, s)| *s)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let den = scores.iter().map(|(_, s)| (s - max).exp()).sum::<f64>();
                    for z in 0..dv {
                        let value = if scores.is_empty() {
                            0.
                        } else {
                            scores
                                .iter()
                                .map(|(j, s)| {
                                    (s - max).exp() / den * v[(khead * kl + j) * dv + z] as f64
                                })
                                .sum()
                        };
                        expected.push(value);
                    }
                }
            }
        }
        assert_eq!(got.len(), expected.len());
        for (actual, expected) in got.iter().zip(expected) {
            assert!(
                (*actual as f64 - expected).abs() < 5e-5,
                "{shape:?}: {actual} != {expected}"
            );
        }
        let budget = AttentionOptions {
            max_work_terms: 0,
            ..options
        };
        if batch * qh * ql * kl * dv > 0 {
            assert!(session
                .scaled_dot_product_attention(&gq, &gk, &gv, shape, budget)
                .is_err());
        }
    }
    // Unread masked NaN key/value, and +Inf scores averaging.
    let shape = AttentionShape {
        batch: 1,
        query_heads: 1,
        kv_heads: 1,
        query_rows: 1,
        key_rows: 2,
        key_width: 1,
        value_width: 1,
    };
    let q = session.upload(&[1.]).unwrap();
    let k = session.upload(&[1., f32::NAN]).unwrap();
    let v = session.upload(&[5., f32::NAN]).unwrap();
    let out = session
        .scaled_dot_product_attention(
            &q,
            &k,
            &v,
            shape,
            AttentionOptions {
                causal: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(session.download(&out).unwrap(), vec![5.]);
    let k = session.upload(&[f32::INFINITY, f32::INFINITY]).unwrap();
    let v = session.upload(&[7., 9.]).unwrap();
    let out = session
        .scaled_dot_product_attention(&q, &k, &v, shape, AttentionOptions::default())
        .unwrap();
    assert_eq!(session.download(&out).unwrap(), vec![8.]);
}

#[test]
#[ignore = "requires physical NVIDIA CUDA device"]
fn resident_attention_backward_against_dense_f64_oracle() {
    use aixr_cuda::{AttentionBackwardOptions, AttentionOptions, AttentionShape};
    let info = discover().expect("CUDA driver");
    let session = Session::new(info[0].ordinal, Limits::default()).unwrap();
    for (batch, qh, kh, ql, kl, d, dv, causal, qs, ks, scale) in [
        (1, 1, 1, 1, 1, 3, 5, false, 0, 0, None),
        (2, 4, 2, 3, 7, 9, 5, false, 0, 0, None),
        (2, 6, 2, 5, 7, 3, 4, true, 2, 1, Some(0.7)),
        (1, 4, 1, 5, 7, 5, 6, true, 0, 8, None),
        (1, 2, 1, 5, 0, 7, 3, true, 0, 0, None),
        (1, 2, 1, 0, 5, 9, 4, true, 0, 0, None),
        (2, 4, 2, 5, 6, 3, 17, true, 10, 11, Some(0.)),
    ] {
        let shape = AttentionShape {
            batch,
            query_heads: qh,
            kv_heads: kh,
            query_rows: ql,
            key_rows: kl,
            key_width: d,
            value_width: dv,
        };
        let attention = AttentionOptions {
            causal,
            query_start: qs,
            key_start: ks,
            scale,
            ..Default::default()
        };
        let options = AttentionBackwardOptions {
            attention,
            max_scratch_bytes: 4096,
        };
        let q = (0..batch * qh * ql * d)
            .map(|i| (i % 19) as f32 / 8. - 1.)
            .collect::<Vec<_>>();
        let k = (0..batch * kh * kl * d)
            .map(|i| (i % 23) as f32 / 8. - 1.)
            .collect::<Vec<_>>();
        let v = (0..batch * kh * kl * dv)
            .map(|i| (i % 13) as f32 / 4. - 1.)
            .collect::<Vec<_>>();
        let go = (0..batch * qh * ql * dv)
            .map(|i| ((i * 5) % 17) as f32 / 8. - 1.)
            .collect::<Vec<_>>();
        let gq = session.upload(&q).unwrap();
        let gk = session.upload(&k).unwrap();
        let gv = session.upload(&v).unwrap();
        let gg = session.upload(&go).unwrap();
        let result = session
            .scaled_dot_product_attention_backward(&gq, &gk, &gv, &gg, shape, options)
            .unwrap();
        assert_eq!(result.scratch_bytes, batch * qh * ql * 12 + 4);
        let actual = [
            session.download(&result.dq).unwrap(),
            session.download(&result.dk).unwrap(),
            session.download(&result.dv).unwrap(),
        ];
        let repeated = session
            .scaled_dot_product_attention_backward(&gq, &gk, &gv, &gg, shape, options)
            .unwrap();
        let again = [
            session.download(&repeated.dq).unwrap(),
            session.download(&repeated.dk).unwrap(),
            session.download(&repeated.dv).unwrap(),
        ];
        for (a, b) in actual.iter().zip(again) {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        let (mut dq, mut dk, mut dval) = (
            vec![0.0f64; q.len()],
            vec![0.0f64; k.len()],
            vec![0.0f64; v.len()],
        );
        let scale = scale.map(f64::from).unwrap_or(1.0 / (d as f64).sqrt());
        for b in 0..batch {
            for h in 0..qh {
                for i in 0..ql {
                    let qr = (b * qh + h) * ql + i;
                    let kvh = b * kh + h / (qh / kh);
                    let mut scores = Vec::new();
                    let mut dprob = Vec::new();
                    for j in 0..kl {
                        if !causal || ks + j as u64 <= qs + i as u64 {
                            let kr = kvh * kl + j;
                            let dot = (0..d)
                                .map(|z| q[qr * d + z] as f64 * k[kr * d + z] as f64)
                                .sum::<f64>();
                            let dyv = (0..dv)
                                .map(|z| go[qr * dv + z] as f64 * v[kr * dv + z] as f64)
                                .sum::<f64>();
                            scores.push((kr, dot * scale));
                            dprob.push(dyv);
                        }
                    }
                    let max = scores
                        .iter()
                        .map(|(_, s)| *s)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let den = scores.iter().map(|(_, s)| (s - max).exp()).sum::<f64>();
                    let probabilities = scores
                        .iter()
                        .map(|(_, s)| (s - max).exp() / den)
                        .collect::<Vec<_>>();
                    let expectation = probabilities
                        .iter()
                        .zip(&dprob)
                        .map(|(p, g)| p * g)
                        .sum::<f64>();
                    for (j, &(kr, _)) in scores.iter().enumerate() {
                        let p = probabilities[j];
                        let ds = p * (dprob[j] - expectation) * scale;
                        for z in 0..d {
                            dq[qr * d + z] += ds * k[kr * d + z] as f64;
                            dk[kr * d + z] += ds * q[qr * d + z] as f64;
                        }
                        for z in 0..dv {
                            dval[kr * dv + z] += p * go[qr * dv + z] as f64;
                        }
                    }
                }
            }
        }
        for (a, e) in actual.iter().zip([dq, dk, dval]) {
            assert_eq!(a.len(), e.len());
            for (actual, expected) in a.iter().zip(e) {
                assert!(
                    (*actual as f64 - expected).abs() < 1e-4 * (1.0 + expected.abs()),
                    "{shape:?}: {actual} != {expected}"
                );
            }
        }
        assert!(session
            .scaled_dot_product_attention_backward(
                &gq,
                &gk,
                &gv,
                &gg,
                shape,
                AttentionBackwardOptions {
                    max_scratch_bytes: 3,
                    ..options
                }
            )
            .is_err());
        let bad = session.upload(&vec![f32::NAN; q.len()]).unwrap();
        if !q.is_empty() {
            assert!(session
                .scaled_dot_product_attention_backward(&bad, &gk, &gv, &gg, shape, options)
                .is_err());
        }
        assert!(!session.is_poisoned());
    }
}
