use aixr_core::{ops::*, Tensor};

fn make(a: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(a.to_vec(), shape).unwrap()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < tol, "{i}: {x} != {y}");
    }
}

#[test]
fn independent_dense_gqa_and_finite_differences() {
    let q: Vec<_> = (0..24).map(|i| ((i * 7 % 19) as f64 - 9.) / 11.).collect();
    let k: Vec<_> = (0..12).map(|i| ((i * 5 % 13) as f64 - 6.) / 8.).collect();
    let v: Vec<_> = (0..18).map(|i| ((i * 3 % 17) as f64 - 8.) / 7.).collect();
    let u: Vec<_> = (0..36).map(|i| ((i * 11 % 23) as f64 - 11.) / 9.).collect();
    let mask = [true, true, true, false, false, false];
    let opts = StreamingAttentionOptions {
        causal: true,
        causal_offset: 1,
        mask: Some(AttentionMask {
            values: &mask,
            shape: &[2, 3],
        }),
        grouped_query_heads: true,
        scale: Some(0.7),
        ..Default::default()
    };
    let run = |q: &[f64], k: &[f64], v: &[f64]| {
        let mut y = vec![0.; 36];
        let mut dq = vec![0.; 24];
        let mut dk = vec![0.; 12];
        let mut dv = vec![0.; 18];
        for h in 0..6 {
            for i in 0..2 {
                let kh = h / 3;
                let qb = (h * 2 + i) * 2;
                let allowed: Vec<_> = (0..3).filter(|&j| mask[i * 3 + j] && j <= i + 1).collect();
                let s: Vec<_> = allowed
                    .iter()
                    .map(|&j| {
                        (0..2)
                            .map(|d| q[qb + d] * k[(kh * 3 + j) * 2 + d])
                            .sum::<f64>()
                            * 0.7
                    })
                    .collect();
                let z = s.iter().map(|x| x.exp()).sum::<f64>();
                let p: Vec<_> = s.iter().map(|x| x.exp() / z).collect();
                let dp: Vec<_> = allowed
                    .iter()
                    .map(|&j| {
                        (0..3)
                            .map(|d| u[(h * 2 + i) * 3 + d] * v[(kh * 3 + j) * 3 + d])
                            .sum::<f64>()
                    })
                    .collect();
                let mean = p.iter().zip(&dp).map(|(a, b)| a * b).sum::<f64>();
                for (idx, &j) in allowed.iter().enumerate() {
                    for d in 0..3 {
                        y[(h * 2 + i) * 3 + d] += p[idx] * v[(kh * 3 + j) * 3 + d];
                        dv[(kh * 3 + j) * 3 + d] += p[idx] * u[(h * 2 + i) * 3 + d];
                    }
                    let ds = p[idx] * (dp[idx] - mean) * 0.7;
                    for d in 0..2 {
                        dq[qb + d] += ds * k[(kh * 3 + j) * 2 + d];
                        dk[(kh * 3 + j) * 2 + d] += ds * q[qb + d];
                    }
                }
            }
        }
        (y, dq, dk, dv)
    };
    let (qt, kt, vt, ut) = (
        make(&q, &[1, 6, 2, 2]),
        make(&k, &[1, 2, 3, 2]),
        make(&v, &[1, 2, 3, 3]),
        make(&u, &[1, 6, 2, 3]),
    );
    let (y, dq, dk, dv) = run(&q, &k, &v);
    close(
        &streaming_attention_forward(&qt, &kt, &vt, opts)
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        &y,
        1e-12,
    );
    let g = streaming_attention_backward(&qt, &kt, &vt, &ut, opts).unwrap();
    for (a, b) in [(&g.query, &dq), (&g.key, &dk), (&g.value, &dv)] {
        close(&a.to_vec_f64().unwrap(), b, 1e-12);
    }
    let opts2 = StreamingAttentionOptions {
        causal: false,
        mask: None,
        dropout: Some(StreamingAttentionDropout {
            seed: 72,
            probability: 0.25,
        }),
        ..opts
    };
    let gradient = streaming_attention_backward(&qt, &kt, &vt, &ut, opts2).unwrap();
    let loss = |q: &[f64], k: &[f64], v: &[f64]| {
        streaming_attention_forward(
            &make(q, &[1, 6, 2, 2]),
            &make(k, &[1, 2, 3, 2]),
            &make(v, &[1, 2, 3, 3]),
            opts2,
        )
        .unwrap()
        .to_vec_f64()
        .unwrap()
        .iter()
        .zip(&u)
        .map(|(a, b)| a * b)
        .sum::<f64>()
    };
    let eps = 1e-5;
    for (which, gg) in [(0, gradient.query), (1, gradient.key), (2, gradient.value)] {
        let src = [&q, &k, &v][which];
        let mut numerical = vec![];
        for i in 0..src.len() {
            let mut plus = [q.clone(), k.clone(), v.clone()];
            let mut minus = plus.clone();
            plus[which][i] += eps;
            minus[which][i] -= eps;
            numerical.push(
                (loss(&plus[0], &plus[1], &plus[2]) - loss(&minus[0], &minus[1], &minus[2]))
                    / (2. * eps),
            );
        }
        close(&gg.to_vec_f64().unwrap(), &numerical, 5e-9);
    }
}

#[test]
fn broadcast_f32_and_masked_nonfinite() {
    let q = Tensor::from_f32(vec![0.5, 1., -1., 2.], &[2, 1, 2]).unwrap();
    let k = Tensor::from_f32(vec![0.1, 0.2, f32::NAN, f32::NAN], &[1, 2, 2]).unwrap();
    let v = Tensor::from_f32(vec![3., f32::NAN], &[1, 2, 1]).unwrap();
    let u = Tensor::from_f32(vec![2., 3.], &[2, 1, 1]).unwrap();
    let o = StreamingAttentionOptions {
        mask: Some(AttentionMask {
            values: &[true, false],
            shape: &[1, 2],
        }),
        ..Default::default()
    };
    let y = streaming_attention_forward(&q, &k, &v, o).unwrap();
    assert_eq!(y.to_vec_f32().unwrap(), vec![3., 3.]);
    let g = streaming_attention_backward(&q, &k, &v, &u, o).unwrap();
    assert_eq!(g.query.to_vec_f32().unwrap(), vec![0.; 4]);
    assert_eq!(g.key.to_vec_f32().unwrap(), vec![0.; 4]);
    assert_eq!(g.value.to_vec_f32().unwrap(), vec![5., 0.]);
    assert!(streaming_attention_forward(&q, &k, &v, StreamingAttentionOptions::default()).is_err());
    let tiny = StreamingAttentionOptions {
        limits: StreamingAttentionLimits {
            max_work: 1,
            max_payload_bytes: 1,
        },
        ..o
    };
    assert!(streaming_attention_backward(&q, &k, &v, &u, tiny).is_err());
}

#[test]
fn streaming_jvp_and_vjp_jvp_independent_dense_oracle() {
    let (q, k, v) = (
        make(&[0.7, 0.2, -0.4, 0.6], &[1, 2, 1, 2]),
        make(&[0.3, 0.8, -0.7, 0.1, 0.5, -0.4], &[1, 1, 3, 2]),
        make(&[0.4, -0.6, 0.9, 0.5, 0.3, -0.7], &[1, 1, 3, 2]),
    );
    let (tq, tk, tv) = (
        make(&[-0.4, 0.3, 0.7, -0.5], q.shape()),
        make(&[0.1, 0.3, 0.5, 0.8, -0.3, 0.2], k.shape()),
        make(&[0.3, 0.4, -0.5, 0.9, -0.6, 0.1], v.shape()),
    );
    let u = make(&[0.6, -0.1, 0.5, 0.9], &[1, 2, 1, 2]);
    let tu = make(&[0.2, -0.3, -0.2, 0.4], u.shape());
    let d = StreamingAttentionTangents {
        query: &tq,
        key: &tk,
        value: &tv,
    };
    let mask = [true, true, false];
    let o = StreamingAttentionOptions {
        grouped_query_heads: true,
        causal: true,
        causal_offset: 2,
        mask: Some(AttentionMask {
            values: &mask,
            shape: &[1, 3],
        }),
        scale: Some(0.8),
        ..Default::default()
    };
    let qv = q.to_vec_f64().unwrap();
    let kv = k.to_vec_f64().unwrap();
    let vv = v.to_vec_f64().unwrap();
    let qd = tq.to_vec_f64().unwrap();
    let kd = tk.to_vec_f64().unwrap();
    let vd = tv.to_vec_f64().unwrap();
    let uv = u.to_vec_f64().unwrap();
    let ud = tu.to_vec_f64().unwrap();
    let mut jvp = vec![0.; 4];
    let mut hq = vec![0.; 4];
    let mut hk = vec![0.; 6];
    let mut hv = vec![0.; 6];
    for h in 0..2 {
        let s: Vec<_> = (0..2)
            .map(|j| 0.8 * (qv[2 * h] * kv[2 * j] + qv[2 * h + 1] * kv[2 * j + 1]))
            .collect();
        let sd: Vec<_> = (0..2)
            .map(|j| {
                0.8 * (qd[2 * h] * kv[2 * j]
                    + qd[2 * h + 1] * kv[2 * j + 1]
                    + qv[2 * h] * kd[2 * j]
                    + qv[2 * h + 1] * kd[2 * j + 1])
            })
            .collect();
        let denom = s.iter().map(|s| s.exp()).sum::<f64>();
        let p: Vec<_> = s.iter().map(|s| s.exp() / denom).collect();
        // Independent explicit softmax Jacobian, J[j,l] = p[j](delta[j,l]-p[l]).
        let pd: Vec<_> = (0..2)
            .map(|j| {
                (0..2)
                    .map(|l| p[j] * (if j == l { 1. } else { 0. } - p[l]) * sd[l])
                    .sum::<f64>()
            })
            .collect();
        let a: Vec<_> = (0..2)
            .map(|j| (0..2).map(|c| uv[2 * h + c] * vv[2 * j + c]).sum::<f64>())
            .collect();
        let ad: Vec<_> = (0..2)
            .map(|j| {
                (0..2)
                    .map(|c| ud[2 * h + c] * vv[2 * j + c] + uv[2 * h + c] * vd[2 * j + c])
                    .sum::<f64>()
            })
            .collect();
        for j in 0..2 {
            let mut score_grad = 0.;
            let mut score_grad_dot = 0.;
            for l in 0..2 {
                let delta = if j == l { 1. } else { 0. };
                let jac = p[j] * (delta - p[l]);
                let djac = pd[j] * (delta - p[l]) - p[j] * pd[l];
                score_grad += 0.8 * jac * a[l];
                score_grad_dot += 0.8 * (djac * a[l] + jac * ad[l]);
            }
            for c in 0..2 {
                jvp[2 * h + c] += pd[j] * vv[2 * j + c] + p[j] * vd[2 * j + c];
                hq[2 * h + c] += score_grad_dot * kv[2 * j + c] + score_grad * kd[2 * j + c];
                hk[2 * j + c] += score_grad_dot * qv[2 * h + c] + score_grad * qd[2 * h + c];
                hv[2 * j + c] += pd[j] * uv[2 * h + c] + p[j] * ud[2 * h + c];
            }
        }
    }
    close(
        &streaming_attention_jvp(&q, &k, &v, d, o)
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        &jvp,
        1e-12,
    );
    let hd = streaming_attention_vjp_jvp(&q, &k, &v, &u, d, Some(&tu), o).unwrap();
    close(&hd.query.to_vec_f64().unwrap(), &hq, 1e-12);
    close(&hd.key.to_vec_f64().unwrap(), &hk, 1e-12);
    close(&hd.value.to_vec_f64().unwrap(), &hv, 1e-12);
    // Adjoint verification for deterministic dropout with the same mask and
    // GQA sharing. A direction of the reverse map is also checked against
    // central differences of the actual first-order kernel.
    let od = StreamingAttentionOptions {
        dropout: Some(StreamingAttentionDropout {
            seed: 13,
            probability: 0.25,
        }),
        ..o
    };
    let tangent = streaming_attention_jvp(&q, &k, &v, d, od).unwrap();
    let grad = streaming_attention_backward(&q, &k, &v, &u, od).unwrap();
    let inner = |a: &Tensor, b: &Tensor| {
        a.to_vec_f64()
            .unwrap()
            .iter()
            .zip(b.to_vec_f64().unwrap())
            .map(|(x, y)| x * y)
            .sum::<f64>()
    };
    let lhs = inner(&tangent, &u);
    let rhs = inner(&grad.query, &tq) + inner(&grad.key, &tk) + inner(&grad.value, &tv);
    assert!((lhs - rhs).abs() < 1e-12);
    let eps = 1e-5;
    let shift = |x: &Tensor, dx: &Tensor, s: f64| {
        make(
            &x.to_vec_f64()
                .unwrap()
                .iter()
                .zip(dx.to_vec_f64().unwrap())
                .map(|(a, b)| a + s * eps * b)
                .collect::<Vec<_>>(),
            x.shape(),
        )
    };
    let rev = |s: f64| {
        streaming_attention_backward(
            &shift(&q, &tq, s),
            &shift(&k, &tk, s),
            &shift(&v, &tv, s),
            &shift(&u, &tu, s),
            od,
        )
        .unwrap()
    };
    let (plus, minus) = (rev(1.), rev(-1.));
    let exact = streaming_attention_vjp_jvp(&q, &k, &v, &u, d, Some(&tu), od).unwrap();
    for (a, p, m) in [
        (&exact.query, &plus.query, &minus.query),
        (&exact.key, &plus.key, &minus.key),
        (&exact.value, &plus.value, &minus.value),
    ] {
        close(
            &a.to_vec_f64().unwrap(),
            &p.to_vec_f64()
                .unwrap()
                .iter()
                .zip(m.to_vec_f64().unwrap())
                .map(|(p, m)| (p - m) / (2. * eps))
                .collect::<Vec<_>>(),
            1e-9,
        );
    }
}
