// SPDX-License-Identifier: AGPL-3.0-only
use aixr_core::{ops::*, DType, Tensor};

fn data(n: usize, s: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 31 + s * 19) % 97) as f64 / 37. - 1.)
        .collect()
}

#[test]
fn packed_independent_oracle() {
    let mut compared = 0usize;
    for dt in [DType::F32, DType::F64] {
        for (m, n, hq, hk, d, dv) in [
            (3, 5, 4, 2, 3, 2),
            (5, 2, 3, 1, 4, 7),
            (1, 1, 1, 1, 1, 1),
            (0, 4, 2, 1, 3, 3),
        ] {
            let qo = [0, m, m, m + 2, m + 2];
            let ko = [0, n, n + 2, n + 2, n + 5];
            let tq = qo[4];
            let tk = ko[4];
            let q = Tensor::from_f64(data(tq * hq * d, 1), &[tq, hq, d])
                .unwrap()
                .cast(dt)
                .unwrap();
            let k = Tensor::from_f64(data(tk * hk * d, 2), &[tk, hk, d])
                .unwrap()
                .cast(dt)
                .unwrap();
            let v = Tensor::from_f64(data(tk * hk * dv, 3), &[tk, hk, dv])
                .unwrap()
                .cast(dt)
                .unwrap();
            let qa = q.to_vec_f64().unwrap();
            let ka = k.to_vec_f64().unwrap();
            let va = v.to_vec_f64().unwrap();
            let pos = [
                RaggedPositions {
                    query_start: 3,
                    key_start: 1,
                },
                RaggedPositions::default(),
                RaggedPositions {
                    query_start: 8,
                    key_start: 1,
                },
                RaggedPositions::default(),
            ];
            let slopes: Vec<_> = (0..hq).map(|h| 0.02 + h as f64 * 0.03).collect();
            let sinks: Vec<_> = (0..hq).map(|h| h as f64 * 0.5 - 1.).collect();
            let bias: Vec<_> = (0..tk)
                .map(|j| {
                    if j % 4 == 0 {
                        f64::NEG_INFINITY
                    } else {
                        j as f64 * 0.1 - 0.4
                    }
                })
                .collect();
            let mut rows = vec![0];
            let mut blocks = vec![];
            for seg in 0..4 {
                let nseg = ko[seg + 1] - ko[seg];
                for i in qo[seg]..qo[seg + 1] {
                    blocks.extend((0..nseg.div_ceil(2)).filter(|b| (i + b) % 3 != 1));
                    rows.push(blocks.len());
                }
            }
            for causal in [false, true] {
                for window in [None, Some((2, 1))] {
                    for sparse in [false, true] {
                        for modern in [false, true] {
                            let options = RaggedAttentionOptions {
                                positions: Some(&pos),
                                causal,
                                window,
                                scale: None,
                                blocks: sparse.then_some(RaggedBlockMask {
                                    block_size: 2,
                                    row_offsets: &rows,
                                    key_blocks: &blocks,
                                }),
                                scores: if modern {
                                    RaggedScorePolicy {
                                        key_bias: Some(&bias),
                                        alibi_slopes: Some(&slopes),
                                        softcap: Some(1.7),
                                        sinks: Some(&sinks),
                                    }
                                } else {
                                    Default::default()
                                },
                                ..Default::default()
                            };
                            let got =
                                ragged_scaled_dot_product_attention(&q, &k, &v, &qo, &ko, options)
                                    .unwrap();
                            assert_eq!(got.output.dtype(), dt);
                            let gotv = got.output.to_vec_f64().unwrap();
                            let mut expected = vec![0.; tq * hq * dv];
                            let mut admitted = 0;
                            let mut eval = 0;
                            for seg in 0..4 {
                                for row in qo[seg]..qo[seg + 1] {
                                    for h in 0..hq {
                                        let kh = h / (hq / hk);
                                        let qp =
                                            pos[seg].query_start as i128 + (row - qo[seg]) as i128;
                                        let mut vals = vec![];
                                        for kr in ko[seg]..ko[seg + 1] {
                                            let kp =
                                                pos[seg].key_start as i128 + (kr - ko[seg]) as i128;
                                            if causal && kp > qp {
                                                continue;
                                            }
                                            if let Some((l, r)) = window {
                                                if kp < qp - l as i128 || kp > qp + r as i128 {
                                                    continue;
                                                }
                                            }
                                            if sparse
                                                && !blocks[rows[row]..rows[row + 1]]
                                                    .contains(&((kr - ko[seg]) / 2))
                                            {
                                                continue;
                                            }
                                            admitted += 1;
                                            if modern && bias[kr] == f64::NEG_INFINITY {
                                                continue;
                                            }
                                            eval += 1;
                                            let dot = (0..d)
                                                .map(|x| {
                                                    qa[(row * hq + h) * d + x]
                                                        * ka[(kr * hk + kh) * d + x]
                                                })
                                                .sum::<f64>()
                                                / (d as f64).sqrt();
                                            let score = if modern {
                                                1.7 * ((dot + bias[kr]
                                                    - slopes[h] * (qp - kp).abs() as f64)
                                                    / 1.7)
                                                    .tanh()
                                            } else {
                                                dot
                                            };
                                            vals.push((Some(kr), score));
                                        }
                                        if modern {
                                            vals.push((None, sinks[h]));
                                        }
                                        let max = vals
                                            .iter()
                                            .map(|x| x.1)
                                            .fold(f64::NEG_INFINITY, f64::max);
                                        let sum =
                                            vals.iter().map(|x| (x.1 - max).exp()).sum::<f64>();
                                        if sum > 0. {
                                            for dim in 0..dv {
                                                expected[(row * hq + h) * dv + dim] = vals
                                                    .iter()
                                                    .filter_map(|(kr, s)| {
                                                        kr.map(|idx| {
                                                            (s - max).exp()
                                                                * va[(idx * hk + kh) * dv + dim]
                                                                / sum
                                                        })
                                                    })
                                                    .sum();
                                            }
                                        }
                                    }
                                }
                            }
                            assert_eq!(got.admitted_score_pairs, admitted);
                            assert_eq!(got.evaluated_score_pairs, eval);
                            assert_eq!(got.work_bound, admitted * (d + dv));
                            for (a, e) in gotv.iter().zip(expected) {
                                assert!(
                                    (a - e).abs() < if dt == DType::F32 { 5e-6 } else { 5e-13 },
                                    "{a} != {e}"
                                );
                                compared += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    println!("Compared {compared} scalar values against independent materialized oracle.");
}

#[test]
fn invalid_metadata_and_work_rejected() {
    let q = Tensor::ones(&[2, 2, 1], DType::F32).unwrap();
    let k = Tensor::ones(&[3, 1, 1], DType::F32).unwrap();
    let v = k.clone();
    let run = |qo: &[usize], ko: &[usize], opts| {
        ragged_scaled_dot_product_attention(&q, &k, &v, qo, ko, opts)
    };
    let base = RaggedAttentionOptions::default();
    assert!(run(&[0, 1, 2], &[0, 3], base).is_err());
    assert!(run(&[0, 2, 1], &[0, 3, 3], base).is_err());
    assert!(run(
        &[0, 2],
        &[0, 3],
        RaggedAttentionOptions {
            positions: Some(&[RaggedPositions {
                query_start: u64::MAX,
                key_start: 0
            }]),
            ..base
        }
    )
    .is_err());
    assert!(run(
        &[0, 2],
        &[0, 3],
        RaggedAttentionOptions {
            limits: RaggedAttentionLimits {
                max_work: 23,
                ..base.limits
            },
            ..base
        }
    )
    .is_err());
    for ids in [&[0, 0][..], &[1, 0], &[2, 3]] {
        assert!(run(
            &[0, 2],
            &[0, 3],
            RaggedAttentionOptions {
                blocks: Some(RaggedBlockMask {
                    block_size: 2,
                    row_offsets: &[0, 2, 2],
                    key_blocks: ids
                }),
                ..base
            }
        )
        .is_err());
    }
    assert!(run(
        &[0, 2],
        &[0, 3],
        RaggedAttentionOptions {
            scores: RaggedScorePolicy {
                softcap: Some(0.),
                ..Default::default()
            },
            ..base
        }
    )
    .is_err());
}

#[test]
fn exceptional_scores_and_masked_values() {
    let q = Tensor::from_f64(vec![1., 1.], &[2, 1, 1]).unwrap();
    let k = Tensor::from_f64(vec![f64::INFINITY, f64::INFINITY, f64::NAN], &[3, 1, 1]).unwrap();
    let v = Tensor::from_f64(vec![2., 8., f64::NAN], &[3, 1, 1]).unwrap();
    let opts = RaggedAttentionOptions {
        blocks: Some(RaggedBlockMask {
            block_size: 2,
            row_offsets: &[0, 1, 1],
            key_blocks: &[0],
        }),
        ..Default::default()
    };
    assert_eq!(
        ragged_scaled_dot_product_attention(&q, &k, &v, &[0, 2], &[0, 3], opts)
            .unwrap()
            .output
            .to_vec_f64()
            .unwrap(),
        vec![5., 0.]
    );
    let q = Tensor::ones(&[2, 1, 1], DType::F64).unwrap();
    let k = Tensor::from_f64(vec![f64::NEG_INFINITY], &[1, 1, 1]).unwrap();
    let v = Tensor::ones(&[1, 1, 1], DType::F64).unwrap();
    let out =
        ragged_scaled_dot_product_attention(&q, &k, &v, &[0, 1, 2], &[0, 1, 1], Default::default())
            .unwrap();
    assert!(out.output.to_vec_f64().unwrap()[0].is_nan());
    assert_eq!(out.output.to_vec_f64().unwrap()[1], 0.);
    let opts = RaggedAttentionOptions {
        scores: RaggedScorePolicy {
            key_bias: Some(&[f64::NEG_INFINITY]),
            ..Default::default()
        },
        ..Default::default()
    };
    let out =
        ragged_scaled_dot_product_attention(&q, &k, &v, &[0, 1, 2], &[0, 1, 1], opts).unwrap();
    assert_eq!(out.output.to_vec_f64().unwrap(), vec![0., 0.]);
    assert_eq!(out.evaluated_score_pairs, 0);
}

#[test]
fn view_inputs_sink_near_position_limit_and_mixed_storage() {
    // Physical [H,T,D] transposed into the required [T,H,D] logical layout.
    let q = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2, 1])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let k = Tensor::from_f64(vec![1., 2.], &[2, 1, 1]).unwrap();
    let v = Tensor::from_f32(vec![2., 6.], &[2, 1, 1]).unwrap();
    let pos = [RaggedPositions {
        query_start: u64::MAX - 1,
        key_start: u64::MAX - 1,
    }];
    let opts = RaggedAttentionOptions {
        positions: Some(&pos),
        causal: true,
        window: Some((0, u64::MAX)),
        scores: RaggedScorePolicy {
            sinks: Some(&[0., 0.]),
            ..Default::default()
        },
        ..Default::default()
    };
    let got = ragged_scaled_dot_product_attention(&q, &k, &v, &[0, 2], &[0, 2], opts).unwrap();
    assert_eq!(got.output.dtype(), DType::F64);
    let expected = [
        2. / (1. + (-1f64).exp()),
        2. / (1. + (-3f64).exp()),
        6. / (1. + (-4f64).exp()),
        6. / (1. + (-8f64).exp()),
    ];
    for (x, e) in got.output.to_vec_f64().unwrap().iter().zip(expected) {
        assert!((x - e).abs() < 1e-13);
    }
    let opts = RaggedAttentionOptions {
        scores: RaggedScorePolicy {
            softcap: Some(1e100),
            ..Default::default()
        },
        ..Default::default()
    };
    let k = k.cast(DType::F32).unwrap();
    assert!(ragged_scaled_dot_product_attention(&q, &k, &v, &[0, 2], &[0, 2], opts).is_err());
}

#[test]
fn packed_backward_finite_difference_independent_dense_oracle() {
    let qo = [0, 2, 2, 3];
    let ko = [0, 3, 5, 7];
    let (tq, tk, hq, hk, d, dv) = (3, 7, 4, 2, 2, 3);
    let qa = data(tq * hq * d, 1);
    let ka = data(tk * hk * d, 2);
    let va = data(tk * hk * dv, 3);
    let upstream = data(tq * hq * dv, 4);
    let qshape = [tq, hq, d];
    let kshape = [tk, hk, d];
    let vshape = [tk, hk, dv];
    let ushape = [tq, hq, dv];
    let pos = [
        RaggedPositions {
            query_start: 2,
            key_start: 0,
        },
        RaggedPositions::default(),
        RaggedPositions {
            query_start: 5,
            key_start: 4,
        },
    ];
    let rows = [0, 2, 3, 4];
    let blocks = [0, 2, 1, 0];
    let bias = [0., f64::NEG_INFINITY, 0.4, 0., 0., 0.2, -0.1];
    let slopes = [0.03, 0.07, 0.02, 0.01];
    let sinks = [-0.3, 0.4, 0.2, -0.1];
    let scale = 0.73;
    let cap = 1.3;
    // Independent materialized softmax objective, direct finite differences
    // across every element of all three inputs (including excluded lanes).
    let objective = |q: &[f64], k: &[f64], v: &[f64], modern: bool| -> f64 {
        let mut loss = 0.;
        for seg in 0..3 {
            for row in qo[seg]..qo[seg + 1] {
                let qp = pos[seg].query_start as i128 + (row - qo[seg]) as i128;
                for h in 0..hq {
                    let kh = h / (hq / hk);
                    let mut scores = Vec::new();
                    for kr in ko[seg]..ko[seg + 1] {
                        let j = kr - ko[seg];
                        let kp = pos[seg].key_start as i128 + j as i128;
                        if kp > qp || kp < qp - 2 || !blocks[rows[row]..rows[row + 1]].contains(&j)
                        {
                            continue;
                        }
                        if modern && bias[kr] == f64::NEG_INFINITY {
                            continue;
                        }
                        let prod = (0..d)
                            .map(|x| q[(row * hq + h) * d + x] * k[(kr * hk + kh) * d + x])
                            .sum::<f64>();
                        let score = if modern {
                            cap * ((prod * scale + bias[kr] - slopes[h] * (qp - kp).abs() as f64)
                                / cap)
                                .tanh()
                        } else {
                            prod * scale
                        };
                        scores.push((Some(kr), score));
                    }
                    if modern {
                        scores.push((None, sinks[h]));
                    }
                    if scores.is_empty() {
                        continue;
                    }
                    let denom = scores.iter().map(|x| x.1.exp()).sum::<f64>();
                    for (kr, s) in scores {
                        if let Some(kr) = kr {
                            loss += s.exp() / denom
                                * (0..dv)
                                    .map(|x| {
                                        upstream[(row * hq + h) * dv + x]
                                            * v[(kr * hk + kh) * dv + x]
                                    })
                                    .sum::<f64>();
                        }
                    }
                }
            }
        }
        loss
    };
    let mut compared = 0;
    for dt in [DType::F32, DType::F64] {
        let q = Tensor::from_f64(qa.clone(), &qshape)
            .unwrap()
            .cast(dt)
            .unwrap();
        let k = Tensor::from_f64(ka.clone(), &kshape)
            .unwrap()
            .cast(dt)
            .unwrap();
        let v = Tensor::from_f64(va.clone(), &vshape)
            .unwrap()
            .cast(dt)
            .unwrap();
        let u = Tensor::from_f64(upstream.clone(), &ushape)
            .unwrap()
            .cast(dt)
            .unwrap();
        for modern in [false, true] {
            let options = RaggedAttentionOptions {
                positions: Some(&pos),
                causal: true,
                window: Some((2, 1)),
                scale: Some(scale),
                blocks: Some(RaggedBlockMask {
                    block_size: 1,
                    row_offsets: &rows,
                    key_blocks: &blocks,
                }),
                scores: if modern {
                    RaggedScorePolicy {
                        key_bias: Some(&bias),
                        alibi_slopes: Some(&slopes),
                        softcap: Some(cap),
                        sinks: Some(&sinks),
                    }
                } else {
                    Default::default()
                },
                ..Default::default()
            };
            let got =
                ragged_scaled_dot_product_attention_backward(&q, &k, &v, &u, &qo, &ko, options)
                    .unwrap();
            assert_eq!(got.query.shape(), qshape);
            assert_eq!(got.key.shape(), kshape);
            assert_eq!(got.value.shape(), vshape);
            assert_eq!(got.query.dtype(), dt);
            let eps = 1e-5;
            for (which, g) in [got.query, got.key, got.value].into_iter().enumerate() {
                let actual = g.to_vec_f64().unwrap();
                for (index, g) in actual.iter().enumerate() {
                    let mut plus = [qa.clone(), ka.clone(), va.clone()];
                    let mut minus = plus.clone();
                    plus[which][index] += eps;
                    minus[which][index] -= eps;
                    let expect = (objective(&plus[0], &plus[1], &plus[2], modern)
                        - objective(&minus[0], &minus[1], &minus[2], modern))
                        / (2. * eps);
                    let tolerance = if dt == DType::F32 { 2e-6 } else { 2e-9 };
                    assert!((g-expect).abs()<tolerance,"which={which}, index={index}, dtype={dt:?}, modern={modern}, got {g}, expected {expect}");
                    compared += 1;
                }
            }
            assert_eq!(got.evaluated_score_pairs % 2, 0);
        }
    }
    println!("Compared {compared} packed backward gradient components via independent dense finite differences");
}

#[test]
fn packed_backward_masked_lanes_finite_and_limits() {
    let q = Tensor::from_f64(vec![1., f64::NAN], &[2, 1, 1]).unwrap();
    let k = Tensor::from_f64(vec![2., f64::NAN], &[2, 1, 1]).unwrap();
    let v = Tensor::from_f64(vec![3., f64::NAN], &[2, 1, 1]).unwrap();
    let u = Tensor::ones(&[2, 1, 1], DType::F64).unwrap();
    let options = RaggedAttentionOptions {
        scores: RaggedScorePolicy {
            key_bias: Some(&[0., f64::NEG_INFINITY]),
            ..Default::default()
        },
        ..Default::default()
    };
    let grad = ragged_scaled_dot_product_attention_backward(
        &q,
        &k,
        &v,
        &u,
        &[0, 1, 2],
        &[0, 2, 2],
        options,
    )
    .unwrap();
    assert_eq!(grad.query.to_vec_f64().unwrap(), vec![0., 0.]);
    assert_eq!(grad.key.to_vec_f64().unwrap(), vec![0., 0.]);
    assert_eq!(grad.value.to_vec_f64().unwrap(), vec![1., 0.]);
    assert_eq!(grad.evaluated_score_pairs, 2);
    assert!(ragged_scaled_dot_product_attention_backward(
        &q,
        &k,
        &v,
        &u,
        &[0, 1, 2],
        &[0, 2, 2],
        Default::default()
    )
    .is_err());
    let opts = RaggedAttentionOptions {
        limits: RaggedAttentionLimits {
            max_work: 3,
            ..Default::default()
        },
        ..options
    };
    assert!(ragged_scaled_dot_product_attention_backward(
        &q,
        &k,
        &v,
        &u,
        &[0, 1, 2],
        &[0, 2, 2],
        opts
    )
    .is_err());
}
