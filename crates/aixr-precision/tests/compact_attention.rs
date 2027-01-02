// SPDX-License-Identifier: AGPL-3.0-only
use aixr_core::{
    ops::{
        AttentionMask, StreamingAttentionDropout, StreamingAttentionLimits,
        StreamingAttentionOptions,
    },
    DType, Tensor,
};
use aixr_precision::{
    compact_attention_backward, compact_attention_forward, CompactTensor, FloatFormat,
    MatmulOperand,
};

fn data(n: usize, s: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 17 + s * 13) % 71) as f32 / 31. - 1.)
        .collect()
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn weight(seed: u64, b: usize, i: usize, j: usize, p: f64) -> f64 {
    let r = mix(mix(mix(seed ^ (b as u64)) ^ (i as u64)) ^ (j as u64));
    if (r >> 11) as f64 / 9007199254740992.0 < p {
        0.
    } else {
        1. / (1. - p)
    }
}

#[test]
fn mixed_grouped_forward_and_vjp_dense_oracle() {
    let (b, h, hk, m, n, d, dv) = (2, 4, 2, 3, 4, 3, 2);
    let q =
        CompactTensor::from_f32(FloatFormat::F16, &[b, h, m, d], &data(b * h * m * d, 1)).unwrap();
    let k = CompactTensor::from_f32(FloatFormat::Bf16, &[b, hk, n, d], &data(b * hk * n * d, 2))
        .unwrap();
    let v = Tensor::from_f32(data(b * hk * n * dv, 3), &[b, hk, n, dv]).unwrap();
    let up = Tensor::from_f32(data(b * h * m * dv, 4), &[b, h, m, dv]).unwrap();
    let params = vec![
        q.to_tensor(DType::F64).unwrap().to_vec_f64().unwrap(),
        k.to_tensor(DType::F64).unwrap().to_vec_f64().unwrap(),
        v.to_vec_f64().unwrap(),
    ];
    let grad = up.to_vec_f64().unwrap();
    let mask: Vec<bool> = (0..m * n).map(|i| i / n != 1 && i % 5 != 3).collect();
    let seed = 9182;
    let scale = 0.7;
    let mut count = 0;
    for drop in [
        None,
        Some(StreamingAttentionDropout {
            seed,
            probability: 0.27,
        }),
    ] {
        let opts = StreamingAttentionOptions {
            causal: true,
            causal_offset: 1,
            grouped_query_heads: true,
            scale: Some(scale),
            mask: Some(AttentionMask {
                values: &mask,
                shape: &[m, n],
            }),
            dropout: drop,
            ..Default::default()
        };
        let oracle = |p: &[Vec<f64>]| -> Vec<f64> {
            let mut out = vec![0.; b * h * m * dv];
            for bi in 0..b {
                for hi in 0..h {
                    for i in 0..m {
                        let kh = hi / (h / hk);
                        let scores: Vec<_> = (0..n)
                            .filter(|&j| j <= i + 1 && mask[i * n + j])
                            .map(|j| {
                                let dot = (0..d)
                                    .map(|x| {
                                        p[0][((bi * h + hi) * m + i) * d + x]
                                            * p[1][((bi * hk + kh) * n + j) * d + x]
                                    })
                                    .sum::<f64>();
                                (j, (dot * scale).exp())
                            })
                            .collect();
                        let sum = scores.iter().map(|x| x.1).sum::<f64>();
                        for (j, s) in scores {
                            let retain = drop
                                .map_or(1., |p| weight(p.seed, bi * h + hi, i, j, p.probability));
                            for x in 0..dv {
                                out[((bi * h + hi) * m + i) * dv + x] +=
                                    s / sum * retain * p[2][((bi * hk + kh) * n + j) * dv + x];
                            }
                        }
                    }
                }
            }
            out
        };
        let inputs = (
            MatmulOperand::Compact(&q),
            MatmulOperand::Compact(&k),
            MatmulOperand::DenseF32(&v),
        );
        let y = compact_attention_forward(inputs.0, inputs.1, inputs.2, opts).unwrap();
        assert_eq!(y.dtype(), DType::F32);
        for (a, e) in y.to_vec_f64().unwrap().iter().zip(oracle(&params)) {
            assert!((a - e).abs() < 2e-6);
            count += 1;
        }
        let g = compact_attention_backward(inputs.0, inputs.1, inputs.2, &up, opts).unwrap();
        let gs = [g.query, g.key, g.value];
        for (g, s) in gs.iter().zip([q.shape(), k.shape(), v.shape()]) {
            assert_eq!(g.shape(), s);
            assert_eq!(g.dtype(), DType::F32);
        }
        let objective =
            |p: &[Vec<f64>]| oracle(p).iter().zip(&grad).map(|(a, b)| a * b).sum::<f64>();
        for (which, g) in gs.iter().enumerate() {
            for (i, a) in g.to_vec_f64().unwrap().into_iter().enumerate() {
                let eps = 1e-5;
                let mut plus = params.clone();
                let mut minus = params.clone();
                plus[which][i] += eps;
                minus[which][i] -= eps;
                let e = (objective(&plus) - objective(&minus)) / (2. * eps);
                assert!((a - e).abs() < 4e-6, "gradient {which}, {i}: {a} != {e}");
                count += 1;
            }
        }
    }
    println!("Compared {count} independent decoded F64 output/gradient scalars.");
}

#[test]
fn broadcast_views_masked_nonfinite_and_payload_limit() {
    let q = Tensor::from_f32(vec![1., 2., 3., 4.], &[1, 1, 2, 2])
        .unwrap()
        .transpose(2, 3)
        .unwrap();
    let k = CompactTensor::from_f32(
        FloatFormat::F16,
        &[2, 1, 2, 2],
        &[1., 0., f32::NAN, f32::NAN, 0., 1., f32::NAN, f32::NAN],
    )
    .unwrap();
    let v = CompactTensor::from_f32(FloatFormat::Bf16, &[1, 1, 2, 1], &[7., f32::NAN]).unwrap();
    let mask = [true, false];
    // Payload is borrowed 16 + 16 + 4 + mask 2 + output 16 = 54.
    let opts = StreamingAttentionOptions {
        mask: Some(AttentionMask {
            values: &mask,
            shape: &[1, 2],
        }),
        limits: StreamingAttentionLimits {
            max_payload_bytes: 54,
            ..Default::default()
        },
        ..Default::default()
    };
    let a = MatmulOperand::DenseF32(&q);
    let b = MatmulOperand::Compact(&k);
    let c = MatmulOperand::Compact(&v);
    assert_eq!(
        compact_attention_forward(a, b, c, opts)
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![7.; 4]
    );
    let opts = StreamingAttentionOptions {
        limits: StreamingAttentionLimits {
            max_payload_bytes: 53,
            ..opts.limits
        },
        ..opts
    };
    assert!(compact_attention_forward(a, b, c, opts).is_err());
    let opts = StreamingAttentionOptions {
        mask: Some(AttentionMask {
            values: &mask,
            shape: &[1, 2],
        }),
        ..Default::default()
    };
    let up = Tensor::ones(&[2, 1, 2, 1], DType::F32).unwrap();
    let g = compact_attention_backward(a, b, c, &up, opts).unwrap();
    assert_eq!(g.query.shape(), q.shape());
    assert_eq!(g.key.shape(), k.shape());
    assert_eq!(g.value.to_vec_f32().unwrap(), vec![4., 0.]);
    assert_eq!(g.query.to_vec_f32().unwrap(), vec![0.; 4]);
    assert_eq!(g.key.to_vec_f32().unwrap(), vec![0.; 8]);
    assert!(compact_attention_forward(a, b, c, Default::default()).is_err());
    let bad = Tensor::ones(&[2, 1, 2, 1], DType::F64).unwrap();
    assert!(compact_attention_backward(a, b, c, &bad, opts).is_err());
}
