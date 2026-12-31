use aixr_autograd::Tape;
use aixr_core::{DType, Result, Tensor};
use aixr_nn::{Mode, SeededRng};
use aixr_transformer::{
    multi_head_attention, projected_self_attention, scaled_dot_product_attention, AllMaskedPolicy,
    AttentionConfig, AttentionInputs, AttentionMask, LinearParams, MultiHeadConfig,
    ProjectionParams,
};

fn tensor(x: &[f64], s: &[usize]) -> Tensor {
    Tensor::from_f64(x.to_vec(), s).unwrap()
}
fn close(t: &Tensor, shape: &[usize], expected: &[f64], tol: f64) {
    assert_eq!(t.shape(), shape);
    let v = t.to_vec_f64().unwrap();
    assert_eq!(v.len(), expected.len());
    for (a, b) in v.iter().zip(expected) {
        assert!(
            (a - b).abs() <= tol + tol * b.abs(),
            "actual {a:.16e}, expected {b:.16e}, tolerance {tol}"
        );
    }
}
fn diff(x: &[f64], h: f64, f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let mut v = x.to_vec();
    (0..x.len())
        .map(|i| {
            v[i] = x[i] + h;
            let a = f(&v);
            v[i] = x[i] - h;
            let b = f(&v);
            v[i] = x[i];
            (a - b) / (2. * h)
        })
        .collect()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Independent scalar attention oracle with max subtraction, no native Tensor
/// operations or tape. A fully masked row has zero probabilities.
fn oracle(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    shape: [usize; 4],
    mask: &[bool],
) -> (Vec<f64>, Vec<f64>) {
    let [rows, cols, depth, value_depth] = shape;
    let mut weights = vec![0.; rows * cols];
    let mut output = vec![0.; rows * value_depth];
    for i in 0..rows {
        let mut logits = vec![f64::NEG_INFINITY; cols];
        for j in 0..cols {
            if mask[i * cols + j] {
                logits[j] = dot(
                    &q[i * depth..i * depth + depth],
                    &k[j * depth..j * depth + depth],
                ) / (depth as f64).sqrt();
            }
        }
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max.is_finite() {
            continue;
        }
        let sum = logits.iter().map(|x| (*x - max).exp()).sum::<f64>();
        for j in 0..cols {
            let p = (logits[j] - max).exp() / sum;
            weights[i * cols + j] = p;
            for z in 0..value_depth {
                output[i * value_depth + z] += p * v[j * value_depth + z];
            }
        }
    }
    (output, weights)
}

#[test]
fn causal_offset_and_mask_intersection_checked() -> Result<()> {
    let mask = AttentionMask::causal(2, 4, 2, 0)?;
    assert_eq!(
        mask.data(),
        &[true, true, true, false, true, true, true, true]
    );
    let explicit = AttentionMask::new(
        2,
        4,
        vec![true, false, true, true, false, true, false, true],
    )?;
    assert_eq!(
        mask.and(&explicit)?.data(),
        &[true, false, true, false, false, true, false, true]
    );
    assert!(mask.allows(2, 1).is_err());
    assert!(AttentionMask::causal(2, 3, usize::MAX, 0).is_err());
    assert!(AttentionMask::new(1, 2, vec![true]).is_err());
    assert!(mask.and(&AttentionMask::allow_all(2, 3)?).is_err());
    Ok(())
}

#[test]
fn causal_uniform_golden_forward_and_exact_value_gradient() -> Result<()> {
    let mut tape = Tape::new();
    let q = tape.variable(Tensor::zeros(&[3, 2], DType::F64)?)?;
    let k = tape.variable(Tensor::zeros(&[3, 2], DType::F64)?)?;
    let v = tape.variable(tensor(&[1., 2., 3.], &[3, 1]))?;
    let mask = AttentionMask::causal(3, 3, 0, 0)?;
    let y = scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        Some(&mask),
        Default::default(),
        Mode::Eval,
        &mut SeededRng::new(0),
    )?;
    close(tape.value(&y.output)?, &[3, 1], &[1., 1.5, 2.], 1e-14);
    close(
        tape.value(&y.probabilities)?,
        &[3, 3],
        &[1., 0., 0., 0.5, 0.5, 0., 1. / 3., 1. / 3., 1. / 3.],
        1e-14,
    );
    let loss = tape.sum_all(&y.output)?;
    let g = tape.backward(&loss)?;
    close(g.get(&q)?.unwrap(), &[3, 2], &[0.; 6], 0.);
    close(g.get(&k)?.unwrap(), &[3, 2], &[0.; 6], 0.);
    close(
        g.get(&v)?.unwrap(),
        &[3, 1],
        &[11. / 6., 5. / 6., 1. / 3.],
        1e-14,
    );
    Ok(())
}

#[test]
fn actual_rectangular_masked_attention_all_three_vjps_match_scalar_oracle() -> Result<()> {
    let q = [0.2, 0.3, -0.7, 1.2, -0.4, 0.5];
    let k = [0.1, -0.2, 0.8, 0.5, 0.3, -0.1, -0.6, 0.9, 0.2];
    let v = [0.8, 0.1, -0.5, 1.3, 0.7, -0.4];
    let allow = [true, false, true, true, true, false];
    let seed = [1.2, -0.7, 0.3, 1.5];
    let reference = |q: &[f64], k: &[f64], v: &[f64]| -> f64 {
        dot(&oracle(q, k, v, [2, 3, 3, 2], &allow).0, &seed)
    };
    let dq = diff(&q, 1e-6, |x| reference(x, &k, &v));
    let dk = diff(&k, 1e-6, |x| reference(&q, x, &v));
    let dv = diff(&v, 1e-6, |x| reference(&q, &k, x));
    let expected = oracle(&q, &k, &v, [2, 3, 3, 2], &allow);
    let mut tape = Tape::new();
    let qv = tape.variable(tensor(&q, &[2, 3]))?;
    let kv = tape.variable(tensor(&k, &[3, 3]))?;
    let vv = tape.variable(tensor(&v, &[3, 2]))?;
    let mask = AttentionMask::new(2, 3, allow.to_vec())?;
    let y = scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&qv, &kv, &vv),
        Some(&mask),
        Default::default(),
        Mode::Eval,
        &mut SeededRng::new(7),
    )?;
    close(tape.value(&y.output)?, &[2, 2], &expected.0, 1e-13);
    close(tape.value(&y.probabilities)?, &[2, 3], &expected.1, 1e-13);
    let g = tape.backward_with_seed(&y.output, &tensor(&seed, &[2, 2]))?;
    close(g.get(&qv)?.unwrap(), &[2, 3], &dq, 2e-8);
    close(g.get(&kv)?.unwrap(), &[3, 3], &dk, 2e-8);
    close(g.get(&vv)?.unwrap(), &[3, 2], &dv, 2e-8);
    Ok(())
}

#[test]
fn all_masked_zero_policy_zero_output_and_zero_gradient_contribution() -> Result<()> {
    let mut tape = Tape::new();
    let q = tape.variable(tensor(&[0.5, -0.3, 0.8, 0.9], &[2, 2]))?;
    let k = tape.variable(tensor(&[0.1, 0.6, 0.3, 0.5], &[2, 2]))?;
    let v = tape.variable(tensor(&[7., 9.], &[2, 1]))?;
    let mask = AttentionMask::new(2, 2, vec![false, false, true, false])?;
    let mut rng = SeededRng::new(10);
    let before = rng.state();
    assert!(scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        Some(&mask),
        Default::default(),
        Mode::Train,
        &mut rng
    )
    .is_err());
    assert_eq!(rng.state(), before);
    let config = AttentionConfig {
        all_masked: AllMaskedPolicy::Zero,
        ..Default::default()
    };
    let y = scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        Some(&mask),
        config,
        Mode::Eval,
        &mut rng,
    )?;
    close(tape.value(&y.output)?, &[2, 1], &[0., 7.], 0.);
    close(
        tape.value(&y.probabilities)?,
        &[2, 2],
        &[0., 0., 1., 0.],
        0.,
    );
    let loss = tape.sum_all(&y.output)?;
    let g = tape.backward(&loss)?;
    close(g.get(&q)?.unwrap(), &[2, 2], &[0.; 4], 0.);
    close(g.get(&k)?.unwrap(), &[2, 2], &[0.; 4], 0.);
    close(g.get(&v)?.unwrap(), &[2, 1], &[1., 0.], 0.);
    Ok(())
}

#[test]
fn zero_key_length_policy_and_empty_query_are_explicit() -> Result<()> {
    let config = AttentionConfig {
        all_masked: AllMaskedPolicy::Zero,
        ..Default::default()
    };
    let mut tape = Tape::new();
    let q = tape.variable(tensor(&[1., 2., 3., 4.], &[2, 2]))?;
    let k = tape.variable(Tensor::zeros(&[0, 2], DType::F64)?)?;
    let v = tape.variable(Tensor::zeros(&[0, 3], DType::F64)?)?;
    let y = scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        None,
        config,
        Mode::Eval,
        &mut SeededRng::new(0),
    )?;
    close(tape.value(&y.output)?, &[2, 3], &[0.; 6], 0.);
    close(tape.value(&y.probabilities)?, &[2, 0], &[], 0.);
    let loss = tape.sum_all(&y.output)?;
    let g = tape.backward(&loss)?;
    close(g.get(&q)?.unwrap(), &[2, 2], &[0.; 4], 0.);
    close(g.get(&k)?.unwrap(), &[0, 2], &[], 0.);
    close(g.get(&v)?.unwrap(), &[0, 3], &[], 0.);
    let q0 = tape.variable(Tensor::zeros(&[0, 2], DType::F64)?)?;
    let k1 = tape.variable(tensor(&[1., 2.], &[1, 2]))?;
    let v1 = tape.variable(tensor(&[3.], &[1, 1]))?;
    let y0 = scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q0, &k1, &v1),
        None,
        Default::default(),
        Mode::Eval,
        &mut SeededRng::new(0),
    )?;
    close(tape.value(&y0.output)?, &[0, 1], &[], 0.);
    Ok(())
}

#[test]
fn attention_probability_dropout_deterministic_and_eval_preserves_rng() -> Result<()> {
    let mut tape = Tape::new();
    let q = tape.constant(Tensor::zeros(&[2, 1], DType::F64)?)?;
    let k = tape.constant(Tensor::zeros(&[3, 1], DType::F64)?)?;
    let v = tape.variable(tensor(&[1., 2., 3.], &[3, 1]))?;
    let config = AttentionConfig {
        dropout: 0.5,
        ..Default::default()
    };
    let mut rng = SeededRng::new(11);
    let mut reference = rng;
    let weights: Vec<f64> = (0..6)
        .map(|_| {
            if reference.uniform01() >= 0.5 {
                2. / 3.
            } else {
                0.
            }
        })
        .collect();
    let y = scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        None,
        config,
        Mode::Train,
        &mut rng,
    )?;
    close(tape.value(&y.probabilities)?, &[2, 3], &[1. / 3.; 6], 1e-15);
    close(tape.value(&y.applied_weights)?, &[2, 3], &weights, 1e-15);
    assert_eq!(rng.state(), reference.state());
    let loss = tape.sum_all(&y.output)?;
    let g = tape.backward(&loss)?;
    close(
        g.get(&v)?.unwrap(),
        &[3, 1],
        &[
            weights[0] + weights[3],
            weights[1] + weights[4],
            weights[2] + weights[5],
        ],
        1e-15,
    );
    let state = rng.state();
    let eval = scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        None,
        config,
        Mode::Eval,
        &mut rng,
    )?;
    assert_eq!(rng.state(), state);
    close(tape.value(&eval.output)?, &[2, 1], &[2., 2.], 1e-14);
    Ok(())
}

fn multi_oracle(q: &[f64], k: &[f64], v: &[f64], masks: &[AttentionMask]) -> (Vec<f64>, Vec<f64>) {
    let mut result = vec![0.; 2 * 2 * 2];
    let mut probabilities = Vec::new();
    for b in 0..2 {
        for h in 0..2 {
            let mut qh = Vec::new();
            let mut kh = Vec::new();
            let mut vh = Vec::new();
            for i in 0..2 {
                qh.extend_from_slice(&q[(b * 2 + i) * 4 + h * 2..(b * 2 + i) * 4 + h * 2 + 2]);
            }
            for j in 0..3 {
                kh.extend_from_slice(&k[(b * 3 + j) * 4 + h * 2..(b * 3 + j) * 4 + h * 2 + 2]);
                vh.push(v[(b * 3 + j) * 2 + h]);
            }
            let (y, p) = oracle(&qh, &kh, &vh, [2, 3, 2, 1], masks[b].data());
            for i in 0..2 {
                result[(b * 2 + i) * 2 + h] = y[i];
            }
            probabilities.extend(p);
        }
    }
    (result, probabilities)
}

#[test]
fn batched_two_head_attention_split_concat_and_all_vjps_match_independent_oracle() -> Result<()> {
    let q: Vec<f64> = (0..16).map(|i| (i as f64 * 0.21).sin()).collect();
    let k: Vec<f64> = (0..24).map(|i| (i as f64 * 0.37).cos()).collect();
    let v: Vec<f64> = (0..12).map(|i| 0.3 * (i as f64) - 1.).collect();
    let masks = [
        AttentionMask::new(2, 3, vec![true, false, true, true, true, false])?,
        AttentionMask::causal(2, 3, 1, 0)?,
    ];
    let seed = [1., 0.5, -0.2, 0.8, 1.3, -0.4, 0.2, -1.];
    let reference = |q: &[f64], k: &[f64], v: &[f64]| dot(&multi_oracle(q, k, v, &masks).0, &seed);
    let dq = diff(&q, 1e-6, |x| reference(x, &k, &v));
    let dk = diff(&k, 1e-6, |x| reference(&q, x, &v));
    let dv = diff(&v, 1e-6, |x| reference(&q, &k, x));
    let expected = multi_oracle(&q, &k, &v, &masks);
    let mut tape = Tape::new();
    // Q as noncontiguous view: physical [2,4,2], logical [2,2,4].
    let mut physical = vec![0.; 16];
    for b in 0..2 {
        for i in 0..2 {
            for j in 0..4 {
                physical[(b * 4 + j) * 2 + i] = q[(b * 2 + i) * 4 + j];
            }
        }
    }
    let qv = tape.variable(tensor(&physical, &[2, 4, 2]).transpose(1, 2)?)?;
    let kv = tape.variable(tensor(&k, &[2, 3, 4]))?;
    let vv = tape.variable(tensor(&v, &[2, 3, 2]))?;
    let config = MultiHeadConfig {
        heads: 2,
        attention: Default::default(),
    };
    let result = multi_head_attention(
        &mut tape,
        AttentionInputs::new(&qv, &kv, &vv),
        &masks,
        config,
        Mode::Eval,
        &mut SeededRng::new(0),
    )?;
    close(tape.value(&result.output)?, &[2, 2, 2], &expected.0, 1e-13);
    close(
        tape.value(&result.probabilities)?,
        &[2, 2, 2, 3],
        &expected.1,
        1e-13,
    );
    let g = tape.backward_with_seed(&result.output, &tensor(&seed, &[2, 2, 2]))?;
    close(g.get(&qv)?.unwrap(), &[2, 2, 4], &dq, 2e-8);
    close(g.get(&kv)?.unwrap(), &[2, 3, 4], &dk, 2e-8);
    close(g.get(&vv)?.unwrap(), &[2, 3, 2], &dv, 2e-8);
    Ok(())
}

fn mm2(x: &[f64], w: &[f64]) -> Vec<f64> {
    let mut y = vec![0.; 4];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                y[2 * i + j] += x[2 * i + k] * w[2 * k + j];
            }
        }
    }
    y
}
#[test]
fn projected_self_attention_all_four_projection_gradients_match_scalar_fd() -> Result<()> {
    let x = [0.2, -0.7, 0.6, 0.3];
    let weights = [
        [0.4, 0.1, -0.8, 0.5],
        [0.1, 0.7, 0.3, -0.2],
        [0.9, -0.1, 0.7, 0.3],
        [0.5, -0.8, 0.2, 0.4],
    ];
    let seed = [1.2, -0.4, 0.3, 0.8];
    let mask = AttentionMask::causal(2, 2, 0, 0)?;
    let oracle_fn = |w: &[[f64; 4]; 4]| {
        let q = mm2(&x, &w[0]);
        let k = mm2(&x, &w[1]);
        let v = mm2(&x, &w[2]);
        let y = oracle(&q, &k, &v, [2, 2, 2, 2], mask.data()).0;
        mm2(&y, &w[3])
    };
    let mut tape = Tape::new();
    let input = tape.variable(tensor(&x, &[1, 2, 2]))?;
    let vars = weights
        .iter()
        .map(|w| tape.variable(tensor(w, &[2, 2])))
        .collect::<Result<Vec<_>>>()?;
    let linear = |i: usize| LinearParams {
        weight: &vars[i],
        bias: None,
    };
    let params = ProjectionParams {
        query: linear(0),
        key: linear(1),
        value: linear(2),
        output: linear(3),
    };
    let y = projected_self_attention(
        &mut tape,
        &input,
        params,
        std::slice::from_ref(&mask),
        MultiHeadConfig {
            heads: 1,
            attention: Default::default(),
        },
        Mode::Eval,
        &mut SeededRng::new(0),
    )?;
    close(
        tape.value(&y.output)?,
        &[1, 2, 2],
        &oracle_fn(&weights),
        1e-13,
    );
    let grads = tape.backward_with_seed(&y.output, &tensor(&seed, &[1, 2, 2]))?;
    for i in 0..4 {
        let expected = diff(&weights[i], 1e-6, |new| {
            let mut candidate = weights;
            candidate[i].copy_from_slice(new);
            dot(&oracle_fn(&candidate), &seed)
        });
        close(grads.get(&vars[i])?.unwrap(), &[2, 2], &expected, 2e-8);
    }
    Ok(())
}

#[test]
fn f32_attention_gradients_match_independent_f64_oracle_with_tolerance() -> Result<()> {
    let q = [0.2f32, 0.4, -0.1, 0.8];
    let k = [0.7f32, -0.4, 0.5, 0.3];
    let v = [0.25f32, -0.9, 1.2, 0.6];
    let seed = [1.2f32, -0.6, 0.3, 0.5];
    let q64 = q.map(f64::from);
    let k64 = k.map(f64::from);
    let v64 = v.map(f64::from);
    let seed64 = seed.map(f64::from);
    let mask = [true, true, true, true];
    let expected = oracle(&q64, &k64, &v64, [2, 2, 2, 2], &mask);
    let dq = diff(&q64, 1e-6, |new| {
        dot(&oracle(new, &k64, &v64, [2, 2, 2, 2], &mask).0, &seed64)
    });
    let mut tape = Tape::new();
    let q = tape.variable(Tensor::from_f32(q.to_vec(), &[2, 2])?)?;
    let k = tape.variable(Tensor::from_f32(k.to_vec(), &[2, 2])?)?;
    let v = tape.variable(Tensor::from_f32(v.to_vec(), &[2, 2])?)?;
    let y = scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        None,
        Default::default(),
        Mode::Eval,
        &mut SeededRng::new(0),
    )?;
    assert_eq!(tape.value(&y.output)?.dtype(), DType::F32);
    close(tape.value(&y.output)?, &[2, 2], &expected.0, 2e-6);
    let g = tape.backward_with_seed(&y.output, &Tensor::from_f32(seed.to_vec(), &[2, 2])?)?;
    assert_eq!(g.get(&q)?.unwrap().dtype(), DType::F32);
    close(g.get(&q)?.unwrap(), &[2, 2], &dq, 3e-6);
    Ok(())
}

#[test]
fn malformed_attention_and_overflow_rejected_without_rng_consumption() -> Result<()> {
    let mut tape = Tape::new();
    let q = tape.variable(tensor(&[1., 2.], &[1, 2]))?;
    let k = tape.variable(tensor(&[0.5, 0.3], &[1, 2]))?;
    let v = tape.variable(tensor(&[3.], &[1, 1]))?;
    let mut rng = SeededRng::new(19);
    let state = rng.state();
    let bad = AttentionMask::allow_all(2, 1)?;
    assert!(scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        Some(&bad),
        Default::default(),
        Mode::Train,
        &mut rng
    )
    .is_err());
    let config = AttentionConfig {
        dropout: 1.,
        ..Default::default()
    };
    assert!(scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&q, &k, &v),
        None,
        config,
        Mode::Train,
        &mut rng
    )
    .is_err());
    let inf = tape.variable(tensor(&[f64::NAN, 1.], &[1, 2]))?;
    assert!(scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&inf, &k, &v),
        None,
        Default::default(),
        Mode::Train,
        &mut rng
    )
    .is_err());
    let huge = tape.variable(tensor(&[1e300, 1e300], &[1, 2]))?;
    assert!(scaled_dot_product_attention(
        &mut tape,
        AttentionInputs::new(&huge, &huge, &v),
        None,
        Default::default(),
        Mode::Train,
        &mut rng
    )
    .is_err());
    assert_eq!(rng.state(), state);
    Ok(())
}
