use aixr_autograd::Tape;
use aixr_core::{DType, Result, Tensor};
use aixr_nn::Activation;
use aixr_transformer::{
    binary_cross_entropy_logits, embedding, feed_forward, huber_loss, label_smoothed_cross_entropy,
    layer_norm, rms_norm, train_tiny_context, FeedForwardParams, LinearParams, LossReduction,
    NormParams,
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

#[test]
fn embedding_duplicate_tokens_accumulate_exact_weight_gradients() -> Result<()> {
    let mut tape = Tape::new();
    let w = tape.variable(tensor(&[1., 2., 3., 4., 5., 6., 7., 8.], &[4, 2]))?;
    let ids = [2, 0, 2, 1, 1, 2];
    let e = embedding(&mut tape, &w, &ids, &[2, 3])?;
    close(
        tape.value(&e)?,
        &[2, 3, 2],
        &[5., 6., 1., 2., 5., 6., 3., 4., 3., 4., 5., 6.],
        0.,
    );
    let seed = tensor(
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        &[2, 3, 2],
    );
    let g = tape.backward_with_seed(&e, &seed)?;
    close(
        g.get(&w)?.unwrap(),
        &[4, 2],
        &[3., 4., 16., 18., 17., 20., 0., 0.],
        0.,
    );
    assert!(embedding(&mut tape, &w, &[4], &[1]).is_err());
    assert!(embedding(&mut tape, &w, &[0, 1], &[3]).is_err());
    Ok(())
}

fn layer_oracle(
    x: &[f64],
    gain: &[f64],
    bias: &[f64],
    width: usize,
    epsilon: f64,
    layer: bool,
) -> Vec<f64> {
    let mut result = Vec::new();
    for row in x.chunks_exact(width) {
        let mean = if layer {
            row.iter().sum::<f64>() / width as f64
        } else {
            0.
        };
        let var = row.iter().map(|v| (*v - mean).powi(2)).sum::<f64>() / width as f64;
        result.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| (*v - mean) / (var + epsilon).sqrt() * gain[i] + bias[i]),
        );
    }
    result
}

#[test]
fn layernorm_strided_input_and_affine_vjps_match_independent_scalar_equations() -> Result<()> {
    let x = [0.2, -0.7, 1.4, -0.3, 0.8, 1.9];
    let gain = [1.3, 0.6, -0.5];
    let bias = [0.1, -0.3, 0.4];
    let seed = [1.0, -0.7, 0.5, 0.6, 1.4, -1.3];
    let eps = 1e-5;
    let reference =
        |x: &[f64], g: &[f64], b: &[f64]| dot(&layer_oracle(x, g, b, 3, eps, true), &seed);
    let dx = diff(&x, 1e-6, |a| reference(a, &gain, &bias));
    let dg = diff(&gain, 1e-6, |a| reference(&x, a, &bias));
    let db = diff(&bias, 1e-6, |a| reference(&x, &gain, a));
    let mut tape = Tape::new();
    let physical = [x[0], x[3], x[1], x[4], x[2], x[5]];
    let xv = tape.variable(tensor(&physical, &[3, 2]).transpose(0, 1)?)?;
    let gv = tape.variable(tensor(&gain, &[3]))?;
    let bv = tape.variable(tensor(&bias, &[3]))?;
    let y = layer_norm(
        &mut tape,
        &xv,
        1,
        eps,
        NormParams {
            scale: Some(&gv),
            bias: Some(&bv),
        },
    )?;
    close(
        tape.value(&y)?,
        &[2, 3],
        &layer_oracle(&x, &gain, &bias, 3, eps, true),
        1e-12,
    );
    let g = tape.backward_with_seed(&y, &tensor(&seed, &[2, 3]))?;
    close(g.get(&xv)?.unwrap(), &[2, 3], &dx, 2e-8);
    close(g.get(&gv)?.unwrap(), &[3], &dg, 2e-8);
    close(g.get(&bv)?.unwrap(), &[3], &db, 2e-8);
    Ok(())
}

#[test]
fn rmsnorm_multi_trailing_axes_matches_independent_finite_difference() -> Result<()> {
    let x = [0.1, 0.9, -0.4, 0.7, -1.3, 0.2, 0.4, 0.5];
    let gain = [0.7, 1.2, -1.1, 0.2];
    let seed = [1., 2., -0.4, 0.2, -0.5, 0.9, 0.3, 1.3];
    let reference =
        |x: &[f64], g: &[f64]| dot(&layer_oracle(x, g, &[0.; 4], 4, 1e-4, false), &seed);
    let dx = diff(&x, 1e-6, |a| reference(a, &gain));
    let dg = diff(&gain, 1e-6, |a| reference(&x, a));
    let mut tape = Tape::new();
    let xv = tape.variable(tensor(&x, &[2, 2, 2]))?;
    let gv = tape.variable(tensor(&gain, &[2, 2]))?;
    let y = rms_norm(&mut tape, &xv, 2, 1e-4, Some(&gv))?;
    close(
        tape.value(&y)?,
        &[2, 2, 2],
        &layer_oracle(&x, &gain, &[0.; 4], 4, 1e-4, false),
        1e-12,
    );
    let g = tape.backward_with_seed(&y, &tensor(&seed, &[2, 2, 2]))?;
    close(g.get(&xv)?.unwrap(), &[2, 2, 2], &dx, 2e-8);
    close(g.get(&gv)?.unwrap(), &[2, 2], &dg, 2e-8);
    Ok(())
}

#[test]
fn layernorm_constant_and_rmsnorm_huge_finite_lanes_have_correct_policy() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[2., 2., 2.], &[1, 3]))?;
    let y = layer_norm(&mut tape, &x, 1, 0.25, NormParams::default())?;
    close(tape.value(&y)?, &[1, 3], &[0.; 3], 0.);
    let g = tape.backward_with_seed(&y, &tensor(&[1., 4., -2.], &[1, 3]))?;
    // In a constant lane, variance's derivative vanishes and the centered
    // Jacobian is (I - 11^T/n)/sqrt(epsilon).
    close(g.get(&x)?.unwrap(), &[1, 3], &[0., 6., -6.], 1e-13);
    let huge = tape.variable(tensor(&[1e200, -1e200], &[1, 2]))?;
    let norm = rms_norm(&mut tape, &huge, 1, 1e-5, None)?;
    close(tape.value(&norm)?, &[1, 2], &[1., -1.], 1e-14);
    let grad = tape.backward_with_seed(&norm, &tensor(&[1., 2.], &[1, 2]))?;
    assert!(grad
        .get(&huge)?
        .unwrap()
        .to_vec_f64()?
        .iter()
        .all(|x| x.is_finite()));
    let constant = tape.variable(tensor(&[1e300, 1e300], &[1, 2]))?;
    // Scaled epsilon is not representable and zero denominator is rejected.
    assert!(layer_norm(&mut tape, &constant, 1, 1e-5, NormParams::default()).is_err());
    Ok(())
}

#[test]
fn normalization_empty_prefix_and_bad_affine_shapes_checked() -> Result<()> {
    let mut tape = Tape::new();
    let empty = tape.variable(Tensor::zeros(&[0, 3], DType::F64)?)?;
    let y = layer_norm(&mut tape, &empty, 1, 1e-5, NormParams::default())?;
    close(tape.value(&y)?, &[0, 3], &[], 0.);
    let loss = tape.sum_all(&y)?;
    close(
        tape.backward(&loss)?.get(&empty)?.unwrap(),
        &[0, 3],
        &[],
        0.,
    );
    let x = tape.variable(tensor(&[1., 2., 3.], &[1, 3]))?;
    let bad = tape.variable(tensor(&[1., 1.], &[2]))?;
    assert!(rms_norm(&mut tape, &x, 1, 1e-5, Some(&bad)).is_err());
    assert!(rms_norm(&mut tape, &x, 0, 1e-5, None).is_err());
    Ok(())
}

#[test]
fn feed_forward_rank_three_matches_independent_tanh_calculation() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[0.2, -0.7, 1.5, 0.4], &[1, 2, 2]))?;
    let w1 = tape.variable(tensor(&[1., 0., 0., 1.], &[2, 2]))?;
    let b1 = tape.variable(tensor(&[0.25, -0.4], &[2]))?;
    let w2 = tape.variable(tensor(&[0.8, -1.2], &[2, 1]))?;
    let params = FeedForwardParams {
        expand: LinearParams {
            weight: &w1,
            bias: Some(&b1),
        },
        contract: LinearParams {
            weight: &w2,
            bias: None,
        },
        activation: Activation::Tanh,
    };
    let y = feed_forward(&mut tape, &x, params)?;
    let expected = [
        0.8 * (0.45f64).tanh() - 1.2 * (-1.1f64).tanh(),
        0.8 * (1.75f64).tanh() - 1.2 * 0.0f64.tanh(),
    ];
    close(tape.value(&y)?, &[1, 2, 1], &expected, 1e-14);
    Ok(())
}

#[test]
fn stable_bce_logits_extremes_and_zero_gradient_match_analytic() -> Result<()> {
    let logits = [-1000., -2., 0., 2., 1000.];
    let targets = [0., 0.3, 0.2, 0.8, 1.];
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&logits, &[5]))?;
    let loss =
        binary_cross_entropy_logits(&mut tape, &x, &tensor(&targets, &[5]), LossReduction::Sum)?;
    let expected = logits
        .iter()
        .zip(&targets)
        .map(|(&x, &y)| x.max(0.) - x * y + (-x.abs()).exp().ln_1p())
        .sum::<f64>();
    close(tape.value(&loss)?, &[], &[expected], 1e-12);
    let derivative: Vec<f64> = logits
        .iter()
        .zip(&targets)
        .map(|(&x, &y)| {
            let s = if x >= 0. {
                1. / (1. + (-x).exp())
            } else {
                x.exp() / (1. + x.exp())
            };
            s - y
        })
        .collect();
    close(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[5],
        &derivative,
        1e-12,
    );
    assert!(binary_cross_entropy_logits(
        &mut tape,
        &x,
        &tensor(&[0., 0., 2., 0., 0.], &[5]),
        LossReduction::Mean
    )
    .is_err());
    Ok(())
}

#[test]
fn huber_loss_piecewise_and_both_operand_gradients() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[-3., -1., 0., 0.5, 1., 2.], &[6]))?;
    let target = tape.variable(tensor(&[0.; 6], &[6]))?;
    let loss = huber_loss(&mut tape, &x, &target, 1., LossReduction::Sum)?;
    close(tape.value(&loss)?, &[], &[5.125], 1e-15);
    let g = tape.backward(&loss)?;
    close(g.get(&x)?.unwrap(), &[6], &[-1., -1., 0., 0.5, 1., 1.], 0.);
    close(
        g.get(&target)?.unwrap(),
        &[6],
        &[1., 1., 0., -0.5, -1., -1.],
        0.,
    );
    Ok(())
}

#[test]
fn label_smoothing_cross_entropy_loss_and_vjp_match_scalar_distribution() -> Result<()> {
    let inputs = [1000., 1001., 999., -600., -599., -602.];
    let labels = [1usize, 0usize];
    let alpha = 0.15;
    let mut expected_loss = 0.;
    let mut expected_grad = vec![0.; 6];
    for i in 0..2 {
        let row = &inputs[i * 3..i * 3 + 3];
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denom = row.iter().map(|x| (*x - max).exp()).sum::<f64>();
        for j in 0..3 {
            let probability = (row[j] - max).exp() / denom;
            let target = alpha / 3. + if labels[i] == j { 1. - alpha } else { 0. };
            expected_loss -= target * probability.ln() / 2.;
            expected_grad[i * 3 + j] = (probability - target) / 2.;
        }
    }
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&inputs, &[2, 3]))?;
    let loss = label_smoothed_cross_entropy(&mut tape, &x, &labels, alpha, LossReduction::Mean)?;
    close(tape.value(&loss)?, &[], &[expected_loss], 1e-12);
    close(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[2, 3],
        &expected_grad,
        1e-12,
    );
    Ok(())
}

#[test]
fn actual_tiny_transformer_learns_context_dependent_next_token() -> Result<()> {
    let report = train_tiny_context(42, 180)?;
    println!("Tiny causal context report: {report:?}");
    assert_eq!(report.correct, report.samples);
    assert!(report.final_loss < 0.05);
    assert!(report.final_loss < report.initial_loss / 10.);
    assert!(report.first_query_gradient_norm > 1e-8 && report.first_key_gradient_norm > 1e-8);
    assert!(report.query_weights_changed && report.key_weights_changed);
    Ok(())
}

#[test]
fn f32_layernorm_forward_and_gradient_match_f64_scalar_reference() -> Result<()> {
    let data = [0.1f32, 1.4, -0.6, 0.8, 0.3, 1.9];
    let seed = [1.2f32, -0.4, 0.5, 0.2, -0.7, 0.9];
    let data64 = data.map(f64::from);
    let seed64 = seed.map(f64::from);
    let expected = layer_oracle(&data64, &[1.; 3], &[0.; 3], 3, 1e-5, true);
    let derivative = diff(&data64, 1e-6, |x| {
        dot(&layer_oracle(x, &[1.; 3], &[0.; 3], 3, 1e-5, true), &seed64)
    });
    let mut tape = Tape::new();
    let x = tape.variable(Tensor::from_f32(data.to_vec(), &[2, 3])?)?;
    let y = layer_norm(&mut tape, &x, 1, 1e-5, NormParams::default())?;
    assert_eq!(tape.value(&y)?.dtype(), DType::F32);
    close(tape.value(&y)?, &[2, 3], &expected, 3e-6);
    let g = tape.backward_with_seed(&y, &Tensor::from_f32(seed.to_vec(), &[2, 3])?)?;
    close(g.get(&x)?.unwrap(), &[2, 3], &derivative, 5e-6);
    Ok(())
}
