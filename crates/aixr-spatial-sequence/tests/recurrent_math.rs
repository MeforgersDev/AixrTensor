use aixr_autograd::Tape;
use aixr_core::{DType, Result, Tensor};
use aixr_spatial_sequence::{
    gru, lstm, train_gru_context, GruParams, LstmParams, RecurrentConfig, RecurrentLimits,
};

fn tensor(x: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(x.to_vec(), shape).unwrap()
}
fn close(t: &Tensor, shape: &[usize], expected: &[f64], tol: f64) {
    assert_eq!(t.shape(), shape);
    let a = t.to_vec_f64().unwrap();
    assert_eq!(a.len(), expected.len());
    for (x, y) in a.iter().zip(expected) {
        assert!(
            (x - y).abs() <= tol + tol * y.abs(),
            "actual {x:.16e}, expected {y:.16e}, tolerance {tol}"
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
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}

struct RefParams<'a> {
    wi: &'a [f64],
    wh: &'a [f64],
    bi: &'a [f64],
    bh: &'a [f64],
    input_width: usize,
    hidden: usize,
}
fn affine(x: &[f64], h: &[f64], p: &RefParams<'_>, gates: usize) -> (Vec<f64>, Vec<f64>) {
    let width = gates * p.hidden;
    let mut a = p.bi.to_vec();
    let mut b = p.bh.to_vec();
    for j in 0..width {
        for i in 0..p.input_width {
            a[j] += x[i] * p.wi[i * width + j];
        }
        for i in 0..p.hidden {
            b[j] += h[i] * p.wh[i * width + j];
        }
    }
    (a, b)
}
/// Scalar GRU using separate gate vectors; no tape or core math operations.
fn gru_ref(x: &[f64], h0: &[f64], p: &RefParams<'_>) -> Vec<f64> {
    let mut h = h0.to_vec();
    let mut sequence = Vec::new();
    let n = p.hidden;
    for x in x.chunks_exact(p.input_width) {
        let (a, b) = affine(x, &h, p, 3);
        let mut next = vec![0.; n];
        for j in 0..n {
            let r = sigmoid(a[j] + b[j]);
            let z = sigmoid(a[n + j] + b[n + j]);
            let g = (a[2 * n + j] + r * b[2 * n + j]).tanh();
            next[j] = (1. - z) * g + z * h[j];
        }
        sequence.extend_from_slice(&next);
        h = next;
    }
    sequence
}
/// Scalar LSTM oracle returning full hidden sequence and final cell.
fn lstm_ref(x: &[f64], h0: &[f64], c0: &[f64], p: &RefParams<'_>) -> (Vec<f64>, Vec<f64>) {
    let mut h = h0.to_vec();
    let mut c = c0.to_vec();
    let mut sequence = Vec::new();
    let n = p.hidden;
    for x in x.chunks_exact(p.input_width) {
        let (a, b) = affine(x, &h, p, 4);
        let z: Vec<f64> = a.iter().zip(b).map(|(a, b)| a + b).collect();
        for j in 0..n {
            let i = sigmoid(z[j]);
            let f = sigmoid(z[n + j]);
            let g = z[2 * n + j].tanh();
            let o = sigmoid(z[3 * n + j]);
            c[j] = f * c[j] + i * g;
            h[j] = o * c[j].tanh();
        }
        sequence.extend_from_slice(&h);
    }
    (sequence, c)
}

#[test]
fn gru_forward_and_all_parameter_input_state_vjps_match_independent_scalar_fd() -> Result<()> {
    let x = [0.2, -0.1, 0.3, 0.6, -0.4, 0.7];
    let wi: Vec<f64> = (0..12).map(|i| (i as f64 * 0.31).sin() * 0.5).collect();
    let wh: Vec<f64> = (0..12).map(|i| (i as f64 * 0.43).cos() * 0.4).collect();
    let bi = [0.1, -0.2, 0.3, 0.4, -0.1, 0.05];
    let bh = [-0.1, 0.1, -0.2, 0.1, 0.2, -0.3];
    let h0 = [0.2, -0.5];
    let seed = [1., -0.3, 0.5, 0.7, -0.2, 0.9];
    let objective = |x: &[f64], wi: &[f64], wh: &[f64], bi: &[f64], bh: &[f64], h0: &[f64]| {
        dot(
            &gru_ref(
                x,
                h0,
                &RefParams {
                    wi,
                    wh,
                    bi,
                    bh,
                    input_width: 2,
                    hidden: 2,
                },
            ),
            &seed,
        )
    };
    let dx = diff(&x, 1e-6, |v| objective(v, &wi, &wh, &bi, &bh, &h0));
    let dwi = diff(&wi, 1e-6, |v| objective(&x, v, &wh, &bi, &bh, &h0));
    let dwh = diff(&wh, 1e-6, |v| objective(&x, &wi, v, &bi, &bh, &h0));
    let dbi = diff(&bi, 1e-6, |v| objective(&x, &wi, &wh, v, &bh, &h0));
    let dbh = diff(&bh, 1e-6, |v| objective(&x, &wi, &wh, &bi, v, &h0));
    let dh = diff(&h0, 1e-6, |v| objective(&x, &wi, &wh, &bi, &bh, v));
    let reference = gru_ref(
        &x,
        &h0,
        &RefParams {
            wi: &wi,
            wh: &wh,
            bi: &bi,
            bh: &bh,
            input_width: 2,
            hidden: 2,
        },
    );
    let mut tape = Tape::new();
    let xv = tape.variable(tensor(&x, &[1, 3, 2]))?;
    let wiv = tape.variable(tensor(&wi, &[2, 6]))?;
    let whv = tape.variable(tensor(&wh, &[2, 6]))?;
    let biv = tape.variable(tensor(&bi, &[6]))?;
    let bhv = tape.variable(tensor(&bh, &[6]))?;
    let hv = tape.variable(tensor(&h0, &[1, 2]))?;
    let y = gru(
        &mut tape,
        &xv,
        Some(&hv),
        GruParams {
            input_weight: &wiv,
            recurrent_weight: &whv,
            input_bias: Some(&biv),
            recurrent_bias: Some(&bhv),
        },
        Default::default(),
    )?;
    close(tape.value(&y.sequence)?, &[1, 3, 2], &reference, 1e-13);
    close(
        tape.value(&y.final_hidden)?,
        &[1, 2],
        &reference[4..],
        1e-13,
    );
    let g = tape.backward_with_seed(&y.sequence, &tensor(&seed, &[1, 3, 2]))?;
    for (var, shape, expected) in [
        (&xv, vec![1, 3, 2], dx),
        (&wiv, vec![2, 6], dwi),
        (&whv, vec![2, 6], dwh),
        (&biv, vec![6], dbi),
        (&bhv, vec![6], dbh),
        (&hv, vec![1, 2], dh),
    ] {
        close(g.get(var)?.unwrap(), &shape, &expected, 3e-8);
    }
    Ok(())
}

#[test]
fn lstm_forward_hidden_cell_and_all_vjps_match_independent_scalar_fd() -> Result<()> {
    let x = [0.3, -0.2];
    let wi: Vec<f64> = (0..8).map(|i| 0.6 * (i as f64 * 0.21).sin()).collect();
    let wh: Vec<f64> = (0..16).map(|i| 0.4 * (i as f64 * 0.19).cos()).collect();
    let bi = [0.1, -0.2, 0.3, 0.2, -0.1, 0.05, 0.4, -0.3];
    let bh = [-0.1, 0.1, -0.2, 0.1, 0.2, -0.3, 0.1, 0.2];
    let h0 = [0.2, -0.1];
    let c0 = [0.3, 0.5];
    let ws = [1., 0.5, -0.3, 0.7];
    let wc = [0.8, -0.2];
    let objective =
        |x: &[f64], wi: &[f64], wh: &[f64], bi: &[f64], bh: &[f64], h: &[f64], c: &[f64]| {
            let (s, c) = lstm_ref(
                x,
                h,
                c,
                &RefParams {
                    wi,
                    wh,
                    bi,
                    bh,
                    input_width: 1,
                    hidden: 2,
                },
            );
            dot(&s, &ws) + dot(&c, &wc)
        };
    let derivatives = [
        diff(&x, 1e-6, |v| objective(v, &wi, &wh, &bi, &bh, &h0, &c0)),
        diff(&wi, 1e-6, |v| objective(&x, v, &wh, &bi, &bh, &h0, &c0)),
        diff(&wh, 1e-6, |v| objective(&x, &wi, v, &bi, &bh, &h0, &c0)),
        diff(&bi, 1e-6, |v| objective(&x, &wi, &wh, v, &bh, &h0, &c0)),
        diff(&bh, 1e-6, |v| objective(&x, &wi, &wh, &bi, v, &h0, &c0)),
        diff(&h0, 1e-6, |v| objective(&x, &wi, &wh, &bi, &bh, v, &c0)),
        diff(&c0, 1e-6, |v| objective(&x, &wi, &wh, &bi, &bh, &h0, v)),
    ];
    let reference = lstm_ref(
        &x,
        &h0,
        &c0,
        &RefParams {
            wi: &wi,
            wh: &wh,
            bi: &bi,
            bh: &bh,
            input_width: 1,
            hidden: 2,
        },
    );
    let mut tape = Tape::new();
    let xv = tape.variable(tensor(&x, &[1, 2, 1]))?;
    let wiv = tape.variable(tensor(&wi, &[1, 8]))?;
    let whv = tape.variable(tensor(&wh, &[2, 8]))?;
    let biv = tape.variable(tensor(&bi, &[8]))?;
    let bhv = tape.variable(tensor(&bh, &[8]))?;
    let hv = tape.variable(tensor(&h0, &[1, 2]))?;
    let cv = tape.variable(tensor(&c0, &[1, 2]))?;
    let y = lstm(
        &mut tape,
        &xv,
        Some(&hv),
        Some(&cv),
        LstmParams {
            input_weight: &wiv,
            recurrent_weight: &whv,
            input_bias: Some(&biv),
            recurrent_bias: Some(&bhv),
        },
        Default::default(),
    )?;
    close(tape.value(&y.sequence)?, &[1, 2, 2], &reference.0, 1e-13);
    close(
        tape.value(&y.final_hidden)?,
        &[1, 2],
        &reference.0[2..],
        1e-13,
    );
    close(tape.value(&y.final_cell)?, &[1, 2], &reference.1, 1e-13);
    let wst = tape.constant(tensor(&ws, &[1, 2, 2]))?;
    let wct = tape.constant(tensor(&wc, &[1, 2]))?;
    let weighted_s = tape.mul(&y.sequence, &wst)?;
    let weighted_c = tape.mul(&y.final_cell, &wct)?;
    let l1 = tape.sum_all(&weighted_s)?;
    let l2 = tape.sum_all(&weighted_c)?;
    let loss = tape.add(&l1, &l2)?;
    let g = tape.backward(&loss)?;
    let vars = [
        (&xv, vec![1, 2, 1]),
        (&wiv, vec![1, 8]),
        (&whv, vec![2, 8]),
        (&biv, vec![8]),
        (&bhv, vec![8]),
        (&hv, vec![1, 2]),
        (&cv, vec![1, 2]),
    ];
    for ((var, shape), expected) in vars.into_iter().zip(derivatives) {
        close(g.get(var)?.unwrap(), &shape, &expected, 3e-8);
    }
    Ok(())
}

#[test]
fn gru_length_mask_carries_state_and_zeroes_padded_input_gradients() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[1., 2., 3., 0.2, -2., 3.], &[2, 3, 1]))?;
    let h = tape.variable(tensor(&[0.5, -0.2], &[2, 1]))?;
    let wi = tape.variable(tensor(&[0.4, 0.2, 0.7], &[1, 3]))?;
    let wh = tape.variable(tensor(&[0.3, -0.1, 0.4], &[1, 3]))?;
    let p = GruParams {
        input_weight: &wi,
        recurrent_weight: &wh,
        input_bias: None,
        recurrent_bias: None,
    };
    let y = gru(
        &mut tape,
        &x,
        Some(&h),
        p,
        RecurrentConfig {
            lengths: Some(&[0, 1]),
            ..Default::default()
        },
    )?;
    let seq = tape.value(&y.sequence)?.to_vec_f64()?;
    assert_eq!(&seq[..3], &[0.5; 3]);
    assert_eq!(seq[3], seq[4]);
    assert_eq!(seq[4], seq[5]);
    let loss = tape.sum_all(&y.sequence)?;
    let g = tape.backward(&loss)?;
    let dx = g.get(&x)?.unwrap().to_vec_f64()?;
    assert_eq!(&dx[..3], &[0.; 3]);
    assert_eq!(&dx[4..], &[0.; 2]);
    assert!(dx[3].abs() > 1e-8);
    assert_eq!(g.get(&h)?.unwrap().to_vec_f64()?[0], 3.);
    assert!(gru(
        &mut tape,
        &x,
        None,
        p,
        RecurrentConfig {
            lengths: Some(&[4, 1]),
            ..Default::default()
        }
    )
    .is_err());
    let limits = RecurrentLimits {
        max_steps: 2,
        ..Default::default()
    };
    assert!(gru(
        &mut tape,
        &x,
        None,
        p,
        RecurrentConfig {
            limits,
            ..Default::default()
        }
    )
    .is_err());
    Ok(())
}

#[test]
fn lstm_zero_length_preserves_both_initial_states_and_gradients() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[1., 2.], &[1, 2, 1]))?;
    let h = tape.variable(tensor(&[0.4], &[1, 1]))?;
    let c = tape.variable(tensor(&[-0.6], &[1, 1]))?;
    let wi = tape.variable(tensor(&[0.1, 0.2, 0.3, 0.4], &[1, 4]))?;
    let wh = tape.variable(tensor(&[0.4, 0.3, 0.2, 0.1], &[1, 4]))?;
    let y = lstm(
        &mut tape,
        &x,
        Some(&h),
        Some(&c),
        LstmParams {
            input_weight: &wi,
            recurrent_weight: &wh,
            input_bias: None,
            recurrent_bias: None,
        },
        RecurrentConfig {
            lengths: Some(&[0]),
            ..Default::default()
        },
    )?;
    close(tape.value(&y.sequence)?, &[1, 2, 1], &[0.4, 0.4], 0.);
    close(tape.value(&y.final_cell)?, &[1, 1], &[-0.6], 0.);
    let a = tape.sum_all(&y.sequence)?;
    let b = tape.sum_all(&y.final_cell)?;
    let loss = tape.add(&a, &b)?;
    let g = tape.backward(&loss)?;
    close(g.get(&x)?.unwrap(), &[1, 2, 1], &[0., 0.], 0.);
    close(g.get(&h)?.unwrap(), &[1, 1], &[2.], 0.);
    close(g.get(&c)?.unwrap(), &[1, 1], &[1.], 0.);
    close(g.get(&wi)?.unwrap(), &[1, 4], &[0.; 4], 0.);
    Ok(())
}

#[test]
fn f32_gru_forward_gradient_checked_against_f64_reference() -> Result<()> {
    let x = [0.4f32, -0.7, 0.2];
    let wi = [0.3f32, 0.6, 0.5];
    let wh = [0.2f32, -0.1, 0.4];
    let xd = x.map(f64::from);
    let wid = wi.map(f64::from);
    let whd = wh.map(f64::from);
    let p = RefParams {
        wi: &wid,
        wh: &whd,
        bi: &[0.; 3],
        bh: &[0.; 3],
        input_width: 1,
        hidden: 1,
    };
    let reference = gru_ref(&xd, &[0.], &p);
    let dx = diff(&xd, 1e-6, |v| gru_ref(v, &[0.], &p).iter().sum());
    let mut tape = Tape::new();
    let x = tape.variable(Tensor::from_f32(x.to_vec(), &[1, 3, 1])?)?;
    let wi = tape.variable(Tensor::from_f32(wi.to_vec(), &[1, 3])?)?;
    let wh = tape.variable(Tensor::from_f32(wh.to_vec(), &[1, 3])?)?;
    let y = gru(
        &mut tape,
        &x,
        None,
        GruParams {
            input_weight: &wi,
            recurrent_weight: &wh,
            input_bias: None,
            recurrent_bias: None,
        },
        Default::default(),
    )?;
    close(tape.value(&y.sequence)?, &[1, 3, 1], &reference, 2e-6);
    let loss = tape.sum_all(&y.sequence)?;
    let g = tape.backward(&loss)?;
    assert_eq!(g.get(&x)?.unwrap().dtype(), DType::F32);
    close(g.get(&x)?.unwrap(), &[1, 3, 1], &dx, 3e-6);
    Ok(())
}

#[test]
fn native_gru_training_learns_earlier_context_with_recurrent_weight_updates() -> Result<()> {
    let report = train_gru_context(42, 150)?;
    println!("Native GRU context training report: {report:?}");
    assert_eq!(report.correct, report.samples);
    assert!(report.final_loss < 0.03 && report.final_loss < report.initial_loss / 10.);
    assert!(report.first_recurrent_gradient_norm > 1e-8);
    assert!(report.recurrent_weights_changed);
    Ok(())
}

#[test]
fn recurrent_input_parameter_caps_and_overflow_rejected() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[1., 2.], &[1, 2, 1]))?;
    let wi = tape.variable(tensor(&[0.4, 0.2, 0.7], &[1, 3]))?;
    let wh = tape.variable(tensor(&[0.3, -0.1, 0.4], &[1, 3]))?;
    let p = GruParams {
        input_weight: &wi,
        recurrent_weight: &wh,
        input_bias: None,
        recurrent_bias: None,
    };
    let limits = RecurrentLimits {
        max_input_elements: 1,
        ..Default::default()
    };
    assert!(gru(
        &mut tape,
        &x,
        None,
        p,
        RecurrentConfig {
            limits,
            ..Default::default()
        }
    )
    .is_err());
    let limits = RecurrentLimits {
        max_parameter_elements: 5,
        ..Default::default()
    };
    assert!(gru(
        &mut tape,
        &x,
        None,
        p,
        RecurrentConfig {
            limits,
            ..Default::default()
        }
    )
    .is_err());
    let x = tape.variable(tensor(&[1e300], &[1, 1, 1]))?;
    let wi = tape.variable(tensor(&[1e300; 3], &[1, 3]))?;
    let p = GruParams {
        input_weight: &wi,
        ..p
    };
    assert!(gru(&mut tape, &x, None, p, Default::default()).is_err());
    Ok(())
}
