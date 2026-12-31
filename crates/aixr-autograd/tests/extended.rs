use aixr_autograd::{Sgd, Tape};
use aixr_core::{DType, Error, Result, Tensor};

fn tensor(data: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(data.to_vec(), shape).unwrap()
}

fn close(actual: &Tensor, shape: &[usize], expected: &[f64], tol: f64) {
    assert_eq!(actual.shape(), shape);
    let v = actual.to_vec_f64().unwrap();
    assert_eq!(v.len(), expected.len());
    for (a, b) in v.iter().zip(expected) {
        assert!(
            (a - b).abs() <= tol + tol * b.abs(),
            "actual {a:.15e}, expected {b:.15e}, tol {tol}"
        );
    }
}

fn diff(x: &[f64], h: f64, f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let mut trial = x.to_vec();
    (0..x.len())
        .map(|i| {
            trial[i] = x[i] + h;
            let plus = f(&trial);
            trial[i] = x[i] - h;
            let minus = f(&trial);
            trial[i] = x[i];
            (plus - minus) / (2. * h)
        })
        .collect()
}

#[test]
fn clear_invalidates_stale_handles_without_destroying_saved_results() -> Result<()> {
    let mut tape = Tape::new();
    let old = tape.variable(tensor(&[2.], &[]))?;
    let y = tape.square(&old)?;
    let gradients = tape.backward(&y)?;
    tape.clear();
    assert!(tape.is_empty());
    let new = tape.variable(tensor(&[5.], &[]))?;
    assert_ne!(old, new);
    assert!(tape.value(&old).is_err());
    assert!(tape.square(&old).is_err());
    assert!(gradients.get(&new).is_err());
    close(gradients.get(&old)?.unwrap(), &[], &[4.], 0.);
    Ok(())
}

#[test]
fn concatenation_repeated_parent_and_empty_parent_gradient() -> Result<()> {
    let mut tape = Tape::new();
    let a = tape.variable(tensor(&[1., 2., 3., 4.], &[2, 2]))?;
    let b = tape.variable(tensor(&[9., 8.], &[2, 1]))?;
    let empty = tape.variable(Tensor::zeros(&[2, 0], DType::F64)?)?;
    let output = tape.concat(&[a.clone(), empty.clone(), b.clone(), a.clone()], 1)?;
    close(
        tape.value(&output)?,
        &[2, 5],
        &[1., 2., 9., 1., 2., 3., 4., 8., 3., 4.],
        0.,
    );
    let seed = tensor(&[1., 2., 3., 4., 5., 6., 7., 8., 9., 10.], &[2, 5]);
    let g = tape.backward_with_seed(&output, &seed)?;
    close(g.get(&a)?.unwrap(), &[2, 2], &[5., 7., 15., 17.], 0.);
    close(g.get(&b)?.unwrap(), &[2, 1], &[3., 8.], 0.);
    close(g.get(&empty)?.unwrap(), &[2, 0], &[], 0.);
    assert!(tape.concat(&[a.clone(), b], 0).is_err());
    Ok(())
}

#[test]
fn stack_new_middle_axis_splits_gradient_and_accumulates_duplicate_edges() -> Result<()> {
    let mut tape = Tape::new();
    let a = tape.variable(tensor(&[1., 2., 3., 4.], &[2, 2]))?;
    let c = tape.constant(tensor(&[5., 6., 7., 8.], &[2, 2]))?;
    let y = tape.stack(&[a.clone(), c.clone(), a.clone()], 1)?;
    close(
        tape.value(&y)?,
        &[2, 3, 2],
        &[1., 2., 5., 6., 1., 2., 3., 4., 7., 8., 3., 4.],
        0.,
    );
    let seed = Tensor::from_f64((1..=12).map(f64::from).collect(), &[2, 3, 2])?;
    let g = tape.backward_with_seed(&y, &seed)?;
    close(g.get(&a)?.unwrap(), &[2, 2], &[6., 8., 18., 20.], 0.);
    assert!(g.get(&c)?.is_none());
    Ok(())
}

#[test]
fn gather_duplicate_indices_on_noncontiguous_leaf_scatter_exact() -> Result<()> {
    let mut tape = Tape::new();
    let base = tensor(&[1., 4., 2., 5., 3., 6.], &[3, 2]).transpose(0, 1)?;
    let x = tape.variable(base)?;
    let indices = [2, 2, 0, 1, 1, 1, 0, 2];
    let y = tape.gather(&x, 1, &indices, &[2, 4])?;
    close(
        tape.value(&y)?,
        &[2, 4],
        &[3., 3., 1., 2., 5., 5., 4., 6.],
        0.,
    );
    let seed = tensor(&[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 4]);
    let g = tape.backward_with_seed(&y, &seed)?;
    close(g.get(&x)?.unwrap(), &[2, 3], &[3., 4., 3., 7., 11., 8.], 0.);
    assert!(tape.gather(&x, 1, &[3], &[1, 1]).is_err());
    Ok(())
}

#[test]
fn index_select_expands_indices_over_orthogonal_axes() -> Result<()> {
    let mut tape = Tape::new();
    let data: Vec<f64> = (0..12).map(f64::from).collect();
    let x = tape.variable(tensor(&data, &[2, 3, 2]))?;
    let y = tape.index_select(&x, 1, &[2, 0, 2])?;
    close(
        tape.value(&y)?,
        &[2, 3, 2],
        &[4., 5., 0., 1., 4., 5., 10., 11., 6., 7., 10., 11.],
        0.,
    );
    let seed = tensor(
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        &[2, 3, 2],
    );
    let g = tape.backward_with_seed(&y, &seed)?;
    close(
        g.get(&x)?.unwrap(),
        &[2, 3, 2],
        &[3., 4., 0., 0., 6., 8., 9., 10., 0., 0., 18., 20.],
        0.,
    );

    let empty = tape.index_select(&x, 1, &[])?;
    let loss = tape.sum_all(&empty)?;
    close(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[2, 3, 2],
        &[0.; 12],
        0.,
    );
    assert!(tape.index_select(&x, 1, &[3]).is_err());
    Ok(())
}

#[test]
fn scatter_add_update_vjp_is_gather_even_with_duplicate_destinations() -> Result<()> {
    let mut tape = Tape::new();
    let base = tape.variable(Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], &[2, 3])?)?;
    let updates = tape.variable(tensor(&[1., 3., 4., 2., 5., 6., 7., 8.], &[2, 4]))?;
    let idx = [2, 2, 0, 1, 1, 1, 0, 2];
    let y = tape.scatter_add(&base, &updates, 1, &idx)?;
    close(tape.value(&y)?, &[2, 3], &[5., 4., 7., 11., 16., 14.], 0.);
    let seed = tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let g = tape.backward_with_seed(&y, &seed)?;
    assert_eq!(g.get(&base)?.unwrap().dtype(), DType::F32);
    close(
        g.get(&base)?.unwrap(),
        &[2, 3],
        &[1., 2., 3., 4., 5., 6.],
        0.,
    );
    close(
        g.get(&updates)?.unwrap(),
        &[2, 4],
        &[3., 3., 1., 2., 5., 5., 4., 6.],
        0.,
    );
    Ok(())
}

#[test]
fn maximum_and_minimum_tie_gradients_split_upstream_equally() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[2., 2., -1., 4., 0., 0.], &[2, 3]))?;
    let max = tape.max(&x, &[1], false)?;
    let min = tape.min(&x, &[1], true)?;
    let gmax = tape.backward_with_seed(&max, &tensor(&[6., 3.], &[2]))?;
    close(
        gmax.get(&x)?.unwrap(),
        &[2, 3],
        &[3., 3., 0., 3., 0., 0.],
        0.,
    );
    let gmin = tape.backward_with_seed(&min, &tensor(&[6., 3.], &[2, 1]))?;
    close(
        gmin.get(&x)?.unwrap(),
        &[2, 3],
        &[0., 0., 6., 0., 1.5, 1.5],
        0.,
    );

    let bad = tape.variable(tensor(&[f64::NAN, 1.], &[2]))?;
    let y = tape.max(&bad, &[0], false)?;
    let grad = tape.backward(&y)?.get(&bad)?.unwrap().to_vec_f64()?;
    assert!(grad.iter().all(|v| v.is_nan()));
    Ok(())
}

#[test]
fn multi_axis_logsumexp_stable_gradient_matches_central_difference() -> Result<()> {
    // Two output lanes, each reduced over axes 0 and 2. Large logits ensure
    // the independent oracle itself uses maximum subtraction.
    let xdata = [
        1000.0, 1001.1, 999.5, 998.0, 1002.3, 1000.7, 1003.2, 1000.3, 998.4, 999.1, 1001.2, 999.4,
    ];
    let weights = [0.7, -1.2];
    let oracle = |a: &[f64]| {
        let mut loss = 0.;
        for j in 0..2 {
            let vals = [
                a[j * 3],
                a[j * 3 + 1],
                a[j * 3 + 2],
                a[6 + j * 3],
                a[6 + j * 3 + 1],
                a[6 + j * 3 + 2],
            ];
            let maximum = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum = vals.iter().map(|v| (*v - maximum).exp()).sum::<f64>();
            loss += weights[j] * (maximum + sum.ln());
        }
        loss
    };
    let expected = diff(&xdata, 1e-4, oracle);
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&xdata, &[2, 2, 3]))?;
    let y = tape.logsumexp(&x, &[2, 0], false)?;
    let g = tape.backward_with_seed(&y, &tensor(&weights, &[2]))?;
    close(g.get(&x)?.unwrap(), &[2, 2, 3], &expected, 2e-8);
    let y2 = tape.logsumexp(&x, &[0, 2], true)?;
    let g2 = tape.backward_with_seed(&y2, &tensor(&weights, &[1, 2, 1]))?;
    close(g2.get(&x)?.unwrap(), &[2, 2, 3], &expected, 2e-8);

    let inf = tape.variable(tensor(&[f64::INFINITY], &[1]))?;
    let identity = tape.logsumexp(&inf, &[], false)?;
    close(
        tape.backward_with_seed(&identity, &tensor(&[3.], &[1]))?
            .get(&inf)?
            .unwrap(),
        &[1],
        &[3.],
        0.,
    );
    Ok(())
}

#[test]
fn silu_vjp_matches_independent_finite_difference() -> Result<()> {
    let data = [-50., -2.3, -0.1, 0., 1.4, 30.];
    let expected = diff(&data, 1e-6, |v| {
        v.iter().map(|x| x / (1. + (-x).exp())).sum()
    });
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&data, &[2, 3]))?;
    let y = tape.silu(&x)?;
    let loss = tape.sum_all(&y)?;
    close(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[2, 3],
        &expected,
        1e-8,
    );
    Ok(())
}

#[test]
fn mse_and_cross_entropy_loss_match_independent_formulas() -> Result<()> {
    let mut tape = Tape::new();
    let p = tape.variable(tensor(&[1., 2., 3.], &[3]))?;
    let q = tape.variable(tensor(&[2., 2., 1.], &[3]))?;
    let mse = tape.mse_loss(&p, &q)?;
    close(tape.value(&mse)?, &[], &[5. / 3.], 1e-14);
    let g = tape.backward(&mse)?;
    close(g.get(&p)?.unwrap(), &[3], &[-2. / 3., 0., 4. / 3.], 1e-14);
    close(g.get(&q)?.unwrap(), &[3], &[2. / 3., 0., -4. / 3.], 1e-14);

    let logits = [1000.0, 1001.0, 998.0, -700.0, -698.0, -701.0];
    let class = [1usize, 0usize];
    let z = tape.variable(tensor(&logits, &[2, 3]))?;
    let loss = tape.cross_entropy_logits(&z, &class)?;
    let mut expected_loss = 0.;
    let mut expected_gradient = vec![0.; 6];
    for i in 0..2 {
        let row = &logits[3 * i..3 * i + 3];
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denom = row.iter().map(|x| (*x - m).exp()).sum::<f64>();
        expected_loss += (m + denom.ln() - row[class[i]]) / 2.;
        for j in 0..3 {
            let softmax = (row[j] - m).exp() / denom;
            expected_gradient[3 * i + j] = (softmax - if j == class[i] { 1. } else { 0. }) / 2.;
        }
    }
    close(tape.value(&loss)?, &[], &[expected_loss], 1e-12);
    close(
        tape.backward(&loss)?.get(&z)?.unwrap(),
        &[2, 3],
        &expected_gradient,
        1e-12,
    );
    let before = tape.len();
    assert!(matches!(
        tape.cross_entropy_logits(&z, &[4, 0]),
        Err(Error::Bounds(_))
    ));
    assert!(tape.cross_entropy_logits(&z, &[1]).is_err());
    assert_eq!(tape.len(), before);
    Ok(())
}

#[test]
fn cross_entropy_trains_real_native_linear_classifier() -> Result<()> {
    let data = tensor(&[-2., -1., 1., 2.], &[4, 1]);
    let labels = [0, 0, 1, 1];
    let mut weight = tensor(&[0., 0.], &[1, 2]);
    let mut bias = tensor(&[0., 0.], &[2]);
    let opt = Sgd::new(0.2)?;
    let mut previous = f64::INFINITY;
    let mut first = 0.;
    for step in 0..120 {
        let mut tape = Tape::new();
        let x = tape.constant(data.clone())?;
        let w = tape.variable(weight.clone())?;
        let b = tape.variable(bias.clone())?;
        let logits = tape.matmul(&x, &w)?;
        let logits = tape.add(&logits, &b)?;
        let loss = tape.cross_entropy_logits(&logits, &labels)?;
        let objective = tape.value(&loss)?.to_vec_f64()?[0];
        if step == 0 {
            first = objective;
        }
        assert!(objective <= previous + 1e-14);
        let g = tape.backward(&loss)?;
        weight = opt.step(&weight, g.get(&w)?.unwrap())?;
        bias = opt.step(&bias, g.get(&b)?.unwrap())?;
        previous = objective;
    }
    let scores = aixr_core::ops::add(&aixr_core::ops::matmul(&data, &weight)?, &bias)?;
    let logits = scores.to_vec_f64()?;
    let correct = (0..4)
        .filter(|&i| usize::from(logits[2 * i + 1] > logits[2 * i]) == labels[i])
        .count();
    assert_eq!(correct, 4);
    assert!(previous < 0.05);
    println!("Native classification cross-entropy: {first:.12e} -> {previous:.12e}, accuracy {correct}/4");
    Ok(())
}
