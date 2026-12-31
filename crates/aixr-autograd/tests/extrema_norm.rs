use aixr_autograd::Tape;
use aixr_core::{ops, DType, Result, Tensor};

fn f64s(v: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(v.to_vec(), shape).unwrap()
}

fn exact(t: &Tensor, shape: &[usize], want: &[f64]) {
    assert_eq!(t.shape(), shape);
    assert_eq!(t.to_vec_f64().unwrap(), want);
}

fn close(got: f64, want: f64, rel: f64, abs: f64) {
    assert!(
        (got - want).abs() <= abs + rel * want.abs(),
        "{got:.17e} != {want:.17e}"
    );
}

#[test]
fn extremum_broadcast_mixed_dtype_ties_and_shared_edges() -> Result<()> {
    let mut t = Tape::new();
    let a = t.variable(Tensor::from_f32(vec![-0., 2.], &[2, 1])?)?;
    let b = t.variable(f64s(&[0., 3., 2.], &[1, 3]))?;
    let seed = f64s(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let max = t.maximum(&a, &b)?;
    let min = t.minimum(&a, &b)?;
    let mv = t.value(&max)?.to_vec_f64()?;
    let nv = t.value(&min)?.to_vec_f64()?;
    assert_eq!(mv[0].to_bits(), 0_f64.to_bits());
    assert_eq!(nv[0].to_bits(), (-0_f64).to_bits());
    assert_eq!(mv, [0., 3., 2., 2., 3., 2.]);
    assert_eq!(nv, [-0., -0., -0., 0., 2., 2.]);
    let g = t.backward_with_seed(&max, &seed)?;
    let ag = g.get(&a)?.unwrap();
    assert_eq!(ag.dtype(), DType::F32);
    exact(ag, &[2, 1], &[0.5, 7.]);
    exact(g.get(&b)?.unwrap(), &[1, 3], &[0.5, 7., 6.]);
    let g = t.backward_with_seed(&min, &seed)?;
    exact(g.get(&a)?.unwrap(), &[2, 1], &[5.5, 8.]);
    exact(g.get(&b)?.unwrap(), &[1, 3], &[4.5, 0., 3.]);
    let same = t.maximum(&a, &a)?;
    let g = t.backward_with_seed(&same, &Tensor::ones(&[2, 1], DType::F32)?)?;
    exact(g.get(&a)?.unwrap(), &[2, 1], &[1., 1.]);
    let empty = t.variable(Tensor::zeros(&[0, 3], DType::F64)?)?;
    let y = t.minimum(&empty, &b)?;
    let g = t.backward_with_seed(&y, &Tensor::zeros(&[0, 3], DType::F64)?)?;
    exact(g.get(&b)?.unwrap(), &[1, 3], &[0., 0., 0.]);
    exact(g.get(&empty)?.unwrap(), &[0, 3], &[]);
    Ok(())
}

#[test]
fn extremum_nan_derivatives_and_infinite_ties() -> Result<()> {
    let mut t = Tape::new();
    let a = t.variable(f64s(
        &[f64::NAN, 3., f64::INFINITY, f64::NEG_INFINITY],
        &[4],
    ))?;
    let b = t.variable(f64s(
        &[3., f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
        &[4],
    ))?;
    for is_min in [false, true] {
        let y = if is_min {
            t.minimum(&a, &b)?
        } else {
            t.maximum(&a, &b)?
        };
        let g = t.backward_with_seed(&y, &f64s(&[1., 1., 6., -4.], &[4]))?;
        for var in [&a, &b] {
            let values = g.get(var)?.unwrap().to_vec_f64()?;
            assert!(values[0].is_nan() && values[1].is_nan());
            assert_eq!(values[2..], [3., -2.]);
        }
    }
    Ok(())
}

#[test]
fn clamp_rounded_bounds_degenerate_interval_and_invalid_arguments() -> Result<()> {
    let mut t = Tape::new();
    // 0.1 as F32 lies slightly above the original F64 bound.
    let x = t.variable(Tensor::from_f32(vec![-1., 0.1, 0.3, 0.5, 3.], &[5])?)?;
    let y = t.clamp(&x, 0.1, 0.5)?;
    let seed = Tensor::from_f32(vec![1., 2., 3., 4., 5.], &[5])?;
    let g = t.backward_with_seed(&y, &seed)?;
    exact(g.get(&x)?.unwrap(), &[5], &[0., 2., 3., 4., 0.]);
    let same = t.clamp(&x, 0.1, 0.1 + 1e-12)?;
    let g = t.backward_with_seed(&same, &seed)?;
    exact(g.get(&x)?.unwrap(), &[5], &[0.; 5]);
    let identity = t.clamp(&x, f64::NEG_INFINITY, f64::INFINITY)?;
    let g = t.backward_with_seed(&identity, &seed)?;
    exact(g.get(&x)?.unwrap(), &[5], &[1., 2., 3., 4., 5.]);
    let prior = t.len();
    assert!(t.clamp(&x, 1., -1.).is_err());
    assert!(t.clamp(&x, f64::NAN, 1.).is_err());
    assert_eq!(t.len(), prior);
    Ok(())
}

#[test]
fn normalization_empty_batch_and_invalid_foreign_affine() -> Result<()> {
    let mut t = Tape::new();
    let x = t.variable(Tensor::zeros(&[0, 2, 3], DType::F32)?)?;
    let gain = t.variable(Tensor::ones(&[2, 3], DType::F32)?)?;
    let bias = t.variable(Tensor::ones(&[2, 3], DType::F64)?)?;
    let y = t.layer_norm(&x, 2, 1e-5, Some(&gain), Some(&bias))?;
    assert_eq!(t.value(&y)?.dtype(), DType::F64);
    let g = t.backward_with_seed(&y, &Tensor::zeros(&[0, 2, 3], DType::F64)?)?;
    exact(g.get(&gain)?.unwrap(), &[2, 3], &[0.; 6]);
    exact(g.get(&bias)?.unwrap(), &[2, 3], &[0.; 6]);
    exact(g.get(&x)?.unwrap(), &[0, 2, 3], &[]);
    assert_eq!(g.get(&x)?.unwrap().dtype(), DType::F32);
    let mut foreign = Tape::new();
    let foreign_gain = foreign.variable(Tensor::ones(&[2, 3], DType::F32)?)?;
    let before = t.len();
    assert!(t
        .layer_norm(&x, 2, 1e-5, Some(&foreign_gain), None)
        .is_err());
    assert!(t.rms_norm(&x, 0, 1e-5, None).is_err());
    assert!(t.rms_norm(&x, 2, -1., None).is_err());
    assert_eq!(t.len(), before);
    Ok(())
}

#[test]
fn huge_constant_layer_norm_preserves_finite_gradient_and_zero_gain() -> Result<()> {
    let mut t = Tape::new();
    let x = t.variable(f64s(&[1e308; 3], &[3]))?;
    let gain = t.variable(f64s(&[0., 2., -1.], &[3]))?;
    let beta = t.variable(f64s(&[0.3, 0.4, -0.5], &[3]))?;
    let y = t.layer_norm(&x, 1, 1e-300, Some(&gain), Some(&beta))?;
    exact(t.value(&y)?, &[3], &[0.3, 0.4, -0.5]);
    let g = t.backward_with_seed(&y, &f64s(&[1., 3., 2.], &[3]))?;
    exact(g.get(&gain)?.unwrap(), &[3], &[0.; 3]);
    exact(g.get(&beta)?.unwrap(), &[3], &[1., 3., 2.]);
    let dx = g.get(&x)?.unwrap().to_vec_f64()?;
    let expected = [-4. / 3., 6. - 4. / 3., -2. - 4. / 3.];
    for (a, e) in dx.iter().zip(expected) {
        close(*a, e * 1e150, 2e-15, 0.);
    }
    Ok(())
}

#[test]
fn rms_projection_survives_overflowing_weighted_gradient_and_scalar_cancellation() -> Result<()> {
    let mut t = Tape::new();
    let x = t.variable(f64s(&[3e200, 4e200], &[2]))?;
    let gain = t.constant(f64s(&[1e200, 1e200], &[2]))?;
    let y = t.rms_norm(&x, 1, 1e-5, Some(&gain))?;
    let g = t.backward_with_seed(&y, &f64s(&[1e200, 1e200], &[2]))?;
    let a = g.get(&x)?.unwrap().to_vec_f64()?;
    // Independent dimensionless calculation uses unit-scaled x and h.
    let std = 12.5_f64.sqrt();
    let z = [3. / std, 4. / std];
    let mean = (z[0] + z[1]) / 2.;
    for (i, dx) in a.iter().enumerate() {
        close(*dx, (1. - z[i] * mean) / std * 1e200, 4e-15, 0.);
    }
    let scalar = t.variable(f64s(&[1e100], &[1]))?;
    let n = t.rms_norm(&scalar, 1, 1., None)?;
    let g = t.backward_with_seed(&n, &f64s(&[1.], &[1]))?;
    let actual = g.get(&scalar)?.unwrap().to_vec_f64()?[0];
    assert!(actual > 0.);
    close(actual, 1e-300, 2e-15, 0.);
    let n = t.layer_norm(&scalar, 1, 1., None, None)?;
    let g = t.backward_with_seed(&n, &f64s(&[1.], &[1]))?;
    exact(g.get(&scalar)?.unwrap(), &[1], &[0.]);
    Ok(())
}

#[test]
fn strided_input_and_shared_gain_input_accumulate_direct_adjoint() -> Result<()> {
    let mut t = Tape::new();
    let x = t.variable(f64s(&[1., 2., 3., 4., 5., 6.], &[2, 3]).transpose(0, 1)?)?;
    let gain = t.constant(f64s(&[1.2, 0.7], &[2]))?;
    let y = t.rms_norm(&x, 1, 0.5, Some(&gain))?;
    assert_eq!(
        t.value(&y)?.to_vec_f64()?,
        ops::rms_norm(t.value(&x)?, 1, 0.5, Some(t.value(&gain)?))?.to_vec_f64()?
    );
    let g = t.backward_with_seed(&y, &Tensor::ones(&[3, 2], DType::F64)?)?;
    let x0 = t.value(&x)?.to_vec_f64()?;
    let dx = g.get(&x)?.unwrap().to_vec_f64()?;
    for i in 0..x0.len() {
        let obj = |a: f64| {
            let mut v = x0.clone();
            v[i] += a;
            v.as_chunks::<2>()
                .0
                .iter()
                .map(|r| {
                    (r[0] * 1.2 + r[1] * 0.7) / ((r[0] * r[0] + r[1] * r[1]) / 2. + 0.5).sqrt()
                })
                .sum::<f64>()
        };
        close(dx[i], (obj(1e-5) - obj(-1e-5)) / 2e-5, 1e-7, 1e-9);
    }
    let aliased = t.variable(f64s(&[0.7, -1.1], &[2]))?;
    let y = t.rms_norm(&aliased, 1, 0.2, Some(&aliased))?;
    let g = t.backward_with_seed(&y, &Tensor::ones(&[2], DType::F64)?)?;
    let z = [0.7, -1.1];
    let m = z.iter().map(|x| x * x).sum::<f64>() / 2.;
    let denom = (m + 0.2).sqrt();
    let dx = g.get(&aliased)?.unwrap().to_vec_f64()?;
    for (i, &a) in dx.iter().enumerate() {
        close(
            a,
            2. * z[i] / denom - m * z[i] / (denom * denom * denom),
            1e-13,
            1e-13,
        );
    }
    Ok(())
}
