use aixr_autograd::{sum_to_shape, Tape, Var};
use aixr_core::{DType, Error, Result, Tensor};

fn tensor(data: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(data.to_vec(), shape).unwrap()
}

fn scalar(value: f64) -> Tensor {
    tensor(&[value], &[])
}

fn assert_close(actual: f64, expected: f64, abs_tol: f64, rel_tol: f64) {
    let error = (actual - expected).abs();
    let bound = abs_tol + rel_tol * expected.abs();
    assert!(
        error <= bound,
        "actual {actual:.16e}, expected {expected:.16e}, error {error:.3e}, tolerance {bound:.3e}"
    );
}

fn close_tensor(actual: &Tensor, shape: &[usize], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.shape(), shape);
    let data = actual.to_vec_f64().unwrap();
    assert_eq!(data.len(), expected.len());
    for (x, y) in data.into_iter().zip(expected) {
        assert_close(x, *y, tolerance, tolerance);
    }
}

// Independent central difference reference. The supplied function uses
// mathematical scalar loops, not the Tape or aixr-core kernels.
fn finite_difference(x: &[f64], h: f64, f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let mut trial = x.to_vec();
    (0..x.len())
        .map(|i| {
            trial[i] = x[i] + h;
            let plus = f(&trial);
            trial[i] = x[i] - h;
            let minus = f(&trial);
            trial[i] = x[i];
            (plus - minus) / (2.0 * h)
        })
        .collect()
}

#[test]
fn shared_graph_accumulates_all_consumers_and_repeated_edges() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(scalar(2.0))?;
    let s = tape.square(&x)?;
    let s_squared = tape.square(&s)?;
    let sx = tape.mul(&s, &x)?;
    let y = tape.add(&s_squared, &sx)?;
    close_tensor(tape.value(&y)?, &[], &[24.0], 0.0);

    // y=x^4+x^3; dy/dx=4*x^3+3*x^2=44.
    let grads = tape.backward(&y)?;
    close_tensor(grads.get(&x)?.unwrap(), &[], &[44.0], 0.0);
    close_tensor(grads.get(&s)?.unwrap(), &[], &[10.0], 0.0);
    close_tensor(grads.get(&y)?.unwrap(), &[], &[1.0], 0.0);
    assert_eq!(grads.populated(), 5);
    assert!(tape.is_leaf(&x)?);
    assert!(!tape.is_leaf(&s)?);
    Ok(())
}

#[test]
fn detach_constants_disconnected_and_tape_identity() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(scalar(3.0))?;
    let unrelated = tape.variable(scalar(10.0))?;
    let detached = tape.detach(&x)?;
    assert!(tape.is_leaf(&detached)?);
    assert!(!tape.requires_grad(&detached)?);
    let product = tape.mul(&x, &detached)?;
    let constant = tape.constant(scalar(2.0))?;
    let y = tape.add(&product, &constant)?;
    let g = tape.backward(&y)?;
    close_tensor(g.get(&x)?.unwrap(), &[], &[3.0], 0.0);
    assert!(g.get(&constant)?.is_none());
    assert!(g.get(&unrelated)?.is_none());
    assert!(g.get(&detached)?.is_none());
    assert!(matches!(
        tape.backward(&detached),
        Err(Error::InvalidArgument(_))
    ));

    let mut other = Tape::new();
    let foreign = other.variable(scalar(3.0))?;
    assert_ne!(foreign, x);
    let len = tape.len();
    assert!(tape.add(&x, &foreign).is_err());
    assert_eq!(len, tape.len());
    assert!(g.get(&foreign).is_err());
    assert!(tape.value(&foreign).is_err());
    Ok(())
}

#[test]
fn gradients_accumulation_is_explicit_and_transactional() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(scalar(4.0))?;
    let y1 = tape.square(&x)?;
    let mut a = tape.backward(&y1)?;

    // New nodes appended after the first backward. Independent gradient
    // sets can still be accumulated without losing prior leaf contributions.
    let three = tape.constant(scalar(3.0))?;
    let y2 = tape.mul(&three, &x)?;
    assert!(a.get(&y2).is_err());
    let b = tape.backward(&y2)?;
    close_tensor(a.get(&x)?.unwrap(), &[], &[8.0], 0.0);
    close_tensor(b.get(&x)?.unwrap(), &[], &[3.0], 0.0);
    a.accumulate(&b)?;
    close_tensor(a.get(&x)?.unwrap(), &[], &[11.0], 0.0);
    close_tensor(a.get(&y1)?.unwrap(), &[], &[1.0], 0.0);
    close_tensor(a.get(&y2)?.unwrap(), &[], &[1.0], 0.0);

    let mut other = Tape::new();
    let y = other.variable(scalar(5.0))?;
    let foreign = other.backward(&y)?;
    assert!(a.accumulate(&foreign).is_err());
    close_tensor(a.get(&x)?.unwrap(), &[], &[11.0], 0.0);
    a.clear();
    assert_eq!(a.populated(), 0);
    assert!(a.get(&x)?.is_none());

    // Backward again independently; it must not implicitly reuse gradients.
    let fresh = tape.backward(&y1)?;
    close_tensor(fresh.get(&x)?.unwrap(), &[], &[8.0], 0.0);
    Ok(())
}

#[test]
fn explicit_seed_shape_and_dtype_are_checked() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[2.0], &[1]))?;
    let y = tape.square(&x)?;
    assert!(matches!(tape.backward(&y), Err(Error::Shape(_))));
    assert!(matches!(
        tape.backward_with_seed(&y, &scalar(1.0)),
        Err(Error::Shape(_))
    ));
    let bad_dtype = Tensor::from_f32(vec![1.0], &[1])?;
    assert!(matches!(
        tape.backward_with_seed(&y, &bad_dtype),
        Err(Error::DType(_))
    ));
    let g = tape.backward_with_seed(&y, &tensor(&[2.5], &[1]))?;
    close_tensor(g.get(&x)?.unwrap(), &[1], &[10.0], 0.0);
    Ok(())
}

#[test]
fn mixed_precision_gradients_keep_operand_dtype() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(Tensor::from_f32(vec![1.25, -2.0], &[2])?)?;
    let y = tape.variable(tensor(&[4.0, 0.25], &[2]))?;
    let z = tape.mul(&x, &y)?;
    assert_eq!(tape.value(&z)?.dtype(), DType::F64);
    let loss = tape.sum_all(&z)?;
    let g = tape.backward(&loss)?;
    let gx = g.get(&x)?.unwrap();
    let gy = g.get(&y)?.unwrap();
    assert_eq!(gx.dtype(), DType::F32);
    assert_eq!(gy.dtype(), DType::F64);
    close_tensor(gx, &[2], &[4.0, 0.25], 0.0);
    close_tensor(gy, &[2], &[1.25, -2.0], 0.0);
    Ok(())
}

#[test]
fn broadcast_binary_vjp_independent_analytic_fixture() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[2.0, 3.0], &[2, 1]))?;
    let y = tape.variable(tensor(&[1.0, 4.0, -2.0], &[1, 3]))?;
    let product = tape.mul(&x, &y)?;
    let output = tape.add(&product, &y)?;
    let seed = tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let g = tape.backward_with_seed(&output, &seed)?;
    close_tensor(g.get(&x)?.unwrap(), &[2, 1], &[3., 12.], 0.0);
    close_tensor(g.get(&y)?.unwrap(), &[1, 3], &[19., 26., 33.], 0.0);
    Ok(())
}

#[test]
fn sum_to_shape_handles_multiple_axes_scalar_and_empty_outputs() -> Result<()> {
    let data: Vec<f64> = (0..24).map(f64::from).collect();
    let input = tensor(&data, &[2, 3, 4]);
    let mut expected = vec![0.; 3];
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                expected[j] += data[(i * 3 + j) * 4 + k];
            }
        }
    }
    close_tensor(&sum_to_shape(&input, &[3, 1])?, &[3, 1], &expected, 0.0);
    close_tensor(&sum_to_shape(&input, &[])?, &[], &[276.], 0.0);
    assert!(sum_to_shape(&input, &[2, 2]).is_err());
    assert!(sum_to_shape(&input, &[1, 2, 3, 4]).is_err());

    let mut tape = Tape::new();
    let singleton = tape.variable(scalar(7.0))?;
    let empty = tape.constant(Tensor::zeros(&[2, 0, 3], DType::F64)?)?;
    let product = tape.mul(&singleton, &empty)?;
    assert_eq!(tape.value(&product)?.shape(), &[2, 0, 3]);
    let loss = tape.sum_all(&product)?;
    close_tensor(tape.value(&loss)?, &[], &[0.0], 0.0);
    let g = tape.backward(&loss)?;
    close_tensor(g.get(&singleton)?.unwrap(), &[], &[0.0], 0.0);
    let empty_leaf = tape.variable(Tensor::zeros(&[0, 2], DType::F64)?)?;
    let empty_sum = tape.sum_all(&empty_leaf)?;
    let ge = tape.backward(&empty_sum)?;
    close_tensor(ge.get(&empty_leaf)?.unwrap(), &[0, 2], &[], 0.0);
    assert!(tape.mean_all(&empty_leaf).is_err());
    Ok(())
}

#[test]
fn divide_subtract_broadcast_matches_independent_central_difference() -> Result<()> {
    let xdata = [1.4, -2.2];
    let ydata = [0.7, -1.3, 3.1];
    let weights = [0.5, -2.0, 1.0, 0.3, 0.8, -0.4];
    let reference = |x: &[f64], y: &[f64]| -> f64 {
        let mut loss = 0.;
        for i in 0..2 {
            for j in 0..3 {
                loss += weights[3 * i + j] * (x[i] / y[j] + x[i] - y[j]);
            }
        }
        loss
    };
    let dx = finite_difference(&xdata, 1e-6, |x| reference(x, &ydata));
    let dy = finite_difference(&ydata, 1e-6, |y| reference(&xdata, y));

    let mut tape = Tape::new();
    let x = tape.variable(tensor(&xdata, &[2, 1]))?;
    let y = tape.variable(tensor(&ydata, &[1, 3]))?;
    let q = tape.div(&x, &y)?;
    let d = tape.sub(&x, &y)?;
    let output = tape.add(&q, &d)?;
    let g = tape.backward_with_seed(&output, &tensor(&weights, &[2, 3]))?;
    close_tensor(g.get(&x)?.unwrap(), &[2, 1], &dx, 2e-8);
    close_tensor(g.get(&y)?.unwrap(), &[1, 3], &dy, 2e-8);
    Ok(())
}

fn unary_loss(tape: &mut Tape, x: &Var) -> Result<Var> {
    let two = tape.constant(scalar(2.0))?;
    let offset = tape.constant(scalar(0.4))?;
    let abs_weight = tape.constant(scalar(0.3))?;
    let t = tape.tanh(x)?;
    let et = tape.exp(&t)?;
    let sx = tape.sigmoid(x)?;
    let s2 = tape.add(&sx, &two)?;
    let log = tape.log(&s2)?;
    let x2 = tape.square(x)?;
    let a = tape.add(&x2, &offset)?;
    let root = tape.sqrt(&a)?;
    let r = tape.relu(x)?;
    let absolute = tape.abs(x)?;
    let penalty = tape.mul(&absolute, &abs_weight)?;
    let neg = tape.neg(x)?;
    let y1 = tape.add(&et, &log)?;
    let y2 = tape.add(&y1, &root)?;
    let y3 = tape.add(&y2, &r)?;
    let y4 = tape.sub(&y3, &penalty)?;
    let y5 = tape.add(&y4, &neg)?;
    tape.sum_all(&y5)
}

#[test]
fn all_unary_vjps_match_independent_central_difference() -> Result<()> {
    let data = [-2.1, -0.35, 0.3, 1.8];
    let reference = |values: &[f64]| {
        values
            .iter()
            .map(|&x| {
                x.tanh().exp()
                    + (1.0 / (1.0 + (-x).exp()) + 2.0).ln()
                    + (x * x + 0.4).sqrt()
                    + x.max(0.)
                    - 0.3 * x.abs()
                    - x
            })
            .sum::<f64>()
    };
    let expected = finite_difference(&data, 1e-6, reference);
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&data, &[2, 2]))?;
    let loss = unary_loss(&mut tape, &x)?;
    assert_close(
        tape.value(&loss)?.to_vec_f64()?[0],
        reference(&data),
        1e-12,
        1e-12,
    );
    close_tensor(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[2, 2],
        &expected,
        2e-8,
    );
    Ok(())
}

#[test]
fn relu_abs_subgradient_zero_and_nan_policy() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[-3.0, -0.0, 0.0, 2.0, f64::NAN], &[5]))?;
    let relu = tape.relu(&x)?;
    let abs = tape.abs(&x)?;
    let seed = Tensor::ones(&[5], DType::F64)?;
    let gr = tape
        .backward_with_seed(&relu, &seed)?
        .get(&x)?
        .unwrap()
        .to_vec_f64()?;
    let ga = tape
        .backward_with_seed(&abs, &seed)?
        .get(&x)?
        .unwrap()
        .to_vec_f64()?;
    assert_eq!(&gr[..4], &[0.0, 0.0, 0.0, 1.0]);
    assert_eq!(&ga[..4], &[-1.0, 0.0, 0.0, 1.0]);
    assert!(gr[4].is_nan() && ga[4].is_nan());
    Ok(())
}

fn naive_matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut result = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                result[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    result
}

#[test]
fn matmul_rectangular_noncontiguous_analytic_vjp() -> Result<()> {
    let mut tape = Tape::new();
    let underlying_a = tensor(&[1., 4., 2., 5., 3., 6.], &[3, 2]);
    let a_view = underlying_a.transpose(0, 1)?;
    assert!(!a_view.is_contiguous());
    let a = tape.variable(a_view)?;
    let underlying_b = tensor(&[2., -1., 3., 4., 0.5, 2.], &[2, 3]);
    let b_view = underlying_b.transpose(0, 1)?;
    assert!(!b_view.is_contiguous());
    let a_values = tape.value(&a)?.to_vec_f64()?;
    let b_values = b_view.to_vec_f64()?;
    let b = tape.variable(b_view)?;
    let c = tape.matmul(&a, &b)?;
    close_tensor(
        tape.value(&c)?,
        &[2, 2],
        &naive_matmul(&a_values, &b_values, 2, 3, 2),
        0.0,
    );
    let seed = [1.0, -0.25, 2.0, 0.75];
    let mut expected_a = vec![0.; 6];
    let mut expected_b = vec![0.; 6];
    for i in 0..2 {
        for j in 0..2 {
            for p in 0..3 {
                expected_a[i * 3 + p] += seed[i * 2 + j] * b_values[p * 2 + j];
                expected_b[p * 2 + j] += a_values[i * 3 + p] * seed[i * 2 + j];
            }
        }
    }
    let grads = tape.backward_with_seed(&c, &tensor(&seed, &[2, 2]))?;
    close_tensor(grads.get(&a)?.unwrap(), &[2, 3], &expected_a, 1e-12);
    close_tensor(grads.get(&b)?.unwrap(), &[3, 2], &expected_b, 1e-12);

    let vector = tape.variable(tensor(&[1., 2., 3.], &[3]))?;
    let vb = tape.matmul(&vector, &b)?;
    close_tensor(
        tape.value(&vb)?,
        &[2],
        &naive_matmul(&[1., 2., 3.], &b_values, 1, 3, 2),
        0.,
    );
    let invalid = tape.variable(tensor(&[1., 2.], &[2]))?;
    assert!(matches!(tape.matmul(&invalid, &b), Err(Error::Shape(_))));
    Ok(())
}

#[test]
fn nonlinear_matmul_loss_matches_independent_central_difference() -> Result<()> {
    let a_data = [0.1, -0.2, 0.8, 0.5, 0.3, -0.6];
    let b_data = [0.8, -0.2, -0.1, 0.7, 0.6, 1.1];
    let reference = |a: &[f64], b: &[f64]| -> f64 {
        naive_matmul(a, b, 2, 3, 2)
            .iter()
            .map(|v| v.tanh().powi(2))
            .sum()
    };
    let da = finite_difference(&a_data, 1e-6, |a| reference(a, &b_data));
    let db = finite_difference(&b_data, 1e-6, |b| reference(&a_data, b));
    let mut tape = Tape::new();
    let a = tape.variable(tensor(&a_data, &[2, 3]))?;
    let b = tape.variable(tensor(&b_data, &[3, 2]))?;
    let c = tape.matmul(&a, &b)?;
    let y = tape.tanh(&c)?;
    let sq = tape.square(&y)?;
    let loss = tape.sum_all(&sq)?;
    let grads = tape.backward(&loss)?;
    close_tensor(grads.get(&a)?.unwrap(), &[2, 3], &da, 2e-8);
    close_tensor(grads.get(&b)?.unwrap(), &[3, 2], &db, 2e-8);
    Ok(())
}

#[test]
fn zero_inner_dimension_matmul_gradients_are_valid_empty_tensors() -> Result<()> {
    let mut tape = Tape::new();
    let a = tape.variable(Tensor::zeros(&[2, 0], DType::F64)?)?;
    let b = tape.variable(Tensor::zeros(&[0, 3], DType::F64)?)?;
    let c = tape.matmul(&a, &b)?;
    close_tensor(tape.value(&c)?, &[2, 3], &[0.; 6], 0.);
    let loss = tape.sum_all(&c)?;
    let g = tape.backward(&loss)?;
    close_tensor(g.get(&a)?.unwrap(), &[2, 0], &[], 0.);
    close_tensor(g.get(&b)?.unwrap(), &[0, 3], &[], 0.);
    Ok(())
}

#[test]
fn reductions_keepdim_and_multiple_axes() -> Result<()> {
    let input: Vec<f64> = (0..24).map(f64::from).collect();
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&input, &[2, 3, 4]))?;
    let mean = tape.mean(&x, &[2, 0], true)?;
    assert_eq!(tape.value(&mean)?.shape(), &[1, 3, 1]);
    let grads = tape.backward_with_seed(&mean, &tensor(&[2., 4., 6.], &[1, 3, 1]))?;
    let expected: Vec<f64> = (0..24).map(|i| [2., 4., 6.][(i / 4) % 3] / 8.).collect();
    close_tensor(grads.get(&x)?.unwrap(), &[2, 3, 4], &expected, 0.);
    let sum = tape.sum(&x, &[0, 2], false)?;
    assert_eq!(tape.value(&sum)?.shape(), &[3]);
    let grads = tape.backward_with_seed(&sum, &tensor(&[2., 4., 6.], &[3]))?;
    let expected: Vec<f64> = (0..24).map(|i| [2., 4., 6.][(i / 4) % 3]).collect();
    close_tensor(grads.get(&x)?.unwrap(), &[2, 3, 4], &expected, 0.);
    let identity = tape.mean(&x, &[], false)?;
    let seed = Tensor::ones(&[2, 3, 4], DType::F64)?;
    close_tensor(
        tape.backward_with_seed(&identity, &seed)?.get(&x)?.unwrap(),
        &[2, 3, 4],
        &[1.; 24],
        0.,
    );
    assert!(tape.sum(&x, &[0, 0], false).is_err());
    assert!(tape.mean(&x, &[3], true).is_err());
    Ok(())
}

#[test]
fn layout_permute_slice_reshape_and_cast_vjps() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[10., 11., 12., 20., 21., 22.], &[2, 3]))?;
    let tr = tape.transpose(&x, 0, 1)?;
    let sliced = tape.slice(&tr, 0, 0, 3, 2)?;
    let contig = tape.contiguous(&sliced)?;
    let flat = tape.reshape(&contig, &[4])?;
    close_tensor(tape.value(&flat)?, &[4], &[10., 20., 12., 22.], 0.);
    let cast = tape.cast(&flat, DType::F32)?;
    let seed = Tensor::from_f32(vec![1., 2., 3., 4.], &[4])?;
    let g = tape.backward_with_seed(&cast, &seed)?;
    assert_eq!(g.get(&x)?.unwrap().dtype(), DType::F64);
    close_tensor(g.get(&x)?.unwrap(), &[2, 3], &[1., 0., 3., 2., 0., 4.], 0.);

    // Empty slice contributes zeros to its parent.
    let empty = tape.slice(&x, 1, 1, 1, 1)?;
    let loss = tape.sum_all(&empty)?;
    close_tensor(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[2, 3],
        &[0.; 6],
        0.,
    );
    Ok(())
}

#[test]
fn explicit_broadcast_view_gradient_sums_expanded_axes() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[1., 2., 3.], &[3, 1]))?;
    let y = tape.broadcast_to(&x, &[2, 3, 4])?;
    assert!(!tape.value(&y)?.is_contiguous());
    let loss = tape.sum_all(&y)?;
    close_tensor(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[3, 1],
        &[8.; 3],
        0.,
    );
    Ok(())
}

#[test]
fn softmax_and_log_softmax_vjps_match_stable_scalar_reference() -> Result<()> {
    let inputs = [90.1, 92.2, 88.8, -75.2, -79.0, -73.3];
    let weights = [2., -0.25, 1.5, 0.3, 0.9, -1.1];
    for logarithmic in [false, true] {
        let reference = |x: &[f64]| {
            let mut sum = 0.;
            for row in 0..2 {
                let r = &x[row * 3..row * 3 + 3];
                let max = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let denom = r.iter().map(|v| (*v - max).exp()).sum::<f64>();
                for j in 0..3 {
                    let p = if logarithmic {
                        r[j] - max - denom.ln()
                    } else {
                        (r[j] - max).exp() / denom
                    };
                    sum += p * weights[row * 3 + j];
                }
            }
            sum
        };
        let expected = finite_difference(&inputs, 1e-5, reference);
        let mut tape = Tape::new();
        let x = tape.variable(tensor(&inputs, &[2, 3]))?;
        let y = if logarithmic {
            tape.log_softmax(&x, 1)?
        } else {
            tape.softmax(&x, 1)?
        };
        let grads = tape.backward_with_seed(&y, &tensor(&weights, &[2, 3]))?;
        let grad = grads.get(&x)?.unwrap();
        close_tensor(grad, &[2, 3], &expected, 2e-8);
        // Invariance to shifting every entry in a softmax row.
        let data = grad.to_vec_f64()?;
        for row in 0..2 {
            assert_close(data[row * 3..row * 3 + 3].iter().sum(), 0., 1e-12, 0.);
        }
    }
    Ok(())
}

#[test]
fn softmax_axis_zero_on_transposed_view_matches_analytic_reference() -> Result<()> {
    let mut tape = Tape::new();
    let original = tensor(&[0.1, 0.7, 1.3, -0.2, 0.4, 0.5], &[2, 3]);
    let view = original.transpose(0, 1)?;
    let xdata = view.to_vec_f64()?;
    let x = tape.variable(view)?;
    let y = tape.softmax(&x, 0)?;
    let weights = [1.0, -2.0, 0.5, 0.8, 2.5, 0.1];
    let mut expected = vec![0.; 6];
    for j in 0..2 {
        let max = (0..3)
            .map(|i| xdata[i * 2 + j])
            .fold(f64::NEG_INFINITY, f64::max);
        let sum = (0..3).map(|i| (xdata[i * 2 + j] - max).exp()).sum::<f64>();
        let p: Vec<f64> = (0..3)
            .map(|i| (xdata[i * 2 + j] - max).exp() / sum)
            .collect();
        let dot = (0..3).map(|i| p[i] * weights[i * 2 + j]).sum::<f64>();
        for i in 0..3 {
            expected[i * 2 + j] = p[i] * (weights[i * 2 + j] - dot);
        }
    }
    let g = tape.backward_with_seed(&y, &tensor(&weights, &[3, 2]))?;
    close_tensor(g.get(&x)?.unwrap(), &[3, 2], &expected, 1e-12);
    Ok(())
}

#[test]
fn deep_tape_backward_is_iterative() -> Result<()> {
    let mut tape = Tape::new();
    let leaf = tape.variable(scalar(0.0))?;
    let one = tape.constant(scalar(1.0))?;
    let mut output = leaf.clone();
    for _ in 0..5000 {
        output = tape.add(&output, &one)?;
    }
    close_tensor(tape.value(&output)?, &[], &[5000.0], 0.);
    close_tensor(
        tape.backward(&output)?.get(&leaf)?.unwrap(),
        &[],
        &[1.0],
        0.,
    );
    Ok(())
}
