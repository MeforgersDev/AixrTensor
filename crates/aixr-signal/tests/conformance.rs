use aixr_core::Tensor;
use aixr_signal::*;
use std::f64::consts::TAU;

fn cfg() -> TransformConfig {
    TransformConfig::default()
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-11 * (1.0 + b.abs()), "{a} != {b}");
}
fn near_complex(a: Complex, b: Complex) {
    near(a.re, b.re);
    near(a.im, b.im);
}

fn scalar_dft(input: &[Complex], inverse: bool) -> Vec<Complex> {
    let n = input.len();
    (0..n)
        .map(|k| {
            let mut re = 0.0;
            let mut im = 0.0;
            for (j, x) in input.iter().enumerate() {
                let theta =
                    (if inverse { 1.0 } else { -1.0 }) * TAU * k as f64 * j as f64 / n as f64;
                re += x.re * theta.cos() - x.im * theta.sin();
                im += x.re * theta.sin() + x.im * theta.cos();
            }
            let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
            Complex::new(re * scale, im * scale)
        })
        .collect()
}

struct Rng(u64);
impl Rng {
    fn sample(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

#[test]
fn golden_impulse_constant_and_frequency() {
    let x = [
        Complex::new(1.0, 0.0),
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
    ];
    let (y, a) = transform(&x, Direction::Forward, cfg()).unwrap();
    assert_eq!(a, Algorithm::Radix2);
    assert_eq!(y, vec![Complex::new(1.0, 0.0); 4]);
    let x = [Complex::new(2.0, 0.0); 8];
    let (y, _) = transform(&x, Direction::Forward, cfg()).unwrap();
    near_complex(y[0], Complex::new(16.0, 0.0));
    for &z in &y[1..] {
        near_complex(z, Complex::ZERO);
    }
    let x: Vec<_> = (0..8).map(|j| Complex::cis(TAU * j as f64 / 8.0)).collect();
    let (y, _) = transform(&x, Direction::Forward, cfg()).unwrap();
    for (k, z) in y.iter().enumerate() {
        near_complex(*z, Complex::new(if k == 1 { 8.0 } else { 0.0 }, 0.0));
    }
}

#[test]
fn randomized_dft_forward_inverse_roundtrip_and_parseval() {
    let mut rng = Rng(42);
    for n in 1usize..=129 {
        for _ in 0..3 {
            let x: Vec<_> = (0..n)
                .map(|_| Complex::new(rng.sample(), rng.sample()))
                .collect();
            for inverse in [false, true] {
                let (y, a) = transform(
                    &x,
                    if inverse {
                        Direction::Inverse
                    } else {
                        Direction::Forward
                    },
                    cfg(),
                )
                .unwrap();
                assert_eq!(
                    a,
                    if n == 1 {
                        Algorithm::Identity
                    } else if n.is_power_of_two() {
                        Algorithm::Radix2
                    } else {
                        Algorithm::DirectDft
                    }
                );
                for (z, e) in y.iter().zip(scalar_dft(&x, inverse)) {
                    near_complex(*z, e);
                }
            }
            let (y, _) = transform(&x, Direction::Forward, cfg()).unwrap();
            let (z, _) = transform(&y, Direction::Inverse, cfg()).unwrap();
            for (a, b) in z.iter().zip(&x) {
                near_complex(*a, *b);
            }
            let energy_in = x.iter().map(|z| z.norm_squared()).sum::<f64>();
            let energy_out = y.iter().map(|z| z.norm_squared()).sum::<f64>() / n as f64;
            near(energy_out, energy_in);
        }
    }
}

#[test]
fn tensor_axes_against_independent_2d_formula() {
    let mut rng = Rng(76);
    for (rows, cols) in [(1, 3), (2, 4), (3, 5), (4, 8), (7, 3)] {
        let x: Vec<_> = (0..rows * cols)
            .map(|_| Complex::new(rng.sample(), rng.sample()))
            .collect();
        let tensor = ComplexTensor::new(&[rows, cols], x.clone()).unwrap();
        for axes in [&[0, 1][..], &[1, 0]] {
            let (out, _) = tensor.transform(axes, Direction::Forward, cfg()).unwrap();
            for k in 0..rows {
                for l in 0..cols {
                    let mut re = 0.0;
                    let mut im = 0.0;
                    for i in 0..rows {
                        for j in 0..cols {
                            let theta = -TAU
                                * ((k * i) as f64 / rows as f64 + (l * j) as f64 / cols as f64);
                            let z = x[i * cols + j];
                            re += z.re * theta.cos() - z.im * theta.sin();
                            im += z.re * theta.sin() + z.im * theta.cos();
                        }
                    }
                    near_complex(out.values()[k * cols + l], Complex::new(re, im));
                }
            }
            let (back, _) = out.transform(axes, Direction::Inverse, cfg()).unwrap();
            for (a, b) in back.values().iter().zip(&x) {
                near_complex(*a, *b);
            }
        }
    }
}

#[test]
fn noncontiguous_axis_lines_rank_three() {
    let input: Vec<_> = (0..24)
        .map(|x| Complex::new(x as f64, -(x as f64)))
        .collect();
    let t = ComplexTensor::new(&[2, 3, 4], input.clone()).unwrap();
    let (out, algs) = t.transform(&[1], Direction::Forward, cfg()).unwrap();
    assert_eq!(algs, [Algorithm::DirectDft]);
    for i in 0..2 {
        for k in 0..4 {
            let line: Vec<_> = (0..3).map(|j| input[i * 12 + j * 4 + k]).collect();
            for (j, z) in scalar_dft(&line, false).into_iter().enumerate() {
                near_complex(out.values()[i * 12 + j * 4 + k], z);
            }
        }
    }
}

fn direct_conv(a: &[f64], b: &[f64], rev: bool) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + if rev { b.len() - 1 - j } else { j }] += x * y;
        }
    }
    out
}

#[test]
fn golden_convolution_and_correlation() {
    let a = [1.0, 2.0, 3.0];
    let b = [4.0, 5.0];
    for (actual, expected) in [
        (
            convolve(&a, &b, ConvolutionMode::Full, cfg()),
            vec![4.0, 13.0, 22.0, 15.0],
        ),
        (
            correlate(&a, &b, ConvolutionMode::Full, cfg()),
            vec![5.0, 14.0, 23.0, 12.0],
        ),
        (
            convolve(&a, &b, ConvolutionMode::Same, cfg()),
            vec![4.0, 13.0, 22.0],
        ),
        (
            convolve(&a, &b, ConvolutionMode::Valid, cfg()),
            vec![13.0, 22.0],
        ),
    ] {
        for (x, y) in actual.unwrap().into_iter().zip(expected) {
            near(x, y);
        }
    }
}

#[test]
fn randomized_convolution_all_modes() {
    let mut rng = Rng(993);
    for m in 1usize..=33 {
        for n in 1usize..=31 {
            let a: Vec<_> = (0..m).map(|_| rng.sample()).collect();
            let b: Vec<_> = (0..n).map(|_| rng.sample()).collect();
            for rev in [false, true] {
                let expected = direct_conv(&a, &b, rev);
                for (mode, start, len) in [
                    (ConvolutionMode::Full, 0, m + n - 1),
                    (ConvolutionMode::Same, (n - 1) / 2, m),
                    (ConvolutionMode::Valid, m.min(n) - 1, m.abs_diff(n) + 1),
                ] {
                    let actual = if rev {
                        correlate(&a, &b, mode, cfg())
                    } else {
                        convolve(&a, &b, mode, cfg())
                    }
                    .unwrap();
                    assert_eq!(actual.len(), len);
                    for (x, y) in actual.into_iter().zip(&expected[start..start + len]) {
                        near(x, *y);
                    }
                }
            }
        }
    }
}

#[test]
fn empty_scalar_shape_and_axis_policies() {
    assert_eq!(
        transform(&[], Direction::Forward, TransformConfig { max_terms: 0 }).unwrap(),
        (vec![], Algorithm::Identity)
    );
    let scalar = ComplexTensor::new(&[], vec![Complex::new(3.0, 4.0)]).unwrap();
    assert_eq!(
        scalar.transform(&[], Direction::Inverse, cfg()).unwrap().0,
        scalar
    );
    assert_eq!(
        scalar.transform(&[0], Direction::Forward, cfg()),
        Err(SignalError::InvalidAxis { axis: 0, rank: 0 })
    );
    let zero = ComplexTensor::new(&[usize::MAX, 0, usize::MAX], vec![]).unwrap();
    assert_eq!(
        zero.transform(
            &[0, 1, 2],
            Direction::Forward,
            TransformConfig { max_terms: 0 }
        )
        .unwrap(),
        (zero, vec![Algorithm::Identity; 3])
    );
    assert_eq!(
        ComplexTensor::new(&[usize::MAX, 2], vec![]),
        Err(SignalError::ShapeOverflow)
    );
    assert_eq!(
        ComplexTensor::new(&[2], vec![]),
        Err(SignalError::LengthMismatch {
            expected: 2,
            actual: 0
        })
    );
    assert_eq!(
        convolve(&[], &[1.0], ConvolutionMode::Full, cfg()),
        Err(SignalError::EmptySignal)
    );
}

#[test]
fn work_budget_checked_for_all_axes_and_convolution() {
    let x = [Complex::ZERO; 8];
    assert_eq!(
        transform(&x, Direction::Forward, TransformConfig { max_terms: 11 }),
        Err(SignalError::WorkLimit)
    );
    assert!(transform(&x, Direction::Forward, TransformConfig { max_terms: 12 }).is_ok());
    let x = [Complex::ZERO; 3];
    assert_eq!(
        transform(&x, Direction::Forward, TransformConfig { max_terms: 8 }),
        Err(SignalError::WorkLimit)
    );
    assert!(transform(&x, Direction::Forward, TransformConfig { max_terms: 9 }).is_ok());
    let t = ComplexTensor::new(&[2, 4], vec![Complex::ZERO; 8]).unwrap();
    assert_eq!(
        t.transform(
            &[0, 1],
            Direction::Forward,
            TransformConfig { max_terms: 11 }
        ),
        Err(SignalError::WorkLimit)
    );
    assert!(t
        .transform(
            &[0, 1],
            Direction::Forward,
            TransformConfig { max_terms: 12 }
        )
        .is_ok());
    assert_eq!(
        t.transform(&[0, 0], Direction::Forward, cfg()),
        Err(SignalError::DuplicateAxis(0))
    );
    assert_eq!(
        convolve(
            &[1.0, 2.0, 3.0],
            &[4.0, 5.0],
            ConvolutionMode::Full,
            TransformConfig { max_terms: 15 }
        ),
        Err(SignalError::WorkLimit)
    );
    assert!(convolve(
        &[1.0, 2.0, 3.0],
        &[4.0, 5.0],
        ConvolutionMode::Full,
        TransformConfig { max_terms: 16 }
    )
    .is_ok());
}

#[test]
fn rejects_nonfinite_and_intermediate_overflow() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            ComplexTensor::new(&[], vec![Complex::new(0.0, bad)]),
            Err(SignalError::NonfiniteInput)
        );
        assert_eq!(
            transform(&[Complex::new(bad, 0.0)], Direction::Forward, cfg()),
            Err(SignalError::NonfiniteInput)
        );
        assert_eq!(
            correlate(&[bad], &[1.0], ConvolutionMode::Full, cfg()),
            Err(SignalError::NonfiniteInput)
        );
    }
    let large = Complex::new(f64::MAX, 0.0);
    assert_eq!(
        transform(&[large, large], Direction::Forward, cfg()),
        Err(SignalError::NonfiniteOutput)
    );
    assert_eq!(
        transform(&[large; 3], Direction::Inverse, cfg()),
        Err(SignalError::NonfiniteOutput)
    );
    assert_eq!(
        convolve(&[f64::MAX], &[2.0], ConvolutionMode::Full, cfg()),
        Err(SignalError::NonfiniteOutput)
    );
}

#[test]
fn real_core_conversion_preserves_logical_values() {
    let real = Tensor::from_f64(vec![1., 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let view = real.permute(&[1, 0]).unwrap();
    let complex = ComplexTensor::from_real(&view).unwrap();
    assert_eq!(complex.shape(), &[3, 2]);
    assert_eq!(complex.payload_bytes().unwrap(), 96);
    assert_eq!(
        complex.real().unwrap().to_vec_f64().unwrap(),
        vec![1., 4., 2., 5., 3., 6.]
    );
    assert_eq!(complex.imag().unwrap().to_vec_f64().unwrap(), vec![0.; 6]);
}

#[test]
fn real_input_has_hermitian_frequency_symmetry() {
    for n in [2, 3, 4, 5, 8, 15, 32] {
        let x: Vec<_> = (0..n)
            .map(|i| Complex::new((i as f64).sqrt(), 0.0))
            .collect();
        let (f, _) = transform(&x, Direction::Forward, cfg()).unwrap();
        near(f[0].im, 0.);
        for k in 1..n {
            near_complex(f[k], f[n - k].conj());
        }
    }
}
