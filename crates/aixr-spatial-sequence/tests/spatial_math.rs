use aixr_autograd::Tape;
use aixr_core::{DType, Result, Tensor};
use aixr_spatial_sequence::{
    conv1d, conv2d, pool1d, pool2d, train_conv_fixture, unfold2d, Conv1dConfig, Conv2dConfig,
    Pool1dConfig, Pool2dConfig, PoolKind, SpatialLimits, Window2d,
};

fn tensor(x: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(x.to_vec(), shape).unwrap()
}
fn close(t: &Tensor, shape: &[usize], expected: &[f64], tol: f64) {
    assert_eq!(t.shape(), shape);
    let actual = t.to_vec_f64().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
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
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[test]
fn explicit_unfold_golden_overlap_gradient() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[1., 2., 3., 4., 5., 6.], &[1, 1, 2, 3]))?;
    let window = Window2d {
        kernel: [2, 2],
        stride: [1, 1],
        dilation: [1, 1],
        padding: [0; 4],
    };
    let unfolded = unfold2d(&mut tape, &x, window, SpatialLimits::default())?;
    assert_eq!(unfolded.output_hw, [1, 2]);
    close(
        tape.value(&unfolded.patches)?,
        &[2, 4],
        &[1., 2., 4., 5., 2., 3., 5., 6.],
        0.,
    );
    let loss = tape.sum_all(&unfolded.patches)?;
    close(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[1, 1, 2, 3],
        &[1., 2., 1., 1., 2., 1.],
        0.,
    );
    Ok(())
}

struct RefConv {
    x: [usize; 4],
    w: [usize; 4],
    output: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    pad: [usize; 4],
    groups: usize,
}
/// Independent direct NCHW cross-correlation oracle. Does not use unfold or
/// any native tensor kernel from the crate under test.
fn conv_ref(x: &[f64], w: &[f64], bias: &[f64], c: &RefConv) -> Vec<f64> {
    let [batch, cin, ih, iw] = c.x;
    let [cout, group_in, kh, kw] = c.w;
    let [oh, ow] = c.output;
    let mut result = vec![0.; batch * cout * oh * ow];
    for n in 0..batch {
        for co in 0..cout {
            let g = co / (cout / c.groups);
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut y = bias[co];
                    for ci in 0..group_in {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let iy = (oy * c.stride[0] + ky * c.dilation[0]) as isize
                                    - c.pad[0] as isize;
                                let ix = (ox * c.stride[1] + kx * c.dilation[1]) as isize
                                    - c.pad[2] as isize;
                                if iy >= 0 && ix >= 0 && (iy as usize) < ih && (ix as usize) < iw {
                                    let channel = g * group_in + ci;
                                    let in_idx =
                                        ((n * cin + channel) * ih + iy as usize) * iw + ix as usize;
                                    let w_idx = ((co * group_in + ci) * kh + ky) * kw + kx;
                                    y += x[in_idx] * w[w_idx];
                                }
                            }
                        }
                    }
                    result[((n * cout + co) * oh + oy) * ow + ox] = y;
                }
            }
        }
    }
    result
}

#[test]
fn grouped_dilated_asymmetric_strided_conv2d_and_all_vjps_match_scalar_oracle() -> Result<()> {
    let fixture = RefConv {
        x: [1, 2, 3, 4],
        w: [2, 1, 2, 2],
        output: [2, 2],
        stride: [1, 2],
        dilation: [2, 1],
        pad: [1, 0, 1, 0],
        groups: 2,
    };
    let x: Vec<f64> = (0..24).map(|i| (i as f64 * 0.21).sin()).collect();
    let w = [0.5, -0.2, 0.7, 0.4, 0.9, 0.3, -0.8, 0.6];
    let b = [0.2, -0.4];
    let seed = [0.2, 0.9, -0.5, 1.2, 0.4, -0.7, 0.3, 1.1];
    let oracle = |x: &[f64], w: &[f64], b: &[f64]| dot(&conv_ref(x, w, b, &fixture), &seed);
    let dx = diff(&x, 1e-6, |new| oracle(new, &w, &b));
    let dw = diff(&w, 1e-6, |new| oracle(&x, new, &b));
    let db = diff(&b, 1e-6, |new| oracle(&x, &w, new));
    let mut physical = vec![0.; 24];
    for c in 0..2 {
        for y in 0..3 {
            for xidx in 0..4 {
                physical[(c * 4 + xidx) * 3 + y] = x[(c * 3 + y) * 4 + xidx];
            }
        }
    }
    let mut tape = Tape::new();
    let xv = tape.variable(tensor(&physical, &[1, 2, 4, 3]).transpose(2, 3)?)?;
    let wv = tape.variable(tensor(&w, &fixture.w))?;
    let bv = tape.variable(tensor(&b, &[2]))?;
    let config = Conv2dConfig {
        stride: fixture.stride,
        dilation: fixture.dilation,
        padding: fixture.pad,
        groups: fixture.groups,
        ..Default::default()
    };
    let y = conv2d(&mut tape, &xv, &wv, Some(&bv), config)?;
    close(
        tape.value(&y)?,
        &[1, 2, 2, 2],
        &conv_ref(&x, &w, &b, &fixture),
        1e-13,
    );
    let g = tape.backward_with_seed(&y, &tensor(&seed, &[1, 2, 2, 2]))?;
    close(g.get(&xv)?.unwrap(), &fixture.x, &dx, 2e-8);
    close(g.get(&wv)?.unwrap(), &fixture.w, &dw, 2e-8);
    close(g.get(&bv)?.unwrap(), &[2], &db, 2e-8);
    Ok(())
}

#[test]
fn conv1d_f32_causal_padding_and_gradient_golden() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(Tensor::from_f32(vec![1., 2., 3., 4.], &[1, 1, 4])?)?;
    let w = tape.variable(Tensor::from_f32(vec![2., -1., 0.5], &[1, 1, 3])?)?;
    let y = conv1d(
        &mut tape,
        &x,
        &w,
        None,
        Conv1dConfig {
            padding: [2, 0],
            ..Default::default()
        },
    )?;
    close(tape.value(&y)?, &[1, 1, 4], &[0.5, 0., 1.5, 3.], 1e-6);
    let loss = tape.sum_all(&y)?;
    let g = tape.backward(&loss)?;
    assert_eq!(g.get(&x)?.unwrap().dtype(), DType::F32);
    close(
        g.get(&x)?.unwrap(),
        &[1, 1, 4],
        &[1.5, 1.5, -0.5, 0.5],
        1e-6,
    );
    close(g.get(&w)?.unwrap(), &[1, 1, 3], &[3., 6., 10.], 1e-6);
    Ok(())
}

#[test]
fn nonempty_weight_empty_output_and_limits_are_explicit() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[2.], &[1, 1, 1, 1]))?;
    let w = tape.variable(tensor(&[1.; 4], &[1, 1, 2, 2]))?;
    let b = tape.variable(tensor(&[0.1], &[1]))?;
    let y = conv2d(&mut tape, &x, &w, Some(&b), Default::default())?;
    close(tape.value(&y)?, &[1, 1, 0, 0], &[], 0.);
    let loss = tape.sum_all(&y)?;
    let g = tape.backward(&loss)?;
    close(g.get(&x)?.unwrap(), &[1, 1, 1, 1], &[0.], 0.);
    close(g.get(&w)?.unwrap(), &[1, 1, 2, 2], &[0.; 4], 0.);
    close(g.get(&b)?.unwrap(), &[1], &[0.], 0.);
    let x = tape.variable(tensor(&[0.; 9], &[1, 1, 3, 3]))?;
    let limits = SpatialLimits {
        max_patch_elements: 3,
        max_output_elements: 3,
        ..Default::default()
    };
    assert!(conv2d(
        &mut tape,
        &x,
        &w,
        None,
        Conv2dConfig {
            limits,
            ..Default::default()
        }
    )
    .is_err());
    assert!(conv2d(
        &mut tape,
        &x,
        &w,
        None,
        Conv2dConfig {
            groups: 2,
            ..Default::default()
        }
    )
    .is_err());
    assert!(Window2d {
        kernel: [usize::MAX, 1],
        stride: [1, 1],
        dilation: [2, 1],
        padding: [0; 4]
    }
    .output_hw([3, 3])
    .is_err());
    Ok(())
}

fn pool_config(kind: PoolKind) -> Pool1dConfig {
    Pool1dConfig {
        kernel: 2,
        stride: 1,
        dilation: 1,
        padding: [1, 0],
        kind,
        limits: Default::default(),
    }
}

#[test]
fn average_pool_padding_divisor_and_vjp_match_known_fixture() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[1., 2., 3.], &[1, 1, 3]))?;
    let excluded = pool1d(
        &mut tape,
        &x,
        pool_config(PoolKind::Average {
            include_padding: false,
        }),
    )?;
    close(tape.value(&excluded)?, &[1, 1, 3], &[1., 1.5, 2.5], 0.);
    let l = tape.sum_all(&excluded)?;
    close(
        tape.backward(&l)?.get(&x)?.unwrap(),
        &[1, 1, 3],
        &[1.5, 1., 0.5],
        0.,
    );
    let included = pool1d(
        &mut tape,
        &x,
        pool_config(PoolKind::Average {
            include_padding: true,
        }),
    )?;
    close(tape.value(&included)?, &[1, 1, 3], &[0.5, 1.5, 2.5], 0.);
    let l = tape.sum_all(&included)?;
    close(
        tape.backward(&l)?.get(&x)?.unwrap(),
        &[1, 1, 3],
        &[1., 1., 0.5],
        0.,
    );
    Ok(())
}

#[test]
fn max_pool_tie_overlap_gradient_and_fully_padded_policy() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[2., 2., 1.], &[1, 1, 3]))?;
    let config = Pool1dConfig {
        padding: [0, 0],
        ..pool_config(PoolKind::Max)
    };
    let y = pool1d(&mut tape, &x, config)?;
    close(tape.value(&y)?, &[1, 1, 2], &[2., 2.], 0.);
    let loss = tape.sum_all(&y)?;
    close(
        tape.backward(&loss)?.get(&x)?.unwrap(),
        &[1, 1, 3],
        &[0.5, 1.5, 0.],
        0.,
    );
    let bad = Pool1dConfig {
        padding: [3, 0],
        ..config
    };
    assert!(pool1d(&mut tape, &x, bad).is_err());
    assert!(pool1d(
        &mut tape,
        &x,
        Pool1dConfig {
            kind: PoolKind::Average {
                include_padding: false
            },
            ..bad
        }
    )
    .is_err());
    let good = pool1d(
        &mut tape,
        &x,
        Pool1dConfig {
            kind: PoolKind::Average {
                include_padding: true,
            },
            ..bad
        },
    )?;
    assert_eq!(tape.value(&good)?.to_vec_f64()?[0], 0.);
    Ok(())
}

#[test]
fn average_pool2d_gradient_matches_independent_scalar_fd() -> Result<()> {
    let data = [0.1, -0.7, 0.4, 1.2, 0.8, 0.5];
    let seed = [0.2, -0.4, 0.7, 1.2, 0.6, -0.3];
    let oracle = |x: &[f64]| {
        let mut y = vec![0.; 6];
        for oy in 0..2 {
            for ox in 0..3 {
                let mut count = 0;
                for ky in 0..2 {
                    for kx in 0..2 {
                        let iy = (oy + ky) as isize - 1;
                        let ix = (ox + kx) as isize - 1;
                        if iy >= 0 && ix >= 0 && iy < 2 && ix < 3 {
                            count += 1;
                            y[oy * 3 + ox] += x[iy as usize * 3 + ix as usize];
                        }
                    }
                }
                y[oy * 3 + ox] /= count as f64;
            }
        }
        y
    };
    let expected = diff(&data, 1e-6, |x| dot(&oracle(x), &seed));
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&data, &[1, 1, 2, 3]))?;
    let y = pool2d(
        &mut tape,
        &x,
        Pool2dConfig {
            window: Window2d {
                kernel: [2, 2],
                stride: [1, 1],
                dilation: [1, 1],
                padding: [1, 0, 1, 0],
            },
            kind: PoolKind::Average {
                include_padding: false,
            },
            limits: Default::default(),
        },
    )?;
    close(tape.value(&y)?, &[1, 1, 2, 3], &oracle(&data), 1e-14);
    let g = tape.backward_with_seed(&y, &tensor(&seed, &[1, 1, 2, 3]))?;
    close(g.get(&x)?.unwrap(), &[1, 1, 2, 3], &expected, 2e-8);
    Ok(())
}

#[test]
fn native_convolution_training_identifies_known_kernel_every_grad_verified() -> Result<()> {
    let report = train_conv_fixture(600)?;
    println!("Native convolution training report: {report:?}");
    assert!(report.final_loss < 1e-10);
    assert!(report.max_analytic_gradient_error < 1e-12);
    for (a, b) in report.learned_kernel.iter().zip([0.5, -1., 2.]) {
        assert!((a - b).abs() < 1e-4);
    }
    assert!((report.learned_bias - 0.3).abs() < 1e-4);
    Ok(())
}

#[test]
fn source_and_group_limits_reject_before_materializing_patches() -> Result<()> {
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[1.; 8], &[1, 2, 2, 2]))?;
    let w = tape.variable(tensor(&[1., 1.], &[2, 1, 1, 1]))?;
    let limits = SpatialLimits {
        max_source_elements: 8,
        ..Default::default()
    };
    assert!(conv2d(
        &mut tape,
        &x,
        &w,
        None,
        Conv2dConfig {
            groups: 2,
            limits,
            ..Default::default()
        }
    )
    .is_err());
    let limits = SpatialLimits {
        max_groups: 1,
        ..Default::default()
    };
    assert!(conv2d(
        &mut tape,
        &x,
        &w,
        None,
        Conv2dConfig {
            groups: 2,
            limits,
            ..Default::default()
        }
    )
    .is_err());
    Ok(())
}
