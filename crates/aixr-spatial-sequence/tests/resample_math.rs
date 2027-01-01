use aixr_core::{DType, Tensor};
use aixr_spatial_sequence::GridNearestConvention as GN;
use aixr_spatial_sequence::{
    grid_sample2d, resize2d, GridInterpolation as I, GridPadding as P, GridSample2dConfig as G,
    ResampleLimits as L, ResamplePlan2d, Resize2dConfig as R, ResizeCoordinate as C,
    ResizeInterpolation as RI, ResizeNearest as RN,
};
fn tensor(values: Vec<f64>, shape: &[usize]) -> Tensor {
    Tensor::from_f64(values, shape).unwrap()
}
fn reflect_loop(mut x: f64, lo: f64, hi: f64) -> f64 {
    if hi == lo {
        return lo;
    }
    while x < lo || x > hi {
        if x < lo {
            x = 2. * lo - x;
        } else {
            x = 2. * hi - x;
        }
    }
    x
}
fn independent_coord(g: f64, size: usize, align: bool, pad: P) -> f64 {
    let mut x = if align {
        (g + 1.) / 2. * (size - 1) as f64
    } else {
        (g + 1.) / 2. * size as f64 - 0.5
    };
    match pad {
        P::Zeros => x,
        P::Border => x.clamp(0., (size - 1) as f64),
        P::Reflection => {
            let (lo, hi) = if align {
                (0., (size - 1) as f64)
            } else {
                (-0.5, size as f64 - 0.5)
            };
            x = reflect_loop(x, lo, hi);
            x.clamp(0., (size - 1) as f64)
        }
    }
}
fn independent_nearest(x: f64) -> i64 {
    let q = x.floor() as i64;
    let delta = x - q as f64;
    if delta < 0.5 || (delta == 0.5 && q % 2 == 0) {
        q
    } else {
        q + 1
    }
}
fn independent_grid(
    input: &[f64],
    grid: &[f64],
    shape: [usize; 4],
    hw: [usize; 2],
    config: G,
) -> Vec<f64> {
    let [n, c, h, w] = shape;
    let [oh, ow] = hw;
    let mut result = Vec::new();
    for batch in 0..n {
        for ch in 0..c {
            for i in 0..oh * ow {
                let xy = (batch * oh * ow + i) * 2;
                let x = independent_coord(grid[xy], w, config.align_corners, config.padding);
                let y = independent_coord(grid[xy + 1], h, config.align_corners, config.padding);
                let mut z = 0.;
                for iy in 0..h {
                    for ix in 0..w {
                        let weight = match config.interpolation {
                            I::Bilinear => {
                                (1. - (x - ix as f64).abs()).max(0.)
                                    * (1. - (y - iy as f64).abs()).max(0.)
                            }
                            I::Nearest => f64::from(
                                independent_nearest(x) == ix as i64
                                    && independent_nearest(y) == iy as i64,
                            ),
                        };
                        z += input[((batch * c + ch) * h + iy) * w + ix] * weight;
                    }
                }
                result.push(z);
            }
        }
    }
    result
}
#[test]
fn independent_grid_all_modes_and_singleton_axes() {
    let mut exact = 0;
    let mut max_error = 0f64;
    for shape in [[2, 2, 3, 4], [1, 3, 1, 5], [1, 1, 4, 1], [1, 1, 1, 1]] {
        let [n, _, _, _] = shape;
        let hw = [3, 5];
        let input = (0..shape.iter().product::<usize>())
            .map(|i| ((i * 19 % 43) as f64 - 21.) / 8.)
            .collect::<Vec<_>>();
        let points = [
            -5., -2.7, -1.5, -1., -0.75, -0.3, 0., 0.24, 0.5, 0.75, 1., 1.5, 2.25, 4., 5.7,
        ];
        let grid = (0..n * hw[0] * hw[1])
            .flat_map(|i| [points[i % 15], points[(i * 7 + 3) % 15]])
            .collect::<Vec<_>>();
        for padding in [P::Zeros, P::Border, P::Reflection] {
            for align_corners in [false, true] {
                for interpolation in [I::Bilinear, I::Nearest] {
                    let config = G {
                        interpolation,
                        padding,
                        align_corners,
                        nearest_convention: GN::PadThenRound,
                    };
                    let expected = independent_grid(&input, &grid, shape, hw, config);
                    let x = tensor(input.clone(), &shape);
                    let g = tensor(grid.clone(), &[n, hw[0], hw[1], 2]);
                    let plan = ResamplePlan2d::grid(&x, &g, config, L::default()).unwrap();
                    let observed = plan.forward(&x).unwrap().to_vec_f64().unwrap();
                    assert_eq!(observed.len(), expected.len());
                    for (a, b) in observed.iter().zip(&expected) {
                        let e = (a - b).abs();
                        assert!(e < 1e-12, "{shape:?} {config:?}: {a} {b}");
                        max_error = max_error.max(e);
                        exact += 1;
                    }
                    let second = tensor(input.iter().map(|x| x * 2.).collect(), &shape);
                    assert_eq!(
                        plan.forward(&second).unwrap().to_vec_f64().unwrap(),
                        observed.iter().map(|v| v * 2.).collect::<Vec<_>>()
                    );
                }
            }
        }
    }
    println!("independent grid samples {exact}, max abs {max_error:e}");
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
#[test]
fn analytic_input_grid_gradients_against_independent_finite_difference() {
    let shape = [1, 2, 3, 4];
    let hw = [2, 3];
    let gshape = [1, hw[0], hw[1], 2];
    let input = (0..24)
        .map(|i| ((i * 17 % 29) as f64 - 14.) / 7.)
        .collect::<Vec<_>>();
    // Avoid nearest ties, interpolation knots and reflection turning points.
    let grid = vec![
        -0.71, -0.83, 0.27, 0.53, 1.13, -0.47, -1.43, 1.21, 2.17, -2.31, 0.81, -0.19,
    ];
    let upstream = (0..12)
        .map(|i| ((i * 7 % 23) as f64 - 11.) / 9.)
        .collect::<Vec<_>>();
    let mut count = 0;
    let mut max_error = 0f64;
    for padding in [P::Zeros, P::Border, P::Reflection] {
        for align_corners in [false, true] {
            for interpolation in [I::Bilinear, I::Nearest] {
                let config = G {
                    interpolation,
                    padding,
                    align_corners,
                    nearest_convention: GN::PadThenRound,
                };
                let x = tensor(input.clone(), &shape);
                let g = tensor(grid.clone(), &gshape);
                let plan = ResamplePlan2d::grid(&x, &g, config, L::default()).unwrap();
                let gradient = plan
                    .backward(&x, &tensor(upstream.clone(), &[1, 2, hw[0], hw[1]]))
                    .unwrap();
                let dx = gradient.input_gradient.to_vec_f64().unwrap();
                let dg = gradient.grid_gradient.unwrap().to_vec_f64().unwrap();
                let objective = |x: &[f64], g: &[f64]| {
                    dot(&independent_grid(x, g, shape, hw, config), &upstream)
                };
                let eps = 1e-6;
                for i in 0..input.len() {
                    let mut a = input.clone();
                    let mut b = input.clone();
                    a[i] += eps;
                    b[i] -= eps;
                    let fd = (objective(&a, &grid) - objective(&b, &grid)) / (2. * eps);
                    let error = (dx[i] - fd).abs();
                    assert!(error < 2e-8, "input {config:?} {i}: {} {fd}", dx[i]);
                    count += 1;
                    max_error = max_error.max(error);
                }
                for i in 0..grid.len() {
                    let mut a = grid.clone();
                    let mut b = grid.clone();
                    a[i] += eps;
                    b[i] -= eps;
                    let fd = (objective(&input, &a) - objective(&input, &b)) / (2. * eps);
                    let error = (dg[i] - fd).abs();
                    assert!(error < 2e-8, "grid {config:?} {i}: {} {fd}", dg[i]);
                    count += 1;
                    max_error = max_error.max(error);
                }
            }
        }
    }
    println!(
        "actual analytic vs independent finite difference {count} scalars, max abs {max_error:e}"
    );
}
fn resize_pos(i: usize, src: usize, dst: usize, c: C) -> f64 {
    let scale = dst as f64 / src as f64;
    match c {
        C::HalfPixel => (i as f64 + 0.5) / scale - 0.5,
        C::PytorchHalfPixel => {
            if dst == 1 {
                0.
            } else {
                (i as f64 + 0.5) / scale - 0.5
            }
        }
        C::AlignCorners => {
            if dst == 1 {
                0.
            } else {
                (src - 1) as f64 * i as f64 / (dst - 1) as f64
            }
        }
        C::Asymmetric => i as f64 / scale,
        C::TfHalfPixelForNearest => (i as f64 + 0.5) / scale,
    }
}
fn resize_oracle(input: &[f64], shape: [usize; 4], config: R) -> Vec<f64> {
    let [n, c, h, w] = shape;
    let [oh, ow] = config.output_hw;
    let mut output = Vec::new();
    for batch in 0..n {
        for channel in 0..c {
            for oy in 0..oh {
                for ox in 0..ow {
                    let x = resize_pos(ox, w, ow, config.coordinate);
                    let y = resize_pos(oy, h, oh, config.coordinate);
                    let mut sum = 0.;
                    let nearest = |v: f64, mode: RN, size: usize| -> usize {
                        let i = match mode {
                            RN::Floor => v.floor(),
                            RN::Ceil => v.ceil(),
                            RN::RoundPreferFloor => (v - 0.5).ceil(),
                            RN::RoundPreferCeil => (v + 0.5).floor(),
                        };
                        i.clamp(0., (size - 1) as f64) as usize
                    };
                    for iy in 0..h {
                        for ix in 0..w {
                            let weight = match config.interpolation {
                                RI::Linear => {
                                    (1. - (x.clamp(0., (w - 1) as f64) - ix as f64).abs()).max(0.)
                                        * (1. - (y.clamp(0., (h - 1) as f64) - iy as f64).abs())
                                            .max(0.)
                                }
                                RI::Nearest(mode) => f64::from(
                                    nearest(x, mode, w) == ix && nearest(y, mode, h) == iy,
                                ),
                            };
                            sum += input[((batch * c + channel) * h + iy) * w + ix] * weight;
                        }
                    }
                    output.push(sum);
                }
            }
        }
    }
    output
}
#[test]
fn resize_modes_singleton_and_analytic_input_gradient() {
    let shape = [1, 2, 3, 4];
    let x = (0..24)
        .map(|i| ((i * 11 % 37) as f64 - 18.) / 8.)
        .collect::<Vec<_>>();
    let t = tensor(x.clone(), &shape);
    let mut values = 0;
    let mut grads = 0;
    let mut max_error = 0f64;
    for hw in [[1, 1], [2, 3], [5, 7], [3, 4]] {
        for coordinate in [
            C::HalfPixel,
            C::PytorchHalfPixel,
            C::AlignCorners,
            C::Asymmetric,
            C::TfHalfPixelForNearest,
        ] {
            for interpolation in [
                RI::Linear,
                RI::Nearest(RN::RoundPreferFloor),
                RI::Nearest(RN::RoundPreferCeil),
                RI::Nearest(RN::Floor),
                RI::Nearest(RN::Ceil),
            ] {
                if coordinate == C::TfHalfPixelForNearest && interpolation == RI::Linear {
                    continue;
                }
                let config = R {
                    output_hw: hw,
                    coordinate,
                    interpolation,
                };
                let plan = ResamplePlan2d::resize(&t, config, L::default()).unwrap();
                let observed = plan.forward(&t).unwrap().to_vec_f64().unwrap();
                let expected = resize_oracle(&x, shape, config);
                for (a, b) in observed.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-12);
                    values += 1;
                }
                let upstream = (0..observed.len())
                    .map(|i| ((i * 17 % 29) as f64 - 14.) / 13.)
                    .collect::<Vec<_>>();
                let gradient = plan
                    .backward(&t, &tensor(upstream.clone(), &[1, 2, hw[0], hw[1]]))
                    .unwrap();
                assert!(gradient.grid_gradient.is_none());
                for (i, a) in gradient
                    .input_gradient
                    .to_vec_f64()
                    .unwrap()
                    .iter()
                    .enumerate()
                {
                    let mut plus = x.clone();
                    let mut minus = x.clone();
                    plus[i] += 1e-6;
                    minus[i] -= 1e-6;
                    let fd = (dot(&resize_oracle(&plus, shape, config), &upstream)
                        - dot(&resize_oracle(&minus, shape, config), &upstream))
                        / (2e-6);
                    let err = (a - fd).abs();
                    assert!(err < 2e-8);
                    max_error = max_error.max(err);
                    grads += 1;
                }
            }
        }
    }
    println!(
        "resize oracle {values} values, {grads} finite-difference grads, max abs {max_error:e}"
    );
}
#[test]
fn resample_rejects_invalid_geometry_nonfinite_quota_and_dtype() {
    let x = tensor(vec![1., 2., 3., 4.], &[1, 1, 2, 2]);
    let grid = tensor(vec![0., 0.], &[1, 1, 1, 2]);
    let config = G {
        interpolation: I::Bilinear,
        padding: P::Border,
        align_corners: false,
        nearest_convention: GN::PadThenRound,
    };
    assert!(grid_sample2d(
        &x,
        &grid,
        config,
        L {
            max_stencil_terms: 3,
            ..L::default()
        }
    )
    .is_err());
    assert!(grid_sample2d(
        &x,
        &grid,
        config,
        L {
            max_temporary_bytes: 1,
            ..L::default()
        }
    )
    .is_err());
    assert!(grid_sample2d(
        &x,
        &tensor(vec![f64::NAN, 0.], &[1, 1, 1, 2]),
        config,
        L::default()
    )
    .is_err());
    assert!(grid_sample2d(
        &x,
        &tensor(vec![1e20, 0.], &[1, 1, 1, 2]),
        config,
        L::default()
    )
    .is_err());
    assert!(grid_sample2d(&x, &grid.cast(DType::F32).unwrap(), config, L::default()).is_err());
    let plan = ResamplePlan2d::grid(&x, &grid, config, L::default()).unwrap();
    assert!(plan
        .forward(&tensor(vec![1., 2., 3., 4.], &[1, 1, 1, 4]))
        .is_err());
    assert!(plan
        .backward(&x, &tensor(vec![f64::INFINITY], &[1, 1, 1, 1]))
        .is_err());
    assert!(resize2d(
        &x,
        R {
            output_hw: [0, 2],
            coordinate: C::HalfPixel,
            interpolation: RI::Linear
        },
        L::default()
    )
    .is_err());
    let x = x.cast(DType::F32).unwrap();
    let g = grid.cast(DType::F32).unwrap();
    let y = grid_sample2d(&x, &g, config, L::default()).unwrap();
    assert_eq!(y.dtype(), DType::F32);
    assert_eq!(y.to_vec_f32().unwrap(), [2.5]);
}

#[test]
fn explicit_reflected_nearest_half_tie_conventions() {
    let input = tensor(vec![10., 20., 30., 40.], &[1, 1, 1, 4]);
    // align_corners=false maps normalized -1.5 to pixel -1.5. Reflecting
    // first yields +0.5 -> even index 0, rounding first gives -2 reflected
    // to index 1. Preserve both documented native reference conventions.
    let grid = tensor(vec![-1.5, 0.], &[1, 1, 1, 2]);
    let config = G {
        interpolation: I::Nearest,
        padding: P::Reflection,
        align_corners: false,
        nearest_convention: GN::PadThenRound,
    };
    assert_eq!(
        grid_sample2d(&input, &grid, config, L::default())
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        [10.]
    );
    assert_eq!(
        grid_sample2d(
            &input,
            &grid,
            G {
                nearest_convention: GN::RoundThenPad,
                ..config
            },
            L::default()
        )
        .unwrap()
        .to_vec_f64()
        .unwrap(),
        [20.]
    );
}

#[test]
fn noncontiguous_native_f32_views_empty_grid_and_gradient_overflow() {
    let raw = (0..24).map(|i| i as f32 / 8. - 1.).collect::<Vec<_>>();
    let input = Tensor::from_f32(raw, &[1, 2, 4, 3])
        .unwrap()
        .transpose(2, 3)
        .unwrap();
    let dense = Tensor::from_f32(input.to_vec_f32().unwrap(), input.shape()).unwrap();
    let grid = Tensor::from_f32(
        vec![
            -0.61, 0.23, 0.72, -0.34, -1.23, 0.84, 0.43, 1.17, 0.18, -0.57, 0.98, 0.61,
        ],
        &[1, 3, 2, 2],
    )
    .unwrap()
    .transpose(1, 2)
    .unwrap();
    let gd = Tensor::from_f32(grid.to_vec_f32().unwrap(), grid.shape()).unwrap();
    assert!(!input.is_contiguous() && !grid.is_contiguous());
    let config = G {
        interpolation: I::Bilinear,
        padding: P::Reflection,
        align_corners: false,
        nearest_convention: GN::PadThenRound,
    };
    let a = ResamplePlan2d::grid(&input, &grid, config, L::default()).unwrap();
    let b = ResamplePlan2d::grid(&dense, &gd, config, L::default()).unwrap();
    assert_eq!(
        a.forward(&input).unwrap().to_vec_f32().unwrap(),
        b.forward(&dense).unwrap().to_vec_f32().unwrap()
    );
    let upstream = Tensor::from_f32(
        (0..12).map(|i| i as f32 / 9. - 0.5).collect(),
        &[1, 2, 3, 2],
    )
    .unwrap()
    .transpose(2, 3)
    .unwrap();
    let ud = Tensor::from_f32(upstream.to_vec_f32().unwrap(), upstream.shape()).unwrap();
    let ga = a.backward(&input, &upstream).unwrap();
    let gb = b.backward(&dense, &ud).unwrap();
    assert_eq!(
        ga.input_gradient.to_vec_f32().unwrap(),
        gb.input_gradient.to_vec_f32().unwrap()
    );
    assert_eq!(
        ga.grid_gradient.unwrap().to_vec_f32().unwrap(),
        gb.grid_gradient.unwrap().to_vec_f32().unwrap()
    );
    let empty = Tensor::from_f32(Vec::new(), &[1, 0, 3, 2]).unwrap();
    let p = ResamplePlan2d::grid(&input, &empty, config, L::default()).unwrap();
    let y = p.forward(&input).unwrap();
    assert_eq!(y.shape(), [1, 2, 0, 3]);
    let back = p.backward(&input, &y).unwrap();
    assert_eq!(back.input_gradient.to_vec_f32().unwrap(), vec![0.; 24]);
    assert!(back.grid_gradient.unwrap().is_empty());
    let tiny = Tensor::from_f32(vec![1.], &[1, 1, 1, 1]).unwrap();
    let grid = Tensor::from_f32(vec![0., 0., 0., 0.], &[1, 1, 2, 2]).unwrap();
    let p = ResamplePlan2d::grid(&tiny, &grid, config, L::default()).unwrap();
    let overflow = Tensor::from_f32(vec![f32::MAX, f32::MAX], &[1, 1, 1, 2]).unwrap();
    assert!(p.backward(&tiny, &overflow).is_err());
}
