use aixr_autograd::Tape;
use aixr_core::Tensor;
use aixr_spatial_sequence::{conv_transpose, ConvTransposeConfig, ConvTransposePlan};

fn scatter(
    x: &[f64],
    w: &[f64],
    b: &[f64],
    xs: [usize; 4],
    ws: [usize; 4],
    ys: [usize; 4],
    cfg: &ConvTransposeConfig,
) -> Vec<f64> {
    let mut y = vec![0.; ys.iter().product()];
    for n in 0..ys[0] {
        for o in 0..ys[1] {
            for h in 0..ys[2] {
                for z in 0..ys[3] {
                    y[((n * ys[1] + o) * ys[2] + h) * ys[3] + z] = b[o];
                }
            }
        }
    }
    for n in 0..xs[0] {
        for c in 0..xs[1] {
            for h in 0..xs[2] {
                for z in 0..xs[3] {
                    for o in 0..ws[1] {
                        for kh in 0..ws[2] {
                            for kw in 0..ws[3] {
                                let oy = (h * cfg.strides[0] + kh * cfg.dilations[0]) as isize
                                    - cfg.pads[0] as isize;
                                let ox = (z * cfg.strides[1] + kw * cfg.dilations[1]) as isize
                                    - cfg.pads[1] as isize;
                                if oy >= 0 && ox >= 0 && oy < ys[2] as isize && ox < ys[3] as isize
                                {
                                    let oc = c / (xs[1] / cfg.groups) * ws[1] + o;
                                    y[((n * ys[1] + oc) * ys[2] + oy as usize) * ys[3]
                                        + ox as usize] += x
                                        [((n * xs[1] + c) * xs[2] + h) * xs[3] + z]
                                        * w[((c * ws[1] + o) * ws[2] + kh) * ws[3] + kw];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    y
}
#[test]
fn independent_scatter_and_all_adjoints() {
    let xs = [1, 4, 2, 3];
    let ws = [4, 2, 2, 2];
    let ys = [1, 4, 4, 3];
    let cfg = ConvTransposeConfig {
        strides: vec![2, 1],
        dilations: vec![1, 2],
        pads: vec![1, 1, 0, 1],
        output_padding: vec![1, 0],
        groups: 2,
        max_elements: 10000,
    };
    let x = (0..24).map(|i| (i as f64 - 11.) / 13.).collect::<Vec<_>>();
    let w = (0..32).map(|i| (i as f64 - 15.) / 19.).collect::<Vec<_>>();
    let b = vec![0.3, -0.1, 0.2, 0.4];
    let mut tape = Tape::new();
    let xv = tape
        .variable(Tensor::from_f64(x.clone(), &xs).unwrap())
        .unwrap();
    let wv = tape
        .variable(Tensor::from_f64(w.clone(), &ws).unwrap())
        .unwrap();
    let bv = tape
        .variable(Tensor::from_f64(b.clone(), &[4]).unwrap())
        .unwrap();
    let y = conv_transpose(&mut tape, &xv, &wv, Some(&bv), &cfg).unwrap();
    let native = tape.value(&y).unwrap();
    assert_eq!(native.shape(), ys);
    for (actual, expected) in native
        .to_vec_f64()
        .unwrap()
        .iter()
        .zip(scatter(&x, &w, &b, xs, ws, ys, &cfg))
    {
        assert!((actual - expected).abs() < 1e-12);
    }
    let seed = (0..48).map(|i| (i as f64 - 31.) / 37.).collect::<Vec<_>>();
    let g = tape
        .backward_with_seed(&y, &Tensor::from_f64(seed.clone(), &ys).unwrap())
        .unwrap();
    let f = |x: &[f64], w: &[f64], b: &[f64]| {
        scatter(x, w, b, xs, ws, ys, &cfg)
            .iter()
            .zip(&seed)
            .map(|(a, b)| a * b)
            .sum::<f64>()
    };
    for (which, p, v) in [(0, &x, &xv), (1, &w, &wv), (2, &b, &bv)] {
        let grad = g.get(v).unwrap().unwrap().to_vec_f64().unwrap();
        for i in 0..p.len() {
            let mut plus = p.clone();
            let mut minus = p.clone();
            plus[i] += 1e-6;
            minus[i] -= 1e-6;
            let eval = |q: &[f64]| match which {
                0 => f(q, &w, &b),
                1 => f(&x, q, &b),
                _ => f(&x, &w, q),
            };
            assert!((grad[i] - (eval(&plus) - eval(&minus)) / 2e-6).abs() < 2e-8);
        }
    }
    let mut bad = cfg.clone();
    bad.max_elements = 32;
    assert!(ConvTransposePlan::new(&xs, &ws, &bad).is_err());
    bad = cfg.clone();
    bad.output_padding[0] = 2;
    assert!(ConvTransposePlan::new(&xs, &ws, &bad).is_err());
}

#[test]
fn rank_one_and_three_exact_overlap() {
    for (xs, ws, ys, x, w, expected) in [
        (
            vec![1, 1, 2],
            vec![1, 1, 2],
            vec![1, 1, 3],
            vec![1., 2.],
            vec![3., 4.],
            vec![3., 10., 8.],
        ),
        (
            vec![1, 1, 1, 1, 2],
            vec![1, 1, 1, 2, 2],
            vec![1, 1, 1, 2, 3],
            vec![1., 2.],
            vec![1., 2., 3., 4.],
            vec![1., 4., 4., 3., 10., 8.],
        ),
    ] {
        let mut tape = Tape::new();
        let xv = tape.variable(Tensor::from_f64(x, &xs).unwrap()).unwrap();
        let wv = tape.variable(Tensor::from_f64(w, &ws).unwrap()).unwrap();
        let y = conv_transpose(
            &mut tape,
            &xv,
            &wv,
            None,
            &ConvTransposeConfig::new(xs.len() - 2),
        )
        .unwrap();
        assert_eq!(tape.value(&y).unwrap().shape(), ys);
        assert_eq!(tape.value(&y).unwrap().to_vec_f64().unwrap(), expected);
    }
}
