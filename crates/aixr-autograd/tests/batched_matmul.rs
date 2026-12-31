use aixr_autograd::Tape;
use aixr_core::{DType, Error, Result, Tensor};

fn product(shape: &[usize]) -> usize {
    shape.iter().product()
}
fn tensor(values: &[f64], shape: &[usize], dtype: DType) -> Tensor {
    match dtype {
        DType::F32 => Tensor::from_f32(values.iter().map(|&v| v as f32).collect(), shape).unwrap(),
        DType::F64 => Tensor::from_f64(values.to_vec(), shape).unwrap(),
    }
}
fn values(n: usize, salt: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * 17 + salt * 7) % 37) as f64 - 18.) / 16.)
        .collect()
}
fn close(actual: &[f64], reference: &[f64], atol: f64) -> f64 {
    assert_eq!(actual.len(), reference.len());
    let mut largest = 0_f64;
    for (&a, &e) in actual.iter().zip(reference) {
        assert!(
            (a - e).abs() <= atol * (1. + e.abs()),
            "{a:.16e} != {e:.16e}"
        );
        largest = largest.max((a - e).abs());
    }
    largest
}
struct Case<'a> {
    a: &'a [usize],
    b: &'a [usize],
    batch: &'a [usize],
    m: usize,
    k: usize,
    n: usize,
    output: &'a [usize],
}
// This scalar reference uses explicitly declared expected batch dimensions,
// not graph inference, Tensor broadcasting, or core matrix products.
fn batch_index(mut flat: usize, batch: &[usize], operand: &[usize]) -> usize {
    let trailing = if operand.len() == 1 {
        &[][..]
    } else {
        &operand[..operand.len() - 2]
    };
    let mut stride = 1;
    let mut offset = 0;
    for j in (0..batch.len()).rev() {
        let coord = flat % batch[j];
        flat /= batch[j];
        if j + trailing.len() >= batch.len() {
            let dim = trailing[j + trailing.len() - batch.len()];
            if dim != 1 {
                offset += coord * stride;
            }
            stride *= dim;
        }
    }
    offset
}
fn oracle(c: &Case<'_>, a: &[f64], b: &[f64], g: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut y = vec![0.; product(c.output)];
    let mut da = vec![0.; a.len()];
    let mut db = vec![0.; b.len()];
    for batch in 0..product(c.batch) {
        let a0 = batch_index(batch, c.batch, c.a) * c.m * c.k;
        let b0 = batch_index(batch, c.batch, c.b) * c.k * c.n;
        let y0 = batch * c.m * c.n;
        for i in 0..c.m {
            for j in 0..c.n {
                let out = y0 + i * c.n + j;
                for p in 0..c.k {
                    let ai = a0 + i * c.k + p;
                    let bi = b0 + p * c.n + j;
                    y[out] += a[ai] * b[bi];
                    da[ai] += g[out] * b[bi];
                    db[bi] += g[out] * a[ai];
                }
            }
        }
    }
    (y, da, db)
}
fn objective(c: &Case<'_>, a: &[f64], b: &[f64], g: &[f64]) -> f64 {
    let (y, _, _) = oracle(c, a, b, g);
    y.iter().zip(g).map(|(y, g)| y * g).sum()
}
fn fd(x: &[f64], f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let mut p = x.to_vec();
    let mut out = Vec::with_capacity(x.len());
    for (i, &v) in x.iter().enumerate() {
        p[i] = v + 1e-5;
        let hi = f(&p);
        p[i] = v - 1e-5;
        let lo = f(&p);
        p[i] = v;
        out.push((hi - lo) / 2e-5);
    }
    out
}

#[test]
fn vectors_and_broadcasted_batches_match_independent_scalar_and_fd_in_three_dtypes() -> Result<()> {
    let cases = [
        Case {
            a: &[3],
            b: &[3],
            batch: &[],
            m: 1,
            k: 3,
            n: 1,
            output: &[],
        },
        Case {
            a: &[3],
            b: &[3, 2],
            batch: &[],
            m: 1,
            k: 3,
            n: 2,
            output: &[2],
        },
        Case {
            a: &[2, 3],
            b: &[3],
            batch: &[],
            m: 2,
            k: 3,
            n: 1,
            output: &[2],
        },
        Case {
            a: &[3],
            b: &[2, 1, 3, 4],
            batch: &[2, 1],
            m: 1,
            k: 3,
            n: 4,
            output: &[2, 1, 4],
        },
        Case {
            a: &[2, 1, 4, 3],
            b: &[3],
            batch: &[2, 1],
            m: 4,
            k: 3,
            n: 1,
            output: &[2, 1, 4],
        },
        Case {
            a: &[2, 1, 3, 4],
            b: &[1, 5, 4, 2],
            batch: &[2, 5],
            m: 3,
            k: 4,
            n: 2,
            output: &[2, 5, 3, 2],
        },
        Case {
            a: &[2, 3, 4],
            b: &[2, 4, 3],
            batch: &[2],
            m: 3,
            k: 4,
            n: 3,
            output: &[2, 3, 3],
        },
        Case {
            a: &[3, 4],
            b: &[2, 3, 4, 5],
            batch: &[2, 3],
            m: 3,
            k: 4,
            n: 5,
            output: &[2, 3, 3, 5],
        },
        Case {
            a: &[2, 3, 3, 4],
            b: &[4, 1],
            batch: &[2, 3],
            m: 3,
            k: 4,
            n: 1,
            output: &[2, 3, 3, 1],
        },
    ];
    let mut compared = 0;
    let mut err = 0_f64;
    for (ad, bd) in [
        (DType::F64, DType::F64),
        (DType::F32, DType::F32),
        (DType::F32, DType::F64),
    ] {
        let od = if ad == DType::F64 || bd == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        for (i, c) in cases.iter().enumerate() {
            let a = values(product(c.a), i + 1);
            let b = values(product(c.b), i + 13);
            let g = values(product(c.output), i + 23);
            let (y, da, db) = oracle(c, &a, &b, &g);
            let mut t = Tape::new();
            let av = t.variable(tensor(&a, c.a, ad))?;
            let bv = t.variable(tensor(&b, c.b, bd))?;
            let out = t.matmul(&av, &bv)?;
            assert_eq!(t.value(&out)?.shape(), c.output);
            assert_eq!(t.value(&out)?.dtype(), od);
            close(&t.value(&out)?.to_vec_f64()?, &y, 1e-12);
            let grads = t.backward_with_seed(&out, &tensor(&g, c.output, od))?;
            let ag = grads.get(&av)?.unwrap();
            let bg = grads.get(&bv)?.unwrap();
            assert_eq!(ag.shape(), c.a);
            assert_eq!(bg.shape(), c.b);
            assert_eq!(ag.dtype(), ad);
            assert_eq!(bg.dtype(), bd);
            let ag = ag.to_vec_f64()?;
            let bg = bg.to_vec_f64()?;
            // Inputs/seed are dyadic fixtures so these small products and
            // reductions are exactly representable even in F32.
            close(&ag, &da, 0.);
            close(&bg, &db, 0.);
            let afd = fd(&a, |x| objective(c, x, &b, &g));
            let bfd = fd(&b, |x| objective(c, &a, x, &g));
            err = err.max(close(&ag, &afd, 2e-8)).max(close(&bg, &bfd, 2e-8));
            compared += ag.len() + bg.len();
        }
    }
    println!("27 actual vector/batched matmul F32/F64/mixed workloads; {compared} exact analytic partials, independent central FD max abs {err:.3e}");
    Ok(())
}

#[test]
fn empty_output_or_contraction_returns_exact_shaped_zero_without_broadcast_materialization(
) -> Result<()> {
    let cases = [
        Case {
            a: &[0, 2, 3],
            b: &[1, 3, 4],
            batch: &[0],
            m: 2,
            k: 3,
            n: 4,
            output: &[0, 2, 4],
        },
        Case {
            a: &[2, 0, 3],
            b: &[3, 4],
            batch: &[2],
            m: 0,
            k: 3,
            n: 4,
            output: &[2, 0, 4],
        },
        Case {
            a: &[2, 3],
            b: &[3, 0],
            batch: &[],
            m: 2,
            k: 3,
            n: 0,
            output: &[2, 0],
        },
        Case {
            a: &[2, 1, 2, 0],
            b: &[1, 4, 0, 3],
            batch: &[2, 4],
            m: 2,
            k: 0,
            n: 3,
            output: &[2, 4, 2, 3],
        },
        Case {
            a: &[0],
            b: &[0],
            batch: &[],
            m: 1,
            k: 0,
            n: 1,
            output: &[],
        },
        Case {
            a: &[3],
            b: &[0, 3, 2],
            batch: &[0],
            m: 1,
            k: 3,
            n: 2,
            output: &[0, 2],
        },
    ];
    for c in cases {
        let mut t = Tape::new();
        let a = t.variable(Tensor::ones(c.a, DType::F32)?)?;
        let b = t.variable(Tensor::ones(c.b, DType::F64)?)?;
        let y = t.matmul(&a, &b)?;
        let actual = t.value(&y)?;
        assert_eq!(actual.shape(), c.output);
        assert!(actual.to_vec_f64()?.iter().all(|&x| x == 0.));
        let g = t.backward_with_seed(&y, &Tensor::ones(c.output, DType::F64)?)?;
        for (v, shape, dtype) in [(&a, c.a, DType::F32), (&b, c.b, DType::F64)] {
            let d = g.get(v)?.unwrap();
            assert_eq!(d.shape(), shape);
            assert_eq!(d.dtype(), dtype);
            assert_eq!(d.to_vec_f64()?, vec![0.; product(shape)]);
        }
    }
    Ok(())
}

#[test]
fn strided_vector_and_noncontiguous_batched_rhs_seed_and_aliased_parent() -> Result<()> {
    let mut t = Tape::new();
    let full = t.variable(tensor(&[1., 9., 2., 9., 3., 9.], &[6], DType::F64))?;
    let a = t.slice(&full, 0, 0, 6, 2)?;
    assert!(!t.value(&a)?.is_contiguous());
    let raw = t.variable(tensor(&values(12, 4), &[2, 2, 3], DType::F64))?;
    let b = t.transpose(&raw, 1, 2)?;
    assert!(!t.value(&b)?.is_contiguous());
    let y = t.matmul(&a, &b)?;
    let grad = tensor(&[1., 2., -3., 4.], &[2, 2], DType::F64).transpose(0, 1)?;
    assert!(!grad.is_contiguous());
    let c = Case {
        a: &[3],
        b: &[2, 3, 2],
        batch: &[2],
        m: 1,
        k: 3,
        n: 2,
        output: &[2, 2],
    };
    let (want, da, db) = oracle(
        &c,
        &[1., 2., 3.],
        &t.value(&b)?.to_vec_f64()?,
        &grad.to_vec_f64()?,
    );
    close(&t.value(&y)?.to_vec_f64()?, &want, 0.);
    let g = t.backward_with_seed(&y, &grad)?;
    close(&g.get(&a)?.unwrap().to_vec_f64()?, &da, 0.);
    close(&g.get(&b)?.unwrap().to_vec_f64()?, &db, 0.);
    close(
        &g.get(&full)?.unwrap().to_vec_f64()?,
        &[da[0], 0., da[1], 0., da[2], 0.],
        0.,
    );
    let expected_raw = tensor(&db, &[2, 3, 2], DType::F64).transpose(1, 2)?;
    close(
        &g.get(&raw)?.unwrap().to_vec_f64()?,
        &expected_raw.to_vec_f64()?,
        0.,
    );
    // A vector dot product with both dependency edges referring to one Var.
    let same = t.matmul(&a, &a)?;
    let g = t.backward(&same)?;
    close(
        &g.get(&full)?.unwrap().to_vec_f64()?,
        &[2., 0., 4., 0., 6., 0.],
        0.,
    );
    Ok(())
}

#[test]
fn invalid_shapes_do_not_mutate_tape_and_constant_operand_needs_no_gradient() -> Result<()> {
    let mut t = Tape::new();
    let scalar = t.variable(tensor(&[1.], &[], DType::F64))?;
    let a = t.variable(Tensor::ones(&[3, 2, 4], DType::F64)?)?;
    let b = t.constant(Tensor::ones(&[1, 4, 3], DType::F64)?)?;
    let mismatch = t.variable(Tensor::ones(&[2, 4, 3], DType::F64)?)?;
    let inner = t.variable(Tensor::ones(&[3, 5, 3], DType::F64)?)?;
    let count = t.len();
    for (x, y) in [(&scalar, &a), (&a, &scalar), (&a, &mismatch), (&a, &inner)] {
        assert!(matches!(t.matmul(x, y), Err(Error::Shape(_))));
        assert_eq!(t.len(), count);
    }
    let y = t.matmul(&a, &b)?;
    let g = t.backward_with_seed(&y, &Tensor::ones(&[3, 2, 3], DType::F64)?)?;
    assert_eq!(g.get(&a)?.unwrap().to_vec_f64()?, vec![3.; 24]);
    assert!(g.get(&b)?.is_none());
    Ok(())
}
