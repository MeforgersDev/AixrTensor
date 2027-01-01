//! Real shaderFloat64 execution and independent f64 scalar arithmetic.
use aixr_vulkan::*;
fn gpu() -> VulkanBackend {
    let info = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .expect("software GPU required");
    VulkanBackend::new_expected_uuid(info.index, info.uuid, AdapterPolicy::AnyVulkan).unwrap()
}
fn up(b: &VulkanBackend, shape: &[usize], x: &[f64]) -> GpuTypedTensor {
    let bits = x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    b.upload_typed(TypedHostData::F64Bits(&bits), shape)
        .unwrap()
}
fn down(b: &VulkanBackend, x: &GpuTypedTensor) -> Vec<f64> {
    match b.download_typed(x).unwrap() {
        TypedValues::F64Bits(bits) => bits.into_iter().map(f64::from_bits).collect(),
        _ => panic!("native F64 values"),
    }
}
fn equal(got: f64, want: f64) {
    assert!(
        got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
        "{got:?} ({:016x}) != {want:?} ({:016x})",
        got.to_bits(),
        want.to_bits()
    );
}
fn extreme(a: f64, b: f64, min: bool) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if if min {
        a < b || (a == b && a.is_sign_negative())
    } else {
        a > b || (a == b && !a.is_sign_negative())
    } {
        a
    } else {
        b
    }
}
fn supported(b: &VulkanBackend) -> bool {
    b.info().shader_float64 && b.info().shader_int64
}
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_f64_ieee_arithmetic_broadcast_and_capability() {
    let b = gpu();
    let before = b.stats();
    if !supported(&b) {
        assert!(b
            .validate_typed_f64_binary(&[2], &[2], BinaryOp::Add)
            .is_err());
        assert_eq!(b.stats(), before);
        println!("native F64 unavailable: explicit no-traffic rejection");
        return;
    }
    let domain = [
        -0.,
        0.,
        1.,
        -1.,
        2.,
        -2.,
        f64::MIN_POSITIVE,
        f64::MAX,
        -f64::MAX,
        f64::from_bits(1),
        f64::from_bits(0x8000000000000001),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8000012345678),
        f64::from_bits(0xfff0000000000001),
        9007199254740994.0,
    ];
    let a = up(&b, &[domain.len(), 1], &domain);
    let c = up(&b, &[1, domain.len()], &domain);
    let mut count = 0;
    let stats = b.stats();
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Minimum,
        BinaryOp::Maximum,
    ] {
        let out = b.typed_f64_binary(op, &a, &c).unwrap();
        assert_eq!(out.shape(), [domain.len(), domain.len()]);
        let actual = down(&b, &out);
        for (i, &x) in domain.iter().enumerate() {
            for (j, &y) in domain.iter().enumerate() {
                let expected = match op {
                    BinaryOp::Add => x + y,
                    BinaryOp::Sub => x - y,
                    BinaryOp::Mul => x * y,
                    BinaryOp::Div => x / y,
                    BinaryOp::Minimum => extreme(x, y, true),
                    BinaryOp::Maximum => extreme(x, y, false),
                    _ => unreachable!(),
                };
                equal(actual[i * domain.len() + j], expected);
                count += 1;
            }
        }
    }
    assert_eq!(b.stats().tensor_upload_bytes, stats.tensor_upload_bytes); // only parameter metadata
    for op in [UnaryOp::Neg, UnaryOp::Abs, UnaryOp::Relu, UnaryOp::Sqrt] {
        let out = b.typed_f64_unary(op, &a).unwrap();
        let values = down(&b, &out);
        for (&x, &v) in domain.iter().zip(&values) {
            let expected = match op {
                UnaryOp::Neg => -x,
                UnaryOp::Abs => x.abs(),
                UnaryOp::Relu => extreme(x, 0., false),
                UnaryOp::Sqrt => x.sqrt(),
                _ => unreachable!(),
            };
            equal(v, expected);
            count += 1;
        }
    }
    let before = b.stats();
    assert!(b.typed_f64_binary(BinaryOp::Equal, &a, &c).is_err());
    assert_eq!(b.stats(), before);
    let other = gpu();
    let foreign = up(&other, &[1], [2.].as_slice());
    assert!(b.typed_f64_binary(BinaryOp::Add, &a, &foreign).is_err());
    assert_eq!(before, b.stats());
    println!("native F64 IEEE binary+unary: {count} exact finite/signed-zero or matching NaN-category scalar checks, broadcast direct native no tensor upload");
}
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_f64_ordered_reductions_axis_and_empty_contract() {
    let b = gpu();
    if !supported(&b) {
        return;
    }
    let shape = [3, 4, 5];
    let data = (0..60)
        .map(|i| ((i * 17 % 31) as f64 - 15.) / 8.)
        .collect::<Vec<_>>();
    let x = up(&b, &shape, &data);
    let mut checked = 0;
    for mask in 1..8 {
        let axes = (0..3).filter(|i| mask & (1 << i) != 0).collect::<Vec<_>>();
        for keep in [false, true] {
            let outshape = shape
                .iter()
                .enumerate()
                .filter_map(|(i, &n)| {
                    if axes.contains(&i) {
                        keep.then_some(1)
                    } else {
                        Some(n)
                    }
                })
                .collect::<Vec<_>>();
            let num = outshape.iter().product();
            let mut groups = vec![Vec::new(); num];
            for (i, &v) in data.iter().enumerate() {
                let coords = [i / 20, i / 5 % 4, i % 5];
                let mut dest = 0;
                for a in 0..3 {
                    if !axes.contains(&a) {
                        dest = dest * shape[a] + coords[a];
                    }
                }
                groups[dest].push(v);
            }
            for op in [
                RowReduction::Sum,
                RowReduction::Mean,
                RowReduction::Min,
                RowReduction::Max,
            ] {
                let native = b
                    .typed_f64_reduce(&x, &axes, keep, op, Default::default())
                    .unwrap();
                assert_eq!(native.shape(), outshape);
                for (got, g) in down(&b, &native).into_iter().zip(&groups) {
                    let expected = match op {
                        RowReduction::Sum => g.iter().fold(0., |s, &v| s + v),
                        RowReduction::Mean => g.iter().fold(0., |s, &v| s + v) / g.len() as f64,
                        RowReduction::Min => {
                            g.iter().fold(f64::INFINITY, |s, &v| extreme(s, v, true))
                        }
                        RowReduction::Max => g
                            .iter()
                            .fold(f64::NEG_INFINITY, |s, &v| extreme(s, v, false)),
                        _ => unreachable!(),
                    };
                    equal(got, expected);
                    checked += 1;
                }
            }
        }
    }
    let edge = up(
        &b,
        &[3, 3],
        &[
            1e16,
            1.,
            -1e16,
            -0.,
            0.,
            -0.,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.,
        ],
    );
    let sums = down(
        &b,
        &b.typed_f64_reduce(&edge, &[1], false, RowReduction::Sum, Default::default())
            .unwrap(),
    );
    equal(sums[0], 0.);
    equal(sums[1], 0.);
    equal(sums[2], f64::NAN);
    let empty = up(&b, &[2, 0], &[]);
    assert_eq!(
        down(
            &b,
            &b.typed_f64_reduce(&empty, &[1], false, RowReduction::Sum, Default::default())
                .unwrap()
        ),
        vec![0.; 2]
    );
    assert!(down(
        &b,
        &b.typed_f64_reduce(&empty, &[1], false, RowReduction::Mean, Default::default())
            .unwrap()
    )
    .iter()
    .all(|v| v.is_nan()));
    let before = b.stats();
    assert!(b
        .typed_f64_reduce(&empty, &[1], false, RowReduction::Min, Default::default())
        .is_err());
    assert!(b
        .typed_f64_reduce(&x, &[1, 1], false, RowReduction::Sum, Default::default())
        .is_err());
    assert!(b
        .typed_f64_reduce(
            &x,
            &[0, 1, 2],
            false,
            RowReduction::Sum,
            TypedReductionLimits {
                max_terms_per_lane: 59,
                max_total_terms: 100
            }
        )
        .is_err());
    assert_eq!(b.stats(), before);
    println!("native F64 arbitrary-axis ordered reductions {checked} exact independent values + cancellation/IEEE/empty and pretraffic caps");
}
#[test]
#[ignore = "actual Vulkan ICD"]
fn native_f64_matmul_batched_broadcast_and_vector_geometry() {
    let b = gpu();
    if !supported(&b) {
        return;
    }
    let mut checked = 0;
    let mut max = 0f64;
    for (batch, m, k, n) in [
        (1, 1, 1, 1),
        (2, 3, 7, 5),
        (3, 5, 17, 9),
        (2, 8, 0, 5),
        (4, 9, 33, 7),
    ] {
        let a = (0..batch * m * k)
            .map(|i| ((i * 17 % 101) as f64 - 50.) / 16.)
            .collect::<Vec<_>>();
        let z = (0..k * n)
            .map(|i| ((i * 11 % 79) as f64 - 39.) / 32.)
            .collect::<Vec<_>>();
        let aa = up(&b, &[batch, m, k], &a);
        let zz = up(&b, &[k, n], &z);
        let before = b.stats();
        let out = b
            .typed_f64_matmul(&aa, &zz, TypedReductionLimits::default())
            .unwrap();
        assert_eq!(b.stats().tensor_upload_bytes, before.tensor_upload_bytes);
        assert_eq!(out.shape(), [batch, m, n]);
        let got = down(&b, &out);
        for bi in 0..batch {
            for row in 0..m {
                for col in 0..n {
                    let expected = (0..k).fold(0., |sum, p| {
                        sum + a[(bi * m + row) * k + p] * z[p * n + col]
                    });
                    let v = got[(bi * m + row) * n + col];
                    equal(v, expected);
                    max = max.max((v - expected).abs());
                    checked += 1;
                }
            }
        }
    }
    let a = up(&b, &[3], &[1e9, 1., -1e9]);
    let z = up(&b, &[3], &[1e9, 1., 1e9]);
    let scalar = b.typed_f64_matmul(&a, &z, Default::default()).unwrap();
    assert!(scalar.shape().is_empty());
    equal(down(&b, &scalar)[0], 0.);
    let before = b.stats();
    assert!(b
        .typed_f64_matmul(
            &a,
            &z,
            TypedReductionLimits {
                max_terms_per_lane: 2,
                max_total_terms: 10
            }
        )
        .is_err());
    assert_eq!(b.stats(), before);
    println!("native F64 ordered batch matmul {checked} exact scalars max_abs={max}, scalar dot and empty K checked");
}

#[test]
#[ignore = "actual Vulkan ICD"]
fn native_f64_transcendentals_against_rust() {
    let b = gpu();
    if !supported(&b) {
        return;
    }
    let mut xs = vec![
        -0.,
        0.,
        -1.,
        1.,
        -0.000000001,
        0.000000001,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MAX,
        -f64::MAX,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        709.7,
        709.78,
        709.782712893384,
        710.,
        -745.13,
        -745.2,
        -744.,
        -708.4,
    ];
    xs.extend((-1000..=1000).map(|i| i as f64 / 13.));
    xs.extend(
        (1..2047)
            .step_by(11)
            .map(|e| f64::from_bits((e as u64) << 52)),
    );
    let a = up(&b, &[xs.len()], &xs);
    let mut count = 0;
    let mut max = 0.0f64;
    for op in [
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Tanh,
        UnaryOp::Sigmoid,
        UnaryOp::Silu,
    ] {
        let before = b.stats();
        let out = b.typed_f64_unary(op, &a).unwrap();
        assert_eq!(b.stats().download_bytes, before.download_bytes);
        let vs = down(&b, &out);
        for (&x, &v) in xs.iter().zip(&vs) {
            let sig = if x >= 0. {
                1. / (1. + (-x).exp())
            } else {
                let t = x.exp();
                t / (1. + t)
            };
            let want = match op {
                UnaryOp::Exp => x.exp(),
                UnaryOp::Log => x.ln(),
                UnaryOp::Tanh => x.tanh(),
                UnaryOp::Sigmoid => sig,
                UnaryOp::Silu => x * sig,
                _ => unreachable!(),
            };
            if want.is_nan() || want.is_infinite() || want == 0. {
                equal(v, want);
            } else {
                let error = (v - want).abs();
                let rel = error / want.abs();
                // Subnormal results may differ by one least representable bit.
                let tol = (6e-14 * want.abs()).max(f64::from_bits(1));
                assert!(
                    error <= tol,
                    "{op:?}({x:e}) = {v:e}, expected {want:e}, relative error {rel:e}"
                );
                if want.is_normal() {
                    max = max.max(rel);
                }
            }
            count += 1;
        }
    }
    println!("Native F64 elementary functions: {count} independent scalar checks, max normal relative error {max:e}");
}
