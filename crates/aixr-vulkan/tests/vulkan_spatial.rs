//! Actual native Vulkan NCHW direct convolution and pooling conformance.
use aixr_core::{ops, Tensor};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, Conv2dOptions, Error, Pool2dOptions, PoolKind,
    SpatialWorkLimit, VulkanBackend,
};
fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let dev = &devices[index];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, dev.uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "native adapter {} {:?} uuid={:02x?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().uuid
    );
    gpu
}
fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + seed * 29) % 127) as f32 - 63.) / 32.)
        .collect()
}
fn extent(n: usize, k: usize, s: usize, d: usize, p: [usize; 2]) -> usize {
    let effective = 1 + (k - 1) * d;
    let padded = n + p[0] + p[1];
    if padded < effective {
        0
    } else {
        1 + (padded - effective) / s
    }
}
fn conv_ref(
    a: &[f32],
    w: &[f32],
    a_shape: [usize; 4],
    w_shape: [usize; 4],
    bias: Option<&[f32]>,
    o: Conv2dOptions,
) -> (Vec<f64>, [usize; 4]) {
    let [n, c, h, width] = a_shape;
    let [co, gi, kh, kw] = w_shape;
    let oh = extent(h, kh, o.stride[0], o.dilation[0], o.padding[0]);
    let ow = extent(width, kw, o.stride[1], o.dilation[1], o.padding[1]);
    let mut out = Vec::new();
    // Independent signed-coordinate and channel mapping oracle, test-only.
    for batch in 0..n {
        for oc in 0..co {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = 0.;
                    for ic in 0..c {
                        let start = (batch * c + ic) * h * width;
                        let plane = &a[start..start + h * width];
                        if ic / gi != oc / (co / o.groups) {
                            continue;
                        }
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let y = (oy * o.stride[0] + ky * o.dilation[0]) as i64
                                    - o.padding[0][0] as i64;
                                let x = (ox * o.stride[1] + kx * o.dilation[1]) as i64
                                    - o.padding[1][0] as i64;
                                if (0..h as i64).contains(&y) && (0..width as i64).contains(&x) {
                                    sum += f64::from(plane[y as usize * width + x as usize])
                                        * f64::from(w[((oc * gi + ic % gi) * kh + ky) * kw + kx]);
                                }
                            }
                        }
                    }
                    if let Some(b) = bias {
                        sum += f64::from(b[oc]);
                    }
                    out.push(sum);
                }
            }
        }
    }
    (out, [n, co, oh, ow])
}
fn pool_ref(
    a: &[f32],
    shape: [usize; 4],
    o: Pool2dOptions,
    kind: PoolKind,
) -> (Vec<f64>, [usize; 4]) {
    let [n, c, h, w] = shape;
    let oh = extent(h, o.kernel[0], o.stride[0], o.dilation[0], o.padding[0]);
    let ow = extent(w, o.kernel[1], o.stride[1], o.dilation[1], o.padding[1]);
    let mut out = vec![];
    for plane in a.chunks(h * w) {
        for y in 0..oh {
            for x in 0..ow {
                let mut v = vec![];
                for ky in 0..o.kernel[0] {
                    for kx in 0..o.kernel[1] {
                        let sy =
                            (y * o.stride[0] + ky * o.dilation[0]) as i64 - o.padding[0][0] as i64;
                        let sx =
                            (x * o.stride[1] + kx * o.dilation[1]) as i64 - o.padding[1][0] as i64;
                        if (0..h as i64).contains(&sy) && (0..w as i64).contains(&sx) {
                            v.push(f64::from(plane[sy as usize * w + sx as usize]));
                        }
                    }
                }
                out.push(match kind {
                    PoolKind::Maximum => v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
                    PoolKind::Average => {
                        v.iter().sum::<f64>()
                            / if o.count_include_pad {
                                (o.kernel[0] * o.kernel[1]) as f64
                            } else {
                                v.len() as f64
                            }
                    }
                });
            }
        }
    }
    (out, [n, c, oh, ow])
}
fn near(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan());
        } else if e.is_infinite() {
            assert_eq!(f64::from(a), e);
        } else {
            assert!(
                (f64::from(a) - e).abs() <= 2e-5 + 3e-6 * e.abs(),
                "index {i}: {a} vs {e}"
            );
        }
    }
}
fn same(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "expected NaN at {i}");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "index {i}: {a} vs {e}");
        }
    }
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn convolution_grouped_dilated_strided_asymmetric_matches_core_and_f64() {
    let gpu = backend();
    for (a_shape, w_shape, options, with_bias) in [
        ([1, 1, 4, 5], [1, 1, 2, 3], Conv2dOptions::default(), false),
        (
            [2, 4, 5, 7],
            [6, 2, 3, 2],
            Conv2dOptions {
                groups: 2,
                stride: [2, 1],
                dilation: [1, 2],
                padding: [[1, 2], [2, 0]],
            },
            true,
        ),
        (
            [1, 3, 7, 5],
            [6, 1, 2, 3],
            Conv2dOptions {
                groups: 3,
                stride: [1, 2],
                dilation: [2, 1],
                padding: [[0, 2], [1, 3]],
            },
            true,
        ),
        ([2, 2, 3, 4], [3, 2, 1, 1], Conv2dOptions::default(), true),
    ] {
        let a = data(a_shape.iter().product(), 1);
        let w = data(w_shape.iter().product(), 2);
        let b = data(w_shape[0], 3);
        let ag = gpu.upload(&a).unwrap();
        let wg = gpu.upload(&w).unwrap();
        let bg = if with_bias {
            Some(gpu.upload(&b).unwrap())
        } else {
            None
        };
        let (out, shape) = gpu
            .conv2d_buffers(
                &ag,
                &wg,
                a_shape,
                w_shape,
                bg.as_ref(),
                options,
                SpatialWorkLimit::DEFAULT,
            )
            .unwrap();
        let actual = gpu.download(&out).unwrap();
        let (expected, expect_shape) = conv_ref(
            &a,
            &w,
            a_shape,
            w_shape,
            if with_bias { Some(&b) } else { None },
            options,
        );
        assert_eq!(shape, expect_shape);
        near(&actual, &expected);
        let cpu_a = Tensor::from_f32(a, &a_shape).unwrap();
        let cpu_w = Tensor::from_f32(w, &w_shape).unwrap();
        let cpu_b = if with_bias {
            Some(Tensor::from_f32(b, &[w_shape[0]]).unwrap())
        } else {
            None
        };
        let cpu = ops::conv2d(&cpu_a, &cpu_w, cpu_b.as_ref(), options).unwrap();
        assert_eq!(cpu.shape(), shape);
        same(&actual, &cpu.to_vec_f32().unwrap());
    }
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn pooling_varied_windows_matches_core_and_f64() {
    let gpu = backend();
    for (shape, options) in [
        ([2, 3, 5, 7], Pool2dOptions::default()),
        (
            [1, 2, 3, 5],
            Pool2dOptions {
                kernel: [2, 3],
                stride: [1, 2],
                dilation: [2, 1],
                padding: [[3, 2], [1, 4]],
                count_include_pad: false,
            },
        ),
        (
            [2, 1, 5, 3],
            Pool2dOptions {
                kernel: [3, 2],
                stride: [2, 1],
                dilation: [1, 2],
                padding: [[2, 1], [1, 3]],
                count_include_pad: true,
            },
        ),
        (
            [1, 1, 2, 3],
            Pool2dOptions {
                kernel: [1, 1],
                stride: [1, 1],
                dilation: [1, 1],
                padding: [[0, 0], [0, 0]],
                count_include_pad: false,
            },
        ),
    ] {
        let a = data(shape.iter().product(), 4);
        let ag = gpu.upload(&a).unwrap();
        let cpu_a = Tensor::from_f32(a.clone(), &shape).unwrap();
        for kind in [PoolKind::Maximum, PoolKind::Average] {
            let (out, out_shape) = gpu
                .pool2d_buffer(&ag, shape, options, kind, SpatialWorkLimit::DEFAULT)
                .unwrap();
            let actual = gpu.download(&out).unwrap();
            let (expected, expect_shape) = pool_ref(&a, shape, options, kind);
            assert_eq!(out_shape, expect_shape);
            near(&actual, &expected);
            let cpu = match kind {
                PoolKind::Maximum => ops::max_pool2d(&cpu_a, options),
                PoolKind::Average => ops::avg_pool2d(&cpu_a, options),
            }
            .unwrap();
            assert_eq!(cpu.shape(), out_shape);
            same(&actual, &cpu.to_vec_f32().unwrap());
        }
    }
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn padding_omits_nonfinite_weights_and_special_values_match() {
    let gpu = backend();
    let input = gpu.upload(&[3.]).unwrap();
    let mut w = [f32::NAN; 9];
    w[4] = 2.;
    let weights = gpu.upload(&w).unwrap();
    let options = Conv2dOptions {
        padding: [[1, 1], [1, 1]],
        ..Default::default()
    };
    let (out, shape) = gpu
        .conv2d_buffers(
            &input,
            &weights,
            [1, 1, 1, 1],
            [1, 1, 3, 3],
            None,
            options,
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    assert_eq!(shape, [1, 1, 1, 1]);
    assert_eq!(gpu.download(&out).unwrap(), [6.]);
    let a = [
        0.,
        1.,
        -1.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
    ];
    let b = [f32::INFINITY];
    let ga = gpu.upload(&a).unwrap();
    let gb = gpu.upload(&b).unwrap();
    let (result, _) = gpu
        .conv2d_buffers(
            &ga,
            &gb,
            [1, 1, 1, 7],
            [1, 1, 1, 1],
            None,
            Conv2dOptions::default(),
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    let cpu = ops::conv2d(
        &Tensor::from_f32(a.to_vec(), &[1, 1, 1, 7]).unwrap(),
        &Tensor::from_f32(b.to_vec(), &[1, 1, 1, 1]).unwrap(),
        None,
        Conv2dOptions::default(),
    )
    .unwrap();
    same(&gpu.download(&result).unwrap(), &cpu.to_vec_f32().unwrap());

    let p = [
        -0.,
        0.,
        f32::from_bits(1),
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    let gp = gpu.upload(&p).unwrap();
    let cpu_p = Tensor::from_f32(p.to_vec(), &[1, 1, 1, 6]).unwrap();
    let po = Pool2dOptions {
        kernel: [1, 2],
        stride: [1, 1],
        padding: [[0, 0], [1, 1]],
        ..Default::default()
    };
    for kind in [PoolKind::Maximum, PoolKind::Average] {
        let (out, _) = gpu
            .pool2d_buffer(&gp, [1, 1, 1, 6], po, kind, SpatialWorkLimit::DEFAULT)
            .unwrap();
        let cpu = match kind {
            PoolKind::Maximum => ops::max_pool2d(&cpu_p, po),
            PoolKind::Average => ops::avg_pool2d(&cpu_p, po),
        }
        .unwrap();
        same(&gpu.download(&out).unwrap(), &cpu.to_vec_f32().unwrap());
    }
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn empty_padded_windows_and_bounds_validation() {
    let gpu = backend();
    let empty = gpu.upload(&[]).unwrap();
    let huge = Pool2dOptions {
        kernel: [1025, 1025],
        stride: [1, 1],
        dilation: [1, 1],
        padding: [[1025, 0], [1025, 0]],
        count_include_pad: true,
    };
    assert!(matches!(
        gpu.pool2d_buffer(
            &empty,
            [1, 1, 0, 0],
            huge,
            PoolKind::Average,
            SpatialWorkLimit { max_taps: u64::MAX }
        ),
        Err(Error::Limit {
            name: "spatial taps per output",
            ..
        })
    ));
    let weights = gpu.upload(&[f32::NAN]).unwrap();
    let bias = gpu.upload(&[5.]).unwrap();
    let opts = Conv2dOptions {
        padding: [[1, 1], [1, 1]],
        ..Default::default()
    };
    let (out, shape) = gpu
        .conv2d_buffers(
            &empty,
            &weights,
            [1, 1, 0, 0],
            [1, 1, 1, 1],
            Some(&bias),
            opts,
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    assert_eq!(shape, [1, 1, 2, 2]);
    assert_eq!(gpu.download(&out).unwrap(), [5.; 4]);
    let po = Pool2dOptions {
        kernel: [1, 1],
        stride: [1, 1],
        padding: [[1, 1], [1, 1]],
        ..Default::default()
    };
    let (out, shape) = gpu
        .pool2d_buffer(
            &empty,
            [1, 1, 0, 0],
            po,
            PoolKind::Maximum,
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    assert_eq!(shape, [1, 1, 2, 2]);
    assert_eq!(gpu.download(&out).unwrap(), [f32::NEG_INFINITY; 4]);
    let (out, _) = gpu
        .pool2d_buffer(
            &empty,
            [1, 1, 0, 0],
            po,
            PoolKind::Average,
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    assert!(gpu.download(&out).unwrap().iter().all(|v| v.is_nan()));
    let (out, _) = gpu
        .pool2d_buffer(
            &empty,
            [1, 1, 0, 0],
            Pool2dOptions {
                count_include_pad: true,
                ..po
            },
            PoolKind::Average,
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    assert_eq!(gpu.download(&out).unwrap(), [0.; 4]);
    let before = gpu.stats();
    let (out, shape) = gpu
        .conv2d_buffers(
            &empty,
            &weights,
            [0, 1, 3, 3],
            [1, 1, 1, 1],
            None,
            Conv2dOptions::default(),
            SpatialWorkLimit { max_taps: 0 },
        )
        .unwrap();
    assert_eq!(shape, [0, 1, 3, 3]);
    assert!(out.is_empty());
    let (out, shape) = gpu
        .pool2d_buffer(
            &empty,
            [1, 0, 3, 3],
            po,
            PoolKind::Average,
            SpatialWorkLimit { max_taps: 0 },
        )
        .unwrap();
    assert_eq!(shape, [1, 0, 5, 5]);
    assert!(out.is_empty());
    assert_eq!(gpu.stats().dispatches, before.dispatches);
    assert!(matches!(
        gpu.conv2d_buffers(
            &empty,
            &weights,
            [1, 1, 0, 0],
            [1, 1, 1, 1],
            None,
            opts,
            SpatialWorkLimit { max_taps: 3 }
        ),
        Err(Error::Limit {
            name: "spatial tap budget",
            ..
        })
    ));
    assert!(matches!(
        gpu.pool2d_buffer(
            &empty,
            [1, 1, 0, 0],
            po,
            PoolKind::Maximum,
            SpatialWorkLimit { max_taps: 3 }
        ),
        Err(Error::Limit {
            name: "spatial tap budget",
            ..
        })
    ));
    assert!(matches!(
        gpu.conv2d_buffers(
            &empty,
            &weights,
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            None,
            opts,
            SpatialWorkLimit::DEFAULT
        ),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.pool2d_buffer(
            &empty,
            [1, 1, 0, 0],
            Pool2dOptions {
                stride: [0, 1],
                ..po
            },
            PoolKind::Maximum,
            SpatialWorkLimit::DEFAULT
        ),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.conv2d_buffers(
            &empty,
            &weights,
            [1, 1, 0, 0],
            [1, 1, 1, 1],
            None,
            Conv2dOptions { groups: 2, ..opts },
            SpatialWorkLimit::DEFAULT
        ),
        Err(Error::InvalidShape(_))
    ));
    let other = backend();
    assert!(matches!(
        other.pool2d_buffer(
            &empty,
            [1, 1, 0, 0],
            po,
            PoolKind::Average,
            SpatialWorkLimit::DEFAULT
        ),
        Err(Error::ForeignBuffer)
    ));
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn resident_conv_pool_chain_measured_no_intermediate_readback() {
    let gpu = backend();
    let a = gpu.upload(&[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
    let w = gpu.upload(&[1., 0., 0., 1.]).unwrap();
    let before = gpu.stats();
    let (conv, shape) = gpu
        .conv2d_buffers(
            &a,
            &w,
            [1, 1, 3, 3],
            [1, 1, 2, 2],
            None,
            Conv2dOptions::default(),
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    assert_eq!(shape, [1, 1, 2, 2]);
    let (pool, shape) = gpu
        .pool2d_buffer(
            &conv,
            shape,
            Pool2dOptions::default(),
            PoolKind::Average,
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    assert_eq!(shape, [1, 1, 1, 1]);
    let after = gpu.stats();
    assert_eq!(after.dispatches - before.dispatches, 2);
    assert_eq!(
        after.parameter_upload_bytes - before.parameter_upload_bytes,
        144
    );
    assert_eq!(after.download_bytes, before.download_bytes);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(gpu.download(&pool).unwrap(), [10.]);
    eprintln!("conv/pool resident before={before:?} after={after:?}");
}

#[test]
#[ignore = "actual native software Vulkan"]
fn actual_implicit_gemm_grouped_depthwise_tiles() {
    let gpu = backend();
    let mut checked = 0usize;
    let mut cases = 0usize;
    for (n, ci, co, groups, h, w, kh, kw) in [
        (1, 1, 1, 1, 1, 1, 1, 1),
        (2, 4, 6, 2, 7, 9, 3, 2),
        (1, 5, 10, 5, 8, 11, 3, 3),
        (2, 8, 16, 8, 5, 7, 1, 3),
        (1, 3, 13, 1, 6, 5, 2, 3),
        (1, 9, 9, 3, 3, 4, 5, 2),
        (0, 4, 4, 2, 5, 7, 3, 3),
        (1, 4, 4, 4, 0, 4, 1, 1),
    ] {
        let a_shape = [n, ci, h, w];
        let w_shape = [co, ci / groups, kh, kw];
        let a = data(a_shape.iter().product(), cases + 7);
        let weight = data(w_shape.iter().product(), cases + 11);
        let bias = data(co, 13);
        let ra = gpu.upload(&a).unwrap();
        let rw = gpu.upload(&weight).unwrap();
        let rb = gpu.upload(&bias).unwrap();
        for (stride, dilation, padding) in [
            ([1, 1], [1, 1], [[0, 0], [0, 0]]),
            ([2, 1], [1, 2], [[1, 2], [2, 0]]),
            ([1, 2], [2, 1], [[2, 1], [0, 1]]),
        ] {
            let opt = Conv2dOptions {
                groups,
                stride,
                dilation,
                padding,
            };
            for with_bias in [false, true] {
                let expected = conv_ref(
                    &a,
                    &weight,
                    a_shape,
                    w_shape,
                    with_bias.then_some(bias.as_slice()),
                    opt,
                );
                let bb = with_bias.then_some(&rb);
                let before = gpu.stats();
                let (output, shape) = gpu
                    .conv2d_implicit_gemm_buffers(
                        &ra,
                        &rw,
                        a_shape,
                        w_shape,
                        bb,
                        opt,
                        SpatialWorkLimit::DEFAULT,
                    )
                    .unwrap();
                let after = gpu.stats();
                assert_eq!(shape, expected.1);
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                assert_eq!(after.download_bytes, before.download_bytes);
                assert_eq!(
                    after.dispatches - before.dispatches,
                    u64::from(!expected.0.is_empty())
                );
                let direct = gpu
                    .conv2d_buffers(
                        &ra,
                        &rw,
                        a_shape,
                        w_shape,
                        bb,
                        opt,
                        SpatialWorkLimit::DEFAULT,
                    )
                    .unwrap()
                    .0;
                let actual = gpu.download(&output).unwrap();
                let native = gpu.download(&direct).unwrap();
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    native.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                for (x, y) in actual.iter().zip(expected.0) {
                    assert!((f64::from(*x) - y).abs() < 1e-4 + 1e-5 * y.abs());
                    checked += 1;
                }
                cases += 1;
            }
        }
    }
    println!("actual native implicit GEMM: {cases} grouped/depthwise cases, {checked} F64 and bit-exact direct comparisons, no im2col storage");
}

#[test]
#[ignore = "actual native software Vulkan"]
fn actual_implicit_gemm_skips_invalid_padding_nan_weight() {
    let gpu = backend();
    let a = gpu.upload(&[2.]).unwrap();
    let w = gpu
        .upload(&[
            f32::NAN,
            f32::INFINITY,
            -3.,
            f32::NAN,
            4.,
            f32::INFINITY,
            f32::NAN,
            0.,
            f32::NAN,
        ])
        .unwrap();
    let opt = Conv2dOptions {
        groups: 1,
        stride: [1, 1],
        dilation: [1, 1],
        padding: [[1, 1], [1, 1]],
    };
    let (out, _) = gpu
        .conv2d_implicit_gemm_buffers(
            &a,
            &w,
            [1, 1, 1, 1],
            [1, 1, 3, 3],
            None,
            opt,
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
    assert_eq!(gpu.download(&out).unwrap(), vec![8.]);
}
