//! Same ONNX Conv bytes and values passed to an independent official ORT runner
//! and the native implicit GEMM dispatch, without linking ORT into Aixr.
use aixr_vulkan::*;
use std::process::Command;
type Enc = Vec<u8>;
fn var(mut n: u64) -> Enc {
    let mut v = vec![];
    while n >= 128 {
        v.push((n as u8) | 128);
        n >>= 7;
    }
    v.push(n as u8);
    v
}
fn int(f: u32, n: usize) -> Enc {
    let mut v = var(u64::from(f) << 3);
    v.extend(var(n as u64));
    v
}
fn bytes(f: u32, b: &[u8]) -> Enc {
    let mut v = var((u64::from(f) << 3) | 2);
    v.extend(var(b.len() as u64));
    v.extend(b);
    v
}
fn msg(f: u32, v: Vec<Enc>) -> Enc {
    bytes(f, &v.concat())
}
fn s(f: u32, v: &str) -> Enc {
    bytes(f, v.as_bytes())
}
fn value(f: u32, name: &str, shape: &[usize]) -> Enc {
    msg(
        f,
        vec![
            s(1, name),
            msg(
                2,
                vec![msg(
                    1,
                    vec![
                        int(1, 1),
                        msg(2, shape.iter().map(|&n| msg(1, vec![int(1, n)])).collect()),
                    ],
                )],
            ),
        ],
    )
}
fn attr(name: &str, v: usize) -> Enc {
    msg(5, vec![s(1, name), int(20, 2), int(3, v)])
}
fn attrs(name: &str, vs: &[usize]) -> Enc {
    msg(
        5,
        vec![
            s(1, name),
            int(20, 7),
            bytes(
                8,
                &vs.iter().flat_map(|&n| var(n as u64)).collect::<Vec<_>>(),
            ),
        ],
    )
}
fn model(a: [usize; 4], w: [usize; 4], o: [usize; 4], bias: bool, opt: Conv2dOptions) -> Enc {
    let mut n = vec![
        s(1, "X"),
        s(1, "W"),
        s(2, "Y"),
        s(4, "Conv"),
        attr("group", opt.groups),
        attrs("strides", &opt.stride),
        attrs("dilations", &opt.dilation),
        attrs(
            "pads",
            &[
                opt.padding[0][0],
                opt.padding[1][0],
                opt.padding[0][1],
                opt.padding[1][1],
            ],
        ),
    ];
    if bias {
        n.push(s(1, "B"));
    }
    let mut g = vec![
        msg(1, n),
        s(2, "implicit-gemm"),
        value(11, "X", &a),
        value(11, "W", &w),
        value(12, "Y", &o),
    ];
    if bias {
        g.push(value(11, "B", &[w[0]]));
    }
    [int(1, 8), msg(8, vec![int(2, 13)]), msg(7, g)].concat()
}
fn fixture(inputs: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut data = b"AXTBIN01".to_vec();
    data.extend((inputs.len() as u32).to_le_bytes());
    for (name, shape, values) in inputs {
        data.extend((name.len() as u32).to_le_bytes());
        data.extend([1, shape.len() as u8, 0, 0]);
        data.extend((values.len() as u64 * 4).to_le_bytes());
        data.extend(name.as_bytes());
        for &d in *shape {
            data.extend((d as u64).to_le_bytes());
        }
        for &v in *values {
            data.extend(v.to_le_bytes());
        }
    }
    data
}
fn read_result(data: &[u8], shape: [usize; 4]) -> Vec<f32> {
    assert_eq!(&data[..8], b"AXTBIN01");
    assert_eq!(u32::from_le_bytes(data[8..12].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(data[12..16].try_into().unwrap()), 1);
    assert_eq!(&data[16..20], &[1, 4, 0, 0]);
    let len = u64::from_le_bytes(data[20..28].try_into().unwrap()) as usize;
    assert_eq!(data[28], b'Y');
    for (d, &extent) in shape.iter().enumerate() {
        assert_eq!(
            u64::from_le_bytes(data[29 + d * 8..37 + d * 8].try_into().unwrap()) as usize,
            extent
        );
    }
    assert_eq!(data.len(), 61 + len);
    assert_eq!(len, shape.iter().product::<usize>() * 4);
    data[61..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}
#[test]
#[ignore = "requires official ORT 1.22.0 and actual Vulkan"]
fn actual_grouped_depthwise_same_onnx_model() {
    let runner = std::env::var("AIXR_IMPLICIT_GEMM_ORT").expect("set AIXR_IMPLICIT_GEMM_ORT");
    let devices = enumerate_devices().unwrap();
    let i = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(0);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(devices[i].kind, AdapterKind::SoftwareCpu);
    }
    let gpu =
        VulkanBackend::new_expected_uuid(i, devices[i].uuid, AdapterPolicy::AnyVulkan).unwrap();
    let base = std::env::temp_dir().join(format!("aixr-implicit-ort-{}", std::process::id()));
    std::fs::create_dir(&base).unwrap();
    let (mp, ip, op) = (
        base.join("model.onnx"),
        base.join("inputs.bin"),
        base.join("output.bin"),
    );
    let mut count = 0;
    let mut cases = 0;
    let mut worst = 0f64;
    for (n, ci, co, g, h, w, kh, kw) in [
        (1, 4, 6, 2, 7, 9, 3, 2),
        (2, 5, 10, 5, 8, 11, 3, 3),
        (1, 8, 16, 8, 5, 7, 1, 3),
        (2, 3, 13, 1, 6, 5, 2, 3),
    ] {
        let ash = [n, ci, h, w];
        let wsh = [co, ci / g, kh, kw];
        let make = |s: usize, salt: usize| {
            (0..s)
                .map(|i| ((i * 19 + salt * 7) % 113) as f32 / 51. - 1.1)
                .collect::<Vec<_>>()
        };
        let a = make(ash.iter().product(), 7);
        let weights = make(wsh.iter().product(), 11);
        let b = make(co, 13);
        let ga = gpu.upload(&a).unwrap();
        let gw = gpu.upload(&weights).unwrap();
        let gb = gpu.upload(&b).unwrap();
        for (stride, dilation, padding) in [
            ([1, 1], [1, 1], [[0, 0], [0, 0]]),
            ([2, 1], [1, 2], [[1, 2], [2, 0]]),
            ([1, 2], [2, 1], [[2, 1], [0, 1]]),
        ] {
            for bias in [false, true] {
                let opt = Conv2dOptions {
                    groups: g,
                    stride,
                    dilation,
                    padding,
                };
                let before = gpu.stats();
                let (out, shape) = gpu
                    .conv2d_implicit_gemm_buffers(
                        &ga,
                        &gw,
                        ash,
                        wsh,
                        bias.then_some(&gb),
                        opt,
                        SpatialWorkLimit::DEFAULT,
                    )
                    .unwrap();
                let after = gpu.stats();
                assert_eq!(after.dispatches - before.dispatches, 1);
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                assert_eq!(after.download_bytes, before.download_bytes);
                std::fs::write(&mp, model(ash, wsh, shape, bias, opt)).unwrap();
                let mut ins: Vec<(&str, &[usize], &[f32])> =
                    vec![("X", &ash, &a), ("W", &wsh, &weights)];
                let bias_shape = [co];
                if bias {
                    ins.push(("B", &bias_shape, &b));
                }
                std::fs::write(&ip, fixture(&ins)).unwrap();
                let result = Command::new(&runner)
                    .arg(&mp)
                    .arg(&ip)
                    .arg(&op)
                    .output()
                    .unwrap();
                assert!(
                    result.status.success(),
                    "{}",
                    String::from_utf8_lossy(&result.stderr)
                );
                let expected = read_result(&std::fs::read(&op).unwrap(), shape);
                for (x, y) in gpu.download(&out).unwrap().iter().zip(expected) {
                    let d = (*x as f64 - y as f64).abs();
                    worst = worst.max(d);
                    assert!(d < 2e-5 + 2e-5 * (y as f64).abs(), "{x} {y} {d}");
                    count += 1;
                }
                cases += 1;
            }
        }
    }
    std::fs::remove_dir_all(base).unwrap();
    println!("same-model ORT 1.22.0 vs native Vulkan implicit GEMM: {cases} runs, {count} values, max_abs={worst:e}");
}
