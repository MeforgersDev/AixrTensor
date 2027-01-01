use aixr_pipeline_runtime::prepost::{wrap_model, Color, ImagePort, Layout, OutputAffine};
use aixr_typed_graph::{self as tg, DType, Data, Graph, Input, Literal, Node, Op, TensorSet};
fn fixture(
    color: Color,
    layout: Layout,
    src: [usize; 2],
    dst: [usize; 2],
) -> (ImagePort, Graph, TensorSet, Vec<f64>) {
    let port = ImagePort {
        model_input: "pixel".into(),
        raw_input: "raw".into(),
        source: src,
        target: dst,
        color,
        layout,
        mean: [32., 67., 111.],
        scale: [7., 13., 29.],
    };
    let model = Graph {
        version: 1,
        inputs: vec![Input {
            id: "pixel".into(),
            shape: port.model_shape(),
            dtype: DType::F32,
            constant: None,
        }],
        nodes: vec![Node {
            id: "activation".into(),
            inputs: vec!["pixel".into()],
            op: Op::FloatUnary {
                op: tg::FloatUnary::Relu,
            },
        }],
        outputs: vec!["activation".into()],
    };
    let len = port.raw_bytes().unwrap();
    let bytes = (0..len)
        .map(|i| ((i * i + 3 * i + 17) % 256) as u8)
        .collect::<Vec<_>>();
    let [h, w] = src;
    let [th, tw] = dst;
    let mut oracle = vec![0.; 3 * th * tw];
    for y in 0..th {
        for x in 0..tw {
            let sy = y * h / th;
            let sx = x * w / tw;
            let rgb = match color {
                Color::Rgb { stride } => {
                    [0, 1, 2].map(|c| f64::from(bytes[sy * stride + 3 * sx + c]))
                }
                Color::Bgr { stride } => {
                    [2, 1, 0].map(|c| f64::from(bytes[sy * stride + 3 * sx + c]))
                }
                Color::Nv12 {
                    y_stride,
                    uv_stride,
                } => {
                    let luma = (f64::from(bytes[sy * y_stride + sx]) - 16.) * 255. / 219.;
                    let i = h * y_stride + (sy / 2) * uv_stride + (sx / 2) * 2;
                    let u = (f64::from(bytes[i]) - 128.) * 255. / 224.;
                    let v = (f64::from(bytes[i + 1]) - 128.) * 255. / 224.;
                    [
                        luma + 2. * (1. - 0.299) * v,
                        luma - 2. * 0.114 * (1. - 0.114) / 0.587 * u
                            - 2. * 0.299 * (1. - 0.299) / 0.587 * v,
                        luma + 2. * (1. - 0.114) * u,
                    ]
                    .map(|p| p.clamp(0., 255.))
                }
            };
            for (c, p) in rgb.into_iter().enumerate() {
                let index = match layout {
                    Layout::Nchw => c * th * tw + y * tw + x,
                    Layout::Nhwc => (y * tw + x) * 3 + c,
                };
                oracle[index] =
                    ((p - f64::from(port.mean[c])) / f64::from(port.scale[c])).max(0.) * 0.5 + 1.25;
            }
        }
    }
    let feeds = TensorSet::from([(
        "raw".into(),
        Literal {
            shape: vec![len],
            data: Data::U8(bytes),
        },
    )]);
    (port, model, feeds, oracle)
}
fn post() -> [OutputAffine; 1] {
    [OutputAffine {
        model_output: "activation".into(),
        public_output: "result".into(),
        multiply: 0.5,
        add: 1.25,
    }]
}
fn actual(t: &TensorSet) -> Vec<f64> {
    let Data::F32(a) = &t["result"].data else {
        panic!()
    };
    a.iter().map(|x| x.value()).collect()
}
fn compare(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut worst = 0f64;
    for (a, b) in actual.iter().zip(expected) {
        let delta = (a - b).abs();
        worst = worst.max(delta);
        assert!(delta < 1e-5, "{a} {b} {delta}");
    }
    worst
}
#[test]
fn image_ports_native_cpu_independent_f64() {
    let limits = tg::Limits::default();
    let mut count = 0;
    let mut max = 0f64;
    for src in [[3, 5], [4, 2], [1, 1]] {
        for dst in [[6, 3], [2, 4], [1, 1]] {
            for layout in [Layout::Nchw, Layout::Nhwc] {
                for color in [
                    Color::Rgb {
                        stride: src[1] * 3 + 3,
                    },
                    Color::Bgr {
                        stride: src[1] * 3 + 5,
                    },
                    Color::Nv12 {
                        y_stride: src[1] + 3,
                        uv_stride: src[1].div_ceil(2) * 2 + 1,
                    },
                ] {
                    let (port, model, feeds, oracle) = fixture(color, layout, src, dst);
                    let wrapped = wrap_model(&model, &port, &post(), &limits).unwrap();
                    let r = tg::execute(&wrapped, &feeds, &limits).unwrap();
                    assert!(!r.fallback_used);
                    assert_eq!(r.outputs["result"].shape, port.model_shape());
                    max = max.max(compare(&actual(&r.outputs), &oracle));
                    count += oracle.len();
                }
            }
        }
    }
    eprintln!("54 model-port graph executions, {count} F64 oracle scalars, max abs {max:e}");
}
#[test]
fn contract_invalid_stride_shape_collision_scale_or_budget() {
    let (mut port, model, mut feeds, _) =
        fixture(Color::Rgb { stride: 17 }, Layout::Nchw, [3, 5], [2, 4]);
    let l = tg::Limits::default();
    let wrapped = wrap_model(&model, &port, &post(), &l).unwrap();
    feeds.get_mut("raw").unwrap().shape = vec![1];
    assert!(tg::execute(&wrapped, &feeds, &l).is_err());
    port.raw_input = "activation".into();
    assert!(wrap_model(&model, &port, &post(), &l).is_err());
    port.raw_input = "raw".into();
    port.scale[0] = 0.;
    assert!(wrap_model(&model, &port, &post(), &l).is_err());
    port.scale[0] = 1.;
    port.color = Color::Rgb { stride: 14 };
    assert!(wrap_model(&model, &port, &post(), &l).is_err());
    port.color = Color::Nv12 {
        y_stride: 5,
        uv_stride: 5,
    };
    assert!(wrap_model(&model, &port, &post(), &l).is_err());
    port.color = Color::Rgb { stride: 17 };
    port.target = [3, 4];
    assert!(wrap_model(&model, &port, &post(), &l).is_err());
    port.target = [2, 4];
    let mut small = l.clone();
    small.max_elements = 50;
    assert!(wrap_model(&model, &port, &post(), &small).is_err());
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual software Vulkan adapter"]
fn actual_native_vulkan_prepost() {
    use aixr_vulkan::{
        enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, VulkanBackend,
    };
    let device = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .expect("software Vulkan required");
    let gpu = VulkanBackend::open(
        AdapterSelector::ExpectedUuid {
            index: device.index,
            uuid: device.uuid,
        },
        AdapterPolicy::AnyVulkan,
    )
    .unwrap();
    let limits = tg::Limits::default();
    let mut count = 0;
    let mut max = 0f64;
    let mut submissions = 0;
    for layout in [Layout::Nchw, Layout::Nhwc] {
        for col in [
            Color::Rgb { stride: 17 },
            Color::Bgr { stride: 19 },
            Color::Nv12 {
                y_stride: 8,
                uv_stride: 7,
            },
        ] {
            let (p, m, feeds, oracle) = fixture(col, layout, [3, 5], [4, 3]);
            let g = wrap_model(&m, &p, &post(), &limits).unwrap();
            let native = tg::execute_vulkan(&g, &feeds, &limits, &gpu, 1 << 20).unwrap();
            assert!(!native.fallback_used);
            let cpu = tg::execute(&g, &feeds, &limits).unwrap();
            max = max.max(compare(&actual(&native.outputs), &oracle));
            compare(&actual(&native.outputs), &actual(&cpu.outputs));
            submissions += native.stats.submissions;
            count += oracle.len();
        }
    }
    eprintln!("6 actual software Vulkan graphs, {count} F64 and CPU comparisons, {submissions} submissions, max abs {max:e}");
}
