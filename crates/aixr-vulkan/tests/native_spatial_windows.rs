use aixr_vulkan::*;
use std::{path::PathBuf, process::Command};
fn open() -> VulkanBackend {
    let d = enumerate_devices().unwrap();
    let i = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(d[i].kind, AdapterKind::SoftwareCpu);
    }
    VulkanBackend::new_expected_uuid(i, d[i].uuid, AdapterPolicy::AnyVulkan).unwrap()
}
fn data(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 29 + salt * 13) % 79) as f32 / 19. - 2.)
        .collect()
}
fn sample(a: &[f32], base: usize, h: usize, w: usize, y: i64, x: i64) -> f64 {
    if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
        0.
    } else {
        a[base + y as usize * w + x as usize] as f64
    }
}
fn interp(a: &[f32], base: usize, h: usize, w: usize, y: f64, x: f64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let mut sum = 0.;
    for dy in 0..2 {
        for dx in 0..2 {
            let wx = if dx == 0 {
                1. - (x - ix as f64)
            } else {
                x - ix as f64
            };
            let wy = if dy == 0 {
                1. - (y - iy as f64)
            } else {
                y - iy as f64
            };
            sum += sample(a, base, h, w, iy + dy, ix + dx) * wx * wy;
        }
    }
    sum
}
fn resize_coord(i: usize, n: usize, o: usize, c: GpuResizeCoordinate) -> f64 {
    match c {
        GpuResizeCoordinate::HalfPixel => {
            ((2 * i + 1) as f64 * n as f64 - o as f64) / (2 * o) as f64
        }
        GpuResizeCoordinate::PytorchHalfPixel => {
            if o == 1 {
                0.
            } else {
                ((2 * i + 1) as f64 * n as f64 - o as f64) / (2 * o) as f64
            }
        }
        GpuResizeCoordinate::AlignCorners => {
            if o == 1 {
                0.
            } else {
                i as f64 * (n - 1) as f64 / (o - 1) as f64
            }
        }
        GpuResizeCoordinate::Asymmetric => i as f64 * n as f64 / o as f64,
        GpuResizeCoordinate::TfHalfPixelForNearest => {
            (2 * i + 1) as f64 * n as f64 / (2 * o) as f64
        }
    }
}
fn near(x: f64, m: GpuResizeNearest) -> f64 {
    match m {
        GpuResizeNearest::Floor => x.floor(),
        GpuResizeNearest::Ceil => x.ceil(),
        GpuResizeNearest::RoundPreferFloor => {
            if x - x.floor() <= 0.5 {
                x.floor()
            } else {
                x.ceil()
            }
        }
        GpuResizeNearest::RoundPreferCeil => {
            if x - x.floor() < 0.5 {
                x.floor()
            } else {
                x.ceil()
            }
        }
    }
}
fn resize_ref(
    a: &[f32],
    s: [usize; 4],
    o: [usize; 2],
    c: GpuResizeCoordinate,
    m: GpuResizeInterpolation,
) -> Vec<f64> {
    let [n, ch, h, w] = s;
    let mut result = vec![];
    for nc in 0..n * ch {
        for i in 0..o[0] {
            for j in 0..o[1] {
                let y = resize_coord(i, h, o[0], c);
                let x = resize_coord(j, w, o[1], c);
                let v = match m {
                    GpuResizeInterpolation::Linear => interp(
                        a,
                        nc * h * w,
                        h,
                        w,
                        y.clamp(0., (h - 1) as f64),
                        x.clamp(0., (w - 1) as f64),
                    ),
                    GpuResizeInterpolation::Nearest(m) => sample(
                        a,
                        nc * h * w,
                        h,
                        w,
                        near(y, m).clamp(0., (h - 1) as f64) as i64,
                        near(x, m).clamp(0., (w - 1) as f64) as i64,
                    ),
                };
                result.push(v);
            }
        }
    }
    result
}
fn pad(x: f64, n: usize, o: GpuGridOptions) -> f64 {
    match o.padding {
        GpuGridPadding::Zeros => x,
        GpuGridPadding::Border => x.clamp(0., (n - 1) as f64),
        GpuGridPadding::Reflection => {
            let (lo, hi) = if o.align_corners {
                (0., (n - 1) as f64)
            } else {
                (-0.5, n as f64 - 0.5)
            };
            if hi == lo {
                return 0.;
            }
            let width = hi - lo;
            let r = (x - lo).rem_euclid(2. * width);
            (if r <= width { lo + r } else { hi - (r - width) }).clamp(0., (n - 1) as f64)
        }
    }
}
fn grid_ref(a: &[f32], g: &[f32], s: [usize; 4], out: [usize; 2], o: GpuGridOptions) -> Vec<f64> {
    let [n, c, h, w] = s;
    let f = |v: f32, l: usize| {
        if o.align_corners {
            (v as f64 + 1.) * (l - 1) as f64 / 2.
        } else {
            ((v as f64 + 1.) * l as f64 - 1.) / 2.
        }
    };
    let mut result = vec![];
    for b in 0..n {
        for ch in 0..c {
            for k in 0..out[0] * out[1] {
                let idx = (b * out[0] * out[1] + k) * 2;
                let mut x = f(g[idx], w);
                let mut y = f(g[idx + 1], h);
                if o.interpolation == GpuGridInterpolation::Nearest && o.round_before_padding {
                    x = x.round_ties_even();
                    y = y.round_ties_even();
                }
                x = pad(x, w, o);
                y = pad(y, h, o);
                let base = (b * c + ch) * h * w;
                let v = if o.interpolation == GpuGridInterpolation::Nearest {
                    sample(
                        a,
                        base,
                        h,
                        w,
                        y.round_ties_even() as i64,
                        x.round_ties_even() as i64,
                    )
                } else {
                    interp(a, base, h, w, y, x)
                };
                result.push(v);
            }
        }
    }
    result
}
fn transpose_ref(
    a: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    s: [usize; 4],
    ws: [usize; 4],
    opt: GpuConvTranspose2dOptions,
) -> (Vec<f64>, [usize; 4]) {
    let [n, ci, ih, iw] = s;
    let [_, go, kh, kw] = ws;
    let co = go * opt.groups;
    let gi = ci / opt.groups;
    let oh = (ih - 1) * opt.stride[0] + (kh - 1) * opt.dilation[0] + 1 + opt.output_padding[0]
        - opt.padding[0].iter().sum::<usize>();
    let ow = (iw - 1) * opt.stride[1] + (kw - 1) * opt.dilation[1] + 1 + opt.output_padding[1]
        - opt.padding[1].iter().sum::<usize>();
    let mut result = vec![0.; n * co * oh * ow];
    // Independent scatter traversal (native output-gather order differs).
    for b in 0..n {
        for inc in 0..ci {
            for iy in 0..ih {
                for ix in 0..iw {
                    for oc in 0..go {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let y = (iy * opt.stride[0] + ky * opt.dilation[0]) as i64
                                    - opt.padding[0][0] as i64;
                                let x = (ix * opt.stride[1] + kx * opt.dilation[1]) as i64
                                    - opt.padding[1][0] as i64;
                                if y >= 0 && x >= 0 && y < oh as i64 && x < ow as i64 {
                                    let out = ((b * co + (inc / gi) * go + oc) * oh + y as usize)
                                        * ow
                                        + x as usize;
                                    let ai = ((b * ci + inc) * ih + iy) * iw + ix;
                                    let wi = ((inc * go + oc) * kh + ky) * kw + kx;
                                    result[out] += a[ai] as f64 * w[wi] as f64;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(b) = bias {
        for (i, v) in result.iter_mut().enumerate() {
            *v += b[(i / ow / oh) % co] as f64;
        }
    }
    (result, [n, co, oh, ow])
}
#[derive(Default)]
struct Counts {
    cases: usize,
    values: usize,
    worst: f64,
    external_cases: usize,
    external_values: usize,
    external_worst: f64,
}
impl Counts {
    fn check(&mut self, a: &[f32], oracle: &[f64]) {
        assert_eq!(a.len(), oracle.len());
        self.cases += 1;
        for (&a, &b) in a.iter().zip(oracle) {
            let d = (a as f64 - b).abs();
            self.worst = self.worst.max(d);
            assert!(
                d < 3e-5 + 2e-5 * b.abs(),
                "native={a}, reference={b}, err={d}"
            );
            self.values += 1;
        }
    }
    fn external(&mut self, a: &[f32], e: &[f32]) {
        self.external_cases += 1;
        assert_eq!(a.len(), e.len());
        for (&a, &b) in a.iter().zip(e) {
            let d = (a as f64 - b as f64).abs();
            self.external_worst = self.external_worst.max(d);
            assert!(d < 3e-5 + 2e-5 * (b as f64).abs(), "native={a}, ORT={b}");
            self.external_values += 1;
        }
    }
    fn report(&self, label: &str) {
        println!("{label}: {} native cases/{} independent F64 values max {}; {} actual same-file ORT cases/{} values max {}",self.cases,self.values,self.worst,self.external_cases,self.external_values,self.external_worst);
    }
}
type Enc = Vec<u8>;
fn var(mut x: u64) -> Enc {
    let mut b = vec![];
    while x >= 128 {
        b.push(x as u8 | 128);
        x >>= 7;
    }
    b.push(x as u8);
    b
}
fn int(f: u32, x: usize) -> Enc {
    [var((f as u64) << 3), var(x as u64)].concat()
}
fn bytes(f: u32, b: &[u8]) -> Enc {
    [var(((f as u64) << 3) | 2), var(b.len() as u64), b.to_vec()].concat()
}
fn s(f: u32, x: &str) -> Enc {
    bytes(f, x.as_bytes())
}
fn msg(f: u32, x: Vec<Enc>) -> Enc {
    bytes(f, &x.concat())
}
fn decl(f: u32, name: &str, dt: usize, shape: &[usize]) -> Enc {
    msg(
        f,
        vec![
            s(1, name),
            msg(
                2,
                vec![msg(
                    1,
                    vec![
                        int(1, dt),
                        msg(2, shape.iter().map(|&x| msg(1, vec![int(1, x)])).collect()),
                    ],
                )],
            ),
        ],
    )
}
fn attr(name: &str, x: usize) -> Enc {
    msg(5, vec![s(1, name), int(20, 2), int(3, x)])
}
fn attrs(name: &str, x: &[usize]) -> Enc {
    msg(
        5,
        vec![
            s(1, name),
            int(20, 7),
            bytes(
                8,
                &x.iter().flat_map(|&x| var(x as u64)).collect::<Vec<_>>(),
            ),
        ],
    )
}
fn attr_s(name: &str, x: &str) -> Enc {
    msg(5, vec![s(1, name), int(20, 3), s(4, x)])
}
fn model(op: &str, inputs: &[&str], attrs: Vec<Enc>, decls: Vec<Enc>, opset: usize) -> Enc {
    let mut node = inputs.iter().map(|x| s(1, x)).collect::<Vec<_>>();
    node.extend([s(2, "Y"), s(4, op)]);
    node.extend(attrs);
    let mut graph = vec![msg(1, node), s(2, "native-spatial")];
    graph.extend(decls);
    [int(1, 8), msg(8, vec![int(2, opset)]), msg(7, graph)].concat()
}
enum Data<'a> {
    F32(&'a [f32]),
    I64(&'a [i64]),
}
fn transport(ins: &[(&str, &[usize], Data<'_>)]) -> Vec<u8> {
    let mut b = b"AXTBIN01".to_vec();
    b.extend((ins.len() as u32).to_le_bytes());
    for (name, shape, data) in ins {
        let (code, bytes) = match data {
            Data::F32(x) => (
                1,
                x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            ),
            Data::I64(x) => (
                4,
                x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            ),
        };
        b.extend((name.len() as u32).to_le_bytes());
        b.extend([code, shape.len() as u8, 0, 0]);
        b.extend((bytes.len() as u64).to_le_bytes());
        b.extend(name.as_bytes());
        for &d in *shape {
            b.extend((d as u64).to_le_bytes());
        }
        b.extend(bytes);
    }
    b
}
struct Ort {
    base: PathBuf,
    runner: String,
}
impl Ort {
    fn open(label: &str) -> Option<Self> {
        let runner = std::env::var("AIXR_SPATIAL_WINDOW_ORT").ok()?;
        let base = std::env::temp_dir().join(format!("aixr-w25-{label}-{}", std::process::id()));
        std::fs::create_dir(&base).unwrap();
        Some(Self { base, runner })
    }
    fn run(&self, m: &[u8], inputs: &[(&str, &[usize], Data<'_>)], shape: [usize; 4]) -> Vec<f32> {
        let mp = self.base.join("m.onnx");
        let ip = self.base.join("in.bin");
        let op = self.base.join("out.bin");
        std::fs::write(&mp, m).unwrap();
        std::fs::write(&ip, transport(inputs)).unwrap();
        let result = Command::new(&self.runner)
            .arg(mp)
            .arg(ip)
            .arg(&op)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "ORT error {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let b = std::fs::read(op).unwrap();
        assert_eq!(&b[..8], b"AXTBIN01");
        assert_eq!(&b[8..12], &1u32.to_le_bytes());
        assert_eq!(&b[16..20], &[1, 4, 0, 0]);
        assert_eq!(b[28], b'Y');
        for (i, &d) in shape.iter().enumerate() {
            assert_eq!(
                u64::from_le_bytes(b[29 + i * 8..37 + i * 8].try_into().unwrap()) as usize,
                d
            );
        }
        assert_eq!(b.len(), 61 + shape.iter().product::<usize>() * 4);
        b[61..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect()
    }
}
impl Drop for Ort {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.base);
    }
}
fn coord_name(x: GpuResizeCoordinate) -> &'static str {
    match x {
        GpuResizeCoordinate::HalfPixel => "half_pixel",
        GpuResizeCoordinate::PytorchHalfPixel => "pytorch_half_pixel",
        GpuResizeCoordinate::AlignCorners => "align_corners",
        GpuResizeCoordinate::Asymmetric => "asymmetric",
        GpuResizeCoordinate::TfHalfPixelForNearest => "tf_half_pixel_for_nn",
    }
}
fn near_name(x: GpuResizeNearest) -> &'static str {
    match x {
        GpuResizeNearest::RoundPreferFloor => "round_prefer_floor",
        GpuResizeNearest::RoundPreferCeil => "round_prefer_ceil",
        GpuResizeNearest::Floor => "floor",
        GpuResizeNearest::Ceil => "ceil",
    }
}
#[test]
#[ignore = "actual Vulkan"]
fn actual_resize_2d_rational_and_linear() {
    let b = open();
    let ort = Ort::open("resize");
    let mut total = Counts::default();
    let coords = [
        GpuResizeCoordinate::HalfPixel,
        GpuResizeCoordinate::PytorchHalfPixel,
        GpuResizeCoordinate::AlignCorners,
        GpuResizeCoordinate::Asymmetric,
        GpuResizeCoordinate::TfHalfPixelForNearest,
    ];
    let interps = [
        GpuResizeInterpolation::Linear,
        GpuResizeInterpolation::Nearest(GpuResizeNearest::RoundPreferFloor),
        GpuResizeInterpolation::Nearest(GpuResizeNearest::RoundPreferCeil),
        GpuResizeInterpolation::Nearest(GpuResizeNearest::Floor),
        GpuResizeInterpolation::Nearest(GpuResizeNearest::Ceil),
    ];
    for (s, o) in [
        ([1, 2, 3, 5], [7, 9]),
        ([2, 1, 1, 4], [5, 1]),
        ([1, 3, 8, 6], [1, 3]),
        ([1, 1, 6, 4], [2, 8]),
        ([1, 2, 5, 7], [5, 7]),
    ] {
        let a = data(s.iter().product(), 7);
        let x = b.upload(&a).unwrap();
        for &c in &coords {
            for &m in &interps {
                if c == GpuResizeCoordinate::TfHalfPixelForNearest
                    && m == GpuResizeInterpolation::Linear
                {
                    continue;
                }
                let before = b.stats();
                let (out, os) = b
                    .resize2d_buffers(&x, s, o, c, m, SpatialWorkLimit::DEFAULT)
                    .unwrap();
                let after = b.stats();
                assert_eq!(after.dispatches - before.dispatches, 3);
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                assert_eq!(after.download_bytes - before.download_bytes, 8);
                let actual = b.download(&out).unwrap();
                total.check(&actual, &resize_ref(&a, s, o, c, m));
                // ORT 1.22 uses a special no-resize fast path / float rounding for
                // deprecated tf_half_pixel_for_nn. We compare supported nonidentity
                // cases in common conventions, and retain independent exact rational
                // coverage for the other modes.
                if let Some(ref ort) = ort {
                    if c == GpuResizeCoordinate::TfHalfPixelForNearest || (o == [s[2], s[3]]) {
                        continue;
                    }
                    let (mode, nearest) = match m {
                        GpuResizeInterpolation::Linear => ("linear", "round_prefer_floor"),
                        GpuResizeInterpolation::Nearest(k) => ("nearest", near_name(k)),
                    };
                    let m = model(
                        "Resize",
                        &["X", "", "", "S"],
                        vec![
                            attr_s("mode", mode),
                            attr_s("coordinate_transformation_mode", coord_name(c)),
                            attr_s("nearest_mode", nearest),
                        ],
                        vec![
                            decl(11, "X", 1, &s),
                            decl(11, "S", 7, &[4]),
                            decl(12, "Y", 1, &os),
                        ],
                        13,
                    );
                    let sizes = os.map(|x| x as i64);
                    total.external(
                        &actual,
                        &ort.run(
                            &m,
                            &[("X", &s, Data::F32(&a)), ("S", &[4], Data::I64(&sizes))],
                            os,
                        ),
                    );
                }
            }
        }
    }
    let x = b.upload(&[1.]).unwrap();
    assert!(b
        .resize2d_buffers(
            &x,
            [1, 1, 1, 1],
            [2, 2],
            GpuResizeCoordinate::HalfPixel,
            GpuResizeInterpolation::Linear,
            SpatialWorkLimit { max_taps: 15 }
        )
        .is_err());
    total.report("Resize");
}
#[test]
#[ignore = "actual Vulkan"]
fn actual_grid_sample_and_coordinate_rejection() {
    let b = open();
    let ort = Ort::open("grid");
    let mut total = Counts::default();
    let coords = [
        -4., -2., -1.5, -1., -0.75, -0.5, -0.125, 0., 0.125, 0.5, 0.75, 1., 1.5, 2., 4.,
    ];
    for (s, o) in [
        ([1, 2, 4, 6], [5, 7]),
        ([2, 2, 1, 3], [3, 4]),
        ([1, 1, 5, 1], [4, 3]),
        ([1, 3, 3, 5], [1, 15]),
    ] {
        let a = data(s.iter().product(), 3);
        let x = b.upload(&a).unwrap();
        let g = (0..s[0] * o[0] * o[1] * 2)
            .map(|i| coords[(i * 7 + i / 2) % coords.len()])
            .collect::<Vec<_>>();
        let grid = b.upload(&g).unwrap();
        for interpolation in [
            GpuGridInterpolation::Bilinear,
            GpuGridInterpolation::Nearest,
        ] {
            for padding in [
                GpuGridPadding::Zeros,
                GpuGridPadding::Border,
                GpuGridPadding::Reflection,
            ] {
                for align in [false, true] {
                    for before in [false, true] {
                        if interpolation == GpuGridInterpolation::Bilinear && before {
                            continue;
                        }
                        let opt = GpuGridOptions {
                            interpolation,
                            padding,
                            align_corners: align,
                            round_before_padding: before,
                        };
                        let prev = b.stats();
                        let (out, os) = b
                            .grid_sample2d_buffers(&x, &grid, s, o, opt, SpatialWorkLimit::DEFAULT)
                            .unwrap();
                        let after = b.stats();
                        assert_eq!(after.dispatches - prev.dispatches, 3);
                        assert_eq!(after.download_bytes - prev.download_bytes, 8);
                        assert_eq!(after.tensor_upload_bytes, prev.tensor_upload_bytes);
                        let actual = b.download(&out).unwrap();
                        total.check(&actual, &grid_ref(&a, &g, s, o, opt));
                        if let Some(ref ort) = ort {
                            // ONNX uses RoundThenPad nearest.
                            if interpolation == GpuGridInterpolation::Nearest && !before {
                                continue;
                            }
                            let mode = if interpolation == GpuGridInterpolation::Nearest {
                                "nearest"
                            } else {
                                "bilinear"
                            };
                            let pad = match padding {
                                GpuGridPadding::Zeros => "zeros",
                                GpuGridPadding::Border => "border",
                                GpuGridPadding::Reflection => "reflection",
                            };
                            let gs = [s[0], o[0], o[1], 2];
                            let m = model(
                                "GridSample",
                                &["X", "G"],
                                vec![
                                    attr_s("mode", mode),
                                    attr_s("padding_mode", pad),
                                    attr("align_corners", usize::from(align)),
                                ],
                                vec![
                                    decl(11, "X", 1, &s),
                                    decl(11, "G", 1, &gs),
                                    decl(12, "Y", 1, &os),
                                ],
                                16,
                            );
                            total.external(
                                &actual,
                                &ort.run(
                                    &m,
                                    &[("X", &s, Data::F32(&a)), ("G", &gs, Data::F32(&g))],
                                    os,
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
    let x = b.upload(&[1.]).unwrap();
    let opt = GpuGridOptions {
        interpolation: GpuGridInterpolation::Bilinear,
        padding: GpuGridPadding::Zeros,
        align_corners: false,
        round_before_padding: false,
    };
    for bad in [17., f32::NAN, f32::INFINITY] {
        let g = b.upload(&[bad, 0.]).unwrap();
        assert!(b
            .grid_sample2d_buffers(&x, &g, [1, 1, 1, 1], [1, 1], opt, SpatialWorkLimit::DEFAULT)
            .is_err());
    }
    total.report("GridSample");
}
#[test]
#[ignore = "actual Vulkan"]
fn actual_conv_transpose_grouped_output_padding() {
    let b = open();
    let ort = Ort::open("transpose");
    let mut divergence_cases = 0usize;
    let mut divergence_values = 0usize;
    let mut divergence_count = 0usize;
    let mut total = Counts::default();
    for (s, ws, g) in [
        ([1, 4, 3, 5], [4, 3, 3, 2], 2),
        ([2, 3, 2, 4], [3, 2, 2, 3], 3),
        ([1, 2, 1, 4], [2, 3, 2, 1], 1),
        ([1, 1, 2, 2], [1, 1, 1, 1], 1),
    ] {
        let a = data(s.iter().product(), 9);
        let w = data(ws.iter().product(), 11);
        let bias = data(ws[1] * g, 13);
        let x = b.upload(&a).unwrap();
        let weight = b.upload(&w).unwrap();
        let bb = b.upload(&bias).unwrap();
        for (stride, dilation, padding, extra) in [
            ([1, 1], [1, 1], [[0, 0], [0, 0]], [0, 0]),
            ([2, 3], [1, 2], [[1, 0], [1, 1]], [1, 2]),
            ([1, 2], [2, 1], [[0, 1], [0, 1]], [1, 1]),
        ] {
            // Skip negative output geometry of 1x1 tail fixture.
            if (s[2] - 1) * stride[0] + (ws[2] - 1) * dilation[0] + 1 + extra[0]
                <= padding[0][0] + padding[0][1]
                || (s[3] - 1) * stride[1] + (ws[3] - 1) * dilation[1] + 1 + extra[1]
                    <= padding[1][0] + padding[1][1]
            {
                continue;
            }
            let opt = GpuConvTranspose2dOptions {
                groups: g,
                stride,
                dilation,
                padding,
                output_padding: extra,
            };
            for with_bias in [false, true] {
                let before = b.stats();
                let (o, os) = b
                    .conv_transpose2d_buffers(
                        &x,
                        &weight,
                        s,
                        ws,
                        with_bias.then_some(&bb),
                        opt,
                        SpatialWorkLimit::DEFAULT,
                    )
                    .unwrap();
                let after = b.stats();
                assert_eq!(after.dispatches - before.dispatches, 1);
                assert_eq!(after.download_bytes, before.download_bytes);
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                let (expected, shape) =
                    transpose_ref(&a, &w, with_bias.then_some(bias.as_slice()), s, ws, opt);
                assert_eq!(os, shape);
                let actual = b.download(&o).unwrap();
                total.check(&actual, &expected);
                if let Some(ref ort) = ort {
                    let co = [os[1]];
                    let mut decls = vec![
                        decl(11, "X", 1, &s),
                        decl(11, "W", 1, &ws),
                        decl(12, "Y", 1, &os),
                    ];
                    let mut inputs = vec!["X", "W"];
                    let mut vals = vec![
                        ("X", s.as_slice(), Data::F32(&a)),
                        ("W", ws.as_slice(), Data::F32(&w)),
                    ];
                    if with_bias {
                        decls.push(decl(11, "B", 1, &co));
                        inputs.push("B");
                        vals.push(("B", &co, Data::F32(&bias)));
                    }
                    let m = model(
                        "ConvTranspose",
                        &inputs,
                        vec![
                            attr("group", g),
                            attrs("strides", &stride),
                            attrs("dilations", &dilation),
                            attrs(
                                "pads",
                                &[padding[0][0], padding[1][0], padding[0][1], padding[1][1]],
                            ),
                            attrs("output_padding", &extra),
                        ],
                        decls,
                        13,
                    );
                    let external = ort.run(&m, &vals, os);
                    if extra.iter().zip(stride).any(|(a, b)| *a >= b) {
                        let differences = actual
                            .iter()
                            .zip(&external)
                            .filter(|(a, b)| {
                                (**a as f64 - **b as f64).abs() > 3e-5 + 2e-5 * (**b as f64).abs()
                            })
                            .count();
                        divergence_cases += 1;
                        divergence_values += actual.len();
                        divergence_count += differences;
                        println!("Separate output-pad>=stride ORT probe {s:?} {ws:?} {opt:?} bias={with_bias}: {differences}/{} differ (not counted as parity)",actual.len());
                    } else {
                        total.external(&actual, &external);
                    }
                }
            }
        }
    }
    if ort.is_some() {
        assert_eq!(
            (divergence_cases, divergence_values, divergence_count),
            (8, 1842, 1644)
        );
    }
    total.report("ConvTranspose");
}
