use aixr_core::{DType, Tensor};
use aixr_spatial_sequence::GridNearestConvention as GN;
use aixr_spatial_sequence::{
    grid_sample2d, resize2d, GridInterpolation as I, GridPadding as P, GridSample2dConfig as G,
    ResampleLimits as L, Resize2dConfig as R, ResizeCoordinate as C, ResizeInterpolation as RI,
    ResizeNearest as RN,
};
use std::{fs, path::PathBuf, process::Command};
type Enc = Vec<u8>;
fn var(mut n: u64) -> Enc {
    let mut v = Vec::new();
    while n >= 128 {
        v.push(n as u8 | 128);
        n >>= 7;
    }
    v.push(n as u8);
    v
}
fn int(f: u32, n: u64) -> Enc {
    let mut v = var(u64::from(f) << 3);
    v.extend(var(n));
    v
}
fn bytes(f: u32, b: &[u8]) -> Enc {
    let mut v = var(u64::from(f) << 3 | 2);
    v.extend(var(b.len() as u64));
    v.extend_from_slice(b);
    v
}
fn s(f: u32, t: &str) -> Enc {
    bytes(f, t.as_bytes())
}
fn msg(f: u32, v: Vec<Enc>) -> Enc {
    bytes(f, &v.concat())
}
fn value(f: u32, name: &str, shape: &[usize], dtype: u64) -> Enc {
    let axes = shape
        .iter()
        .map(|&n| msg(1, vec![int(1, n as u64)]))
        .collect();
    msg(
        f,
        vec![
            s(1, name),
            msg(2, vec![msg(1, vec![int(1, dtype), msg(2, axes)])]),
        ],
    )
}
fn attr_s(name: &str, val: &str) -> Enc {
    msg(5, vec![s(1, name), int(20, 3), s(4, val)])
}
fn attr_i(name: &str, val: u64) -> Enc {
    msg(5, vec![s(1, name), int(20, 2), int(3, val)])
}
fn make_model(is_grid: bool, hw: [usize; 2], attrs: Vec<Enc>, wide: bool) -> Enc {
    let dtype = if wide { 11 } else { 1 };
    let mut fields = vec![
        value(11, "X", &[2, 2, 3, 4], dtype),
        value(12, "Y", &[2, 2, hw[0], hw[1]], dtype),
        s(2, "resample"),
    ];
    let mut node = vec![s(1, "X")];
    if is_grid {
        fields.push(value(11, "G", &[2, hw[0], hw[1], 2], dtype));
        node.push(s(1, "G"));
    } else {
        let payload = [2i64, 2, hw[0] as i64, hw[1] as i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>();
        fields.push(msg(
            5,
            vec![int(1, 4), int(2, 7), s(8, "sizes"), bytes(9, &payload)],
        ));
        node.extend([s(1, ""), s(1, ""), s(1, "sizes")]);
    }
    node.extend([
        s(2, "Y"),
        s(4, if is_grid { "GridSample" } else { "Resize" }),
    ]);
    node.extend(attrs);
    fields.push(msg(1, node));
    [
        int(1, 8),
        msg(8, vec![int(2, if is_grid { 16 } else { 13 })]),
        msg(7, fields),
    ]
    .concat()
}
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn run_case(
    exe: &std::ffi::OsStr,
    temp: &Temp,
    model: Enc,
    fixture_payload: Vec<u8>,
    id: usize,
) -> Option<(usize, f64)> {
    let model_file = temp.0.join(format!("case-{id}.onnx"));
    let fixture = temp.0.join(format!("case-{id}.bin"));
    fs::write(&model_file, model).unwrap();
    fs::write(&fixture, fixture_payload).unwrap();
    let result = Command::new(exe)
        .arg(&model_file)
        .arg(&fixture)
        .output()
        .unwrap();
    if result.status.code() == Some(77) {
        assert!(String::from_utf8_lossy(&result.stderr).contains("NOT_RUN_UNSUPPORTED_F64"));
        return None;
    }
    assert!(
        result.status.success(),
        "case {id}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8(result.stdout).unwrap();
    let mut words = stdout.split_whitespace();
    Some((
        words.next().unwrap().parse().unwrap(),
        words.next().unwrap().parse().unwrap(),
    ))
}
fn payload(hw: [usize; 2], input: &Tensor, grid: Option<&Tensor>, expected: &Tensor) -> Vec<u8> {
    let wide = input.dtype() == DType::F64;
    let mut result = Vec::new();
    for n in [
        u64::from(grid.is_some()),
        hw[0] as u64,
        hw[1] as u64,
        u64::from(wide),
    ] {
        result.extend(n.to_le_bytes());
    }
    for tensor in std::iter::once(input)
        .chain(grid)
        .chain(std::iter::once(expected))
    {
        if wide {
            for v in tensor.to_vec_f64().unwrap() {
                result.extend(v.to_le_bytes());
            }
        } else {
            for v in tensor.to_vec_f32().unwrap() {
                result.extend(v.to_le_bytes());
            }
        }
    }
    result
}
#[test]
#[ignore = "requires actual pinned ORT CPU C driver"]
fn actual_native_resample_same_serialized_onnx_models() {
    let exe = std::env::var_os("AIXR_RESAMPLE_ORT").expect("set actual native ORT driver");
    let temp = Temp(std::env::temp_dir().join(format!("aixr-resample-ref-{}", std::process::id())));
    fs::create_dir(&temp.0).unwrap();
    let input = (0..48)
        .map(|i| ((i * 19 % 43) as f32 - 21.) / 8.)
        .collect::<Vec<_>>();
    let x = Tensor::from_f32(input.clone(), &[2, 2, 3, 4]).unwrap();
    let grid = (0..30)
        .flat_map(|i| {
            let p = [
                -2.7f32, -1.5, -1., -0.71, -0.3, -0.15, 0., 0.23, 0.51, 0.79, 1., 1.4, 2.1, 3.2,
                4.1,
            ];
            [p[i % 15], p[(i * 7 + 3) % 15]]
        })
        .collect::<Vec<_>>();
    let g = Tensor::from_f32(grid.clone(), &[2, 3, 5, 2]).unwrap();
    let mut cases = 0usize;
    let mut values = 0usize;
    let mut max_error = 0f64;
    let mut unsupported = 0usize;
    for padding in [P::Zeros, P::Border, P::Reflection] {
        for align_corners in [false, true] {
            for interpolation in [I::Bilinear, I::Nearest] {
                let config = G {
                    interpolation,
                    padding,
                    align_corners,
                    nearest_convention: GN::RoundThenPad,
                };
                let attrs = vec![
                    attr_s(
                        "mode",
                        match interpolation {
                            I::Bilinear => "bilinear",
                            I::Nearest => "nearest",
                        },
                    ),
                    attr_s(
                        "padding_mode",
                        match padding {
                            P::Zeros => "zeros",
                            P::Border => "border",
                            P::Reflection => "reflection",
                        },
                    ),
                    attr_i("align_corners", u64::from(align_corners)),
                ];
                for dtype in [DType::F32, DType::F64] {
                    let xx = x.cast(dtype).unwrap();
                    let gg = g.cast(dtype).unwrap();
                    let expected = grid_sample2d(&xx, &gg, config, L::default()).unwrap();
                    let result = run_case(
                        &exe,
                        &temp,
                        make_model(true, [3, 5], attrs.clone(), dtype == DType::F64),
                        payload([3, 5], &xx, Some(&gg), &expected),
                        cases,
                    );
                    cases += 1;
                    if let Some((n, e)) = result {
                        values += n;
                        max_error = max_error.max(e);
                    } else {
                        assert_eq!(dtype, DType::F64);
                        unsupported += 1;
                    }
                }
            }
        }
    }
    for hw in [[1, 1], [5, 7]] {
        for coordinate in [
            C::HalfPixel,
            C::PytorchHalfPixel,
            C::AlignCorners,
            C::Asymmetric,
        ] {
            for interpolation in [
                RI::Linear,
                RI::Nearest(RN::RoundPreferFloor),
                RI::Nearest(RN::RoundPreferCeil),
                RI::Nearest(RN::Floor),
                RI::Nearest(RN::Ceil),
            ] {
                let config = R {
                    output_hw: hw,
                    coordinate,
                    interpolation,
                };
                let mut attrs = vec![attr_s(
                    "coordinate_transformation_mode",
                    match coordinate {
                        C::HalfPixel => "half_pixel",
                        C::PytorchHalfPixel => "pytorch_half_pixel",
                        C::AlignCorners => "align_corners",
                        C::Asymmetric => "asymmetric",
                        _ => unreachable!(),
                    },
                )];
                match interpolation {
                    RI::Linear => attrs.push(attr_s("mode", "linear")),
                    RI::Nearest(m) => {
                        attrs.push(attr_s("mode", "nearest"));
                        attrs.push(attr_s(
                            "nearest_mode",
                            match m {
                                RN::RoundPreferFloor => "round_prefer_floor",
                                RN::RoundPreferCeil => "round_prefer_ceil",
                                RN::Floor => "floor",
                                RN::Ceil => "ceil",
                            },
                        ));
                    }
                }
                let expected = resize2d(&x, config, L::default()).unwrap();
                let (n, e) = run_case(
                    &exe,
                    &temp,
                    make_model(false, hw, attrs, false),
                    payload(hw, &x, None, &expected),
                    cases,
                )
                .expect("supported F32 resize");
                cases += 1;
                values += n;
                max_error = max_error.max(e);
            }
        }
    }
    println!("actual ONNX Runtime 1.22 CPU native resample: {} same serialized model cases, {values} scalar outputs max abs {max_error:e}; {unsupported} actual F64 kernel unsupported probes",cases-unsupported);
    println!("F64 independent Rust math remains separately verified");
}
