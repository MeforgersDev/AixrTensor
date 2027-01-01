use aixr_vulkan::*;
use std::path::PathBuf;
fn fixture(rows: u32, cols: u32) -> StructuredTileProgram {
    let n = rows * cols;
    StructuredTileProgram {
        rows,
        cols,
        first: AffineMap2 {
            offset: 0,
            row_stride: cols as i32,
            col_stride: 1,
        },
        // Second plane is laid out transposed and reversed along row.
        second: AffineMap2 {
            offset: (n + rows - 1) as i32,
            row_stride: -1,
            col_stride: rows as i32,
        },
        bias: 0.5,
        terms: vec![
            StencilTerm {
                row: 0,
                col: 0,
                weight: 0.5,
            },
            StencilTerm {
                row: -1,
                col: 2,
                weight: 0.25,
            },
            StencilTerm {
                row: 2,
                col: -1,
                weight: -0.25,
            },
            StencilTerm {
                row: 0,
                col: -1,
                weight: 0.125,
            },
        ],
    }
}
fn reference(rows: u32, cols: u32, x: &[f32]) -> Vec<f32> {
    let n = (rows * cols) as usize;
    let producer = |r: i32, c: i32| {
        if r < 0 || c < 0 || r >= rows as i32 || c >= cols as i32 {
            0.
        } else {
            let a = x[(r as u32 * cols + c as u32) as usize] as f64;
            let b = x[n + (c as u32 * rows + rows - 1 - r as u32) as usize] as f64;
            a * b + 0.5
        }
    };
    let mut result = vec![];
    for i in 0..rows as i32 {
        for j in 0..cols as i32 {
            result.push(
                (0.5 * producer(i, j) + 0.25 * producer(i - 1, j + 2)
                    - 0.25 * producer(i + 2, j - 1)
                    + 0.125 * producer(i, j - 1)) as f32,
            );
        }
    }
    result
}
fn input(r: u32, c: u32) -> Vec<f32> {
    (0..r * c * 2)
        .map(|i| ((i * 17 % 51) as f32 - 25.) / 8.)
        .collect()
}
#[test]
fn tile_geometry_affine_bounds_and_native_cpu() {
    let mut checked = 0;
    for r in 1..10 {
        for c in 1..12 {
            let p = fixture(r, c);
            let x = input(r, c);
            assert_eq!(
                p.evaluate_cpu(&x, TileLimits::default()).unwrap(),
                reference(r, c, &x)
            );
            checked += r * c;
            let geometry = TileGeometry {
                rows: 3,
                cols: 5,
                vector_width: 4,
            };
            let shader = p.lower(x.len(), geometry, TileLimits::default()).unwrap();
            assert!(shader.source.contains("vec4"));
            assert!(shader.source.contains("barrier()"));
            assert_eq!(shader.plan.groups, [c.div_ceil(5), r.div_ceil(3), 1]);
            assert_eq!(shader.plan.shared_bytes, 7 * 9 * 4);
            assert!(p
                .lower(x.len() - 1, geometry, TileLimits::default())
                .is_err());
            assert!(p
                .lower(
                    x.len(),
                    geometry,
                    TileLimits {
                        scratch_bytes: 16,
                        padded_scalar_work: u64::MAX
                    }
                )
                .is_err());
            assert!(p
                .lower(
                    x.len(),
                    geometry,
                    TileLimits {
                        scratch_bytes: 65536,
                        padded_scalar_work: 1
                    }
                )
                .is_err());
        }
    }
    println!("99 native CPU geometry fixtures, {checked} exact independent output values");
}
#[test]
#[ignore = "actual Vulkan software or physical compute and shader tools required"]
fn actual_affine_halo_vectorized_tiling() {
    let infos = enumerate_devices().unwrap();
    let b = VulkanBackend::new_expected_uuid(0, infos[0].uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(b.info().kind, AdapterKind::SoftwareCpu);
    }
    let compiler = PathBuf::from(std::env::var_os("AIXR_GLSLANG").unwrap());
    let validator = PathBuf::from(std::env::var_os("AIXR_SPIRV_VAL").unwrap());
    let parent = std::env::temp_dir().join(format!("aixr-structured-tile-{}", std::process::id()));
    std::fs::create_dir(&parent).unwrap();
    let mut checks = 0;
    let mut dispatches = 0;
    for (r, c) in [(1, 1), (3, 7), (7, 3), (9, 17), (17, 11), (33, 35)] {
        let p = fixture(r, c);
        let x = input(r, c);
        let expected = reference(r, c, &x);
        let input = b.upload(&x).unwrap();
        for tile in [
            TileGeometry {
                rows: 3,
                cols: 5,
                vector_width: 1,
            },
            TileGeometry {
                rows: 8,
                cols: 7,
                vector_width: 2,
            },
            TileGeometry {
                rows: 16,
                cols: 13,
                vector_width: 4,
            },
        ] {
            let result = b
                .execute_structured_tile(
                    &p,
                    tile,
                    TileLimits::default(),
                    &input,
                    &compiler,
                    &validator,
                    &parent,
                )
                .unwrap();
            assert_eq!(result.output.len(), (r * c) as usize);
            assert_eq!(b.download(&result.output).unwrap(), expected);
            checks += expected.len();
            dispatches += 1;
        }
    }
    assert_eq!(std::fs::read_dir(&parent).unwrap().count(), 0);
    std::fs::remove_dir(parent).unwrap();
    println!("{dispatches} actual native dispatches, {checks} independent bit-exact output values");
}

// Minimal protobuf encoder for reference fixtures; this is not an ONNX
// engine or a Python dependency. The independent C ORT runner reads the same
// input bytes and actual model file.
type Enc = Vec<u8>;
fn var(mut v: u64) -> Enc {
    let mut out = vec![];
    while v >= 128 {
        out.push(v as u8 | 128);
        v >>= 7;
    }
    out.push(v as u8);
    out
}
fn int(f: u32, v: u64) -> Enc {
    let mut x = var(u64::from(f) << 3);
    x.extend(var(v));
    x
}
fn bytes(f: u32, v: &[u8]) -> Enc {
    let mut x = var(u64::from(f) << 3 | 2);
    x.extend(var(v.len() as u64));
    x.extend(v);
    x
}
fn string(f: u32, v: &str) -> Enc {
    bytes(f, v.as_bytes())
}
fn message(f: u32, v: Vec<Enc>) -> Enc {
    bytes(f, &v.concat())
}
fn vi(f: u32, name: &str, shape: &[u64]) -> Enc {
    let dims = shape.iter().map(|&d| message(1, vec![int(1, d)])).collect();
    message(
        f,
        vec![
            string(1, name),
            message(2, vec![message(1, vec![int(1, 1), message(2, dims)])]),
        ],
    )
}
fn initializer(name: &str, dt: u64, dims: &[u64], raw: &[u8]) -> Enc {
    message(
        5,
        vec![
            string(8, name),
            int(2, dt),
            bytes(1, &dims.iter().flat_map(|&n| var(n)).collect::<Vec<_>>()),
            bytes(9, raw),
        ],
    )
}
fn i64bytes(values: &[i64]) -> Enc {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn f32bytes(values: &[f32]) -> Enc {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn node(op: &str, inputs: &[&str], output: &str, attrs: Vec<Enc>) -> Enc {
    let mut v = inputs.iter().map(|n| string(1, n)).collect::<Vec<_>>();
    v.extend([string(2, output), string(4, op)]);
    v.extend(attrs);
    message(1, v)
}
fn ort_model(rows: u32, cols: u32) -> Enc {
    let n = u64::from(rows) * u64::from(cols);
    let ai = (0..n as i64).collect::<Vec<_>>();
    let bi = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (n + u64::from(c * rows + rows - 1 - r)) as i64))
        .collect::<Vec<_>>();
    let mut kernel = vec![0f32; 25];
    kernel[12] = 0.5;
    kernel[9] = 0.25;
    kernel[21] = -0.25;
    kernel[11] = 0.125;
    let fields = vec![
        string(2, "affine_halo_reference"),
        vi(11, "X", &[n * 2]),
        vi(12, "Y", &[1, 1, rows.into(), cols.into()]),
        initializer("AI", 7, &[n], &i64bytes(&ai)),
        initializer("BI", 7, &[n], &i64bytes(&bi)),
        initializer("bias", 1, &[], &f32bytes(&[0.5])),
        initializer(
            "shape",
            7,
            &[4],
            &i64bytes(&[1, 1, rows.into(), cols.into()]),
        ),
        initializer("K", 1, &[1, 1, 5, 5], &f32bytes(&kernel)),
        node("Gather", &["X", "AI"], "A", vec![]),
        node("Gather", &["X", "BI"], "B", vec![]),
        node("Mul", &["A", "B"], "M", vec![]),
        node("Add", &["M", "bias"], "P", vec![]),
        node("Reshape", &["P", "shape"], "R", vec![]),
        node(
            "Conv",
            &["R", "K"],
            "Y",
            vec![message(
                5,
                vec![string(1, "pads"), int(20, 7), bytes(8, &[2, 2, 2, 2])],
            )],
        ),
    ];
    [int(1, 7), message(8, vec![int(2, 13)]), message(7, fields)].concat()
}
fn transport(x: &[f32]) -> Enc {
    let mut b = b"AXTBIN01".to_vec();
    b.extend(1u32.to_le_bytes()); // one tensor
    b.extend(1u32.to_le_bytes()); // name bytes
    b.extend([1, 1, 0, 0]); // F32, rank1, reserved
    b.extend((x.len() as u64 * 4).to_le_bytes());
    b.push(b'X');
    b.extend((x.len() as u64).to_le_bytes());
    b.extend(f32bytes(x));
    b
}
#[test]
#[ignore = "official ORT 1.22 C runner, Vulkan and shader tools required"]
fn actual_onnxruntime_same_model_cpu_and_tiled_gpu() {
    let runner = PathBuf::from(std::env::var_os("AIXR_TILE_ORT").expect("set AIXR_TILE_ORT"));
    let compiler = PathBuf::from(std::env::var_os("AIXR_GLSLANG").unwrap());
    let validator = PathBuf::from(std::env::var_os("AIXR_SPIRV_VAL").unwrap());
    let infos = enumerate_devices().unwrap();
    let b = VulkanBackend::new_expected_uuid(0, infos[0].uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(b.info().kind, AdapterKind::SoftwareCpu);
    }
    let parent = std::env::temp_dir().join(format!("aixr-tile-ort-{}", std::process::id()));
    std::fs::create_dir(&parent).unwrap();
    let mut checked = 0;
    for (r, c) in [(1, 1), (3, 7), (7, 3), (9, 17), (17, 11), (33, 35)] {
        let p = fixture(r, c);
        let x = input(r, c);
        let model = parent.join("reference.onnx");
        let vals = parent.join("input.bin");
        let out = parent.join("output.bin");
        std::fs::write(&model, ort_model(r, c)).unwrap();
        std::fs::write(&vals, transport(&x)).unwrap();
        let status = std::process::Command::new(&runner)
            .args([&model, &vals, &out])
            .status()
            .unwrap();
        assert!(status.success());
        let raw = std::fs::read(&out).unwrap();
        assert_eq!(&raw[..8], b"AXTBIN01");
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 1);
        assert_eq!(&raw[12..20], &[1, 0, 0, 0, 1, 4, 0, 0]);
        assert_eq!(
            u64::from_le_bytes(raw[20..28].try_into().unwrap()),
            u64::from(r * c) * 4
        );
        assert_eq!(raw[28], b'Y');
        assert_eq!(raw.len(), 61 + (r * c) as usize * 4);
        let actual = raw[61..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        assert_eq!(actual, reference(r, c, &x));
        assert_eq!(actual, p.evaluate_cpu(&x, TileLimits::default()).unwrap());
        let input = b.upload(&x).unwrap();
        let result = b
            .execute_structured_tile(
                &p,
                TileGeometry {
                    rows: 8,
                    cols: 7,
                    vector_width: 4,
                },
                TileLimits::default(),
                &input,
                &compiler,
                &validator,
                &parent,
            )
            .unwrap();
        assert_eq!(actual, b.download(&result.output).unwrap());
        checked += actual.len();
    }
    std::fs::remove_dir_all(parent).unwrap();
    println!("{checked} exact same-input actual ORT, native CPU and tiled Vulkan outputs");
}
