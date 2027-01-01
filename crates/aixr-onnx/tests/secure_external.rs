#![cfg(any(target_os = "linux", windows))]
use aixr_onnx::{import_typed, load_typed_external, ExternalLimits, TypedOnnxSession};
use aixr_typed_graph::{Data, Limits, Literal, TensorSet};
#[cfg(target_os = "linux")]
use std::os::unix::fs::symlink;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static ID: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-secure-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn var(mut n: u64) -> Vec<u8> {
    let mut b = vec![];
    while n >= 128 {
        b.push(n as u8 | 128);
        n >>= 7;
    }
    b.push(n as u8);
    b
}
fn int(f: u32, v: u64) -> Vec<u8> {
    [var(u64::from(f) << 3), var(v)].concat()
}
fn field(f: u32, b: &[u8]) -> Vec<u8> {
    [
        var((u64::from(f) << 3) | 2),
        var(b.len() as u64),
        b.to_vec(),
    ]
    .concat()
}
fn string(f: u32, s: &str) -> Vec<u8> {
    field(f, s.as_bytes())
}
fn msg(f: u32, b: Vec<Vec<u8>>) -> Vec<u8> {
    field(f, &b.concat())
}
fn value(f: u32, name: &str) -> Vec<u8> {
    msg(
        f,
        vec![
            string(1, name),
            msg(
                2,
                vec![msg(
                    1,
                    vec![int(1, 7), msg(2, vec![msg(1, vec![int(1, 3)])])],
                )],
            ),
        ],
    )
}
fn metadata(k: &str, v: &str) -> Vec<u8> {
    msg(13, vec![string(1, k), string(2, v)])
}
fn tensor(name: &str, entries: &[(&str, &str)], inline: bool) -> Vec<u8> {
    let mut t = vec![int(1, 3), int(2, 7), string(8, name), int(14, 1)];
    for (k, v) in entries {
        t.push(metadata(k, v));
    }
    if inline {
        t.push(field(9, &[0; 24]));
    }
    msg(5, t)
}
fn model(entries: &[(&str, &str)], inline: bool, twice: bool) -> Vec<u8> {
    let mut g = vec![
        value(11, "X"),
        value(12, "Y"),
        tensor("W", entries, inline),
        msg(
            1,
            vec![
                string(1, "X"),
                string(1, "W"),
                string(2, if twice { "Z" } else { "Y" }),
                string(4, "Add"),
            ],
        ),
    ];
    if twice {
        g.push(tensor("Q", entries, false));
        g.push(msg(
            1,
            vec![
                string(1, "Z"),
                string(1, "Q"),
                string(2, "Y"),
                string(4, "Add"),
            ],
        ));
    }
    [int(1, 7), msg(8, vec![int(2, 13)]), msg(7, g)].concat()
}
fn weights(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn run(m: aixr_onnx::TypedOnnxModel) -> Vec<i64> {
    let mut s = TypedOnnxSession::new(m, Default::default(), Default::default()).unwrap();
    let r = s
        .run(&TensorSet::from([(
            "X".into(),
            Literal {
                shape: vec![3],
                data: Data::I64(vec![1, 2, 3]),
            },
        )]))
        .unwrap();
    match &r.outputs["Y"].data {
        Data::I64(x) => x.clone(),
        _ => panic!(),
    }
}
#[test]
fn range_native_execution_and_bytes_api_stays_closed() {
    let t = Temp::new();
    let d = t.0.join("bundle");
    fs::create_dir(&d).unwrap();
    fs::create_dir(d.join("weights")).unwrap();
    fs::write(d.join("weights/w.bin"), weights(&[99, 10, -20, 80, 123])).unwrap();
    let b = model(
        &[
            ("location", "weights/w.bin"),
            ("offset", "8"),
            ("length", "24"),
        ],
        false,
        false,
    );
    fs::write(d.join("m.onnx"), &b).unwrap();
    assert!(import_typed(&b, &Limits::default()).is_err());
    assert_eq!(
        run(load_typed_external(
            &t.0,
            "bundle/m.onnx",
            &Limits::default(),
            ExternalLimits::default()
        )
        .unwrap()),
        vec![11, -18, 83]
    );
    // Omitted length means the exact remainder, not silently ignoring trailing bytes.
    let b = model(
        &[("location", "weights/w.bin"), ("offset", "16")],
        false,
        false,
    );
    fs::write(d.join("m.onnx"), &b).unwrap();
    assert_eq!(
        run(load_typed_external(
            &t.0,
            "bundle/m.onnx",
            &Limits::default(),
            ExternalLimits::default()
        )
        .unwrap()),
        vec![-19, 82, 126]
    );
}
#[test]
fn reject_path_alias_ranges_mixed_payload_and_metadata() {
    let t = Temp::new();
    let base = t.0.join("dir");
    fs::create_dir(&base).unwrap();
    fs::write(base.join("w"), weights(&[3, 4, 5])).unwrap();
    fs::write(t.0.join("outside"), weights(&[6, 7, 8])).unwrap();
    #[cfg(target_os = "linux")]
    symlink(t.0.join("outside"), base.join("link")).unwrap();
    #[cfg(target_os = "linux")]
    symlink(&t.0, base.join("linkdir")).unwrap();
    #[cfg(windows)]
    {
        let status = std::process::Command::new("cmd.exe")
            .args(["/D", "/C", "mklink", "/J"])
            .arg(base.join("linkdir"))
            .arg(&t.0)
            .status()
            .unwrap();
        assert!(status.success(), "actual Windows junction fixture creation");
    }
    fs::hard_link(t.0.join("outside"), base.join("hard")).unwrap();
    let cases = [
        vec![("location", "../outside")],
        vec![("location", "/etc/passwd")],
        #[cfg(target_os = "linux")]
        vec![("location", "link")],
        vec![("location", "linkdir/outside")],
        vec![("location", "hard")],
        vec![("location", "./w")],
        vec![("location", "C:\\w")],
        vec![("location", "dir//w")],
        vec![("location", "w"), ("offset", "1")],
        vec![("location", "w"), ("offset", "18446744073709551615")],
        vec![("location", "w"), ("length", "23")],
        vec![("location", "w"), ("offset", "-1")],
        vec![("location", "w"), ("location", "w")],
        vec![("location", "w"), ("checksum", "anything")],
        vec![("offset", "0")],
    ];
    for c in cases {
        fs::write(base.join("m.onnx"), model(&c, false, false)).unwrap();
        assert!(
            load_typed_external(
                &t.0,
                "dir/m.onnx",
                &Limits::default(),
                ExternalLimits::default()
            )
            .is_err(),
            "{c:?}"
        );
    }
    fs::write(
        base.join("m.onnx"),
        model(&[("location", "w")], true, false),
    )
    .unwrap();
    assert!(load_typed_external(
        &t.0,
        "dir/m.onnx",
        &Limits::default(),
        ExternalLimits::default()
    )
    .is_err());
    assert!(load_typed_external(
        &t.0,
        "../dir/m.onnx",
        &Limits::default(),
        ExternalLimits::default()
    )
    .is_err());
    #[cfg(target_os = "linux")]
    symlink(base.join("m.onnx"), t.0.join("model-link")).unwrap();
    #[cfg(target_os = "linux")]
    assert!(load_typed_external(
        &t.0,
        "model-link",
        &Limits::default(),
        ExternalLimits::default()
    )
    .is_err());
    #[cfg(windows)]
    fs::remove_dir(base.join("linkdir")).unwrap();
}
#[test]
fn aggregate_count_and_shape_budgets_before_loading() {
    let t = Temp::new();
    fs::write(t.0.join("w"), weights(&[1, 2, 3])).unwrap();
    fs::write(t.0.join("m"), model(&[("location", "w")], false, true)).unwrap();
    let load = |p| load_typed_external(&t.0, "m", &Limits::default(), p);
    assert!(load(ExternalLimits {
        max_external_bytes: 47,
        ..Default::default()
    })
    .is_err());
    assert!(load(ExternalLimits {
        max_external_tensors: 1,
        ..Default::default()
    })
    .is_err());
    assert_eq!(
        run(load(ExternalLimits {
            max_external_bytes: 48,
            max_external_tensors: 2,
            ..Default::default()
        })
        .unwrap()),
        vec![3, 6, 9]
    );
}

#[test]
fn actual_external_checksum_identity_and_reference() {
    let t = Temp::new();
    let base = t.0.join("bundle");
    fs::create_dir(&base).unwrap();
    let path = base.join("weights.bin");
    let bytes = weights(&[99, 10, -20, 80, 123]);
    fs::write(&path, &bytes).unwrap();
    // Full file digest; not a hash of the selected 24-byte tensor range.
    // Independent Node/OpenSSL SHA1 fixture.
    let hash = "7ccf32ac1bad1df4ebfcbf84b0d348d618409514";
    let input = base.join("in.bin");
    let mut fixture = b"AXTBIN01".to_vec();
    fixture.extend(1u32.to_le_bytes());
    fixture.extend(1u32.to_le_bytes());
    fixture.extend([4, 1, 0, 0]);
    fixture.extend(24u64.to_le_bytes());
    fixture.push(b'X');
    fixture.extend(3u64.to_le_bytes());
    fixture.extend(weights(&[1, 2, 3]));
    fs::write(&input, fixture).unwrap();
    let m = base.join("model.onnx");
    let output = base.join("out.bin");
    let reference = std::env::var("AIXR_EXTERNAL_ORT").ok();
    let mut comparisons = 0;
    for (offset, expected) in [
        ("0", vec![100, 12, -17]),
        ("8", vec![11, -18, 83]),
        ("16", vec![-19, 82, 126]),
    ] {
        for twice in [false, true] {
            for upper in [false, true] {
                let supplied = if upper {
                    hash.to_uppercase()
                } else {
                    hash.to_owned()
                };
                fs::write(
                    &m,
                    model(
                        &[
                            ("location", "weights.bin"),
                            ("offset", offset),
                            ("length", "24"),
                            ("checksum", &supplied),
                        ],
                        false,
                        twice,
                    ),
                )
                .unwrap();
                let actual = run(load_typed_external(
                    &t.0,
                    "bundle/model.onnx",
                    &Limits::default(),
                    ExternalLimits {
                        max_checksum_bytes: 40,
                        ..Default::default()
                    },
                )
                .unwrap());
                let expected2: Vec<_> = expected
                    .iter()
                    .zip([1, 2, 3])
                    .map(|(y, x)| if twice { 2 * y - x } else { *y })
                    .collect();
                assert_eq!(actual, expected2);
                if let Some(ref exe) = reference {
                    let run = std::process::Command::new(exe)
                        .arg(&m)
                        .arg(&input)
                        .arg(&output)
                        .output()
                        .unwrap();
                    assert!(
                        run.status.success(),
                        "{}",
                        String::from_utf8_lossy(&run.stderr)
                    );
                    let result = fs::read(&output).unwrap();
                    assert_eq!(&result[..8], b"AXTBIN01");
                    assert_eq!(&result[16..20], &[4, 1, 0, 0]);
                    assert_eq!(result[28], b'Y');
                    assert_eq!(result.len(), 61);
                    let values: Vec<_> = result[37..]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|x| i64::from_le_bytes(*x))
                        .collect();
                    assert_eq!(values, actual);
                    comparisons += values.len();
                }
            }
        }
    }
    assert!(load_typed_external(
        &t.0,
        "bundle/model.onnx",
        &Limits::default(),
        ExternalLimits {
            max_checksum_bytes: 39,
            ..Default::default()
        }
    )
    .is_err());
    let mut corrupted = bytes.clone();
    corrupted[39] ^= 1;
    fs::write(&path, corrupted).unwrap();
    assert!(load_typed_external(
        &t.0,
        "bundle/model.onnx",
        &Limits::default(),
        ExternalLimits::default()
    )
    .is_err());
    fs::write(&path, bytes).unwrap();
    fs::write(
        &m,
        model(
            &[
                ("location", "weights.bin"),
                ("offset", "8"),
                ("length", "24"),
                ("checksum", "0000000000000000000000000000000000000000"),
            ],
            false,
            false,
        ),
    )
    .unwrap();
    assert!(load_typed_external(
        &t.0,
        "bundle/model.onnx",
        &Limits::default(),
        ExternalLimits::default()
    )
    .is_err());
    println!("12 native checksum range cases; {comparisons} actual same-file ORT values (0 means reference not supplied)");
}
