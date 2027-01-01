use aixr_gguf::{
    convert::{prepare, Calibration, CandidateStatus, Decision, ErrorGate, Metrics, Policy, Rule},
    encoder::{decode_block, encode_block, EncodeType},
    parse,
    writer::{plan, repack, TensorSpec},
    Limits, Type, Value,
};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};
const FORMATS: [EncodeType; 10] = [
    EncodeType::F32,
    EncodeType::F16,
    EncodeType::Bf16,
    EncodeType::Q4_0,
    EncodeType::Q8_0,
    EncodeType::Q2K,
    EncodeType::Q3K,
    EncodeType::Q4K,
    EncodeType::Q5K,
    EncodeType::Q6K,
];

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 + seed * 29 + i / 17 * 71) % 251) as f32 / 125. - 1.)
        .collect()
}
fn fixture() -> Vec<u8> {
    let metadata = BTreeMap::from([
        ("general.alignment", Value::U32(128)),
        ("general.architecture", Value::String("llama")),
        ("general.name", Value::String("native converter \u{262f}")),
        ("custom.u8", Value::U8(0xfe)),
        ("custom.i8", Value::I8(-104)),
        ("custom.u16", Value::U16(65501)),
        ("custom.i16", Value::I16(-32211)),
        ("custom.u32", Value::U32(0xdeadbeef)),
        ("custom.i32", Value::I32(i32::MIN)),
        ("custom.u64", Value::U64(u64::MAX)),
        ("custom.i64", Value::I64(i64::MIN)),
        ("custom.f32", Value::F32(f32::from_bits(0x7fc0abcd))),
        ("custom.f64", Value::F64(f64::from_bits(0xfff800000000abcd))),
        ("custom.bool", Value::Bool(true)),
        (
            "custom.array",
            Value::Array {
                kind: 6,
                items: vec![Value::F32(-0.), Value::F32(f32::from_bits(0x7fc00001))],
            },
        ),
        (
            "custom.empty",
            Value::Array {
                kind: 8,
                items: vec![],
            },
        ),
    ]);
    let specs = vec![
        TensorSpec {
            name: "token_embd.weight",
            dimensions: vec![256, 3],
            dtype: Type::F32,
        },
        TensorSpec {
            name: "output_norm.weight",
            dimensions: vec![256],
            dtype: Type::F32,
        },
        TensorSpec {
            name: "blk.0.attn_q.weight",
            dimensions: vec![256, 5],
            dtype: Type::F32,
        },
        TensorSpec {
            name: "blk.1.attn_q.weight",
            dimensions: vec![32, 7],
            dtype: Type::F32,
        },
        TensorSpec {
            name: "blk.1.ffn_up.weight",
            dimensions: vec![31, 2],
            dtype: Type::F32,
        },
    ];
    let p = plan(&metadata, specs, &Limits::default(), 1 << 20).unwrap();
    let mut out = Vec::new();
    let mut seed = 0;
    p.write_to(&mut out, |t, w| {
        for x in values(t.dimensions.iter().product(), seed) {
            w.write_all(&x.to_le_bytes())?;
        }
        seed += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(out.len(), p.total_bytes());
    out
}
fn compare_bits(a: &Value<'_>, b: &Value<'_>) {
    match (a, b) {
        (Value::F32(x), Value::F32(y)) => assert_eq!(x.to_bits(), y.to_bits()),
        (Value::F64(x), Value::F64(y)) => assert_eq!(x.to_bits(), y.to_bits()),
        (Value::Array { kind: k, items: x }, Value::Array { kind: l, items: y }) => {
            assert_eq!(k, l);
            assert_eq!(x.len(), y.len());
            for (a, b) in x.iter().zip(y) {
                compare_bits(a, b)
            }
        }
        _ => assert_eq!(a, b),
    }
}
#[test]
fn metadata_and_padding_roundtrip_and_no_payload_alias() {
    let bytes = fixture();
    let l = Limits::default();
    let g = parse(&bytes, &l).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.alignment, 128);
    assert_eq!(g.data_offset() % 128, 0);
    let specs = g
        .descriptors()
        .iter()
        .map(|d| TensorSpec {
            name: d.name,
            dimensions: d.dimensions.clone(),
            dtype: d.dtype,
        })
        .collect();
    let p = plan(&g.metadata, specs, &l, 1 << 20).unwrap();
    let mut replica = Vec::new();
    p.write_to(&mut replica, |t, w| {
        w.write_all(g.tensor(t.name)?.bytes())?;
        Ok(())
    })
    .unwrap();
    assert_eq!(replica, bytes);
    for d in g.descriptors() {
        assert_eq!(d.offset % 128, 0);
        let end = g.data_offset() + d.offset + d.bytes;
        let pad = d.bytes.next_multiple_of(128) - d.bytes;
        assert!(bytes[end..end + pad].iter().all(|&b| b == 0));
    }
    let copy = parse(&replica, &l).unwrap();
    for (k, v) in &g.metadata {
        compare_bits(v, &copy.metadata[k]);
    }
}
#[test]
fn every_wire_encoder_deterministic_zero_extremes_and_generated_error_bounds() {
    // Absolute tolerances set independently from observed error. For signed
    // small codes clipping may trade max error for weighted least squares.
    let mut count = 0;
    for f in FORMATS {
        let (n, b) = f.dtype().block();
        let max_rel = match f {
            EncodeType::F32 => 0.,
            EncodeType::F16 => 0.001,
            EncodeType::Bf16 => 0.006,
            EncodeType::Q2K => 0.48,
            EncodeType::Q3K => 0.34,
            EncodeType::Q4_0 | EncodeType::Q4K => 0.18,
            EncodeType::Q5K => 0.11,
            EncodeType::Q6K => 0.06,
            EncodeType::Q8_0 => 0.018,
            EncodeType::Tq1_0
            | EncodeType::Tq2_0
            | EncodeType::Ptq1_0
            | EncodeType::Iq4Nl
            | EncodeType::Iq4Xs
            | EncodeType::Iq2Xxs
            | EncodeType::Iq2Xs
            | EncodeType::Iq3Xxs
            | EncodeType::Iq1S
            | EncodeType::Iq3S
            | EncodeType::Iq2S
            | EncodeType::Iq1M => unreachable!("new formats have independent tests"),
        };
        for seed in 0..24 {
            let x: Vec<_> = if seed == 0 {
                vec![0.; n]
            } else if seed == 1 {
                vec![-0.; n]
            } else if seed == 2 {
                vec![0.125; n]
            } else if seed == 3 {
                vec![-0.75; n]
            } else {
                values(n, seed)
            };
            let w = vec![1.; n];
            let mut p = vec![0; b];
            let mut again = vec![0xaa; b];
            let mut y = vec![0.; n];
            encode_block(f, &x, &w, &mut p).unwrap();
            encode_block(f, &x, &w, &mut again).unwrap();
            assert_eq!(p, again);
            decode_block(f.dtype(), &p, &mut y).unwrap();
            let (err, base) = x.iter().zip(&y).fold((0f64, 0f64), |(a, b), (&x, &y)| {
                let x = f64::from(x);
                let y = f64::from(y);
                (a + (x - y).powi(2), b + x * x)
            });
            let relative = if base == 0. {
                assert_eq!(err, 0.);
                0.
            } else {
                (err / base).sqrt()
            };
            assert!(relative <= max_rel, "{f:?} seed={seed} relative={relative}");
            count += n;
        }
        let mut bad = vec![1.; n];
        bad[0] = f32::NAN;
        assert!(encode_block(f, &bad, &vec![1.; n], &mut vec![0; b]).is_err());
        assert!(encode_block(f, &vec![1.; n], &vec![-1.; n], &mut vec![0; b]).is_err());
        assert!(decode_block(f.dtype(), &vec![0; b - 1], &mut vec![0.; n]).is_err());
    }
    println!("independent bounded F64 error check {count} encoded scalars");
}
fn rule(candidates: Vec<EncodeType>, gate: ErrorGate, fallback: bool) -> Rule {
    Rule {
        candidates,
        gate,
        preserve_on_failure: fallback,
    }
}
fn permissive() -> ErrorGate {
    ErrorGate {
        max_abs: 1.,
        max_relative_l2: 0.5,
        max_weighted_relative_l2: 0.5,
    }
}
fn setup() -> Policy {
    Policy {
        matrix: rule(
            vec![EncodeType::Q2K, EncodeType::Q8_0, EncodeType::F16],
            permissive(),
            false,
        ),
        per_tensor: BTreeMap::new(),
        per_layer: BTreeMap::new(),
        calibration: BTreeMap::new(),
        max_total_elements: 1 << 20,
        max_candidate_elements: 1 << 20,
        max_output_bytes: 1 << 20,
    }
}
fn exact_metrics(x: &[f32], y: &[f32], imp: &[f64]) -> Metrics {
    let mut max_abs = 0f64;
    let mut sum = 0.;
    let mut base = 0.;
    let mut ws = 0.;
    let mut wb = 0.;
    for (i, (&x, &y)) in x.iter().zip(y).enumerate() {
        let x = f64::from(x);
        let y = f64::from(y);
        let e = x - y;
        max_abs = max_abs.max(e.abs());
        sum += e * e;
        base += x * x;
        ws += imp[i % imp.len()] * e * e;
        wb += imp[i % imp.len()] * x * x;
    }
    Metrics {
        elements: x.len(),
        max_abs,
        relative_l2: (sum / base).sqrt(),
        weighted_relative_l2: (ws / wb).sqrt(),
        rmse: (sum / x.len() as f64).sqrt(),
    }
}
#[test]
fn calibrated_policy_acceptance_per_layer_per_tensor_and_exact_payload_accounting() {
    let bytes = fixture();
    let l = Limits::default();
    let g = parse(&bytes, &l).unwrap();
    let mut p = setup();
    p.per_layer
        .insert(0, rule(vec![EncodeType::Q6K], permissive(), false));
    p.per_tensor.insert(
        "blk.0.attn_q.weight".into(),
        rule(vec![EncodeType::Q4K], permissive(), false),
    );
    let profile: Vec<_> = (0..3 * 256)
        .map(|i| if i % 256 < 32 { 4. } else { 0.125 })
        .collect();
    let cal = Calibration::from_rows(256, &profile, 3).unwrap();
    assert_eq!(cal.samples(), 3);
    assert_eq!(&cal.importance()[..32], &[1.; 32]);
    assert_eq!(cal.importance()[32], 1. / 1024.);
    p.calibration.insert("blk.0.attn_q.weight".into(), cal);
    let q = prepare(&g, &p, &l).unwrap();
    let mut out = Vec::new();
    q.write_to(&mut out).unwrap();
    let artifact = parse(&out, &l).unwrap();
    let r = q.report();
    assert_eq!(r.tensors[0].output_type, Type::Q2K);
    assert_eq!(r.tensors[1].decision, Decision::PreserveVector);
    assert_eq!(r.tensors[2].output_type, Type::Q4K);
    assert_eq!(r.tensors[2].calibration_samples, 3);
    assert_eq!(r.tensors[3].output_type, Type::Q8_0);
    assert_eq!(r.tensors[4].output_type, Type::F16);
    assert_eq!(r.output_file_bytes, out.len());
    assert_eq!(
        r.output_payload_bytes,
        artifact.descriptors().iter().map(|t| t.bytes).sum()
    );
    assert!(r.output_payload_bytes < r.input_payload_bytes / 2);
    assert!(artifact.tensor("output.weight").is_err()); // tied output remains implicit
    assert_eq!(
        artifact.tensor("output_norm.weight").unwrap().bytes(),
        g.tensor("output_norm.weight").unwrap().bytes()
    );
    assert_eq!(
        artifact.metadata["general.quantization_version"],
        Value::U32(2)
    );
    for (key, v) in &g.metadata {
        compare_bits(v, &artifact.metadata[key]);
    }
    let mut scalars = 0;
    for d in &r.tensors {
        let x = g.tensor(&d.name).unwrap().decode().unwrap();
        let y = artifact.tensor(&d.name).unwrap().decode().unwrap();
        let imp = p
            .calibration
            .get(&d.name)
            .map(Calibration::importance)
            .unwrap_or(&[1.]);
        if let Decision::Convert(f) = d.decision {
            let report = d.candidates.iter().find(|c| c.format == f).unwrap();
            let CandidateStatus::Measured {
                metrics,
                accepted: true,
            } = report.status
            else {
                panic!("selected candidate is unqualified")
            };
            assert_eq!(metrics, exact_metrics(&x, &y, imp));
            scalars += x.len();
        } else {
            assert_eq!(x, y)
        }
    }
    let mut again = Vec::new();
    q.write_to(&mut again).unwrap();
    assert_eq!(out, again);
    println!(
        "mixed conversion {scalars} independently checked weight scalars; payload {} -> {}",
        r.input_payload_bytes, r.output_payload_bytes
    );
}
#[test]
fn calibration_fitting_changes_actual_codes_and_improves_measured_weighted_error() {
    let f = EncodeType::Q4_0;
    let n = 32;
    let mut x = values(n, 21);
    x[0] = 8.;
    x[1] = -7.;
    let mut weights = vec![1.; n];
    weights[0] = 0.0001;
    weights[1] = 0.0001;
    let mut weighted = vec![0; 18];
    let mut uniform = vec![0; 18];
    encode_block(f, &x, &weights, &mut weighted).unwrap();
    encode_block(f, &x, &[1.; 32], &mut uniform).unwrap();
    let mut y = vec![0.; n];
    let mut z = vec![0.; n];
    decode_block(f.dtype(), &weighted, &mut y).unwrap();
    decode_block(f.dtype(), &uniform, &mut z).unwrap();
    let a = exact_metrics(&x, &y, &weights);
    let b = exact_metrics(&x, &z, &weights);
    println!(
        "weighted diagonal error {} -> {}",
        b.weighted_relative_l2, a.weighted_relative_l2
    );
    assert!(a.weighted_relative_l2 < b.weighted_relative_l2);
    assert_ne!(weighted, uniform);
}
#[test]
fn strict_work_limits_reject_failure_no_fallback_or_misconfiguration() {
    let bytes = fixture();
    let l = Limits::default();
    let g = parse(&bytes, &l).unwrap();
    let mut p = setup();
    p.max_candidate_elements = 100;
    assert!(prepare(&g, &p, &l).is_err());
    p = setup();
    p.max_output_bytes = 100;
    assert!(prepare(&g, &p, &l).is_err());
    p = setup();
    p.max_total_elements = 100;
    assert!(prepare(&g, &p, &l).is_err());
    p = setup();
    p.per_layer.insert(89, p.matrix.clone());
    assert!(prepare(&g, &p, &l).is_err());
    p = setup();
    p.per_tensor
        .insert("missing.weight".into(), p.matrix.clone());
    assert!(prepare(&g, &p, &l).is_err());
    p = setup();
    p.calibration.insert(
        "token_embd.weight".into(),
        Calibration::from_rows(32, &[1.; 32], 1).unwrap(),
    );
    assert!(prepare(&g, &p, &l).is_err());
    p = setup();
    p.matrix = rule(
        vec![EncodeType::Q4K],
        ErrorGate {
            max_abs: 0.,
            max_relative_l2: 0.,
            max_weighted_relative_l2: 0.,
        },
        false,
    );
    assert!(prepare(&g, &p, &l).is_err());
    p.matrix.preserve_on_failure = true;
    let q = prepare(&g, &p, &l).unwrap();
    assert_eq!(
        q.report().input_payload_bytes,
        q.report().output_payload_bytes
    );
    assert!(q
        .report()
        .tensors
        .iter()
        .any(|t| t.decision == Decision::PreserveFallback));
    for rows in [&[][..], &[0.; 4][..], &[f32::NAN; 4][..], &[1.; 3][..]] {
        assert!(Calibration::from_rows(4, rows, 10).is_err());
    }
    assert!(Calibration::from_rows(2, &[1.; 4], 1).is_err());
}
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-w18-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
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
#[test]
fn atomic_writer_races_no_clobber_and_discards_failed_output() {
    let t = Temp::new();
    let output = t.0.join("model.gguf");
    let bytes = fixture();
    let l = Limits::default();
    let g = parse(&bytes, &l).unwrap();
    let specs = g
        .descriptors()
        .iter()
        .map(|d| TensorSpec {
            name: d.name,
            dimensions: d.dimensions.clone(),
            dtype: d.dtype,
        })
        .collect();
    let p = plan(&g.metadata, specs, &l, 1 << 20).unwrap();
    assert!(p.write_atomic(&output, |_, _| Ok(())).is_err());
    assert!(!output.exists());
    assert_eq!(fs::read_dir(&t.0).unwrap().count(), 0);
    assert!(p
        .write_atomic(&output, |_, w| {
            w.write_all(&vec![0; 1 << 16])?;
            Ok(())
        })
        .is_err());
    assert!(!output.exists());
    std::thread::scope(|s| {
        let calls: Vec<_> = (0..4)
            .map(|_| s.spawn(|| repack(&g, &output, &l, 1 << 20).is_ok()))
            .collect();
        assert_eq!(
            calls
                .into_iter()
                .map(|x| x.join().unwrap())
                .filter(|&x| x)
                .count(),
            1
        );
    });
    assert_eq!(fs::read(&output).unwrap(), bytes);
    assert_eq!(fs::read_dir(&t.0).unwrap().count(), 1);
    let input = t.0.join("input.gguf");
    fs::write(&input, &bytes).unwrap();
    let bad = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-quantize"))
        .arg(&input)
        .arg(&output)
        .args(["q4k,f16", "1", "0.5", "0.5"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert_eq!(fs::read(&output).unwrap(), bytes);
    let cli = t.0.join("cli.gguf");
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-quantize"))
        .arg(&input)
        .arg(&cli)
        .args([
            "q4k,f16",
            "1",
            "0.5",
            "0.5",
            "--tensor",
            "token_embd.weight=q6k",
            "--layer",
            "0=q5k",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let cli_bytes = fs::read(cli).unwrap();
    let cli_g = parse(&cli_bytes, &l).unwrap();
    assert_eq!(
        cli_g
            .tensor("token_embd.weight")
            .unwrap()
            .descriptor()
            .dtype,
        Type::Q6K
    );
    assert_eq!(
        cli_g
            .tensor("blk.0.attn_q.weight")
            .unwrap()
            .descriptor()
            .dtype,
        Type::Q5K
    );
}
#[test]
fn writer_rejects_malformed_headers_before_output() {
    let l = Limits::default();
    let spec = |dtype| TensorSpec {
        name: "x",
        dimensions: vec![17, 2],
        dtype,
    };
    assert!(plan(&BTreeMap::new(), vec![spec(Type::Q4_0)], &l, 1024).is_err());
    assert!(plan(
        &BTreeMap::new(),
        vec![spec(Type::F32), spec(Type::F32)],
        &l,
        1024
    )
    .is_err());
    assert!(plan(
        &BTreeMap::from([(
            "bad",
            Value::Array {
                kind: 4,
                items: vec![Value::I32(1)]
            }
        )]),
        vec![],
        &l,
        1024
    )
    .is_err());
    assert!(plan(
        &BTreeMap::from([("general.alignment", Value::U32(3))]),
        vec![],
        &l,
        1024
    )
    .is_err());
    assert!(plan(
        &BTreeMap::new(),
        vec![spec(Type::F32)],
        &Limits {
            max_elements: 1,
            ..l.clone()
        },
        1024
    )
    .is_err());
    assert!(plan(&BTreeMap::new(), vec![spec(Type::F32)], &l, 10).is_err());
}
