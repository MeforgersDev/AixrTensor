mod support;
use aixr_decoder::Model;
use aixr_model_loader::*;
use support::*;

fn near(a: f32, b: f64) {
    assert!((a as f64 - b).abs() < 3e-6 * (1. + b.abs()), "{a} != {b}");
}
// Independent closed-form model: zero Q/K scores imply uniform causal attention.
// V and O are identity, gate/up identity, down is half identity.
fn scalar(tokens: &[usize]) -> Vec<[f64; 3]> {
    let table = [[1., 0.], [0., 2.], [-1., 1.]];
    fn norm(x: [f64; 2]) -> [f64; 2] {
        let den = ((x[0] * x[0] + x[1] * x[1]) / 2. + 0.25).sqrt();
        [x[0] / den, x[1] / den]
    }
    let mut total = [0.; 2];
    let mut out = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        let x = table[t];
        let v = norm(x);
        total[0] += v[0];
        total[1] += v[1];
        let r = [
            x[0] + total[0] / (i + 1) as f64,
            x[1] + total[1] / (i + 1) as f64,
        ];
        let n = norm(r);
        let y = norm([
            r[0] + 0.5 * n[0] * n[0] / (1. + (-n[0]).exp()),
            r[1] + 0.5 * n[1] * n[1] / (1. + (-n[1]).exp()),
        ]);
        out.push([y[0], y[1], y[0] - y[1]]);
    }
    out
}
#[test]
fn real_fixture_load_logits_and_bytes() {
    let file = fixture();
    let loaded = load(&file, &Limits::default()).unwrap();
    let reference = Model::new(config(), weights()).unwrap();
    let tokens = [0, 1, 2, 1, 0];
    let logits = loaded.model.prefill(&tokens).unwrap();
    assert_eq!(logits, reference.prefill(&tokens).unwrap());
    assert_eq!(
        logits,
        loaded.model.session().unwrap().append(&tokens).unwrap()
    );
    for (row, e) in logits.iter().zip(scalar(&tokens)) {
        for (&a, b) in row.iter().zip(e) {
            near(a, b);
        }
    }
    assert_eq!(loaded.report.tensor_count, 12);
    assert_eq!(loaded.report.f32_tensors, 10);
    assert_eq!(loaded.report.f16_tensors, 1);
    assert_eq!(loaded.report.bf16_tensors, 1);
    assert_eq!(loaded.report.dense_weight_bytes, 46 * 4);
    assert_eq!(loaded.report.encoded_weight_bytes, 46 * 4 - 16);
    assert_eq!(loaded.report.max_cache_bytes, 80);
}
#[test]
fn reject_metadata_and_tensor_mismatch() {
    let limits = Limits::default();
    assert!(matches!(
        load(
            &serialize(&tensors(), "llama", "adjacent-pairs-unscaled"),
            &limits
        ),
        Err(Error::InvalidMetadata("general.architecture"))
    ));
    assert!(matches!(
        load(
            &serialize(&tensors(), "aixr-decoder", "split-half"),
            &limits
        ),
        Err(Error::InvalidMetadata("aixr.rope_layout"))
    ));
    let mut ts = tensors();
    ts.pop();
    assert!(matches!(
        load(
            &serialize(&ts, "aixr-decoder", "adjacent-pairs-unscaled"),
            &limits
        ),
        Err(Error::MissingTensor(_))
    ));
    let mut ts = tensors();
    ts[0].name = "unknown.weight".into();
    assert!(matches!(
        load(
            &serialize(&ts, "aixr-decoder", "adjacent-pairs-unscaled"),
            &limits
        ),
        Err(Error::UnexpectedTensor(_))
    ));
    let mut ts = tensors();
    ts[0].dims = vec![1, 4];
    assert!(matches!(
        load(
            &serialize(&ts, "aixr-decoder", "adjacent-pairs-unscaled"),
            &limits
        ),
        Err(Error::Shape(_))
    ));
    let mut ts = tensors();
    ts[0].name = ts[1].name.clone();
    assert!(matches!(
        load(
            &serialize(&ts, "aixr-decoder", "adjacent-pairs-unscaled"),
            &limits
        ),
        Err(Error::Gguf(_))
    ));
    let mut ts = tensors();
    ts[0].dtype = 99;
    assert!(matches!(
        load(
            &serialize(&ts, "aixr-decoder", "adjacent-pairs-unscaled"),
            &limits
        ),
        Err(Error::Gguf(_))
    ));
}
#[test]
fn budget_and_truncation() {
    let file = fixture();
    for limits in [
        Limits {
            max_file_bytes: file.len() - 1,
            ..Limits::default()
        },
        Limits {
            max_weight_elements: 45,
            ..Limits::default()
        },
        Limits {
            max_cache_elements: 19,
            ..Limits::default()
        },
        Limits {
            max_sequence: 4,
            ..Limits::default()
        },
        Limits {
            max_layers: 0,
            ..Limits::default()
        },
    ] {
        assert!(load(&file, &limits).is_err());
    }
    for i in 0..file.len() {
        assert!(load(&file[..i], &Limits::default()).is_err());
    }
}
#[test]
fn reject_nonfinite_payload() {
    let mut ts = tensors();
    let t = ts.iter_mut().find(|t| t.name == "output.weight").unwrap();
    t.data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(
        load(
            &serialize(&ts, "aixr-decoder", "adjacent-pairs-unscaled"),
            &Limits::default()
        ),
        Err(Error::Decoder(aixr_decoder::Error::Nonfinite))
    ));
}
#[test]
fn file_and_cli() {
    let path = std::env::temp_dir().join(format!("aixr-loader-test-{}.gguf", std::process::id()));
    std::fs::write(&path, fixture()).unwrap();
    let loaded = load_file(&path, &Limits::default()).unwrap();
    assert_eq!(loaded.report.tensor_count, 12);
    let stdout = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-model-loader"))
        .arg(&path)
        .args(["0", "1", "2"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(stdout.status.success(), "{:?}", stdout.stderr);
    let text = String::from_utf8(stdout.stdout).unwrap();
    assert!(text.contains("position=2 token=2 logits="));
    assert!(text.contains("cache_payload_bytes=48"));
}

#[test]
fn quantized_matrices_expand_to_dense_f32() {
    let c = aixr_decoder::Config {
        width: 32,
        hidden: 32,
        max_elements: 100_000,
        ..config()
    };
    let mut ts = Vec::new();
    for (name, dims) in expected_shapes(&c).unwrap() {
        let count: usize = dims.iter().product();
        let (dtype, data) = match name.as_str() {
            "token_embd.weight" => {
                let mut data = Vec::new();
                for _ in 0..count / 32 {
                    data.extend(0x3800u16.to_le_bytes());
                    data.extend([0x99; 16]);
                }
                (2, data)
            }
            "output.weight" => {
                let mut data = Vec::new();
                for _ in 0..count / 32 {
                    data.extend(0x3800u16.to_le_bytes());
                    data.extend([2; 32]);
                }
                (8, data)
            }
            _ => {
                let value = if dims.len() == 1 { 1f32 } else { 0f32 };
                (0, (0..count).flat_map(|_| value.to_le_bytes()).collect())
            }
        };
        ts.push(FixtureTensor {
            name,
            dims,
            dtype,
            data,
        });
    }
    let raw = serialize_config(&ts, "aixr-decoder", "adjacent-pairs-unscaled", &c);
    let g = load(&raw, &Limits::default()).unwrap();
    assert_eq!((g.report.q4_tensors, g.report.q8_tensors), (1, 1));
    assert!(g.report.dense_weight_bytes > g.report.encoded_weight_bytes);
    let rows = g.model.prefill(&[0, 1]).unwrap();
    for row in rows {
        for val in row {
            near(val, 16.0 / 0.5f64.sqrt());
        }
    }
    let norm = ts
        .iter_mut()
        .find(|t| t.name == "output_norm.weight")
        .unwrap();
    norm.dtype = 2;
    norm.data = vec![0; 18];
    assert!(matches!(
        load(
            &serialize_config(&ts, "aixr-decoder", "adjacent-pairs-unscaled", &c),
            &Limits::default()
        ),
        Err(Error::Dtype(_))
    ));
}

#[test]
fn missing_and_unknown_metadata_are_rejected() {
    let mut raw = fixture();
    let key = b"aixr.rope_layout";
    let start = raw.windows(key.len()).position(|x| x == key).unwrap();
    raw[start] = b'X';
    assert!(matches!(
        load(&raw, &Limits::default()),
        Err(Error::UnknownMetadata(_))
    ));
}
