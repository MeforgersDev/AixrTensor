#[path = "support/safe_fixture.rs"]
mod support;
use aixr_compact_decoder::{load_llama_safetensors, Limits};
use aixr_model_loader::safetensors::{parse_file, LlamaSafeModel};
fn refs(f: &support::Fixture) -> Vec<(&str, &[u8])> {
    f.shards
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect()
}
#[test]
fn exact_owned_sharded_native_execution_and_raw_payload_borrow() {
    let l = Limits::default();
    for (tied, mixed) in [(true, true), (false, true), (true, false)] {
        let f = support::fixture(tied, mixed);
        let shards = refs(&f);
        let m = LlamaSafeModel::parse(&f.config, Some(&f.index), &shards, &l.loader, 3).unwrap();
        assert_eq!(m.file_count(), 3);
        let p = m.payload("token_embd.weight").unwrap().bytes;
        assert!(
            shards
                .iter()
                .any(|(_, s)| p.as_ptr() >= s.as_ptr()
                    && p.as_ptr_range().end <= s.as_ptr_range().end)
        );
        let a = load_llama_safetensors(&m, &l).unwrap();
        assert_eq!(a.weight_report().tied_output, tied);
        let ids = [1, 3, 4, 3];
        let full = a.session().unwrap().append(&ids).unwrap();
        let mut s = a.session().unwrap();
        let step = ids
            .into_iter()
            .flat_map(|i| s.append(&[i]).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(full, step);
        let mut rev = shards.clone();
        rev.reverse();
        let n = LlamaSafeModel::parse(&f.config, Some(&f.index), &rev, &l.loader, 3).unwrap();
        assert_eq!(m.fingerprint(), n.fingerprint());
        let report = a.weight_report();
        assert!(report.borrowed_matrix_bytes > 0);
        assert!(report.owned_norm_bytes > 0);
        if mixed {
            assert!(report.f16_matrices > 0 && report.bf16_matrices > 0);
        }
    }
}
#[test]
fn strict_config_index_bounds_and_duplicate_missing_shards() {
    let l = Limits::default();
    let f = support::fixture(true, true);
    let r = refs(&f);
    assert!(LlamaSafeModel::parse(&f.config, None, &r, &l.loader, 3).is_err());
    assert!(LlamaSafeModel::parse(&f.config, Some(&f.index), &r[..2], &l.loader, 3).is_err());
    assert!(LlamaSafeModel::parse(&f.config, Some(&f.index), &r, &l.loader, 2).is_err());
    assert!(
        LlamaSafeModel::parse(&f.config, Some(&f.index), &[r[0], r[1], r[1]], &l.loader, 3)
            .is_err()
    );
    let mut bad = r.clone();
    bad[0].0 = "../model.safetensors";
    assert!(LlamaSafeModel::parse(&f.config, Some(&f.index), &bad, &l.loader, 3).is_err());
    let mut bad = r.clone();
    bad[0].1 = &bad[0].1[..bad[0].1.len() - 1];
    assert!(LlamaSafeModel::parse(&f.config, Some(&f.index), &bad, &l.loader, 3).is_err());
    assert!(LlamaSafeModel::parse(
        &f.config,
        Some(&f.index),
        &r,
        &aixr_model_loader::Limits {
            max_file_bytes: 64,
            ..l.loader.clone()
        },
        3
    )
    .is_err());
    let config = String::from_utf8(f.config.clone()).unwrap();
    for (a, b) in [
        ("\"rope_scaling\":null", "\"rope_scaling\":{}"),
        (
            "\"tie_word_embeddings\":true",
            "\"tie_word_embeddings\":false",
        ),
        ("\"attention_bias\":false", "\"attention_bias\":true"),
        ("\"hidden_size\":32", "\"hidden_size\":31"),
        ("\"hidden_act\":\"silu\"", "\"hidden_act\":\"relu\""),
        ("\"model_type\":\"llama\"", "\"model_type\":\"qwen2\""),
        (
            "\"hidden_size\":32",
            "\"hidden_size\":32,\"hidden_size\":32",
        ),
    ] {
        assert!(LlamaSafeModel::parse(
            config.replace(a, b).as_bytes(),
            Some(&f.index),
            &r,
            &l.loader,
            3
        )
        .is_err());
    }
    let index = String::from_utf8(f.index.clone()).unwrap();
    for (a, b) in [
        ("model-00001-of-00003.safetensors", "../unsafe.safetensors"),
        (
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
        ),
        ("model.embed_tokens.weight", "unrecognized.weight"),
    ] {
        assert!(LlamaSafeModel::parse(
            &f.config,
            Some(index.replace(a, b).as_bytes()),
            &r,
            &l.loader,
            3
        )
        .is_err());
    }
}
fn file(header: &str, n: usize) -> Vec<u8> {
    let mut b = (header.len() as u64).to_le_bytes().to_vec();
    b.extend(header.as_bytes());
    b.resize(b.len() + n, 0);
    b
}
#[test]
fn safe_header_fuzz_bounds_zero_scalar_and_disjoint_intervals() {
    let l = Limits::default();
    let good = file(
        r#"{"__metadata__":{"format":"pt"},"zero":{"dtype":"F32","shape":[0,4],"data_offsets":[0,0]},"scalar":{"dtype":"F16","shape":[],"data_offsets":[0,2]},"matrix":{"dtype":"BF16","shape":[2,3],"data_offsets":[2,14]}}"#,
        14,
    );
    let s = parse_file(&good, &l.loader).unwrap();
    assert_eq!(s.metadata["format"], "pt");
    assert_eq!(s.tensors["matrix"].bytes.len(), 12);
    for h in [
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,2]}}"#,
        r#"{"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F16","shape":[18446744073709551615,3],"data_offsets":[0,4]}}"#,
    ] {
        assert!(parse_file(&file(h, 4), &l.loader).is_err(), "{h}");
    }
    for i in 0..good.len() {
        assert!(parse_file(&good[..i], &l.loader).is_err(), "truncation {i}");
    }
    // Deterministic malformed-header mutations must return errors or a fully
    // checked parse; no panics or out-of-file borrowed payloads.
    let mut n = 0;
    for i in 0..good.len() {
        for bit in [1, 16, 128] {
            let mut b = good.clone();
            b[i] ^= bit;
            if let Ok(p) = parse_file(&b, &l.loader) {
                for t in p.tensors.values() {
                    assert!(
                        t.bytes.as_ptr() >= b.as_ptr()
                            && t.bytes.as_ptr_range().end <= b.as_ptr_range().end
                    );
                }
            }
            n += 1;
        }
    }
    println!("bounded safetensors mutations: {n}");
}

#[test]
fn actual_cli_reads_explicit_named_shards_and_exports_atomically() {
    use std::fs;
    let f = support::fixture(true, false);
    let directory =
        std::env::temp_dir().join(format!("aixr-safetensor-cli-{}", std::process::id()));
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fs::create_dir(&directory).unwrap();
    let _clean = Cleanup(directory.clone());
    let config = directory.join("config.json");
    fs::write(&config, &f.config).unwrap();
    let index = directory.join("model.safetensors.index.json");
    fs::write(&index, &f.index).unwrap();
    let paths = f
        .shards
        .iter()
        .map(|(n, b)| {
            let p = directory.join(n);
            fs::write(&p, b).unwrap();
            p
        })
        .collect::<Vec<_>>();
    let out = directory.join("export.gguf");
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-safetensors"))
        .arg(config)
        .arg(index)
        .args(&paths)
        .arg("--export")
        .arg(&out)
        .args(["--", "1", "3", "4"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert_eq!(
        stdout
            .lines()
            .filter(|s| s.starts_with("position="))
            .count(),
        3
    );
    let bytes = fs::read(out).unwrap();
    let l = Limits::default();
    assert!(aixr_compact_decoder::load_llama(&bytes, &l).is_ok());
}

#[test]
fn single_file_vs_shards_and_explicit_tied_duplicate_are_exact() {
    let l = Limits::default();
    let f = support::fixture_sharded(true, true, 1, true);
    let r = refs(&f);
    let m = LlamaSafeModel::parse(&f.config, None, &r, &l.loader, 1).unwrap();
    let g = support::fixture(true, true);
    let refs = refs(&g);
    let sharded = LlamaSafeModel::parse(&g.config, Some(&g.index), &refs, &l.loader, 3).unwrap();
    let ids = [1, 3, 4, 7];
    assert_eq!(
        load_llama_safetensors(&m, &l)
            .unwrap()
            .session()
            .unwrap()
            .append(&ids)
            .unwrap(),
        load_llama_safetensors(&sharded, &l)
            .unwrap()
            .session()
            .unwrap()
            .append(&ids)
            .unwrap()
    );
    assert!(m.payload("output.weight").is_none());
    let mut bad = f.shards[0].1.clone();
    let last = bad.len() - 1;
    bad[last] ^= 1;
    assert!(
        LlamaSafeModel::parse(&f.config, None, &[(&f.shards[0].0, &bad)], &l.loader, 1).is_err()
    );
    let virtual_index = m.borrowed_index(&l.loader).unwrap();
    assert!(virtual_index.is_borrowed_index());
    assert!(aixr_gguf::convert::prepare(
        &virtual_index,
        &aixr_gguf::convert::Policy {
            matrix: aixr_gguf::convert::Rule {
                candidates: vec![aixr_gguf::encoder::EncodeType::F16],
                gate: aixr_gguf::convert::ErrorGate {
                    max_abs: 1.,
                    max_relative_l2: 1.,
                    max_weighted_relative_l2: 1.
                },
                preserve_on_failure: false
            },
            per_tensor: Default::default(),
            per_layer: Default::default(),
            calibration: Default::default(),
            max_total_elements: 1 << 20,
            max_candidate_elements: 1 << 20,
            max_output_bytes: 1 << 20
        },
        &l.loader.container
    )
    .is_err());
}
