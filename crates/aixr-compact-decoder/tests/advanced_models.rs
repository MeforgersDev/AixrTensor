#[path = "support/advanced.rs"]
mod support;
use aixr_compact_decoder::advanced::{self, CacheType, SessionConfig};
use support::*;

fn compare(a: &[Vec<f32>], b: &[Vec<f64>], tol: f64) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut max_error = 0f64;
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.len(), b.len());
        for (j, (&a, &b)) in a.iter().zip(b).enumerate() {
            let error = (a as f64 - b).abs();
            max_error = max_error.max(error);
            assert!(
                error <= tol + tol * b.abs(),
                "row {i} col {j}: {a} != {b}, error {error}"
            );
        }
    }
    max_error
}

#[test]
fn actual_native_models_match_independent_full_sequence_oracle() {
    let mut max_error = 0f64;
    let mut count = 0;
    for &case in CASES {
        let f = fixture(case);
        let bytes = f.wire.encode();
        let model =
            advanced::load(&bytes, &Default::default()).unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let mut s = model.session().unwrap();
        let actual = s
            .append(&TOKENS)
            .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let independent = f.oracle(&TOKENS, &vec![CacheType::F32; f.q.len()], f.context);
        let e = compare(&actual, &independent, 4e-6);
        eprintln!(
            "{case}: {} independent logits, max abs={e:.12e}, stats={:?}",
            TOKENS.len() * f.vocab,
            s.stats()
        );
        count += TOKENS.len() * f.vocab;
        max_error = max_error.max(e);
        assert_eq!(
            model.weight_report().encoded_bytes,
            f.wire.encoded_payload_bytes()
        );
        let owned = 4 * f
            .wire
            .tensors
            .values()
            .filter(|t| t.shape.len() == 1)
            .map(|t| t.values.len())
            .sum::<usize>();
        assert_eq!(model.weight_report().owned_vector_bytes, owned);
        let work = s.stats();
        assert_eq!(work.tokens, TOKENS.len());
        assert_eq!(work.routed_expert_calls, TOKENS.len() * f.q.len() * f.used);
        assert_eq!(
            work.shared_expert_calls,
            if f.shared > 0 {
                TOKENS.len() * f.q.len()
            } else {
                0
            }
        );
        let expected_cache =
            f.kv.iter()
                .map(|kv| 8 * kv * f.head * TOKENS.len())
                .sum::<usize>();
        assert_eq!(work.logical_cache_bytes, expected_cache);
        assert!(work.backing_cache_bytes >= work.logical_cache_bytes);
        let mut incremental = model.session().unwrap();
        for (i, &token) in TOKENS.iter().enumerate() {
            assert_eq!(incremental.decode(token).unwrap(), actual[i]);
        }
        assert_eq!(
            incremental
                .cache_report()
                .unwrap()
                .iter()
                .map(|x| x.logical_payload)
                .sum::<usize>(),
            expected_cache
        );
        s.rewind(3).unwrap();
        assert_eq!(s.append(&TOKENS[3..]).unwrap(), actual[3..]);
    }
    eprintln!("{count} exact-shape independently computed native/model logits; max error={max_error:.12e}");
}
#[test]
fn heterogeneous_typed_pages_copy_on_write_and_failure_are_transactional() {
    let f = fixture("deci");
    let bytes = f.wire.encode();
    let model = advanced::load(&bytes, &Default::default()).unwrap();
    let dtypes = vec![CacheType::F16, CacheType::Bf16, CacheType::F32];
    let cfg = SessionConfig {
        context: 24,
        page_tokens: 4,
        cache_types: dtypes.clone(),
    };
    let mut s = model.session_with(cfg.clone()).unwrap();
    let actual = s.append(&TOKENS).unwrap();
    let max = compare(&actual, &f.oracle(&TOKENS, &dtypes, 24), 5e-5);
    let r = s.cache_report().unwrap();
    let width: Vec<_> = f.kv.iter().map(|k| k * f.head).collect();
    for (i, report) in r.iter().enumerate() {
        assert_eq!(report.width, width[i]);
        assert_eq!(report.dtype, dtypes[i]);
        assert_eq!(report.pages, 3);
        assert_eq!(
            report.logical_payload,
            2 * TOKENS.len() * width[i] * dtypes[i].bytes()
        );
        assert_eq!(report.backing_bytes, report.logical_payload);
    }
    s.rewind(7).unwrap();
    let before = s.cache_report().unwrap();
    let mut child = s.fork().unwrap();
    assert_eq!(
        s.cache_report()
            .unwrap()
            .iter()
            .map(|r| r.shared_pages)
            .sum::<usize>(),
        6
    );
    let old = child.cache_report().unwrap();
    assert!(child.append(&[f.vocab]).is_err());
    assert_eq!(old, child.cache_report().unwrap());
    let mut calls = 0;
    let err = child.append_with_cancel(&TOKENS[7..], || {
        calls += 1;
        calls == 5
    });
    assert!(err.is_err());
    assert_eq!(child.position(), 7);
    assert_eq!(old, child.cache_report().unwrap());
    let mut different = TOKENS[..7].to_vec();
    different.extend([0, 3, 5, 2]);
    let other = child.append(&different[7..]).unwrap();
    let independent = f.oracle(&different, &dtypes, 24);
    compare(&other, &independent[7..], 5e-5);
    assert_eq!(s.position(), 7);
    assert_eq!(
        s.cache_report()
            .unwrap()
            .iter()
            .map(|r| r.shared_pages)
            .sum::<usize>(),
        3
    );
    assert_eq!(
        before.iter().map(|r| r.logical_payload).sum::<usize>(),
        s.stats().logical_cache_bytes
    );
    assert_eq!(s.append(&TOKENS[7..]).unwrap(), actual[7..]);
    assert_ne!(other, actual[7..11]);
    let dense = model
        .session_with(SessionConfig {
            cache_types: vec![CacheType::F32; 3],
            ..cfg
        })
        .unwrap();
    assert_eq!(dense.position(), 0);
    eprintln!(
        "compact heterogeneous cache oracle max={max:.12e}, actual logical/backing report={r:?}"
    );
}
#[test]
fn malformed_geometry_factors_and_budget_refuse_before_execution() {
    let f = fixture("llama-long");
    let mut wrong = f.clone();
    wrong.wire.tensors.remove("rope_factors_long.weight");
    assert!(advanced::load(&wrong.wire.encode(), &Default::default()).is_err());
    wrong = f.clone();
    wrong
        .wire
        .tensors
        .get_mut("rope_factors_short.weight")
        .unwrap()
        .values[0] = 0.;
    assert!(advanced::load(&wrong.wire.encode(), &Default::default()).is_err());
    wrong = f.clone();
    wrong
        .wire
        .tensors
        .get_mut("blk.0.attn_qkv.weight")
        .unwrap()
        .shape
        .reverse();
    assert!(advanced::load(&wrong.wire.encode(), &Default::default()).is_err());
    // Duplicate packed + separate Q projection is ambiguous, even if shape is valid.
    wrong = f.clone();
    wrong.wire.tensors.insert(
        "blk.0.attn_q.weight".into(),
        wrong.wire.tensors["blk.0.attn_output.weight"].clone(),
    );
    assert!(advanced::load(&wrong.wire.encode(), &Default::default()).is_err());
    let bytes = f.wire.encode();
    let limited = advanced::load(
        &bytes,
        &advanced::Limits {
            max_cache_bytes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(limited.session().is_err());
    let limited = advanced::load(
        &bytes,
        &advanced::Limits {
            max_dot_terms: 1,
            ..Default::default()
        },
    )
    .unwrap();
    // Weight validation/preflight can be independent of available dot terms.
    let mut s = limited.session().unwrap();
    assert!(s.decode(1).is_err());
    assert_eq!(s.position(), 0);
    assert!(s.cache_report().unwrap().iter().all(|p| p.pages == 0));
    let m = advanced::load(&bytes, &Default::default()).unwrap();
    let mut s = m
        .session_with(SessionConfig {
            context: 3,
            page_tokens: 2,
            cache_types: vec![CacheType::F32; 2],
        })
        .unwrap();
    assert!(s.append(&[1, 2, 3, 4]).is_err());
    assert_eq!(s.position(), 0);
}
#[test]
fn independent_top_k_router_policy_and_stable_ties() {
    let mut count = 0;
    for n in 1..=20 {
        let logits: Vec<_> = (0..n)
            .map(|i| ((i * 13 + 7) % 11) as f32 / 4. - 2.)
            .collect();
        for k in 1..=n {
            for normalize in [true, false] {
                let a = advanced::route(&logits, k, normalize).unwrap();
                let mut reference: Vec<_> = (0..n).collect();
                reference.sort_by(|&i, &j| logits[j].total_cmp(&logits[i]).then(i.cmp(&j)));
                reference.truncate(k);
                assert_eq!(a.iter().map(|x| x.0).collect::<Vec<_>>(), reference);
                let denom = if normalize {
                    reference
                        .iter()
                        .map(|&i| f64::from(logits[i]).exp())
                        .sum::<f64>()
                } else {
                    logits.iter().map(|&v| f64::from(v).exp()).sum()
                };
                for (i, p) in a {
                    assert!((f64::from(p) - f64::from(logits[i]).exp() / denom).abs() < 2e-7);
                    count += 1;
                }
            }
        }
    }
    assert!(advanced::route(&[f32::INFINITY], 1, true).is_err());
    assert!(advanced::route(&[0.], 0, true).is_err());
    assert_eq!(
        advanced::route(&[0., 0., 0.], 2, true).unwrap(),
        vec![(0, 0.5), (1, 0.5)]
    );
    eprintln!("{count} independent selected probabilities");
}

#[test]
fn shared_typed_prefix_store_counts_unique_pages_and_isolates_context() {
    use advanced::{PrefixLimits, PrefixStore};
    let f = fixture("deci");
    let bytes = f.wire.encode();
    let model = advanced::load(&bytes, &Default::default()).unwrap();
    let config = SessionConfig {
        context: 24,
        page_tokens: 4,
        cache_types: vec![CacheType::F16, CacheType::Bf16, CacheType::F32],
    };
    let mut store = PrefixStore::new(
        &model,
        PrefixLimits {
            max_entries: 2,
            max_backing_bytes: 4096,
            max_token_metadata: 64,
        },
    )
    .unwrap();
    let mut initial = model.session_with(config.clone()).unwrap();
    initial.append(&TOKENS[..8]).unwrap();
    store.remember(&initial).unwrap();
    let prefix_report = store.report().unwrap();
    assert_eq!(prefix_report.entries, 1);
    assert_eq!(prefix_report.distinct_pages, 6);
    let mut branch = TOKENS[..8].to_vec();
    branch.extend([0, 0, 3, 1]);
    let new = store.prefill(config.clone(), &branch).unwrap();
    assert_eq!(new.reused_tokens, 8);
    let expected = model
        .session_with(config.clone())
        .unwrap()
        .append(&branch)
        .unwrap();
    assert_eq!(new.suffix_logits, expected[8..]);
    assert_eq!(new.session.history(), &branch);
    store.remember(&new.session).unwrap();
    let shared = store.report().unwrap();
    assert_eq!(shared.distinct_pages, 9);
    assert_eq!(shared.entries, 2);
    assert_eq!(
        shared.backing_bytes,
        new.session.stats().backing_cache_bytes
    );
    assert_eq!(shared.hits, 1);
    assert_eq!(shared.reused_tokens, 8);
    let whole = store.prefill(config.clone(), &branch).unwrap();
    assert_eq!(whole.reused_tokens, branch.len() - 1);
    assert_eq!(whole.suffix_logits, expected[branch.len() - 1..]);
    let before = store.report().unwrap();
    assert!(store
        .prefill_with_cancel(config.clone(), &branch, || true)
        .is_err());
    assert_eq!(store.report().unwrap(), before);
    // Changed cache dtype and context policy intentionally cannot reuse
    // retained K/V, even though the same tokens exist.
    let different = SessionConfig {
        cache_types: vec![CacheType::F32; 3],
        ..config.clone()
    };
    let fresh = store.prefill(different.clone(), &branch).unwrap();
    assert_eq!(fresh.reused_tokens, 0);
    assert_eq!(
        fresh.suffix_logits,
        model
            .session_with(different)
            .unwrap()
            .append(&branch)
            .unwrap()
    );
    let mut third = model.session_with(config.clone()).unwrap();
    third.append(&[9, 1, 2, 3, 4, 5, 6, 7]).unwrap();
    store.remember(&third).unwrap();
    let r = store.report().unwrap();
    assert_eq!(r.entries, 2);
    assert!(r.evictions >= 1);
    assert!(r.backing_bytes <= 4096);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for k in 0..8 {
            let mut session = initial.fork().unwrap();
            handles.push(scope.spawn(move || {
                let ids = [k, k + 1, k + 2];
                (ids, session.append(&ids).unwrap())
            }));
        }
        for h in handles {
            let (ids, logits) = h.join().unwrap();
            let mut oracle = model.session_with(config.clone()).unwrap();
            oracle.append(&TOKENS[..8]).unwrap();
            assert_eq!(oracle.append(&ids).unwrap(), logits);
        }
    });
    assert_eq!(initial.history(), &TOKENS[..8]);
    eprintln!("typed multi-sequence prefix actual page report: initial={prefix_report:?} shared={shared:?} retained={r:?}");
}

#[test]
fn advanced_cli_uses_native_compact_model_and_checked_inputs() {
    let f = fixture("deci");
    let path = std::env::temp_dir().join(format!("aixr-advanced-cli-{}.gguf", std::process::id()));
    std::fs::write(&path, f.wire.encode()).unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-advanced-decoder"))
        .args([
            "--context",
            "16",
            "--cache-types",
            "f16,bf16,f32",
            "--page-tokens",
            "4",
        ])
        .arg(&path)
        .args(TOKENS.map(|n| n.to_string()))
        .output()
        .unwrap();
    assert!(run.status.success(), "{:?}", run);
    let text = String::from_utf8(run.stdout).unwrap();
    assert_eq!(text.lines().count(), TOKENS.len());
    let native: Vec<Vec<f32>> = text
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let mut parts = line.split(',');
            assert_eq!(parts.next(), Some("step"));
            assert_eq!(parts.next().unwrap().parse::<usize>().unwrap(), i);
            parts.map(|s| s.parse::<f32>().unwrap()).collect()
        })
        .collect();
    compare(
        &native,
        &f.oracle(
            &TOKENS,
            &[CacheType::F16, CacheType::Bf16, CacheType::F32],
            16,
        ),
        5e-5,
    );
    let rejected = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-advanced-decoder"))
        .args(["--cache-types", "f16"])
        .arg(&path)
        .arg("1")
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn replacing_identical_logical_prefix_rechecks_unique_physical_budget() {
    let fixture = fixture("deci");
    let bytes = fixture.wire.encode();
    let model = advanced::load(&bytes, &Default::default()).unwrap();
    let config = SessionConfig {
        context: 24,
        page_tokens: 4,
        cache_types: vec![CacheType::F16, CacheType::Bf16, CacheType::F32],
    };
    let mut store = advanced::PrefixStore::new(
        &model,
        advanced::PrefixLimits {
            max_entries: 4,
            max_backing_bytes: 1920,
            max_token_metadata: 64,
        },
    )
    .unwrap();
    let mut first = model.session_with(config.clone()).unwrap();
    first.append(&TOKENS[..8]).unwrap();
    store.remember(&first).unwrap();
    let mut branch = first.fork().unwrap();
    branch.append(&TOKENS[8..]).unwrap();
    store.remember(&branch).unwrap();
    assert_eq!(store.report().unwrap().backing_bytes, 1920);
    let mut independent = model.session_with(config.clone()).unwrap();
    independent.append(&TOKENS[..8]).unwrap();
    // Same tokens and policy but new physical pages. Old early replacement
    // path would have left 3200 bytes resident in a 1920-byte retention cap.
    store.remember(&independent).unwrap();
    let report = store.report().unwrap();
    assert_eq!(report.entries, 1);
    assert_eq!(report.evictions, 1);
    assert_eq!(report.backing_bytes, 1280);
    let from_prefix = store.prefill(config, &TOKENS).unwrap();
    assert_eq!(from_prefix.reused_tokens, 8);
    assert_eq!(
        from_prefix.suffix_logits,
        branch
            .fork()
            .and_then(|mut s| {
                s.rewind(8)?;
                s.append(&TOKENS[8..])
            })
            .unwrap()
    );
}

#[test]
fn gemma2_sliding_window_pattern_and_work_admission_match_real_math() {
    let f = fixture("gemma2-pattern");
    let bytes = f.wire.encode();
    let native = advanced::load(&bytes, &Default::default()).unwrap();
    let mut window = native.session().unwrap();
    let output = window.append(&TOKENS).unwrap();
    let window_terms = window.stats().dot_terms;
    let mut dense_fixture = f.clone();
    dense_fixture.wire.set(
        "gemma2.attention.sliding_window_pattern",
        support_meta_for_dense(),
    );
    // All-global pattern keeps weights unchanged, but attention must differ
    // after the four-token boundary; compare work on actual native paths.
    let dense_bytes = dense_fixture.wire.encode();
    let dense = advanced::load(&dense_bytes, &Default::default()).unwrap();
    let mut global = dense.session().unwrap();
    let global_output = global.append(&TOKENS).unwrap();
    let expected_saved: usize = (0..TOKENS.len())
        .map(|pos| (pos + 1).saturating_sub(4))
        .sum::<usize>()
        * (2 * 16 * 2);
    assert_eq!(global.stats().dot_terms - window_terms, expected_saved);
    assert_ne!(&output[4..], &global_output[4..]);
    let limits = advanced::Limits {
        max_dot_terms: window_terms,
        ..Default::default()
    };
    let bounded = advanced::load(&bytes, &limits).unwrap();
    assert_eq!(bounded.session().unwrap().append(&TOKENS).unwrap(), output);
    let denied = advanced::load(&dense_bytes, &limits).unwrap();
    let mut s = denied.session().unwrap();
    assert!(s.append(&TOKENS).is_err());
    assert_eq!(s.position(), 0);
    let incompatible = advanced::load(&bytes, &Default::default())
        .unwrap()
        .with_gemma_fp16_gelu()
        .unwrap();
    assert_ne!(native.identity(), incompatible.identity());
    let compatible_logits = incompatible.session().unwrap().append(&TOKENS).unwrap();
    compare(
        &compatible_logits,
        &f.oracle_policy(&TOKENS, &[CacheType::F32; 3], f.context, true),
        4e-6,
    );
    eprintln!(
        "native Gemma2 attention window work={window_terms}, dense work={}, actual savings {}",
        global.stats().dot_terms,
        expected_saved
    );
}
