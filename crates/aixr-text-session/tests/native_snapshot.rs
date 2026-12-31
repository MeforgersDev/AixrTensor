#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
mod support;
use aixr_text_session::{Budget, Engine, Error, Limits, Sampling, Scheduler, Status};
use aixr_tokenizer::EncodeSpecial;
use sha2::{Digest, Sha256};
fn budget(n: usize, b: usize) -> Budget {
    Budget {
        max_new_tokens: n,
        max_new_bytes: b,
    }
}
#[test]
fn standard_text_and_token_routes_exact_native_logits() {
    let f = fixture::spm_fixture(false, true);
    let data = f.encode();
    assert!(Engine::load(&data, Limits::default()).is_err());
    let engine = Engine::load_llama(&data, Limits::default()).unwrap();
    let a = engine
        .start_text("abc", EncodeSpecial::Literal, budget(4, 64))
        .unwrap();
    let b = engine.start_tokens(&[1, 19], budget(4, 64)).unwrap();
    assert_eq!(a.prompt(), [1, 19]);
    assert_eq!(a.logits(), b.logits());
    let c = engine
        .start_text("abc<eot>hello", EncodeSpecial::Recognize, budget(2, 64))
        .unwrap();
    assert_eq!(c.prompt(), [1, 19, 3, 24]);
    let mut scheduler = Scheduler::new(&engine);
    let id = scheduler
        .start_text(
            "abc",
            EncodeSpecial::Literal,
            budget(4, 64),
            Sampling::Greedy,
        )
        .unwrap();
    assert_eq!(scheduler.session(id).unwrap().logits(), a.logits());
    assert!(engine
        .start_text("abc<eot>hello", EncodeSpecial::Reject, budget(2, 64))
        .is_err());
}
#[test]
fn custom_and_standard_snapshot_continuation_all_states() {
    for standard in [false, true] {
        let bytes = if standard {
            fixture::spm_fixture(false, true).encode()
        } else {
            support::fixture(120, support::EOS, 259)
        };
        let e = if standard {
            Engine::load_llama(&bytes, Limits::default()).unwrap()
        } else {
            Engine::load(&bytes, Limits::default()).unwrap()
        };
        for sampler in [
            Sampling::Greedy,
            Sampling::Sample {
                temperature: 0.75,
                top_k: Some(5),
                top_p: 0.8,
                seed: 19,
            },
        ] {
            for stop_after in 0..5 {
                let text = if standard { "abc" } else { "a" };
                let mut a = e
                    .start_text_with_sampling(text, EncodeSpecial::Literal, budget(5, 64), sampler)
                    .unwrap();
                for _ in 0..stop_after {
                    a.step().unwrap();
                }
                if stop_after == 3 {
                    a.cancel();
                }
                let snapshot = a.checkpoint_native().unwrap();
                assert!(e.restore(&snapshot).is_err());
                let mut b = e.restore_native(&snapshot).unwrap();
                let mut replay = e.restore(&a.checkpoint().unwrap()).unwrap();
                assert_eq!(b.logits(), a.logits());
                assert_eq!(b.checkpoint_native().unwrap(), snapshot);
                assert_eq!(b.cache_bytes().unwrap(), a.cache_bytes().unwrap());
                assert_eq!(b.rng_state(), a.rng_state());
                a.run().unwrap();
                b.run().unwrap();
                replay.run().unwrap();
                assert_eq!(
                    a.checkpoint_native().unwrap(),
                    b.checkpoint_native().unwrap()
                );
                assert_eq!(
                    a.checkpoint_native().unwrap(),
                    replay.checkpoint_native().unwrap()
                );
                assert_eq!(a.generated(), b.generated());
                assert_eq!(a.logits(), b.logits());
                let mut scheduler = Scheduler::new(&e);
                let id = scheduler.restore_native(&snapshot).unwrap();
                assert_eq!(
                    scheduler.session(id).unwrap().checkpoint_native().unwrap(),
                    snapshot
                );
            }
        }
    }
    let bytes = support::fixture(120, support::EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    for (text, budget, status) in [
        ("!", budget(4, 64), Status::Eos),
        ("a", budget(4, 1), Status::ByteLimit),
        ("a", budget(0, 4), Status::TokenLimit),
    ] {
        let mut s = e.start_text(text, EncodeSpecial::Literal, budget).unwrap();
        assert_eq!(s.run().unwrap(), status);
        let restored = e.restore_native(&s.checkpoint_native().unwrap()).unwrap();
        assert_eq!(restored.status(), status);
        assert_eq!(
            restored.checkpoint_native().unwrap(),
            s.checkpoint_native().unwrap()
        );
    }
}
#[test]
fn native_state_rejects_truncation_recomputed_checksum_invalid_state_and_limits() {
    let bytes = support::fixture(120, support::EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let mut s = e
        .start_text("a", EncodeSpecial::Literal, budget(5, 64))
        .unwrap();
    s.step().unwrap();
    let snapshot = s.checkpoint_native().unwrap();
    for cut in 0..snapshot.len() {
        assert!(e.restore_native(&snapshot[..cut]).is_err())
    }
    let mut altered = snapshot.clone();
    altered[100] ^= 0x80;
    assert!(e.restore_native(&altered).is_err());
    // Recompute checksum after changing terminal status to TokenLimit when
    // the one committed token is below budget, or inserting nonfinite logits.
    let n = snapshot.len() - 32;
    let hlen = u64::from_le_bytes(snapshot[8..16].try_into().unwrap()) as usize;
    for (loc, raw) in [
        (32 + 44, vec![2]),
        (32 + hlen, f32::NAN.to_le_bytes().to_vec()),
    ] {
        let mut corrupt = snapshot.clone();
        corrupt[loc..loc + raw.len()].copy_from_slice(&raw);
        let digest = Sha256::digest(&corrupt[..n]);
        corrupt[n..].copy_from_slice(&digest);
        assert!(e.restore_native(&corrupt).is_err());
    }
    let limited = Engine::load(
        &bytes,
        Limits {
            max_checkpoint_bytes: snapshot.len() - 1,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(matches!(
        limited.restore_native(&snapshot),
        Err(Error::Limit(_))
    ));
    let limited = Engine::load(
        &bytes,
        Limits {
            max_batch_cache_bytes: 1,
            ..Limits::default()
        },
    )
    .unwrap();
    let mut scheduler = Scheduler::new(&limited);
    assert!(scheduler.restore_native(&snapshot).is_err());
    assert_eq!(scheduler.usage().unwrap().live_sequences, 0);
}
