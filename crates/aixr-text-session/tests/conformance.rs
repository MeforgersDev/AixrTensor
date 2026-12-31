mod support;
use aixr_text_session::*;
use aixr_tokenizer::EncodeSpecial;
use support::*;

fn budget(n: usize) -> Budget {
    Budget {
        max_new_tokens: n,
        max_new_bytes: 32,
    }
}
fn fixture_bytes() -> Vec<u8> {
    fixture(120, EOS, 259)
}

#[test]
fn continuation_exact_and_native_w9_parity() {
    let bytes = fixture_bytes();
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let mut before = e
        .start_text("aab", EncodeSpecial::Reject, budget(4))
        .unwrap();
    assert_eq!(before.prompt(), [97, 256]);
    assert_eq!(before.step().unwrap(), Some(120));
    assert_eq!(before.step().unwrap(), Some(120));
    let cp = before.checkpoint().unwrap();
    let mut restored = e.restore(&cp).unwrap();
    assert_eq!(restored.checkpoint().unwrap(), cp);
    assert_eq!(
        restored.cache_bytes().unwrap(),
        before.cache_bytes().unwrap()
    );
    assert_eq!(restored.logits(), before.logits());
    assert_eq!(restored.run().unwrap(), Status::TokenLimit);
    before.run().unwrap();
    assert_eq!(restored.generated(), before.generated());
    assert_eq!(restored.logits(), before.logits());
    assert_eq!(restored.checkpoint().unwrap(), before.checkpoint().unwrap());
    let native = aixr_text_runtime::Runtime::load(&bytes, Default::default())
        .unwrap()
        .generate_text("aab", EncodeSpecial::Reject, 4)
        .unwrap();
    assert_eq!(native.generated_tokens, restored.generated());
    assert_eq!(native.next_logits, restored.logits());
    assert_eq!(native.cache_payload_bytes, restored.cache_bytes().unwrap());
}
#[test]
fn eos_byte_limit_cancel_and_terminal_restore() {
    let bytes = fixture_bytes();
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let mut eos = e.start_text("!", EncodeSpecial::Reject, budget(3)).unwrap();
    assert_eq!(eos.step().unwrap(), Some(EOS));
    assert_eq!(eos.status(), Status::Eos);
    assert_eq!(eos.cache_bytes().unwrap(), 256);
    let s = e.restore(&eos.checkpoint().unwrap()).unwrap();
    assert_eq!(s.status(), Status::Eos);
    assert_eq!(s.generated(), [EOS]);
    let mut bytes = e
        .start_text(
            "a",
            EncodeSpecial::Reject,
            Budget {
                max_new_tokens: 4,
                max_new_bytes: 1,
            },
        )
        .unwrap();
    assert_eq!(bytes.run().unwrap(), Status::ByteLimit);
    assert_eq!(bytes.generated_bytes(), b"x");
    assert_eq!(
        e.restore(&bytes.checkpoint().unwrap()).unwrap().status(),
        Status::ByteLimit
    );
    let mut cancelled = e.start_text("a", EncodeSpecial::Reject, budget(4)).unwrap();
    cancelled.step().unwrap();
    cancelled.cancel();
    let mut r = e.restore(&cancelled.checkpoint().unwrap()).unwrap();
    assert_eq!(r.status(), Status::Cancelled);
    assert_eq!(r.step().unwrap(), None);
    let s = e.start_text("a", EncodeSpecial::Reject, budget(0)).unwrap();
    assert_eq!(
        e.restore(&s.checkpoint().unwrap()).unwrap().status(),
        Status::TokenLimit
    );
}
#[test]
fn checkpoint_tamper_and_bounds() {
    let bytes = fixture_bytes();
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let mut s = e
        .start_text("ab", EncodeSpecial::Literal, budget(4))
        .unwrap();
    s.step().unwrap();
    let cp = s.checkpoint().unwrap();
    for i in 0..cp.len() {
        assert!(e.restore(&cp[..i]).is_err());
    }
    let mut altered = cp.clone();
    altered[12] ^= 1;
    assert!(matches!(e.restore(&altered), Err(Error::Fingerprint)));
    let mut altered = cp.clone();
    let n = altered.len();
    altered[n - 4..].copy_from_slice(&121u32.to_le_bytes());
    assert!(matches!(e.restore(&altered), Err(Error::HistoryMismatch)));
    let mut altered = cp.clone();
    altered[44] = 1; // fake EOS status
    assert!(matches!(e.restore(&altered), Err(Error::HistoryMismatch)));
    let different = fixture(121, EOS, 259);
    let other = Engine::load(&different, Limits::default()).unwrap();
    assert!(matches!(other.restore(&cp), Err(Error::Fingerprint)));
    let limited = Engine::load(
        &bytes,
        Limits {
            max_checkpoint_bytes: 16,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(limited.restore(&cp).is_err());
    assert!(limited
        .start_text("ab", EncodeSpecial::Reject, budget(1))
        .unwrap()
        .checkpoint()
        .is_err());
}
#[test]
fn bounded_batch_independent_eos_cancel_and_restore() {
    let bytes = fixture_bytes();
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let mut b = Batch::new(&e);
    let a = b
        .push(
            e.start_text("ab", EncodeSpecial::Reject, budget(3))
                .unwrap(),
        )
        .unwrap();
    let c = b
        .push(e.start_text("!", EncodeSpecial::Reject, budget(3)).unwrap())
        .unwrap();
    let d = b
        .push(e.start_text("a", EncodeSpecial::Reject, budget(3)).unwrap())
        .unwrap();
    assert_eq!(b.cache_bound(), 3 * 4 * 256);
    let r = b.round().unwrap();
    assert_eq!(r[a].as_ref().unwrap(), &Some(120));
    assert_eq!(r[c].as_ref().unwrap(), &Some(EOS));
    assert_eq!(r[d].as_ref().unwrap(), &Some(120));
    b.cancel(d).unwrap();
    while !b.all_stopped() {
        b.round().unwrap().into_iter().for_each(|r| {
            r.unwrap();
        });
    }
    assert_eq!(b.session(a).unwrap().generated(), [120, 120, 120]);
    assert_eq!(b.session(c).unwrap().status(), Status::Eos);
    assert_eq!(b.session(d).unwrap().status(), Status::Cancelled);
    let r = e
        .restore(&b.session(a).unwrap().checkpoint().unwrap())
        .unwrap();
    assert_eq!(r.generated(), [120, 120, 120]);
    let limited = Engine::load(
        &bytes,
        Limits {
            max_sequences: 1,
            max_batch_cache_bytes: 1024,
            ..Default::default()
        },
    )
    .unwrap();
    let mut b = Batch::new(&limited);
    b.push(
        limited
            .start_text("ab", EncodeSpecial::Reject, budget(3))
            .unwrap(),
    )
    .unwrap();
    assert!(b
        .push(
            limited
                .start_text("ab", EncodeSpecial::Reject, budget(3))
                .unwrap()
        )
        .is_err());
    assert!(b
        .push(
            e.start_text("ab", EncodeSpecial::Reject, budget(3))
                .unwrap()
        )
        .is_err());
    let limited = Engine::load(
        &bytes,
        Limits {
            max_batch_cache_bytes: 255,
            ..Default::default()
        },
    )
    .unwrap();
    let mut b = Batch::new(&limited);
    assert!(b
        .push(
            limited
                .start_text("ab", EncodeSpecial::Reject, budget(1))
                .unwrap()
        )
        .is_err());
}
#[test]
fn actual_cli_start_resume() {
    let base = std::env::temp_dir().join(format!("aixr-session-{}", std::process::id()));
    let model = base.with_extension("gguf");
    let a = base.with_extension("state1");
    let b = base.with_extension("state2");
    std::fs::write(&model, fixture_bytes()).unwrap();
    let exe = env!("CARGO_BIN_EXE_aixr-text-session");
    let x = std::process::Command::new(exe)
        .arg("start")
        .arg(&model)
        .args(["ab", "4", "2"])
        .arg(&a)
        .output()
        .unwrap();
    assert!(x.status.success(), "{:?}", x.stderr);
    let y = std::process::Command::new(exe)
        .arg("resume")
        .arg(&model)
        .arg(&a)
        .arg("2")
        .arg(&b)
        .output()
        .unwrap();
    assert!(y.status.success(), "{:?}", y.stderr);
    let text = String::from_utf8(y.stdout).unwrap();
    assert!(text.contains("generated=[120, 120, 120, 120]") && text.contains("status=TokenLimit"));
    println!("{}", String::from_utf8(x.stdout).unwrap());
    println!("{text}");
    let raw = std::fs::read(&model).unwrap();
    let e = Engine::load(&raw, Limits::default()).unwrap();
    let restored = e.restore(&std::fs::read(&b).unwrap()).unwrap();
    assert_eq!(restored.status(), Status::TokenLimit);
    for p in [model, a, b] {
        std::fs::remove_file(p).unwrap();
    }
}

#[test]
fn batch_preflight_rejects_before_session_creation() {
    let bytes = fixture_bytes();
    let e = Engine::load(
        &bytes,
        Limits {
            max_batch_dot_terms: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut batch = Batch::new(&e);
    assert!(matches!(
        batch.start_text("ab", EncodeSpecial::Reject, budget(2)),
        Err(Error::Limit("batch dot terms"))
    ));
    assert_eq!(batch.cache_bound(), 0);
    assert!(batch.all_stopped());
}
