mod support;
use aixr_text_session::*;
use aixr_tokenizer::EncodeSpecial;
use support::*;

fn params(seed: u64) -> Sampling {
    Sampling::Sample {
        temperature: 100.,
        top_k: Some(8),
        top_p: 0.9,
        seed,
    }
}
#[test]
fn domain_mask_and_greedy_tie() {
    for cfg in [
        Sampling::Sample {
            temperature: 0.,
            top_k: None,
            top_p: 1.,
            seed: 0,
        },
        Sampling::Sample {
            temperature: f64::NAN,
            top_k: None,
            top_p: 1.,
            seed: 0,
        },
        Sampling::Sample {
            temperature: 1.,
            top_k: Some(0),
            top_p: 1.,
            seed: 0,
        },
        Sampling::Sample {
            temperature: 1.,
            top_k: None,
            top_p: 0.,
            seed: 0,
        },
        Sampling::Sample {
            temperature: 1.,
            top_k: None,
            top_p: 1.1,
            seed: 0,
        },
    ] {
        assert!(Sampler::new(cfg).is_err());
    }
    let mut s = Sampler::new(Sampling::Greedy).unwrap();
    assert_eq!(s.select(&[-0., 0., 10.], &[true, true, false]).unwrap(), 0);
    assert!(s.select(&[1.], &[]).is_err());
    assert!(s.select(&[f32::NAN], &[false]).is_err());
    assert!(s.select(&[1.], &[false]).is_err());
    assert_eq!(s.rng_state(), 0);
    let mut s = Sampler::new(Sampling::Sample {
        temperature: f64::MIN_POSITIVE,
        top_k: None,
        top_p: 1.,
        seed: 0,
    })
    .unwrap();
    assert_eq!(s.select(&[f32::MAX, -f32::MAX], &[true, true]).unwrap(), 0);
}
#[test]
fn independent_scalar_reference_and_rng_golden() {
    let cfg = Sampling::Sample {
        temperature: 2.,
        top_k: Some(3),
        top_p: 0.8,
        seed: 0,
    };
    let mut sampler = Sampler::new(cfg).unwrap();
    let logits = [1., 3., 2., -1., 100.];
    // Exp shifted logits 3,2,1: nucleus retains IDs 1,2 because
    // (1+exp(-.5))/(1+exp(-.5)+exp(-1)) > .8.
    let weights = [1., (-0.5f64).exp()];
    let mut state = 0u64;
    let mut expected = Vec::new();
    let mut actual = Vec::new();
    for _ in 0..1000 {
        // Independently evaluate the documented SplitMix64 arithmetic using
        // explicit wrapping u128 multiplication reduction.
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let reduce =
            |a: u64, b: u64| ((u128::from(a) * u128::from(b)) & u128::from(u64::MAX)) as u64;
        let z = reduce(state ^ (state >> 30), 0xbf58476d1ce4e5b9);
        let z = reduce(z ^ (z >> 27), 0x94d049bb133111eb);
        let bits = z ^ (z >> 31);
        if expected.is_empty() {
            assert_eq!(bits, 0xe220a8397b1dcdaf);
        }
        let u = (bits / 2048) as f64 / 2f64.powi(53);
        expected.push(if u < weights[0] / weights.iter().sum::<f64>() {
            1
        } else {
            2
        });
        actual.push(
            sampler
                .select(&logits, &[true, true, true, true, false])
                .unwrap(),
        );
    }
    assert_eq!(actual, expected);
    assert_eq!(sampler.rng_state(), state);
    let count = actual.iter().filter(|&&x| x == 1).count();
    assert!((550..700).contains(&count));
}
#[test]
fn top_k_top_p_order_and_no_state_on_invalid() {
    for cfg in [
        Sampling::Sample {
            temperature: 1.,
            top_k: Some(1),
            top_p: 1.,
            seed: 12,
        },
        Sampling::Sample {
            temperature: 1.,
            top_k: None,
            top_p: 0.01,
            seed: 12,
        },
    ] {
        let mut s = Sampler::new(cfg).unwrap();
        assert_eq!(s.select(&[0., 5., 4.], &[true, true, true]).unwrap(), 1);
        let state = s.rng_state();
        assert!(s.select(&[f32::INFINITY], &[true]).is_err());
        assert_eq!(s.rng_state(), state);
    }
}
#[test]
fn sample_resume_exact_and_legacy_greedy() {
    let bytes = fixture(120, EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let budget = Budget {
        max_new_tokens: 5,
        max_new_bytes: 30,
    };
    let mut a = e
        .start_text_with_sampling("ab", EncodeSpecial::Reject, budget, params(42))
        .unwrap();
    a.step().unwrap();
    a.step().unwrap();
    let cp = a.checkpoint().unwrap();
    assert_eq!(u32::from_le_bytes(cp[8..12].try_into().unwrap()), 2);
    let mut b = e.restore(&cp).unwrap();
    assert_eq!(b.checkpoint().unwrap(), cp);
    assert_eq!(a.rng_state(), b.rng_state());
    assert_eq!(a.sampling(), b.sampling());
    assert_eq!(a.logits(), b.logits());
    a.run().unwrap();
    b.run().unwrap();
    assert_eq!(a.generated(), b.generated());
    assert_eq!(a.logits(), b.logits());
    assert_eq!(a.rng_state(), b.rng_state());
    assert_eq!(a.checkpoint().unwrap(), b.checkpoint().unwrap());
    assert!(a.generated().iter().any(|&id| id != 120));
    assert!(!a.generated().contains(&CTRL));
    let g = e.start_text("ab", EncodeSpecial::Reject, budget).unwrap();
    let old = g.checkpoint().unwrap();
    assert_eq!(u32::from_le_bytes(old[8..12].try_into().unwrap()), 1);
    assert_eq!(e.restore(&old).unwrap().sampling(), Sampling::Greedy);
    assert_eq!(e.restore(&old).unwrap().checkpoint().unwrap(), old);
}
#[test]
fn tampered_sampler_and_noncommitted_draw() {
    let bytes = fixture(120, EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let mut s = e
        .start_text_with_sampling(
            "ab",
            EncodeSpecial::Reject,
            Budget {
                max_new_tokens: 3,
                max_new_bytes: 0,
            },
            params(9),
        )
        .unwrap();
    let state = s.rng_state();
    assert_eq!(s.step().unwrap(), None);
    assert_eq!(s.status(), Status::ByteLimit);
    assert_eq!(s.rng_state(), state);
    assert_eq!(
        e.restore(&s.checkpoint().unwrap()).unwrap().rng_state(),
        state
    );
    let mut s = e
        .start_text_with_sampling(
            "ab",
            EncodeSpecial::Reject,
            Budget {
                max_new_tokens: 3,
                max_new_bytes: 30,
            },
            params(9),
        )
        .unwrap();
    s.step().unwrap();
    let cp = s.checkpoint().unwrap();
    for n in 0..cp.len() {
        assert!(e.restore(&cp[..n]).is_err());
    }
    let mut bad = cp.clone();
    bad[109] ^= 1; // RNG current state
    assert!(matches!(e.restore(&bad), Err(Error::HistoryMismatch)));
    let mut bad = cp.clone();
    bad[77..85].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(e.restore(&bad).is_err());
    let mut bad = cp.clone();
    bad[93..101].copy_from_slice(&0f64.to_le_bytes());
    assert!(e.restore(&bad).is_err());
}

#[test]
fn actual_sample_cli_resume_and_batch_independence() {
    let bytes = fixture(120, EOS, 259);
    let base = std::env::temp_dir().join(format!("aixr-sampler-test-{}", std::process::id()));
    let model = base.with_extension("gguf");
    let a = base.with_extension("state-a");
    let b = base.with_extension("state-b");
    std::fs::write(&model, &bytes).unwrap();
    let exe = env!("CARGO_BIN_EXE_aixr-text-session");
    let x = std::process::Command::new(exe)
        .arg("start-sample")
        .arg(&model)
        .args(["ab", "5", "2"])
        .arg(&a)
        .args(["100", "8", "0.9", "42"])
        .output()
        .unwrap();
    assert!(x.status.success(), "{:?}", x.stderr);
    let y = std::process::Command::new(exe)
        .arg("resume")
        .arg(&model)
        .arg(&a)
        .arg("3")
        .arg(&b)
        .output()
        .unwrap();
    assert!(y.status.success(), "{:?}", y.stderr);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let restored = e.restore(&std::fs::read(&b).unwrap()).unwrap();
    let mut direct = e
        .start_text_with_sampling(
            "ab",
            EncodeSpecial::Reject,
            Budget {
                max_new_tokens: 5,
                max_new_bytes: Limits::default().runtime.max_generated_bytes,
            },
            params(42),
        )
        .unwrap();
    direct.run().unwrap();
    assert_eq!(restored.checkpoint().unwrap(), direct.checkpoint().unwrap());
    println!("{}", String::from_utf8(x.stdout).unwrap());
    println!("{}", String::from_utf8(y.stdout).unwrap());
    for p in [model, a, b] {
        std::fs::remove_file(p).unwrap();
    }
    let budget = Budget {
        max_new_tokens: 5,
        max_new_bytes: 30,
    };
    let mut batch = Batch::new(&e);
    let a = batch
        .push(
            e.start_text_with_sampling("ab", EncodeSpecial::Reject, budget, params(42))
                .unwrap(),
        )
        .unwrap();
    let b = batch
        .push(
            e.start_text_with_sampling("ab", EncodeSpecial::Reject, budget, params(42))
                .unwrap(),
        )
        .unwrap();
    batch.round().unwrap().into_iter().for_each(|r| {
        r.unwrap();
    });
    assert_eq!(
        batch.session(a).unwrap().generated(),
        batch.session(b).unwrap().generated()
    );
    batch.cancel(a).unwrap();
    while !batch.all_stopped() {
        batch.round().unwrap().into_iter().for_each(|r| {
            r.unwrap();
        });
    }
    assert_eq!(batch.session(a).unwrap().status(), Status::Cancelled);
    assert_eq!(batch.session(b).unwrap().generated(), direct.generated());
}
