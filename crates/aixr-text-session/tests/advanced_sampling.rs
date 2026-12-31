mod support;
use aixr_text_session::{AdvancedSampling, Budget, Engine, Limits, Sampler, Sampling};
use aixr_tokenizer::EncodeSpecial;
fn cfg() -> AdvancedSampling {
    AdvancedSampling {
        temperature: 0.75,
        top_k: Some(4),
        top_p: 0.9,
        min_p: 0.15,
        min_keep: 2,
        last_n: 4,
        repeat_penalty: 1.5,
        frequency_penalty: 0.25,
        presence_penalty: 0.125,
        seed: 123,
    }
}
#[test]
fn independent_exact_penalties_chain_probability_and_ties() {
    let c = AdvancedSampling {
        temperature: 1.,
        top_k: Some(4),
        top_p: 1.,
        min_p: 0.,
        min_keep: 1,
        last_n: 4,
        repeat_penalty: 2.,
        frequency_penalty: 0.5,
        presence_penalty: 0.25,
        seed: 5,
    };
    let s = Sampler::new(Sampling::Advanced(c)).unwrap();
    let logits = [4., -1., 2., 2., 100.];
    // Recent [0,0,1,2], penalties yield [-?]: id0 4/2-1-.25=.75,
    // id1 -1*2-.5-.25=-2.75, id2 2/2-.5-.25=.25, id3 untouched 2.
    let dist = s
        .distribution(
            &logits,
            &[true, true, true, true, false],
            &[3, 0, 0],
            &[1, 2],
        )
        .unwrap();
    let exact = [(3, 2f64), (0, 0.75), (2, 0.25), (1, -2.75)];
    let mass = exact.iter().map(|(_, x)| (*x - 2.).exp()).sum::<f64>();
    for ((id, p), (expected, score)) in dist.iter().zip(exact) {
        assert_eq!(*id, expected);
        assert!((p - (score - 2.).exp() / mass).abs() < 1e-15);
    }
    assert_eq!(s.rng_state(), 5);
    let s = Sampler::new(Sampling::Advanced(AdvancedSampling {
        min_p: 0.5,
        min_keep: 2,
        top_p: 0.01,
        last_n: 0,
        ..c
    }))
    .unwrap();
    let dist = s
        .distribution(&[0., -1., -4., -7.], &[true; 4], &[], &[])
        .unwrap();
    assert_eq!(dist.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [0, 1]);
    let s = Sampler::new(Sampling::Advanced(AdvancedSampling { last_n: 0, ..c })).unwrap();
    let same = s
        .distribution(&[0., -0., 0.], &[true; 3], &[], &[])
        .unwrap();
    assert_eq!(same.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 1, 2]);
    assert!(same.iter().all(|x| (x.1 - 1. / 3.).abs() < 1e-15));
}
#[test]
fn frequency_distribution_deterministic_history_and_invalid_no_rng_advance() {
    let c = cfg();
    let logits = [0.3, 1.2, -1.5, 1.3, 0.0, 0.9];
    let allowed = [true; 6];
    let mut s = Sampler::new(Sampling::Advanced(c)).unwrap();
    let mut same = s;
    let dist = s.distribution(&logits, &allowed, &[3, 3, 3], &[1]).unwrap();
    let mut counts = [0usize; 6];
    for _ in 0..40_000 {
        let id = s
            .select_with_history(&logits, &allowed, &[3, 3, 3], &[1])
            .unwrap();
        assert_eq!(
            same.select_with_history(&logits, &allowed, &[3, 3, 3], &[1])
                .unwrap(),
            id
        );
        counts[id as usize] += 1;
    }
    for (id, p) in dist {
        assert!((counts[id as usize] as f64 / 40000. - p).abs() < 0.01);
        counts[id as usize] = 0;
    }
    assert_eq!(counts, [0; 6]);
    let before = s.rng_state();
    assert!(s
        .select_with_history(&logits, &allowed, &[90], &[])
        .is_err());
    assert!(s.select(&[f32::NAN], &[false]).is_err());
    assert_eq!(before, s.rng_state());
    for bad in [
        AdvancedSampling { min_keep: 0, ..c },
        AdvancedSampling { min_p: 1.1, ..c },
        AdvancedSampling {
            repeat_penalty: 0.,
            ..c
        },
        AdvancedSampling {
            presence_penalty: f64::INFINITY,
            ..c
        },
        AdvancedSampling {
            last_n: 1_000_001,
            ..c
        },
    ] {
        assert!(Sampler::new(Sampling::Advanced(bad)).is_err());
    }
}
#[test]
fn v3_history_and_trusted_native_snapshot_replay_exact() {
    let bytes = support::fixture(120, support::EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let mut a = e
        .start_text_with_sampling(
            "aab",
            EncodeSpecial::Literal,
            Budget {
                max_new_tokens: 5,
                max_new_bytes: 64,
            },
            Sampling::Advanced(cfg()),
        )
        .unwrap();
    a.step().unwrap();
    let history = a.checkpoint().unwrap();
    assert_eq!(u32::from_le_bytes(history[8..12].try_into().unwrap()), 3);
    let mut b = e.restore(&history).unwrap();
    let mut c = e.restore_native(&a.checkpoint_native().unwrap()).unwrap();
    assert_eq!(b.sampling(), a.sampling());
    assert_eq!(a.logits(), c.logits());
    a.run().unwrap();
    b.run().unwrap();
    c.run().unwrap();
    assert_eq!(
        a.checkpoint_native().unwrap(),
        b.checkpoint_native().unwrap()
    );
    assert_eq!(
        a.checkpoint_native().unwrap(),
        c.checkpoint_native().unwrap()
    );
    assert_eq!(a.generated(), c.generated());
    // Old checkpoint version path stays version 2; no conversion forced.
    let s = e
        .start_tokens_with_sampling(
            &[97],
            Budget {
                max_new_tokens: 2,
                max_new_bytes: 64,
            },
            Sampling::Sample {
                temperature: 1.,
                top_k: Some(2),
                top_p: 0.9,
                seed: 8,
            },
        )
        .unwrap();
    let old = s.checkpoint().unwrap();
    assert_eq!(u32::from_le_bytes(old[8..12].try_into().unwrap()), 2);
    assert_eq!(old, e.restore(&old).unwrap().checkpoint().unwrap());
}
