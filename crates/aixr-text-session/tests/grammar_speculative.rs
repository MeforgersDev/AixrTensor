mod support;
use aixr_text_session::{
    Budget, ByteGrammar, ConstrainedSession, Distribution, Engine, GrammarLimits, Limits, Outcome,
    Proposal, RejectionSampler, Sampling, SpeculativeLimits, SpeculativeSession, Status,
    Transition,
};
fn budget() -> Budget {
    Budget {
        max_new_tokens: 6,
        max_new_bytes: 8,
    }
}
#[test]
fn dfa_literal_and_cyclic_regular_grammar_validates_all_prefixes() {
    let grammar = ByteGrammar::literals(
        &[b"ab", b"ac", "é".as_bytes(), b""],
        GrammarLimits::default(),
    )
    .unwrap();
    assert!(grammar.accepts(b""));
    assert!(grammar.accepts(b"ab"));
    assert!(grammar.accepts(b"ac"));
    assert!(grammar.accepts("é".as_bytes()));
    assert!(!grammar.accepts(b"a"));
    assert!(!grammar.accepts(b"abc"));
    let next = grammar.advance(grammar.start(), &[0xc3]).unwrap();
    assert!(!grammar.is_accepting(next));
    assert!(grammar.is_accepting(grammar.advance(next, &[0xa9]).unwrap()));
    assert!(grammar.advance(next, b"a").is_none());
    let g = ByteGrammar::new(
        4,
        0,
        &[2],
        &[
            Transition {
                from: 0,
                byte: b'a',
                to: 1,
            },
            Transition {
                from: 1,
                byte: b'a',
                to: 1,
            },
            Transition {
                from: 1,
                byte: b'b',
                to: 2,
            },
            Transition {
                from: 0,
                byte: b'x',
                to: 3,
            },
            Transition {
                from: 3,
                byte: b'x',
                to: 3,
            },
        ],
        GrammarLimits::default(),
    )
    .unwrap();
    assert!(g.accepts(b"ab"));
    assert!(g.accepts(b"aaaaaaaaab"));
    assert!(g.advance(0, b"x").is_none());
    assert!(!g.accepts(b"b"));
    assert!(!g.accepts(b"aba"));
    for n in 0..512u16 {
        let bits = n.to_be_bytes();
        let text: Vec<_> = (0..9)
            .map(|i| {
                if (bits[usize::from(i < 1)] >> (i % 8)) & 1 == 1 {
                    b'a'
                } else {
                    b'b'
                }
            })
            .collect();
        let expected =
            text.last() == Some(&b'b') && text[..text.len() - 1].iter().all(|&b| b == b'a');
        assert_eq!(g.accepts(&text), expected);
    }
}
#[test]
fn malformed_grammar_bounds_are_not_silently_fixed() {
    let l = GrammarLimits::default();
    assert!(ByteGrammar::new(1, 0, &[], &[], l).is_err());
    assert!(ByteGrammar::new(1, 0, &[0, 0], &[], l).is_err());
    assert!(ByteGrammar::new(2, 0, &[1], &[], l).is_err());
    assert!(ByteGrammar::new(
        2,
        0,
        &[1],
        &[
            Transition {
                from: 0,
                byte: b'a',
                to: 1
            },
            Transition {
                from: 0,
                byte: b'a',
                to: 0
            }
        ],
        l
    )
    .is_err());
    assert!(ByteGrammar::new(
        2,
        0,
        &[1],
        &[Transition {
            from: 0,
            byte: b'a',
            to: 2
        }],
        l
    )
    .is_err());
    assert!(ByteGrammar::literals(&[b"abc"], GrammarLimits { max_states: 3, ..l }).is_err());
    assert!(ByteGrammar::literals(
        &[b"abc"],
        GrammarLimits {
            max_transitions: 2,
            ..l
        }
    )
    .is_err());
    assert!(ByteGrammar::literals(
        &[b"abc"],
        GrammarLimits {
            max_literal_bytes: 2,
            ..l
        }
    )
    .is_err());
}
#[test]
fn native_model_masks_multibyte_piece_control_and_eos_and_replays() {
    let model = support::fixture(256, support::EOS, 259);
    let e = Engine::load(&model, Limits::default()).unwrap();
    let grammar = ByteGrammar::literals(&[b"ab"], GrammarLimits::default()).unwrap();
    let mut session =
        ConstrainedSession::new(e.start_tokens(&[33 + 1], budget()).unwrap(), &grammar).unwrap();
    let mask = session.allowed_mask().unwrap();
    assert!(mask[97]);
    assert!(mask[256]);
    assert!(!mask[120]);
    assert!(!mask[support::CTRL as usize]);
    assert!(!mask[support::EOS as usize]);
    let first = session.step().unwrap().unwrap();
    assert_eq!(first, 256);
    assert_eq!(session.generated_bytes(), b"ab");
    assert!(session.accepted());
    let terminal = session.allowed_mask().unwrap();
    assert_eq!(terminal.iter().filter(|&&x| x).count(), 1);
    assert!(terminal[support::EOS as usize]);
    assert_eq!(session.run().unwrap(), Status::Eos);
    assert_eq!(session.generated(), [256, support::EOS]);
    let mut replay =
        ConstrainedSession::new(e.start_tokens(&[34], budget()).unwrap(), &grammar).unwrap();
    replay.replay(session.generated()).unwrap();
    assert_eq!(replay.generated_bytes(), b"ab");
    assert_eq!(
        replay.cache_bytes().unwrap(),
        session.cache_bytes().unwrap()
    );
    // Two individual byte tokens representing one UTF-8 character.
    let grammar = ByteGrammar::literals(&["é".as_bytes()], GrammarLimits::default()).unwrap();
    let mut s =
        ConstrainedSession::new(e.start_tokens(&[34], budget()).unwrap(), &grammar).unwrap();
    assert_eq!(s.step().unwrap(), Some(195));
    assert!(!s.accepted());
    assert_eq!(s.generated_bytes(), &[195]);
    assert_eq!(s.step().unwrap(), Some(169));
    assert!(s.accepted());
    assert_eq!(s.step().unwrap(), Some(support::EOS));
    assert_eq!(s.generated_bytes(), "é".as_bytes());
}
#[test]
fn constraint_budget_and_work_failure_preserve_native_state() {
    let model = support::fixture(120, support::EOS, 259);
    let e = Engine::load(&model, Limits::default()).unwrap();
    let grammar = ByteGrammar::literals(
        &[b"ab"],
        GrammarLimits {
            max_candidate_byte_work: 1,
            ..GrammarLimits::default()
        },
    )
    .unwrap();
    let mut s = ConstrainedSession::new(
        e.start_tokens_with_sampling(
            &[34],
            budget(),
            Sampling::Sample {
                temperature: 1.,
                top_k: None,
                top_p: 1.,
                seed: 18,
            },
        )
        .unwrap(),
        &grammar,
    )
    .unwrap();
    let state = s.state();
    let cache = s.cache_bytes().unwrap();
    let rng = s.rng_state();
    assert!(s.step().is_err());
    assert_eq!(s.state(), state);
    assert_eq!(s.cache_bytes().unwrap(), cache);
    assert_eq!(s.rng_state(), rng);
    assert!(s.generated().is_empty());
    let grammar = ByteGrammar::literals(&[b"abc"], GrammarLimits::default()).unwrap();
    let mut s = ConstrainedSession::new(
        e.start_tokens(
            &[34],
            Budget {
                max_new_tokens: 1,
                max_new_bytes: 8,
            },
        )
        .unwrap(),
        &grammar,
    )
    .unwrap();
    assert_eq!(s.run().unwrap(), Status::TokenLimit);
    assert!(!s.accepted());
    assert!(!s.generated_bytes().is_empty());
}
fn d(v: usize, p: &[(u32, f64)]) -> Distribution {
    Distribution::new(v, p, v).unwrap()
}
#[test]
fn exact_acceptance_residual_distribution_identity_and_invalid_rng_transaction() {
    let p = d(5, &[(0, 0.4), (1, 0.1), (2, 0.2), (3, 0.3)]);
    let q = d(5, &[(0, 0.1), (1, 0.5), (2, 0.4)]);
    let residual = p.residual(&q).unwrap();
    assert_eq!(residual.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 3]);
    assert!((residual[0].1 - 0.5).abs() < 1e-15);
    assert!((residual[1].1 - 0.5).abs() < 1e-15);
    let rejection = q
        .entries()
        .map(|(id, q)| {
            q * (1.
                - p.acceptance_probability(&d(5, &[(0, 0.1), (1, 0.5), (2, 0.4)]), id)
                    .unwrap())
        })
        .sum::<f64>();
    for id in 0..5 {
        let accepted = p.probability(id).min(q.probability(id));
        let res = residual.iter().find(|x| x.0 == id).map_or(0., |x| x.1);
        assert!((accepted + rejection * res - p.probability(id)).abs() < 1e-15);
    }
    let mut rng = RejectionSampler::new(7);
    let before = rng.state();
    assert!(rng.verify(&q, &p, 3).is_err());
    assert_eq!(rng.state(), before);
    assert!(rng.verify(&q, &d(4, &[(0, 1.)]), 0).is_err());
    assert_eq!(rng.state(), before);
    assert_eq!(rng.verify(&q, &p, 0).unwrap(), Outcome::Accept(0));
    assert_eq!(rng.state(), before);
    for invalid in [
        vec![(0, 0.9)],
        vec![(0, 0.5), (0, 0.5)],
        vec![(5, 1.)],
        vec![(0, f64::NAN)],
        vec![(0, -0.1), (1, 1.1)],
    ] {
        assert!(Distribution::new(5, &invalid, 5).is_err());
    }
}
#[test]
fn monte_carlo_speculative_rejection_matches_target_with_independent_draft_rng() {
    let mut draft_rng = RejectionSampler::new(0x123456);
    let mut target_rng = RejectionSampler::new(0xcafebabe);
    let q = d(6, &[(0, 0.05), (1, 0.45), (2, 0.2), (3, 0.3)]);
    let p = d(6, &[(0, 0.4), (1, 0.05), (2, 0.3), (4, 0.25)]);
    let mut counts = [0usize; 6];
    let mut accepted = 0usize;
    let n = 160_000;
    for _ in 0..n {
        let token = draft_rng.sample(&q).unwrap();
        let result = target_rng.verify(&q, &p, token).unwrap();
        if matches!(result, Outcome::Accept(_)) {
            accepted += 1
        }
        counts[result.token() as usize] += 1;
    }
    let mut max = 0f64;
    for (id, count) in counts.into_iter().enumerate() {
        let observed = count as f64 / n as f64;
        let error = (observed - p.probability(id as u32)).abs();
        max = max.max(error);
        assert!(error < 0.006);
    }
    let accept_rate = p
        .entries()
        .map(|(id, p)| p.min(q.probability(id)))
        .sum::<f64>();
    assert!((accepted as f64 / n as f64 - accept_rate).abs() < 0.005);
    println!("speculative actual independent proposal draws {n}, max probability error={max:.8e}, acceptance {accepted}/{n}, expected={accept_rate}");
}
#[test]
fn native_target_speculative_prefix_replacement_and_bonus_with_grammar() {
    let model = support::fixture(256, support::EOS, 259);
    let e = Engine::load(&model, Limits::default()).unwrap();
    let grammar = ByteGrammar::literals(&[b"ab"], GrammarLimits::default()).unwrap();
    let make = || {
        SpeculativeSession::new(
            e.start_tokens(&[34], budget()).unwrap(),
            Some(&grammar),
            41,
            SpeculativeLimits::default(),
        )
        .unwrap()
    };
    let mut s = make();
    let target = s.distribution().unwrap();
    assert_eq!(target.probability(256), 1.);
    let bogus = Proposal {
        token: 120,
        distribution: d(259, &[(120, 1.)]),
    };
    let tail = Proposal {
        token: 0,
        distribution: d(259, &[(0, 1.)]),
    };
    let actual = s.verify_block(&[bogus, tail], true).unwrap();
    assert_eq!(actual.rejected_at, Some(0));
    assert_eq!(actual.committed, [256]);
    assert!(!actual.bonus);
    assert_eq!(s.generated_bytes(), b"ab");
    assert_eq!(s.grammar_accepting(), Some(true));
    assert_eq!(s.bonus().unwrap(), Some(support::EOS));
    assert_eq!(s.status(), Status::Eos);
    let mut t = make();
    let actual = t
        .verify_block(
            &[Proposal {
                token: 256,
                distribution: d(259, &[(256, 1.)]),
            }],
            true,
        )
        .unwrap();
    assert_eq!(actual.accepted_proposals, 1);
    assert!(actual.bonus);
    assert_eq!(actual.committed, [256, support::EOS]);
    assert_eq!(t.generated(), s.generated());
    let mut t = make();
    let before = t.rng_state();
    let failure = t.verify_block(
        &[
            Proposal {
                token: 256,
                distribution: d(259, &[(256, 1.)]),
            },
            Proposal {
                token: 7,
                distribution: d(5, &[(0, 1.)]),
            },
        ],
        true,
    );
    assert!(failure.is_err());
    assert!(t.generated().is_empty());
    assert_eq!(t.rng_state(), before);
    assert_eq!(
        t.verify_one(&Proposal {
            token: 256,
            distribution: d(259, &[(256, 1.)])
        })
        .unwrap(),
        Some(Outcome::Accept(256))
    );
}
