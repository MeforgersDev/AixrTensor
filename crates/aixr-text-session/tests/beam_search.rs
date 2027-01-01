#[allow(dead_code)]
mod support;
use aixr_text_session::{BeamConfig, Budget, Engine, Limits, Status};
use aixr_tokenizer::TokenId;
fn log_probs(logits: &[f32], ids: &[TokenId]) -> Vec<f64> {
    // Direct softmax oracle for small fixture, separate from log-normalizer.
    let weights = ids
        .iter()
        .map(|&i| (logits[i as usize] as f64).exp())
        .collect::<Vec<_>>();
    let sum: f64 = weights.iter().sum();
    weights.into_iter().map(|p| (p / sum).ln()).collect()
}
fn enumerate(
    e: &Engine<'_>,
    prompt: &[TokenId],
    prefix: &mut Vec<TokenId>,
    ids: &[TokenId],
    budget: Budget,
    score: f64,
    out: &mut Vec<(Vec<TokenId>, f64)>,
) {
    if prefix.len() == budget.max_new_tokens || prefix.last() == Some(&support::EOS) {
        out.push((prefix.clone(), score));
        return;
    }
    let context = [prompt, prefix.as_slice()].concat();
    let s = e.start_tokens(&context, budget).unwrap();
    let probabilities = log_probs(s.logits(), ids);
    for (&id, logp) in ids.iter().zip(probabilities) {
        prefix.push(id);
        enumerate(e, prompt, prefix, ids, budget, score + logp, out);
        prefix.pop();
    }
}
#[test]
fn beam_exact_exhaustive_native_hypothesis_ranking() {
    let bytes = support::varied_fixture();
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let prompt = [34];
    let ids = [1, 2, support::EOS];
    let budget = Budget {
        max_new_tokens: 3,
        max_new_bytes: 10,
    };
    for alpha in [0., 0.7, 2.] {
        let mut oracle = Vec::new();
        enumerate(&e, &prompt, &mut vec![], &ids, budget, 0., &mut oracle);
        oracle.sort_by(|(a, x), (b, y)| {
            (y / (b.len() as f64).powf(alpha))
                .total_cmp(&(x / (a.len() as f64).powf(alpha)))
                .then(a.cmp(b))
        });
        let result = e
            .beam_search_tokens(
                &prompt,
                budget,
                BeamConfig {
                    width: 32,
                    length_penalty: alpha,
                    max_candidate_scores: 100000,
                    max_live_cache_bytes: 1000000,
                    allowed_tokens: Some(ids.to_vec()),
                },
            )
            .unwrap();
        assert_eq!(result.hypotheses.len(), oracle.len());
        for (hyp, (tokens, logp)) in result.hypotheses.iter().zip(oracle) {
            assert_eq!(hyp.tokens, tokens);
            assert!((hyp.log_probability - logp).abs() < 1e-10);
            assert_eq!(
                hyp.status,
                if tokens.last() == Some(&support::EOS) {
                    Status::Eos
                } else {
                    Status::TokenLimit
                }
            );
        }
        assert!(
            result.native_forks > 0 && result.native_decodes > 0 && result.peak_shared_pages > 0
        );
        println!(
            "native beam exhaustive {} hypotheses; {} native forks, {} decodes, {} shared pages",
            result.hypotheses.len(),
            result.native_forks,
            result.native_decodes,
            result.peak_shared_pages
        );
    }
}
#[test]
fn width_one_matches_native_greedy_and_caps() {
    let bytes = support::varied_fixture();
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let budget = Budget {
        max_new_tokens: 3,
        max_new_bytes: 10,
    };
    let prompt = [34];
    let mut greedy = e.start_tokens(&prompt, budget).unwrap();
    greedy.run().unwrap();
    let cfg = BeamConfig {
        width: 1,
        length_penalty: 0.,
        max_candidate_scores: 100000,
        max_live_cache_bytes: 1000000,
        allowed_tokens: None,
    };
    let result = e.beam_search_tokens(&prompt, budget, cfg.clone()).unwrap();
    assert_eq!(result.hypotheses[0].tokens, greedy.generated());
    assert_eq!(result.hypotheses[0].bytes, greedy.generated_bytes());
    assert!(e
        .beam_search_tokens(
            &prompt,
            budget,
            BeamConfig {
                max_candidate_scores: 1,
                ..cfg.clone()
            }
        )
        .is_err());
    assert!(e
        .beam_search_tokens(
            &prompt,
            budget,
            BeamConfig {
                max_live_cache_bytes: 1,
                ..cfg.clone()
            }
        )
        .is_err());
    assert!(e
        .beam_search_tokens(
            &prompt,
            budget,
            BeamConfig {
                allowed_tokens: Some(vec![support::CTRL]),
                ..cfg
            }
        )
        .is_err());
}
#[test]
fn no_fitting_ordinary_piece_ends_at_byte_limit() {
    let bytes = support::fixture(256, support::EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let result = e
        .beam_search_tokens(
            &[34],
            Budget {
                max_new_bytes: 1,
                max_new_tokens: 3,
            },
            BeamConfig {
                width: 2,
                length_penalty: 0.,
                max_candidate_scores: 10000,
                max_live_cache_bytes: 100000,
                allowed_tokens: Some(vec![256]),
            },
        )
        .unwrap();
    assert_eq!(result.hypotheses[0].status, Status::ByteLimit);
    assert!(result.hypotheses[0].tokens.is_empty());
    assert_eq!(result.native_decodes, 0);
}
