#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_compact_decoder::{load_gemma, load_qwen3, BatchLimits, Limits};
use fixture::*;
fn seq(n: usize, seed: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 11 + i / 3 + seed) % V).collect()
}
#[test]
fn actual_ragged_projection_and_packed_attention_exact_solo() {
    for family in ["qwen3", "gemma"] {
        let mut f = new_family_fixture(family, true, 1, 6, false);
        f.set(&format!("{family}.context_length"), Meta::U(64));
        let bytes = f.encode();
        let m = if family == "gemma" {
            load_gemma(&bytes, &Limits::default()).unwrap()
        } else {
            load_qwen3(&bytes, &Limits::default()).unwrap()
        };
        let history = [seq(4, 3), seq(18, 2), seq(0, 1), seq(31, 5), seq(1, 6)];
        let suffix = [seq(3, 5), seq(5, 1), seq(8, 4), seq(0, 8), seq(1, 2)];
        let mut sessions = history
            .iter()
            .map(|prefix| {
                let mut s = m.session().unwrap();
                s.append(prefix).unwrap();
                s
            })
            .collect::<Vec<_>>();
        let mut batch_sessions = sessions.iter_mut().collect::<Vec<_>>();
        let suffixes = suffix.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let out = m
            .append_batch(&mut batch_sessions, &suffixes, BatchLimits::default())
            .unwrap();
        let mut expected = 0;
        for i in 0..history.len() {
            let full = [history[i].clone(), suffix[i].clone()].concat();
            let solo = m.session().unwrap().append(&full).unwrap();
            assert_eq!(out.logits[i], solo[history[i].len()..]);
            assert_eq!(sessions[i].position(), full.len());
            if i != 3 {
                assert_eq!(
                    sessions[i].decode(7).unwrap(),
                    m.session()
                        .unwrap()
                        .append(&[full, vec![7]].concat())
                        .unwrap()
                        .pop()
                        .unwrap()
                );
            }
            expected += suffix[i].len();
        }
        assert_eq!(out.stats.decoded_tokens, expected);
        assert_eq!(out.stats.peak_active_sequences, 4);
        assert_eq!(out.stats.rounds, 8);
        assert_eq!(out.stats.actual_projection_dispatches, 8 * (L * 7 + 1));
        assert!(out.stats.actual_weight_scalar_decodes < out.stats.actual_projection_dot_terms);
        assert!(out.stats.peak_packed_score_elements == 31);
        println!(
            "{family}: {} exact ragged logits, report={:?}",
            expected * V,
            out.stats
        );
    }
}
#[test]
fn bound_preflight_and_late_arithmetic_failure_are_transactional() {
    let mut f = new_family_fixture("qwen3", false, 1, 6, false);
    f.set("qwen3.context_length", Meta::U(32));
    let embedding = &mut f.tensors.get_mut("token_embd.weight").unwrap().values;
    embedding[2 * D..3 * D].fill(f32::MAX / 2.);
    let bytes = f.encode();
    let m = load_qwen3(&bytes, &Limits::default()).unwrap();
    let mut a = m.session().unwrap();
    let mut b = m.session().unwrap();
    a.append(&[1, 3]).unwrap();
    b.append(&[1]).unwrap();
    let before_a = a.snapshot(100000).unwrap();
    let before_b = b.snapshot(100000).unwrap();
    let input: &[&[usize]] = &[&[1, 3], &[1, 2]];
    assert!(m
        .append_batch(
            &mut [&mut a, &mut b],
            input,
            BatchLimits {
                max_dot_terms: 1,
                ..Default::default()
            }
        )
        .is_err());
    assert!(m
        .append_batch(
            &mut [&mut a, &mut b],
            input,
            BatchLimits {
                max_workspace_elements: 1,
                ..Default::default()
            }
        )
        .is_err());
    assert!(m
        .append_batch(
            &mut [&mut a, &mut b],
            input,
            BatchLimits {
                max_output_elements: 1,
                ..Default::default()
            }
        )
        .is_err());
    // A later ragged round fails in RMS of token 2, after the first round
    // wrote both sessions' KV pages. Rollback must restore both exactly.
    assert!(m
        .append_batch(&mut [&mut a, &mut b], input, BatchLimits::default())
        .is_err());
    assert_eq!(a.snapshot(100000).unwrap(), before_a);
    assert_eq!(b.snapshot(100000).unwrap(), before_b);
    assert!(m
        .append_batch(&mut [&mut a, &mut b], &[&[V], &[]], BatchLimits::default())
        .is_err());
    let another = load_qwen3(&bytes, &Limits::default()).unwrap();
    let mut alien = another.session().unwrap();
    assert!(m
        .append_batch(
            &mut [&mut a, &mut alien],
            &[&[1], &[1]],
            BatchLimits::default()
        )
        .is_err());
}
