#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_compact_decoder::native_prompt::{MediaEmbedding, Positioned, PromptItem};
use aixr_compact_decoder::{
    load_gemma, load_qwen3, Error, LayerPrefillOptions, Limits, PrefillArithmetic, RmsReduction,
    RotaryArithmetic,
};
use fixture::*;
#[test]
fn layer_major_causal_text_media_matches_sequential_cache_and_logits() {
    let mut checked = 0;
    for family in ["qwen3", "gemma"] {
        let mut f = new_family_fixture(family, true, 1, 6, false);
        f.set(&format!("{family}.context_length"), Meta::U(64));
        let bytes = f.encode();
        let m = if family == "gemma" {
            load_gemma(&bytes, &Limits::default()).unwrap()
        } else {
            load_qwen3(&bytes, &Limits::default()).unwrap()
        };
        for prefix in [0usize, 7, 31] {
            let mut s = m.session().unwrap();
            let past = (0..prefix).map(|i| (i * 7 + 3) % V).collect::<Vec<_>>();
            s.append(&past).unwrap();
            let items = (0..13)
                .map(|i| Positioned {
                    position: [prefix + i, prefix + i / 2, prefix + i / 3],
                    item: if i % 3 == 1 {
                        PromptItem::Media(MediaEmbedding {
                            row: i / 3,
                            col: i % 3,
                            values: (0..D)
                                .map(|j| ((i * 13 + j * 17) % 11) as f32 / 16. - 0.25)
                                .collect(),
                        })
                    } else {
                        PromptItem::Token((i * 5 + 2) % V)
                    },
                })
                .collect::<Vec<_>>();
            let mut reference = s.fork().unwrap();
            let want = reference.append_positioned(&items, || false).unwrap();
            for tile in [1usize, 4, 8, 32] {
                let mut candidate = s.fork().unwrap();
                let out = candidate
                    .append_positioned_layer_major(
                        &items,
                        LayerPrefillOptions {
                            activation_tile: tile,
                            ..Default::default()
                        },
                        || false,
                    )
                    .unwrap();
                assert_eq!(out.logits, want);
                assert_eq!(
                    candidate.snapshot(1 << 20).unwrap(),
                    reference.snapshot(1 << 20).unwrap()
                );
                assert_eq!(out.stats.actual_projection_dispatches, L * 7 + 1);
                assert_eq!(out.stats.decoded_tokens, items.len());
                if tile > 1 {
                    assert!(
                        out.stats.actual_weight_scalar_decodes
                            < out.stats.actual_projection_dot_terms
                    );
                }
                assert_eq!(
                    candidate.decode(3).unwrap(),
                    reference.fork().unwrap().decode(3).unwrap()
                );
                checked += items.len() * V;
            }
            // The explicit wide policy must be invariant under partitioning
            // a causal prefill; it must not leak into default inference.
            let options = LayerPrefillOptions {
                rms_reduction: RmsReduction::RoundedSquaresF64,
                rotary_arithmetic: RotaryArithmetic::RecurrentF32Fma,
                ..Default::default()
            };
            let mut wide = s.fork().unwrap();
            let out = wide
                .append_positioned_layer_major(&items, options, || false)
                .unwrap();
            let mut partitioned = s.fork().unwrap();
            let mut logits = Vec::new();
            for chunk in items.chunks(3) {
                logits.extend(
                    partitioned
                        .append_positioned_layer_major(chunk, options, || false)
                        .unwrap()
                        .logits,
                );
            }
            assert_eq!(out.logits, logits);
            assert_eq!(
                wide.snapshot(1 << 20).unwrap(),
                partitioned.snapshot(1 << 20).unwrap()
            );
            let before = s.snapshot(1 << 20).unwrap();
            assert!(s
                .append_positioned_layer_major(
                    &items,
                    LayerPrefillOptions {
                        arithmetic: PrefillArithmetic::FixedFma32,
                        ..Default::default()
                    },
                    || false
                )
                .is_err());
            assert_eq!(s.snapshot(1 << 20).unwrap(), before);
            let mut polls = 0;
            assert!(matches!(
                s.append_positioned_layer_major(&items, Default::default(), || {
                    polls += 1;
                    polls > items.len() + 5
                }),
                Err(Error::Cancelled)
            ));
            assert_eq!(s.snapshot(1 << 20).unwrap(), before);
            assert!(s
                .append_positioned_layer_major(
                    &items,
                    LayerPrefillOptions {
                        max_workspace_elements: 1,
                        ..Default::default()
                    },
                    || false
                )
                .is_err());
            assert_eq!(s.snapshot(1 << 20).unwrap(), before);
            let mut invalid = items.clone();
            invalid[5].item = PromptItem::Token(V);
            assert!(s
                .append_positioned_layer_major(&invalid, Default::default(), || false)
                .is_err());
            assert_eq!(s.snapshot(1 << 20).unwrap(), before);
        }
    }
    println!("Layer-major text/media prefill {checked} exact sequential logits, exact COW cache snapshots, cancellation, quota and malformed-input rollback.");
}

#[test]
fn fixed_math_prefill_counts_padded_work_and_matches_one_position_partitions() {
    let head = 32;
    let hidden = 16;
    let mut f = new_family_fixture("qwen3", true, 1, head, false);
    f.set("qwen3.context_length", Meta::U(320));
    f.set("qwen3.feed_forward_length", Meta::U(hidden as u32));
    for layer in 0..L {
        for (j, name, shape) in [
            (0, "ffn_gate", vec![D, hidden]),
            (1, "ffn_up", vec![D, hidden]),
            (2, "ffn_down", vec![hidden, D]),
        ] {
            let values = (0..shape.iter().product::<usize>())
                .map(|i| ((i * 17 + layer * 11 + j * 7) % 29) as f32 / 64.0 - 0.2)
                .collect();
            f.tensors.insert(
                format!("blk.{layer}.{name}.weight"),
                Tensor {
                    shape,
                    dtype: 0,
                    values,
                },
            );
        }
    }
    let bytes = f.encode();
    let model = load_qwen3(&bytes, &Limits::default()).unwrap();
    let items = (0..5)
        .map(|i| Positioned {
            position: [i, i, i],
            item: if i == 2 {
                PromptItem::Media(MediaEmbedding {
                    row: 0,
                    col: 0,
                    values: (0..D).map(|j| j as f32 / 8.0 - 0.3).collect(),
                })
            } else {
                PromptItem::Token((3 * i + 1) % V)
            },
        })
        .collect::<Vec<_>>();
    let options = LayerPrefillOptions {
        arithmetic: PrefillArithmetic::FixedFma32,
        rotary_arithmetic: RotaryArithmetic::RecurrentF32Fma,
        rms_reduction: RmsReduction::RoundedSquaresF64,
        ..Default::default()
    };
    let mut whole = model.session().unwrap();
    let out = whole
        .append_positioned_layer_major(&items, options, || false)
        .unwrap();
    let mut sequential = model.session().unwrap();
    let mut expected = Vec::new();
    for item in &items {
        expected.extend(
            sequential
                .append_positioned_layer_major(std::slice::from_ref(item), options, || false)
                .unwrap()
                .logits,
        );
    }
    assert_eq!(out.logits, expected);
    assert_eq!(
        whole.snapshot(1 << 20).unwrap(),
        sequential.snapshot(1 << 20).unwrap()
    );
    assert_eq!(
        out.stats.actual_attention_dot_terms,
        Q * head * L * (1 + 2 + 3 + 4 + 5 + 5 * 256)
    );
    assert_eq!(out.stats.peak_packed_score_elements, 256);
    let mut rejected = model.session().unwrap();
    let before = rejected.snapshot(1 << 20).unwrap();
    let work = out.stats.actual_projection_dot_terms + out.stats.actual_attention_dot_terms;
    assert!(rejected
        .append_positioned_layer_major(
            &items,
            LayerPrefillOptions {
                max_dot_terms: work - 1,
                ..options
            },
            || false
        )
        .is_err());
    assert_eq!(rejected.snapshot(1 << 20).unwrap(), before);
    assert!(rejected
        .append_positioned_layer_major(
            &items,
            LayerPrefillOptions {
                max_workspace_elements: out.stats.workspace_bound_elements - 1,
                ..options
            },
            || false
        )
        .is_err());
    assert_eq!(rejected.snapshot(1 << 20).unwrap(), before);
}
