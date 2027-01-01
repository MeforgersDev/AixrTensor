//! Independent external mtmd artifact consumer. No fallback or model
//! rewriting, and full native vision must be explicitly selected.
use aixr_compact_decoder::{
    load_llama,
    native_prompt::{image_tiles as it, marker_splice as ms, siglip::VisionModel, MediaEmbedding},
    Limits,
};
use aixr_gguf::Value;
struct Reader<'a> {
    data: &'a [u8],
    p: usize,
}
impl Reader<'_> {
    fn word(&mut self) -> u32 {
        let n = self.p.checked_add(4).expect("wire overflow");
        let v = u32::from_le_bytes(
            self.data
                .get(self.p..n)
                .expect("truncated wire")
                .try_into()
                .unwrap(),
        );
        self.p = n;
        v
    }
    fn f(&mut self) -> f32 {
        let v = f32::from_bits(self.word());
        assert!(v.is_finite());
        v
    }
}
enum Chunk {
    Text(Vec<usize>),
    Media(Vec<MediaEmbedding>),
}
fn metrics(
    name: &str,
    a: impl Iterator<Item = f32>,
    b: impl Iterator<Item = f32>,
    rel_cap: f64,
    max_cap: f64,
) {
    let (mut n, mut norm, mut err, mut max) = (0usize, 0f64, 0f64, 0f64);
    for (x, y) in a.zip(b) {
        let d = f64::from(x) - f64::from(y);
        norm += f64::from(y).powi(2);
        err += d * d;
        max = max.max(d.abs());
        n += 1;
    }
    assert!(n > 0 && norm > 0.);
    let rel = (err / norm).sqrt();
    println!("{name}: {n} values, max_abs={max:e}, rel_l2={rel:e}");
    assert!(
        rel <= rel_cap && max <= max_cap,
        "reference tolerance exceeded: {name}"
    );
}
fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0
}
fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    assert!(
        args.len() == 5 || args.len() == 6,
        "usage: mtmd_reference text.gguf vision.gguf original.ppm external.bin [--full-vision|--vision-only|--vision-only-q8|--vision-only-q8-f16|--layer-major-q8|--layer-major-q8-fused|--layer-major-q8-fused-wide-rms|--layer-major-reference-math|--layer-major-reference-math-exact|--vision-only-q8-fused-f16|--vision-only-q8-fused-f16-rounded-norm|--vision-only-q8-fused-f16-fixed-attention]"
    );
    let full = args.len() == 6 && args[5] == "--full-vision";
    let fixed_vision = args.len() == 6 && args[5] == "--vision-only-q8-fused-f16-fixed-attention";
    let rounded_vision =
        args.len() == 6 && (args[5] == "--vision-only-q8-fused-f16-rounded-norm" || fixed_vision);
    let fused_vision =
        args.len() == 6 && (args[5] == "--vision-only-q8-fused-f16" || rounded_vision);
    let f16_vision = args.len() == 6 && (args[5] == "--vision-only-q8-f16" || fused_vision);
    let q8_vision = args.len() == 6 && (args[5] == "--vision-only-q8" || f16_vision);
    let vision_only = args.len() == 6 && (args[5] == "--vision-only" || q8_vision);
    let exact_sequential = args.len() == 6 && args[5] == "--layer-major-reference-math-exact";
    let reference_math =
        args.len() == 6 && (args[5] == "--layer-major-reference-math" || exact_sequential);
    let wide_rms =
        args.len() == 6 && (args[5] == "--layer-major-q8-fused-wide-rms" || reference_math);
    let fused_text = args.len() == 6 && (args[5] == "--layer-major-q8-fused" || wide_rms);
    let layer_major = args.len() == 6 && (args[5] == "--layer-major-q8" || fused_text);
    assert!(args.len() == 5 || full || vision_only || layer_major);
    let text = std::fs::read(&args[1]).unwrap();
    let parsed = aixr_gguf::parse(&text, &Default::default()).unwrap();
    let marker = match &parsed.metadata["tokenizer.ggml.tokens"] {
        Value::Array { items, .. } => {
            let v = items
                .iter()
                .enumerate()
                .filter_map(|(i, x)| matches!(x,Value::String(s) if *s=="<image>").then_some(i))
                .collect::<Vec<_>>();
            assert_eq!(v.len(), 1);
            v[0]
        }
        _ => panic!("marker metadata"),
    };
    drop(parsed);
    let model = load_llama(
        &text,
        &Limits {
            loader: aixr_model_loader::Limits {
                max_sequence: 32768,
                max_weight_elements: 600_000_000,
                max_cache_elements: 600_000_000,
                ..Default::default()
            },
            max_dot_terms: usize::try_from(100_000_000_000u64).unwrap(),
        },
    )
    .unwrap();
    let raw = std::fs::read(&args[4]).unwrap();
    assert!(raw.len() <= 64 << 20 && raw.starts_with(b"AXMTMD01"));
    let mut r = Reader { data: &raw, p: 8 };
    let width = r.word() as usize;
    let vocab = r.word() as usize;
    assert_eq!((width, vocab), (model.config().width, model.config().vocab));
    let n = r.word() as usize;
    assert!((1..=256).contains(&n));
    let mut chunks = vec![];
    let (mut total, mut media, mut media_chunks) = (0usize, 0usize, 0usize);
    for _ in 0..n {
        let kind = r.word();
        let count = r.word() as usize;
        total = total.checked_add(count).unwrap();
        assert!(count > 0 && total <= 4096);
        match kind {
            0 => {
                let ids = (0..count).map(|_| r.word() as usize).collect::<Vec<_>>();
                assert!(ids.iter().all(|&i| i < vocab && i != marker));
                chunks.push(Chunk::Text(ids));
            }
            1 => {
                media += count;
                media_chunks += 1;
                let mut emb = Vec::new();
                for i in 0..count {
                    emb.push(MediaEmbedding {
                        row: 0,
                        col: i,
                        values: (0..width).map(|_| r.f()).collect(),
                    });
                }
                chunks.push(Chunk::Media(emb));
            }
            _ => panic!("chunk kind"),
        }
    }
    assert!(media > 0 && matches!(chunks.last(), Some(Chunk::Text(_))));
    let expected = (0..vocab).map(|_| r.f()).collect::<Vec<_>>();
    assert_eq!(r.p, raw.len());
    let ml = ms::MarkerLimits::default();
    if !vision_only {
        let mut sess = model.session().unwrap();
        let mut last = vec![];
        for chunk in &chunks {
            if layer_major {
                use aixr_compact_decoder::{
                    native_prompt::{Positioned, PromptItem},
                    LayerPrefillOptions,
                };
                let start = sess.position();
                let items = match chunk {
                    Chunk::Text(t) => t.iter().copied().map(PromptItem::Token).collect::<Vec<_>>(),
                    Chunk::Media(v) => v.iter().cloned().map(PromptItem::Media).collect::<Vec<_>>(),
                }
                .into_iter()
                .enumerate()
                .map(|(i, item)| Positioned {
                    item,
                    position: [start + i; 3],
                })
                .collect::<Vec<_>>();
                let mut out = sess
                    .append_positioned_layer_major(
                        &items,
                        LayerPrefillOptions {
                            max_dot_terms: usize::try_from(100_000_000_000u64).unwrap(),
                            max_workspace_elements: 32_000_000,
                            q8_activation_policy: Some(if fused_text {
                                aixr_gguf_matmul::Q8ActivationPolicy::FusedEightLaneNearestEven
                            } else {
                                aixr_gguf_matmul::Q8ActivationPolicy::ScalarNearestAway
                            }),
                            rms_reduction: if wide_rms {
                                aixr_compact_decoder::RmsReduction::RoundedSquaresF64
                            } else {
                                aixr_compact_decoder::RmsReduction::SequentialF32
                            },
                            rotary_arithmetic: if reference_math {
                                aixr_compact_decoder::RotaryArithmetic::RecurrentF32Fma
                            } else {
                                Default::default()
                            },
                            arithmetic: if reference_math {
                                aixr_compact_decoder::PrefillArithmetic::FixedFma32
                            } else {
                                Default::default()
                            },
                            ..Default::default()
                        },
                        || false,
                    )
                    .unwrap();
                println!(
                    "layer-major chunk: {} positions, {} projections, {} logical weight decodes",
                    items.len(),
                    out.stats.actual_projection_dispatches,
                    out.stats.actual_weight_scalar_decodes
                );
                last = out.logits.pop().unwrap();
                continue;
            }
            last = match chunk {
                Chunk::Text(t) => sess.append(t).unwrap().pop().unwrap(),
                Chunk::Media(v) => sess
                    .append_marked(&vec![marker; v.len()], marker, &[v], ml, || false)
                    .unwrap()
                    .0
                    .pop()
                    .unwrap(),
            };
        }
        assert_eq!(sess.position(), total);
        assert_eq!(last.len(), expected.len());
        if exact_sequential {
            let exact = last
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() == b.to_bits())
                .count();
            println!(
                "Exact sequential reference logits: {exact}/{}",
                expected.len()
            );
            assert_eq!(
                exact,
                expected.len(),
                "sequential reference logits must match bits"
            );
        }
        // Quantized upstream activation kernels can differ from native Q8-weight
        // F32 input dot products; use explicit bounded, non-bitwise tolerance.
        metrics(
            "external prepared image vectors -> native text logits",
            last.iter().copied(),
            expected.iter().copied(),
            0.04,
            0.75,
        );
        assert_eq!(
            argmax(&last),
            argmax(&expected),
            "external-decoder top token"
        );
        println!(
            "actual external prepared embedding path: {media} media vectors {total} positions"
        );
    }
    if !full && !vision_only {
        return;
    }
    let vision_raw = std::fs::read(&args[2]).unwrap();
    let original = std::fs::read(&args[3]).unwrap();
    let vm = VisionModel::load(
        &vision_raw,
        aixr_compact_decoder::native_prompt::Limits {
            max_weights: 120_000_000,
            max_work: usize::try_from(200_000_000_000u64).unwrap(),
            ..Default::default()
        },
    )
    .unwrap();
    let vm = if fused_vision {
        vm.with_q8_activation_policy(
            aixr_gguf_matmul::Q8ActivationPolicy::FusedEightLaneNearestEven,
        )
    } else if q8_vision {
        vm.with_q8_activations()
    } else {
        vm
    };
    let vm = if f16_vision {
        vm.with_binary16_intermediates()
    } else {
        vm
    };
    let vm = if rounded_vision {
        vm.with_normalization(
            aixr_compact_decoder::native_prompt::siglip::VisionNormalization::RoundedF32Group8,
        )
    } else {
        vm
    };
    let vm = if fixed_vision {
        vm.with_attention(aixr_compact_decoder::native_prompt::siglip::VisionAttention::FixedFma32)
    } else {
        vm
    };
    let image = it::decode_ppm(&original, it::ImageLimits::default()).unwrap();
    assert_eq!((image.width(), image.height()), (512, 512));
    let tiled = it::tile(&image, 512, 512, it::ImageLimits::default()).unwrap();
    // Only this explicit original square fixture may reuse the two identical
    // native views. Any unexpected external tile geometry is a failure.
    assert_eq!(tiled.tiles.len(), 2);
    assert_eq!(media_chunks, 2);
    for tile in &tiled.tiles {
        assert_eq!(tile.image, image);
    }
    let native = vm
        .encode_crop(tiled.tiles[0].image.view(), [0, 0], || false)
        .unwrap()
        .embeddings;
    if vision_only {
        for chunk in &chunks {
            if let Chunk::Media(external) = chunk {
                assert_eq!(external.len(), native.len());
                metrics(
                    "same-original full native vs external vision",
                    native.iter().flat_map(|x| x.values.iter().copied()),
                    external.iter().flat_map(|x| x.values.iter().copied()),
                    0.06,
                    1.25,
                );
            }
        }
        return;
    }
    let mut s = model.session().unwrap();
    let mut native_last = vec![];
    for chunk in &chunks {
        native_last = match chunk {
            Chunk::Text(ids) => s.append(ids).unwrap().pop().unwrap(),
            Chunk::Media(external) => {
                assert_eq!(external.len(), native.len());
                metrics(
                    "same-original full native vs external vision",
                    native.iter().flat_map(|x| x.values.iter().copied()),
                    external.iter().flat_map(|x| x.values.iter().copied()),
                    0.06,
                    1.25,
                );
                s.append_marked(&vec![marker; native.len()], marker, &[&native], ml, || {
                    false
                })
                .unwrap()
                .0
                .pop()
                .unwrap()
            }
        };
    }
    assert_eq!(native_last.len(), expected.len());
    assert_eq!(s.position(), total);
    metrics(
        "same-original native full image -> native text logits",
        native_last.iter().copied(),
        expected.iter().copied(),
        0.06,
        1.0,
    );
    assert_eq!(
        argmax(&native_last),
        argmax(&expected),
        "full end-to-end top token"
    );
}
