//! Actual licensed TinyStories trunk, native generated projector and classifier
//! distillation fixture. Independent pinned upstream consumes identical embeddings.
use aixr_compact_decoder::{load_llama, native_prompt::*};
use aixr_gguf::{
    writer::{self, TensorSpec},
    Type, Value,
};
use std::collections::BTreeMap;
type W<'a> = BTreeMap<&'a str, (Vec<usize>, Vec<f32>)>;
fn synth(name_seed: usize, shape: &[usize], scale: f32) -> (Vec<usize>, Vec<f32>) {
    (
        shape.to_vec(),
        (0..shape.iter().product())
            .map(|i| (((i * 17 + name_seed * 3) % 73) as f32 - 36.) * scale / 36.)
            .collect(),
    )
}
fn encode(
    w: &W<'_>,
    meta: BTreeMap<&str, Value<'_>>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let specs = w
        .iter()
        .map(|(&name, (shape, _))| TensorSpec {
            name,
            dimensions: shape.clone(),
            dtype: Type::F32,
        })
        .collect();
    let plan = writer::plan(&meta, specs, &Default::default(), 32 << 20)?;
    let mut bytes = vec![];
    plan.write_to(&mut bytes, |s, sink| {
        for x in &w[s.name].1 {
            sink.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    })?;
    Ok(bytes)
}
fn argmax(v: &[f32]) -> usize {
    (0..v.len())
        .max_by(|&i, &j| v[i].total_cmp(&v[j]).then_with(|| j.cmp(&i)))
        .unwrap()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("usage: reference-executable pretrained.gguf temporary-dir".into());
    }
    let file = std::fs::read(&args[1])?;
    let model = load_llama(&file, &Default::default())?;
    let width = model.config().width;
    let vocab = model.config().vocab;
    let mut w = W::new();
    w.insert("pixel.mean", (vec![3], vec![0.5; 3]));
    w.insert("pixel.scale", (vec![3], vec![2.; 3]));
    for (i, (name, shape)) in [
        ("patch.weight", vec![12, 16]),
        ("patch.bias", vec![16]),
        ("project.weight", vec![16, width]),
        ("project.bias", vec![width]),
    ]
    .into_iter()
    .enumerate()
    {
        w.insert(name, synth(i, &shape, 0.04));
    }
    let bytes = encode(
        &w,
        BTreeMap::from([
            ("general.architecture", Value::String("aixr-rgb-patch-v1")),
            ("aixr.patch", Value::U32(2)),
            ("aixr.hidden", Value::U32(16)),
            ("aixr.width", Value::U32(width as u32)),
        ]),
    )?;
    let projector = Projector::load(&bytes, Limits::default())?;
    let pixels = (0..48)
        .map(|i| ((i * 13 + 7) % 256) as u8)
        .collect::<Vec<_>>();
    let patches = projector.encode(
        RgbImage {
            width: 4,
            height: 4,
            row_stride: 12,
            bytes: &pixels,
        },
        || false,
    )?;
    let mut items = vec![Positioned {
        item: PromptItem::Token(1),
        position: [0; 3],
    }];
    for p in patches {
        let pos = items.len();
        items.push(Positioned {
            item: PromptItem::Media(p),
            position: [pos; 3],
        });
    }
    items.push(Positioned {
        item: PromptItem::Token(3),
        position: [items.len(); 3],
    });
    let mut wire = vec![];
    for item in &items {
        match &item.item {
            PromptItem::Token(t) => {
                wire.extend(0u32.to_le_bytes());
                wire.extend((*t as u32).to_le_bytes());
            }
            PromptItem::Media(m) => {
                wire.extend(1u32.to_le_bytes());
                for x in &m.values {
                    wire.extend(x.to_le_bytes());
                }
            }
        }
    }
    let input = format!("{}/inputs.bin", args[2]);
    let output = format!("{}/reference.bin", args[2]);
    std::fs::write(&input, wire)?;
    let status = std::process::Command::new(&args[0])
        .args([&args[1], &input, &output])
        .status()?;
    if !status.success() {
        return Err("actual llama embedding reference failed".into());
    }
    let reference = std::fs::read(&output)?;
    let actual = model.session()?.append_positioned(&items, || false)?;
    let expected = reference
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect::<Vec<_>>();
    assert_eq!(expected.len(), items.len() * vocab);
    let mut max = 0f64;
    let mut err2 = 0f64;
    let mut ref2 = 0f64;
    for (a, b) in actual.iter().flatten().zip(&expected) {
        let e = f64::from(*a) - f64::from(*b);
        max = max.max(e.abs());
        err2 += e * e;
        ref2 += f64::from(*b).powi(2);
    }
    for (a, b) in actual.iter().zip(expected.chunks_exact(vocab)) {
        assert_eq!(argmax(a), argmax(b));
    }
    let rel = (err2 / ref2.max(1e-30)).sqrt();
    assert!(max < 4e-4 && rel < 5e-5, "max={max} rel={rel}");
    println!("Actual pretrained mixed token/media embedding native reference: {} logits, max_abs={max:e}, relative_l2={rel:e}, exact argmax",expected.len());
    // Build the frozen learned predictor trunk with explicit identity, then
    // train its output classifier on native teacher feedback and reload.
    let hidden = 16;
    let mut w = W::new();
    w.insert("nextn.enorm", (vec![width], vec![1.; width]));
    w.insert("nextn.hnorm", (vec![width], vec![1.; width]));
    for (i, (name, shape, scale)) in [
        ("nextn.eh_proj", vec![2 * width, width], 0.015),
        ("nextn.eh_bias", vec![width], 0.005),
        ("nextn.gate", vec![width, hidden], 0.04),
        ("nextn.up", vec![width, hidden], 0.04),
        ("nextn.down", vec![hidden, width], 0.04),
        ("nextn.output", vec![width, vocab], 0.001),
        ("nextn.output_bias", vec![vocab], 0.001),
    ]
    .into_iter()
    .enumerate()
    {
        w.insert(name, synth(i, &shape, scale));
    }
    let identity = Predictor::trunk_identity(&model);
    let bytes = encode(
        &w,
        BTreeMap::from([
            ("general.architecture", Value::String("aixr-nextn-v1")),
            ("aixr.trunk.sha256", Value::String(&identity)),
            ("aixr.width", Value::U32(width as u32)),
            ("aixr.hidden", Value::U32(hidden as u32)),
            ("aixr.vocab", Value::U32(vocab as u32)),
        ]),
    )?;
    let mut predictor = Predictor::load(&bytes, &model, Limits::default())?;
    let histories: &[&[usize]] = &[
        &[1, 3, 4, 3, 5, 7],
        &[1, 298, 301, 141, 255, 89, 1, 2],
        &[1, 7, 9, 11, 13, 15],
        &[1, 19, 23, 29, 31, 37],
    ];
    let report = predictor.fit_classifier(
        &model,
        histories,
        FitConfig {
            epochs: 12,
            learning_rate: 0.08,
            max_examples: 64,
            max_terms: 1 << 29,
        },
        || false,
    )?;
    assert!(report.final_loss < report.initial_loss);
    let trained = predictor.export()?;
    std::fs::write(format!("{}/trained-nextn.gguf", args[2]), &trained)?;
    let predictor = Predictor::load(&trained, &model, Limits::default())?;
    let mut accepted = 0;
    let mut committed = 0;
    let mut logits_count = 0;
    for history in [&[1, 3][..], &[1, 298, 301][..], &[1, 19, 23][..]] {
        let mut target = model.session()?;
        let mut logits = target.append(history)?.pop().unwrap();
        let mut actual = NextNSession::new(&model, &predictor, history)?;
        for _ in 0..5 {
            let block = actual.verify(3, || false)?;
            accepted += block.accepted;
            for (&t, row) in block.committed.iter().zip(&block.target_logits) {
                assert_eq!(row, &logits);
                assert_eq!(argmax(&logits), t);
                logits_count += vocab;
                committed += 1;
                logits = target.decode(t)?;
            }
            assert_eq!(actual.logits(), logits);
        }
    }
    println!("Actual native teacher distillation: {report:?}, saved trained predictor {} bytes; verifier accepted {accepted}, committed {committed}, {logits_count} exact native target logits",trained.len());
    Ok(())
}
