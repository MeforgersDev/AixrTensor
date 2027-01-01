use aixr_compact_decoder::native_prompt::{siglip::VisionModel, Limits, RgbImage};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 && args.len() != 5 {
        return Err(
            "usage: GGML-reference actual-mmproj.gguf tmpdir [llama-reference language.gguf]"
                .into(),
        );
    }
    let bytes = std::fs::read(&args[1])?;
    let limits = Limits {
        max_weights: 120_000_000,
        max_work: 2_000_000_000,
        ..Default::default()
    };
    let model = VisionModel::load(&bytes, limits)?;
    assert_eq!(model.geometry().layers, 12);
    assert_eq!(model.geometry().output_width, 576);
    let pixels = (0..64 * (64 * 3 + 5))
        .map(|i| ((i * 17 + i / 97 * 13) % 256) as u8)
        .collect::<Vec<_>>();
    let input = format!("{}/image.bin", args[2]);
    let output = format!("{}/reference.bin", args[2]);
    std::fs::write(&input, &pixels)?;
    let actual = model.encode_crop(
        RgbImage {
            width: 64,
            height: 64,
            row_stride: 64 * 3 + 5,
            bytes: &pixels,
        },
        [2, 3],
        || false,
    )?;
    assert_eq!(actual.embeddings.len(), 1);
    let status = std::process::Command::new(&args[0])
        .args([&args[1], &input, &output])
        .status()?;
    if !status.success() {
        return Err("actual GGML crop reference failed".into());
    }
    let raw = std::fs::read(&output)?;
    let expected = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect::<Vec<_>>();
    let compare = |name: &str, a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        let (mut max, mut err2, mut ref2) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            let e = f64::from(x) - f64::from(y);
            max = max.max(e.abs());
            err2 += e * e;
            ref2 += f64::from(y).powi(2);
        }
        let rel = (err2 / ref2.max(1e-30)).sqrt();
        println!(
            "actual same-file SigLIP crop {name}: {} values max={max:e}, relative_l2={rel:e}",
            a.len()
        );
        assert!(max < 0.02 && rel < 3e-4, "{name} max={max} rel={rel}");
    };
    compare(
        "12-layer final features",
        &actual.features,
        &expected[..actual.features.len()],
    );
    compare(
        "trained connector",
        &actual.embeddings[0].values,
        &expected[actual.features.len()..],
    );
    println!(
        "actual native borrowed SigLIP geometry {:?}, stats {:?}",
        model.geometry(),
        actual.stats
    );
    assert!(model
        .encode_crop(
            RgbImage {
                width: 64,
                height: 64,
                row_stride: 64 * 3 + 4,
                bytes: &pixels
            },
            [31, 0],
            || false
        )
        .is_err());
    assert!(model
        .encode_crop(
            RgbImage {
                width: 64,
                height: 64,
                row_stride: 64 * 3 + 5,
                bytes: &pixels
            },
            [2, 3],
            || true
        )
        .is_err());

    if args.len() == 5 {
        use aixr_compact_decoder::{
            load_llama,
            native_prompt::{Positioned, PromptItem},
        };
        let language = std::fs::read(&args[4])?;
        let mut limits = aixr_compact_decoder::Limits::default();
        limits.loader.max_sequence = 8192;
        limits.loader.max_weight_elements = 250_000_000;
        limits.loader.max_cache_elements = 128_000_000;
        let model = load_llama(&language, &limits)?;
        let media = actual.embeddings[0].clone();
        assert_eq!(model.config().width, media.values.len());
        let items = [
            Positioned {
                item: PromptItem::Token(1),
                position: [0; 3],
            },
            Positioned {
                item: PromptItem::Media(media),
                position: [1; 3],
            },
            Positioned {
                item: PromptItem::Token(3),
                position: [2; 3],
            },
        ];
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
        let input = format!("{}/language-input.bin", args[2]);
        let output = format!("{}/language-output.bin", args[2]);
        std::fs::write(&input, wire)?;
        let logits = model.session()?.append_positioned(&items, || false)?;
        // The actual pinned Q8 native llama path uses its own compact
        // activation quantization; compare with a clearly separate budget.
        let status = std::process::Command::new(&args[3])
            .args([&args[4], &input, &output])
            .status()?;
        if !status.success() {
            return Err("actual language reference failed".into());
        }
        let raw = std::fs::read(&output)?;
        let reference = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect::<Vec<_>>();
        assert_eq!(reference.len(), model.config().vocab * items.len());
        let (mut max, mut err2, mut ref2) = (0f64, 0f64, 0f64);
        for (&x, &y) in logits.iter().flatten().zip(&reference) {
            let e = f64::from(x) - f64::from(y);
            max = max.max(e.abs());
            err2 += e * e;
            ref2 += f64::from(y).powi(2);
        }
        let rel = (err2 / ref2.max(1e-30)).sqrt();
        let argmax = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap();
        let matches = logits
            .iter()
            .zip(reference.chunks_exact(model.config().vocab))
            .filter(|(x, y)| argmax(x) == argmax(y))
            .count();
        println!("Actual SmolVLM crop-to-language Q8 compact same-file native reference: {} logits max_abs={max:e} relative_l2={rel:e}, argmax {matches}/{}",reference.len(),items.len());
        // The pinned upstream Q8 activation quantizes intermediate
        // activations, while Aixr uses the same decoded Q8 weights and F32
        // accumulation. Report this actual same-packed delta separately; it
        // is NOT the strict logical-weight acceptance if above 4%.
        println!(
            "same-packed activation budget 4%: {}",
            if rel < 0.04 && max < 1.5 {
                "PASS"
            } else {
                "OUTSIDE_BUDGET"
            }
        );
        // Verify the identical logical decoded weights against actual
        // upstream F32 native execution. No vendor code or converted model
        // is retained; serialize temporary F32 tensors through native writer.
        let g = aixr_gguf::parse(&language, &Default::default())?;
        let mut metadata = g.metadata.clone();
        metadata.insert("general.file_type", aixr_gguf::Value::U32(0));
        let specs = g
            .descriptors()
            .iter()
            .map(|d| aixr_gguf::writer::TensorSpec {
                name: d.name,
                dimensions: d.dimensions.clone(),
                dtype: aixr_gguf::Type::F32,
            })
            .collect();
        let plan = aixr_gguf::writer::plan(&metadata, specs, &Default::default(), 1usize << 30)?;
        let decoded = format!("{}/language-logical-f32.gguf", args[2]);
        let mut sink = std::io::BufWriter::new(std::fs::File::create(&decoded)?);
        plan.write_to(&mut sink, |spec, out| {
            let values = g.tensor(spec.name)?.decode()?;
            let mut block = Vec::with_capacity(32768);
            for chunk in values.chunks(8192) {
                block.clear();
                for &x in chunk {
                    block.extend(x.to_le_bytes());
                }
                out.write_all(&block)?;
            }
            Ok(())
        })?;
        drop(sink);
        let status = std::process::Command::new(&args[3])
            .args([&decoded, &input, &output])
            .status()?;
        if !status.success() {
            return Err("actual logical decoded llama reference failed".into());
        }
        let raw = std::fs::read(output)?;
        let reference = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect::<Vec<_>>();
        assert_eq!(reference.len(), model.config().vocab * items.len());
        let (mut max, mut err2, mut ref2) = (0f64, 0f64, 0f64);
        for (&x, &y) in logits.iter().flatten().zip(&reference) {
            let e = f64::from(x) - f64::from(y);
            max = max.max(e.abs());
            err2 += e * e;
            ref2 += f64::from(y).powi(2);
        }
        let rel = (err2 / ref2.max(1e-30)).sqrt();
        let matches = logits
            .iter()
            .zip(reference.chunks_exact(model.config().vocab))
            .filter(|(x, y)| argmax(x) == argmax(y))
            .count();
        println!("Actual SmolVLM crop-to-language strict logical decoded GGML reference: {} logits max_abs={max:e} relative_l2={rel:e}, argmax {matches}/{}",reference.len(),items.len());
        assert!(
            rel < 2e-4 && max < 0.01 && matches == items.len(),
            "strict logical decoded budget {rel} {max}"
        );
    }
    Ok(())
}
