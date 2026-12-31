//! Use blocks genuinely encoded by separately built pinned GGML; construct
//! identical logical quantized and F32-decoded GGUF model files for native
//! compact/dense and optional actual external reference execution.
use aixr_compact_decoder::{load_llama, BatchLimits, Limits};
use aixr_gguf::Type;
use std::{
    fs,
    io::Read,
    path::Path,
    time::{Duration, Instant},
};
const W: usize = 256;
const H: usize = 256;
const Q: usize = 8;
const KV: usize = 4;
const V: usize = 17;
struct Tensor {
    name: String,
    shape: Vec<usize>,
    dtype: u32,
    data: Vec<u8>,
}
fn u32v(v: &mut Vec<u8>, n: u32) {
    v.extend(n.to_le_bytes());
}
fn u64v(v: &mut Vec<u8>, n: usize) {
    v.extend((n as u64).to_le_bytes());
}
fn string(v: &mut Vec<u8>, s: &str) {
    u64v(v, s.len());
    v.extend(s.as_bytes());
}
fn pad(v: &mut Vec<u8>) {
    v.resize(v.len().div_ceil(32) * 32, 0);
}
fn encode(tensors: &[Tensor]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    u32v(&mut out, 3);
    u64v(&mut out, tensors.len());
    u64v(&mut out, 17);
    for (key, val) in [
        ("general.architecture", "llama"),
        ("general.type", "model"),
        ("general.name", "Aixr GGML actual generated K weights"),
        ("tokenizer.ggml.model", "none"),
        ("llama.rope.scaling.type", "none"),
    ] {
        string(&mut out, key);
        u32v(&mut out, 8);
        string(&mut out, val);
    }
    for (key, val) in [
        ("general.alignment", 32),
        ("llama.vocab_size", V),
        ("llama.embedding_length", W),
        ("llama.block_count", 1),
        ("llama.attention.head_count", Q),
        ("llama.attention.head_count_kv", KV),
        ("llama.feed_forward_length", H),
        ("llama.context_length", 32),
        ("llama.rope.dimension_count", W / Q),
        ("llama.attention.key_length", W / Q),
    ] {
        string(&mut out, key);
        u32v(&mut out, 4);
        u32v(&mut out, val as u32);
    }
    for (key, val) in [
        ("llama.attention.layer_norm_rms_epsilon", 0.125f32),
        ("llama.rope.freq_base", 10000.),
    ] {
        string(&mut out, key);
        u32v(&mut out, 6);
        out.extend(val.to_le_bytes());
    }
    let mut offset = 0;
    for t in tensors {
        string(&mut out, &t.name);
        u32v(&mut out, t.shape.len() as u32);
        for &d in &t.shape {
            u64v(&mut out, d);
        }
        u32v(&mut out, t.dtype);
        u64v(&mut out, offset);
        offset += t.data.len().div_ceil(32) * 32;
    }
    pad(&mut out);
    for t in tensors {
        out.extend(&t.data);
        pad(&mut out);
    }
    out
}
fn make(dtype_id: u32, block_size: usize, raw: &[u8], decoded: &[u8], dense: bool) -> Vec<u8> {
    let mut tensors = Vec::new();
    for (i, (name, shape)) in [
        ("token_embd.weight", vec![W, V]),
        ("output_norm.weight", vec![W]),
        ("output.weight", vec![W, V]),
        ("blk.0.attn_norm.weight", vec![W]),
        ("blk.0.attn_q.weight", vec![W, W]),
        ("blk.0.attn_k.weight", vec![W, W / Q * KV]),
        ("blk.0.attn_v.weight", vec![W, W / Q * KV]),
        ("blk.0.attn_output.weight", vec![W, W]),
        ("blk.0.ffn_norm.weight", vec![W]),
        ("blk.0.ffn_gate.weight", vec![W, H]),
        ("blk.0.ffn_up.weight", vec![W, H]),
        ("blk.0.ffn_down.weight", vec![H, W]),
    ]
    .into_iter()
    .enumerate()
    {
        let n = shape.iter().product::<usize>();
        let norm = shape.len() == 1;
        let mut data = Vec::new();
        if norm {
            for j in 0..n {
                data.extend((0.875f32 + ((i + j) % 5) as f32 / 32.).to_le_bytes());
            }
        } else {
            let blocks = raw.len() / block_size;
            for b in 0..n / 256 {
                let j = (i * 7 + b * 11 + b / 3) % blocks;
                if dense {
                    data.extend(&decoded[j * 1024..(j + 1) * 1024]);
                } else {
                    data.extend(&raw[j * block_size..(j + 1) * block_size]);
                }
            }
        }
        tensors.push(Tensor {
            name: name.to_owned(),
            shape,
            dtype: if norm || dense { 0 } else { dtype_id },
            data,
        });
    }
    encode(&tensors)
}
fn check_and_benchmark(
    path: &Path,
    bytes: &[u8],
    dense_bytes: &[u8],
    tag: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let l = Limits::default();
    let m = load_llama(bytes, &l)?;
    let dense = aixr_model_loader::load_llama(bytes, &l.loader)?;
    let native_dense = load_llama(dense_bytes, &l)?;
    let input = [1, 3, 4, 3, 5, 7];
    let out = m.session()?.append(&input)?;
    let decoded_out = native_dense.session()?.append(&input)?;
    let oracle = dense.model.prefill(&input)?;
    let mut max: f32 = 0.;
    for (a, b) in out.iter().zip(&oracle) {
        for (&a, &b) in a.iter().zip(b) {
            max = max.max((a - b).abs());
            assert!((a - b).abs() <= 2e-5 + 2e-5 * b.abs());
        }
    }
    assert_eq!(out, decoded_out);
    println!("{tag}: same logical decoded GGUF {} exact native compact logits, native dense max abs={max:.9e}, borrowed packed={} dense equivalent={}",
        input.len()*V,m.weight_report().borrowed_matrix_bytes,m.weight_report().dense_equivalent_bytes);
    if tag == "q4k" {
        let prompts: Vec<Vec<usize>> = (0..8)
            .map(|i| (0..(4 + i % 4)).map(|j| (i * 3 + j * 7) % V).collect())
            .collect();
        let refs: Vec<_> = prompts.iter().map(Vec::as_slice).collect();
        let mut timings_solo = Vec::new();
        let mut timings_batch = Vec::new();
        let mut dispatch = 0;
        let mut weight_decodes = 0;
        let mut terms = 0;
        for trial in 0..8 {
            let solo = || -> Result<_, Box<dyn std::error::Error>> {
                let start = Instant::now();
                let output = prompts
                    .iter()
                    .map(|p| m.session()?.append(p))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((start.elapsed(), output))
            };
            let batched = || -> Result<_, Box<dyn std::error::Error>> {
                let mut s = prompts
                    .iter()
                    .map(|_| m.session())
                    .collect::<Result<Vec<_>, _>>()?;
                let mut refs_s = s.iter_mut().collect::<Vec<_>>();
                let start = Instant::now();
                let output = m.append_batch(&mut refs_s, &refs, BatchLimits::default())?;
                Ok((start.elapsed(), output))
            };
            let ((ts, solo), (tb, batch)) = if trial % 2 == 0 {
                let s = solo()?;
                let b = batched()?;
                (s, b)
            } else {
                let b = batched()?;
                let s = solo()?;
                (s, b)
            };
            assert_eq!(solo, batch.logits);
            if trial > 0 {
                timings_solo.push(ts);
                timings_batch.push(tb);
            }
            dispatch = batch.stats.actual_projection_dispatches;
            weight_decodes = batch.stats.actual_weight_scalar_decodes;
            terms = batch.stats.actual_projection_dot_terms;
        }
        let median = |mut d: Vec<Duration>| {
            d.sort_unstable();
            d[d.len() / 2].as_secs_f64() * 1000.
        };
        println!("actual Q4_K same-process ragged batch vs solo: {} sequences {} tokens, 7 alternated samples; median batch {:.3}ms vs solo {:.3}ms; packed dispatch {dispatch}, scalar weight decodes {weight_decodes}, same projection terms {terms}",prompts.len(),prompts.iter().map(Vec::len).sum::<usize>(),median(timings_batch),median(timings_solo));
    }
    fs::write(path.join(format!("{tag}.gguf")), bytes)?;
    fs::write(path.join(format!("{tag}-dense.gguf")), dense_bytes)?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let source = args.next().ok_or("source")?;
    let dir = args.next().ok_or("output dir")?;
    let dir = Path::new(&dir);
    fs::create_dir(dir)?;
    let mut raw = Vec::new();
    fs::File::open(source)?
        .take(2 * 1024 * 1024)
        .read_to_end(&mut raw)?;
    let mut offset = 0;
    let n = 7 * 768;
    for (id, dtype, tag) in [
        (10, Type::Q2K, "q2k"),
        (11, Type::Q3K, "q3k"),
        (12, Type::Q4K, "q4k"),
        (13, Type::Q5K, "q5k"),
        (14, Type::Q6K, "q6k"),
        (15, Type::Q8K, "q8k"),
    ] {
        let block = dtype.block().1;
        let end = offset + n / 256 * block;
        let packed = raw.get(offset..end).ok_or("packed block payload")?;
        let decoded = raw.get(end..end + n * 4).ok_or("decoded block payload")?;
        offset = end + n * 4;
        let quant = make(id, block, packed, decoded, false);
        let dense = make(id, block, packed, decoded, true);
        check_and_benchmark(dir, &quant, &dense, tag)?;
    }
    if offset != raw.len() {
        return Err("reference trailing bytes".into());
    }
    Ok(())
}
