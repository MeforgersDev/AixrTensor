//! Actual pinned pretrained trunk and architecture sidecar. Independent dense
//! F64 reference explicitly duplicates cross-layer KV for each consumer.
use aixr_compact_decoder::{
    load_llama,
    native_prompt::{Limits, Predictor, SharedKv},
};
use aixr_gguf::{writer, Gguf, Value};
use std::collections::BTreeMap;
fn get(g: &Gguf<'_>, n: &str) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    Ok(g.tensor(n)?
        .decode()?
        .iter()
        .map(|&x| f64::from(x))
        .collect())
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn mv(w: &[f64], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}
fn rms(x: &[f64], weights: &[f64], eps: f64) -> Vec<f64> {
    let inv = (dot(x, x) / x.len() as f64 + eps).sqrt().recip();
    x.iter().zip(weights).map(|(x, w)| x * w * inv).collect()
}
fn rotary(x: &mut [f64], head: usize, p: usize, base: f64) {
    for h in x.chunks_exact_mut(head) {
        for (i, pair) in h.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let angle = p as f64 * base.powf(-2. * i as f64 / head as f64);
            let (s, c) = angle.sin_cos();
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    }
}
fn dense_oracle(
    g: &Gguf<'_>,
    c: &aixr_decoder::Config,
    sources: &[usize],
    tokens: &[usize],
) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
    let width = c.width;
    let hd = width / c.query_heads;
    let kw = hd * c.kv_heads;
    let embedding = get(g, "token_embd.weight")?;
    let mut rows = tokens
        .iter()
        .map(|&t| embedding[t * width..(t + 1) * width].to_vec())
        .collect::<Vec<_>>();
    let mut all_keys: Vec<Vec<Vec<f64>>> = vec![];
    let mut all_values = all_keys.clone();
    for (i, &source) in sources.iter().enumerate() {
        let key = |n: &str| format!("blk.{i}.{n}.weight");
        let scale = get(g, &key("attn_norm"))?;
        let query = get(g, &key("attn_q"))?;
        let norm = rows
            .iter()
            .map(|x| rms(x, &scale, c.epsilon))
            .collect::<Vec<_>>();
        let q = norm
            .iter()
            .enumerate()
            .map(|(p, r)| {
                let mut q = mv(&query, r);
                rotary(&mut q, hd, p, c.rope_base);
                q
            })
            .collect::<Vec<_>>();
        if source == i {
            let key_w = get(g, &key("attn_k"))?;
            let val_w = get(g, &key("attn_v"))?;
            all_keys.push(
                norm.iter()
                    .enumerate()
                    .map(|(p, r)| {
                        let mut k = mv(&key_w, r);
                        rotary(&mut k, hd, p, c.rope_base);
                        k
                    })
                    .collect(),
            );
            all_values.push(norm.iter().map(|x| mv(&val_w, x)).collect());
        } else {
            // This reference intentionally duplicates actual payloads. It
            // cannot receive aliases or use the optimized cache implementation.
            all_keys.push(all_keys[source].clone());
            all_values.push(all_values[source].clone());
        }
        let o = get(g, &key("attn_output"))?;
        let ff_norm = get(g, &key("ffn_norm"))?;
        let gate = get(g, &key("ffn_gate"))?;
        let up = get(g, &key("ffn_up"))?;
        let down = get(g, &key("ffn_down"))?;
        for (pos, row) in rows.iter_mut().enumerate() {
            let mut out = Vec::new();
            for head in 0..c.query_heads {
                let kh = head * c.kv_heads / c.query_heads;
                let raw = (0..=pos)
                    .map(|t| {
                        dot(
                            &q[pos][head * hd..(head + 1) * hd],
                            &all_keys[i][t][kh * hd..(kh + 1) * hd],
                        ) / (hd as f64).sqrt()
                    })
                    .collect::<Vec<_>>();
                let max = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights = raw.iter().map(|s| (*s - max).exp()).collect::<Vec<_>>();
                let den = weights.iter().sum::<f64>();
                for d in 0..hd {
                    out.push(
                        (0..=pos)
                            .map(|t| weights[t] / den * all_values[i][t][kh * hd + d])
                            .sum(),
                    );
                }
            }
            assert_eq!(all_keys[i][pos].len(), kw);
            for (r, o) in row.iter_mut().zip(mv(&o, &out)) {
                *r += o
            }
            let n = rms(row, &ff_norm, c.epsilon);
            let f = mv(&gate, &n)
                .iter()
                .zip(mv(&up, &n))
                .map(|(a, b)| a / (1. + (-a).exp()) * b)
                .collect::<Vec<_>>();
            for (r, y) in row.iter_mut().zip(mv(&down, &f)) {
                *r += y;
            }
        }
    }
    let final_norm = get(g, "output_norm.weight")?;
    let output = if g.tensor("output.weight").is_ok() {
        get(g, "output.weight")?
    } else {
        embedding
    };
    Ok(rows
        .iter()
        .map(|r| mv(&output, &rms(r, &final_norm, c.epsilon)))
        .collect())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("pinned checkpoint path")?;
    let bytes = std::fs::read(path)?;
    let model = load_llama(&bytes, &Default::default())?;
    let g = aixr_gguf::parse(&bytes, &Default::default())?;
    let layers = model.config().layers;
    let tokens = [1, 3, 4, 3, 5, 7, 1, 2];
    for sources in [
        (0..layers).map(|_| 0).collect::<Vec<_>>(),
        (0..layers).collect::<Vec<_>>(),
        (0..layers).map(|i| i / 2 * 2).collect::<Vec<_>>(),
    ] {
        let identity = Predictor::trunk_identity(&model);
        let metadata = BTreeMap::from([
            ("general.architecture", Value::String("aixr-shared-kv-v1")),
            ("aixr.trunk.sha256", Value::String(&identity)),
            ("aixr.kv.profile", Value::String("uniform-causal")),
            (
                "aixr.kv.sources",
                Value::Array {
                    kind: 4,
                    items: sources.iter().map(|x| Value::U32(*x as u32)).collect(),
                },
            ),
        ]);
        let plan = writer::plan(&metadata, vec![], &Default::default(), 65536)?;
        let mut descriptor = vec![];
        plan.write_to(&mut descriptor, |_, _| unreachable!())?;
        let mut s = SharedKv::load_plan(&model, &descriptor, Limits::default())?;
        let actual = s.append(&tokens, || false)?;
        let expected = dense_oracle(&g, model.config(), &sources, &tokens)?;
        let (mut max, mut err2, mut ref2) = (0f64, 0f64, 0f64);
        for (&a, &b) in actual.iter().flatten().zip(expected.iter().flatten()) {
            let err = f64::from(a) - b;
            max = max.max(err.abs());
            err2 += err * err;
            ref2 += b * b;
        }
        let rel = (err2 / ref2).sqrt();
        assert!(max < 3e-4 && rel < 3e-5, "{max} {rel}");
        let report = s.report()?;
        let mut fork = s.fork()?;
        fork.rewind(3)?;
        assert_eq!(fork.append(&tokens[3..], || false)?, actual[3..]);
        assert_eq!(s.position(), tokens.len());
        println!("Actual pinned trunk shared architecture {sources:?}: {} independent F64 logits max={max:e} relative L2={rel:e}, logical/physical {}/{}, resident payload {}",actual.len()*model.config().vocab,report.logical_bytes,report.physical_backing_bytes,report.resident_payload_bytes);
    }
    Ok(())
}
