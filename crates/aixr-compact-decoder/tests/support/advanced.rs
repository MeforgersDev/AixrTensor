//! Independently authored deterministic fixtures and F64 full-sequence oracle.
#![allow(dead_code)]
#[path = "../../../aixr-model-loader/tests/support/llama.rs"]
mod wire;
use aixr_compact_decoder::advanced::CacheType;
use std::collections::BTreeMap;
use wire::{Fixture, Meta, Tensor};

pub const TOKENS: [usize; 12] = [1, 3, 4, 3, 5, 7, 2, 8, 6, 4, 1, 2];
pub const CASES: &[&str] = &[
    "llama-linear",
    "llama-yarn",
    "llama-factors",
    "llama-ntk-factors",
    "llama-long",
    "llama-short",
    "llama-moe",
    "qwen2moe",
    "qwen3",
    "deci",
    "phi3-partial",
    "phi3-long",
    "gemma2-alternate",
    "gemma2-pattern",
];
#[derive(Debug, Clone)]
pub struct Spec {
    pub wire: Fixture,
    pub family: &'static str,
    pub width: usize,
    pub vocab: usize,
    pub q: Vec<usize>,
    pub kv: Vec<usize>,
    pub hidden: Vec<usize>,
    pub head: usize,
    pub rot: usize,
    pub context: usize,
    pub orig: usize,
    pub base: f64,
    pub scale: f64,
    pub magnitude: f64,
    pub scaling: &'static str,
    pub n_exp: usize,
    pub used: usize,
    pub shared: usize,
    pub packed: Vec<bool>,
    pub bias: bool,
    pub tied: bool,
    pub windows: Vec<Option<usize>>,
    pub swa_base: f64,
    pub attention_cap: f64,
    pub final_cap: f64,
}
fn tensor(shape: &[usize], seed: usize, kind: &str) -> Tensor {
    let count = shape.iter().product::<usize>();
    let values = (0..count)
        .map(|i| match kind {
            "norm" => 0.75 + ((i * 3 + seed) % 11) as f32 / 32.,
            "rope" => 0.625 + ((i * 5 + seed) % 9) as f32 / 8.,
            "router" => ((i * 17 + seed * 11 + 3 * (i / shape[0])) % 41) as f32 / 128. - 0.15625,
            "bias" => ((i * 7 + seed) % 13) as f32 / 128. - 0.046875,
            _ => ((i * 13 + seed * 7 + 5 * (i / shape[0])) % 31) as f32 / 128. - 0.1171875,
        })
        .collect();
    Tensor {
        shape: shape.to_vec(),
        dtype: 0,
        values,
    }
}
pub fn fixture(case: &str) -> Spec {
    let family = match case {
        "qwen2moe" => "qwen2moe",
        "qwen3" => "qwen3",
        "deci" => "deci",
        "phi3-partial" | "phi3-long" => "phi3",
        "gemma2-alternate" | "gemma2-pattern" => "gemma2",
        _ => "llama",
    };
    let width = 16;
    let vocab = 11;
    let (q, kv, hidden) = if family == "deci" {
        (vec![2, 4, 1], vec![1, 2, 1], vec![12, 20, 8])
    } else if family == "gemma2" {
        (vec![2, 2, 2], vec![1, 1, 1], vec![12, 12, 12])
    } else {
        (vec![2, 2], vec![1, 1], vec![12, 12])
    };
    let head = 8;
    let rot = if case == "phi3-partial" { 4 } else { 8 };
    let n_exp = if matches!(case, "llama-moe" | "qwen2moe") {
        4
    } else {
        0
    };
    let used = if n_exp > 0 { 2 } else { 0 };
    let shared = if family == "qwen2moe" { 8 } else { 0 };
    let scaling = match case {
        "llama-linear" | "phi3-partial" => "linear",
        "llama-yarn" => "yarn",
        "llama-long" | "llama-short" | "phi3-long" => "longrope",
        _ => "none",
    };
    let context = 32;
    // Actual pinned llama uses padded context allocation for optional long
    // factors. 512 original definitely selects short, 4 selects long.
    let orig = if case == "llama-short" { 512 } else { 4 };
    let base = 100.;
    let scale: f64 = if matches!(scaling, "linear" | "yarn") {
        2.5
    } else {
        1.
    };
    let attn = if scaling == "yarn" { 1.125 } else { 1. };
    let magnitude = if scaling == "yarn" {
        attn * (1. + 0.1 * scale.ln())
    } else {
        attn
    };
    let windows = if case == "gemma2-pattern" {
        vec![None, Some(4), Some(4)]
    } else if case == "gemma2-alternate" {
        vec![Some(4), None, Some(4)]
    } else {
        vec![None; q.len()]
    };
    let swa_base = 25.;
    let attention_cap = 0.15;
    let final_cap = 0.1;
    let packed = vec![true; q.len()];
    let bias = matches!(family, "llama" | "deci" | "qwen2moe") && case != "llama-moe";
    let tied = family != "qwen2moe" && case != "llama-moe";
    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".into(), Meta::s(family));
    meta.insert("general.type".into(), Meta::s("model"));
    meta.insert(
        "general.name".into(),
        Meta::s("Native advanced geometry conformance"),
    );
    meta.insert("general.file_type".into(), Meta::U(0));
    meta.insert("tokenizer.ggml.model".into(), Meta::s("none"));
    for (key, value) in [
        ("embedding_length", width),
        ("vocab_size", vocab),
        ("block_count", q.len()),
        ("context_length", context),
        ("attention.key_length", head),
        ("attention.value_length", head),
        ("rope.dimension_count", rot),
        ("rope.scaling.original_context_length", orig),
        ("expert_count", n_exp),
        ("expert_used_count", used),
    ] {
        meta.insert(format!("{family}.{key}"), Meta::U(value as u32));
    }
    for (key, values) in [
        ("attention.head_count", &q),
        ("attention.head_count_kv", &kv),
        ("feed_forward_length", &hidden),
    ] {
        meta.insert(
            format!("{family}.{key}"),
            if family == "deci" {
                Meta::Uints(values.iter().map(|&v| v as u32).collect())
            } else {
                Meta::U(values[0] as u32)
            },
        );
    }
    if family == "qwen2moe" {
        meta.insert(
            format!("{family}.expert_feed_forward_length"),
            Meta::U(hidden[0] as u32),
        );
        meta.insert(
            format!("{family}.expert_shared_feed_forward_length"),
            Meta::U(shared as u32),
        );
    }
    if family == "gemma2" {
        meta.insert("gemma2.attention.sliding_window".into(), Meta::U(4));
        let pattern = if case == "gemma2-pattern" {
            Meta::Uints(vec![0, 1, 1])
        } else {
            Meta::U(2)
        };
        meta.insert("gemma2.attention.sliding_window_pattern".into(), pattern);
        meta.insert("gemma2.rope.freq_base_swa".into(), Meta::F(swa_base as f32));
        meta.insert(
            "gemma2.attn_logit_softcapping".into(),
            Meta::F(attention_cap as f32),
        );
        meta.insert(
            "gemma2.final_logit_softcapping".into(),
            Meta::F(final_cap as f32),
        );
    }
    meta.insert(format!("{family}.rope.scaling.type"), Meta::s(scaling));
    for (key, value) in [
        ("rope.freq_base", base),
        ("rope.scaling.factor", scale),
        ("rope.scaling.attn_factor", attn),
        ("attention.layer_norm_rms_epsilon", 0.125),
        ("rope.scaling.yarn_beta_fast", 2.0),
        ("rope.scaling.yarn_beta_slow", 0.25),
    ] {
        meta.insert(format!("{family}.{key}"), Meta::F(value as f32));
    }
    // YaRN chooses a nontrivial mix across rotary bands. Both direct
    // frequency factors and distinct LongRoPE vectors are real tensors.
    let mut tensors = BTreeMap::new();
    let mut seed = 0;
    let mut add = |name: &str, shape: &[usize], kind: &str| {
        seed += 1;
        tensors.insert(name.into(), tensor(shape, seed, kind));
    };
    add("token_embd.weight", &[width, vocab], "w");
    add("output_norm.weight", &[width], "norm");
    if !tied {
        add("output.weight", &[width, vocab], "w");
    }
    if matches!(case, "llama-factors" | "llama-ntk-factors") {
        add("rope_freqs.weight", &[rot / 2], "rope");
    }
    if scaling == "longrope" {
        add("rope_factors_short.weight", &[rot / 2], "rope");
        add("rope_factors_long.weight", &[rot / 2], "rope");
    }
    for i in 0..q.len() {
        let qw = q[i] * head;
        let kw = kv[i] * head;
        let h = hidden[i];
        let mut add = |s: &str, d: &[usize], k: &str| add(&format!("blk.{i}.{s}"), d, k);
        add("attn_norm.weight", &[width], "norm");
        if packed[i] {
            add("attn_qkv.weight", &[width, qw + kw * 2], "w");
            if bias {
                if i % 2 == 0 {
                    add("attn_qkv.bias", &[qw + kw * 2], "bias");
                } else {
                    for (p, w) in [("attn_q", qw), ("attn_k", kw), ("attn_v", kw)] {
                        add(&format!("{p}.bias"), &[w], "bias");
                    }
                }
            }
        } else {
            for (p, w) in [("attn_q", qw), ("attn_k", kw), ("attn_v", kw)] {
                add(&format!("{p}.weight"), &[width, w], "w");
            }
        }
        add("attn_output.weight", &[qw, width], "w");
        if bias && family != "qwen2moe" {
            add("attn_output.bias", &[width], "bias");
        }
        if family == "qwen3" {
            add("attn_q_norm.weight", &[head], "norm");
            add("attn_k_norm.weight", &[head], "norm");
        }
        add("ffn_norm.weight", &[width], "norm");
        if family == "gemma2" {
            add("post_attention_norm.weight", &[width], "norm");
            add("post_ffw_norm.weight", &[width], "norm");
        }
        if n_exp == 0 {
            if family == "phi3" {
                add("ffn_up.weight", &[width, 2 * h], "w");
            } else {
                add("ffn_gate.weight", &[width, h], "w");
                add("ffn_up.weight", &[width, h], "w");
                if bias {
                    add("ffn_gate.bias", &[h], "bias");
                    add("ffn_up.bias", &[h], "bias");
                    add("ffn_down.bias", &[width], "bias");
                }
            }
            add("ffn_down.weight", &[h, width], "w");
        } else {
            add("ffn_gate_inp.weight", &[width, n_exp], "router");
            add("ffn_gate_exps.weight", &[width, h, n_exp], "w");
            add("ffn_up_exps.weight", &[width, h, n_exp], "w");
            add("ffn_down_exps.weight", &[h, width, n_exp], "w");
            if shared > 0 {
                add("ffn_gate_inp_shexp.weight", &[width], "router");
                add("ffn_gate_shexp.weight", &[width, shared], "w");
                add("ffn_up_shexp.weight", &[width, shared], "w");
                add("ffn_down_shexp.weight", &[shared, width], "w");
            }
        }
    }
    if case == "llama-ntk-factors" {
        let adjusted: f64 = base * 4f64.powf(rot as f64 / (rot - 2) as f64);
        tensors.get_mut("rope_freqs.weight").unwrap().values = (0..rot / 2)
            .map(|i| (adjusted / base).powf(2. * i as f64 / rot as f64) as f32)
            .collect();
    }
    Spec {
        wire: Fixture {
            meta,
            tensors,
            kv_heads: 1,
        },
        family,
        width,
        vocab,
        q,
        kv,
        hidden,
        head,
        rot,
        context,
        orig,
        base,
        scale,
        magnitude,
        scaling,
        n_exp,
        used,
        shared,
        packed,
        bias,
        tied,
        windows,
        swa_base,
        attention_cap: f64::from(attention_cap as f32),
        final_cap: f64::from(final_cap as f32),
    }
}
fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    (0..a.len()).map(|i| a[i] * b[i]).sum()
}
fn rms(a: &[f64], w: &[f64]) -> Vec<f64> {
    let scale = (a.iter().map(|v| v * v).sum::<f64>() / a.len() as f64 + 0.125).sqrt();
    a.iter().zip(w).map(|(a, w)| a * w / scale).collect()
}
fn mm(a: &[f64], w: &[f64], rows: usize) -> Vec<f64> {
    assert_eq!(w.len(), a.len() * rows);
    (0..rows)
        .map(|r| dot(a, &w[r * a.len()..(r + 1) * a.len()]))
        .collect()
}
fn gated(g: &[f64], u: &[f64]) -> Vec<f64> {
    g.iter()
        .zip(u)
        .map(|(g, u)| g * u / (1. + (-g).exp()))
        .collect()
}
fn round_cache(x: f64, dtype: CacheType) -> f64 {
    let x = x as f32;
    match dtype {
        CacheType::F32 => x as f64,
        CacheType::Bf16 => {
            let b = x.to_bits();
            f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1))) & 0xffff0000) as f64
        }
        CacheType::F16 => {
            // Integer multiple of the exponent-specific quantum, including
            // the half subnormal interval, with independent ties-even.
            let abs = (x as f64).abs();
            if abs == 0. {
                return x as f64;
            }
            let exponent = abs.log2().floor().max(-14.);
            let quantum = 2f64.powf(exponent - 10.);
            ((abs / quantum).round_ties_even() * quantum).copysign(x as f64)
        }
    }
}
impl Spec {
    pub fn data(&self, name: &str) -> Vec<f64> {
        self.wire.tensors[name]
            .values
            .iter()
            .map(|&x| x as f64)
            .collect()
    }
    pub fn oracle(&self, tokens: &[usize], cache: &[CacheType], context: usize) -> Vec<Vec<f64>> {
        self.oracle_policy(tokens, cache, context, false)
    }
    pub fn oracle_policy(
        &self,
        tokens: &[usize],
        cache: &[CacheType],
        context: usize,
        half_gelu: bool,
    ) -> Vec<Vec<f64>> {
        let emb = self.data("token_embd.weight");
        let mut xs: Vec<_> = tokens
            .iter()
            .map(|&t| emb[t * self.width..(t + 1) * self.width].to_vec())
            .collect();
        if self.family == "gemma2" {
            for x in &mut xs {
                for v in x {
                    *v *= (self.width as f64).sqrt();
                }
            }
        }
        let weights = if self.scaling == "longrope" {
            self.data(if context > self.orig {
                "rope_factors_long.weight"
            } else {
                "rope_factors_short.weight"
            })
        } else if self.wire.tensors.contains_key("rope_freqs.weight") {
            self.data("rope_freqs.weight")
        } else {
            vec![1.; self.rot / 2]
        };
        let angle = |j: usize, pos: usize, base: f64| {
            let t = (pos as f64) / (base.powf(2. * j as f64 / self.rot as f64) * weights[j]);
            if self.scaling != "yarn" {
                return t / self.scale;
            }
            // Independent wavelength derivation of correction band endpoints.
            let fast = (self.rot as f64 * (self.orig as f64 / (2. * std::f64::consts::TAU)).ln()
                / (2. * self.base.ln()))
            .floor()
            .max(0.);
            let slow = (self.rot as f64 * (self.orig as f64 / (0.25 * std::f64::consts::TAU)).ln()
                / (2. * self.base.ln()))
            .ceil()
            .min((self.rot - 1) as f64);
            let blend = ((j as f64 - fast) / (slow - fast).max(0.001)).clamp(0., 1.);
            t * (1. - blend) + t / self.scale * blend
        };
        for (i, &dtype) in cache.iter().enumerate() {
            let qw = self.q[i] * self.head;
            let kw = self.kv[i] * self.head;
            let n = |p: &str| format!("blk.{i}.{p}");
            let v = |p: &str| self.data(&n(p));
            let bias = |x: Vec<f64>, p: &str| {
                if self.wire.tensors.contains_key(&n(p)) {
                    add(&x, &v(p))
                } else {
                    x
                }
            };
            let mut qs = Vec::new();
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for (pos, x) in xs.iter().enumerate() {
                let a = rms(x, &v("attn_norm.weight"));
                let (mut q, mut k, val) = if self.packed[i] {
                    let data = bias(mm(&a, &v("attn_qkv.weight"), qw + 2 * kw), "attn_qkv.bias");
                    (
                        bias(data[..qw].to_vec(), "attn_q.bias"),
                        bias(data[qw..qw + kw].to_vec(), "attn_k.bias"),
                        bias(data[qw + kw..].to_vec(), "attn_v.bias"),
                    )
                } else {
                    (
                        bias(mm(&a, &v("attn_q.weight"), qw), "attn_q.bias"),
                        bias(mm(&a, &v("attn_k.weight"), kw), "attn_k.bias"),
                        bias(mm(&a, &v("attn_v.weight"), kw), "attn_v.bias"),
                    )
                };
                if self.family == "qwen3" {
                    for h in q.chunks_exact_mut(self.head) {
                        h.copy_from_slice(&rms(h, &v("attn_q_norm.weight")));
                    }
                    for h in k.chunks_exact_mut(self.head) {
                        h.copy_from_slice(&rms(h, &v("attn_k_norm.weight")));
                    }
                }
                for arr in [&mut q, &mut k] {
                    for h in arr.chunks_exact_mut(self.head) {
                        let previous = h.to_vec();
                        for j in 0..self.rot / 2 {
                            let (a, b) = if matches!(self.family, "llama" | "deci") {
                                (2 * j, 2 * j + 1)
                            } else {
                                (j, j + self.rot / 2)
                            };
                            let t = angle(
                                j,
                                pos,
                                if self.windows[i].is_some() {
                                    self.swa_base
                                } else {
                                    self.base
                                },
                            );
                            h[a] = self.magnitude * (previous[a] * t.cos() - previous[b] * t.sin());
                            h[b] = self.magnitude * (previous[b] * t.cos() + previous[a] * t.sin());
                        }
                    }
                }
                qs.push(q);
                ks.push(
                    k.into_iter()
                        .map(|x| round_cache(x, dtype))
                        .collect::<Vec<_>>(),
                );
                vs.push(
                    val.into_iter()
                        .map(|x| round_cache(x, dtype))
                        .collect::<Vec<_>>(),
                );
            }
            for (pos, x) in xs.iter_mut().enumerate() {
                let mut att = vec![0.; qw];
                for h in 0..self.q[i] {
                    let kh = h * self.kv[i] / self.q[i];
                    let query = &qs[pos][h * self.head..(h + 1) * self.head];
                    let start = self.windows[i].map_or(0, |w| (pos + 1).saturating_sub(w));
                    let weights: Vec<_> = (start..=pos)
                        .map(|p| {
                            let score = dot(query, &ks[p][kh * self.head..(kh + 1) * self.head])
                                / (self.head as f64).sqrt();
                            if self.family == "gemma2" {
                                (self.attention_cap * (score / self.attention_cap).tanh()).exp()
                            } else {
                                score.exp()
                            }
                        })
                        .collect();
                    let sum = weights.iter().sum::<f64>();
                    for c in 0..self.head {
                        att[h * self.head + c] = (start..=pos)
                            .map(|p| weights[p - start] * vs[p][kh * self.head + c] / sum)
                            .sum();
                    }
                }
                let hidden = self.hidden[i];
                let mut att = bias(
                    mm(&att, &v("attn_output.weight"), self.width),
                    "attn_output.bias",
                );
                if self.family == "gemma2" {
                    att = rms(&att, &v("post_attention_norm.weight"));
                }
                *x = add(x, &att);
                let a = rms(x, &v("ffn_norm.weight"));
                let feed = if self.n_exp == 0 {
                    let hidden_values = if self.family == "phi3" {
                        let f = mm(&a, &v("ffn_up.weight"), 2 * hidden);
                        gated(&f[..hidden], &f[hidden..])
                    } else if self.family == "gemma2" {
                        let gate = mm(&a, &v("ffn_gate.weight"), hidden);
                        let up = mm(&a, &v("ffn_up.weight"), hidden);
                        gate.iter()
                            .zip(up)
                            .map(|(&g, u)| {
                                let x = if half_gelu {
                                    round_cache(g, CacheType::F16)
                                } else {
                                    g
                                };
                                let gelu = x
                                    * 0.5
                                    * (1.
                                        + ((2. / std::f64::consts::PI).sqrt()
                                            * (x + 0.044715 * x.powi(3)))
                                        .tanh());
                                u * if half_gelu {
                                    round_cache(gelu, CacheType::F16)
                                } else {
                                    gelu
                                }
                            })
                            .collect()
                    } else {
                        gated(
                            &bias(mm(&a, &v("ffn_gate.weight"), hidden), "ffn_gate.bias"),
                            &bias(mm(&a, &v("ffn_up.weight"), hidden), "ffn_up.bias"),
                        )
                    };
                    bias(
                        mm(&hidden_values, &v("ffn_down.weight"), self.width),
                        "ffn_down.bias",
                    )
                } else {
                    let logits = mm(&a, &v("ffn_gate_inp.weight"), self.n_exp);
                    let p: Vec<_> = logits.iter().map(|l| l.exp()).collect();
                    let mut ids: Vec<_> = (0..self.n_exp).collect();
                    ids.sort_by(|&i, &j| p[j].total_cmp(&p[i]).then(i.cmp(&j)));
                    ids.truncate(self.used);
                    let denominator = if self.family == "llama" {
                        ids.iter().map(|&e| p[e]).sum::<f64>()
                    } else {
                        p.iter().sum()
                    };
                    let g = v("ffn_gate_exps.weight");
                    let u = v("ffn_up_exps.weight");
                    let d = v("ffn_down_exps.weight");
                    let elements = self.width * hidden;
                    let mut result = vec![0.; self.width];
                    for e in ids {
                        let rg = &g[e * elements..(e + 1) * elements];
                        let ru = &u[e * elements..(e + 1) * elements];
                        let rd = &d[e * elements..(e + 1) * elements];
                        let h = gated(&mm(&a, rg, hidden), &mm(&a, ru, hidden));
                        let y = mm(&h, rd, self.width);
                        for (j, r) in result.iter_mut().enumerate() {
                            *r += p[e] * y[j] / denominator;
                        }
                    }
                    if self.shared > 0 {
                        let h = gated(
                            &mm(&a, &v("ffn_gate_shexp.weight"), self.shared),
                            &mm(&a, &v("ffn_up_shexp.weight"), self.shared),
                        );
                        let shared = mm(&h, &v("ffn_down_shexp.weight"), self.width);
                        let scale = 1. / (1. + (-dot(&a, &v("ffn_gate_inp_shexp.weight"))).exp());
                        for (j, r) in result.iter_mut().enumerate() {
                            *r += scale * shared[j];
                        }
                    }
                    result
                };
                let feed = if self.family == "gemma2" {
                    rms(&feed, &v("post_ffw_norm.weight"))
                } else {
                    feed
                };
                *x = add(x, &feed);
            }
        }
        let out = if self.tied {
            emb
        } else {
            self.data("output.weight")
        };
        xs.iter()
            .map(|x| {
                let mut row = mm(&rms(x, &self.data("output_norm.weight")), &out, self.vocab);
                if self.family == "gemma2" {
                    for v in &mut row {
                        *v = self.final_cap * (*v / self.final_cap).tanh();
                    }
                }
                row
            })
            .collect()
    }
}
pub fn support_meta_for_dense() -> Meta {
    Meta::U(1)
}
