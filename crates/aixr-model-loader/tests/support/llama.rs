//! Original deterministic synthetic GGUF data and independent F64 reference.
//! No upstream code or pretrained weights.
#![allow(dead_code)]
use std::collections::BTreeMap;

pub const D: usize = 8;
pub const V: usize = 9;
pub const Q: usize = 2;
pub const K: usize = 1;
pub const H: usize = 12;
pub const L: usize = 2;
pub const T: usize = 8;
pub const EPS: f64 = 0.125;
pub const BASE: f64 = 100.;
pub const TOKENS: [usize; 6] = [1, 3, 4, 3, 5, 7];

#[derive(Clone, Debug)]
pub enum Meta {
    U(u32),
    F(f32),
    B(bool),
    S(String),
    Strings(Vec<String>),
    Scores(Vec<f32>),
    Ints(Vec<i32>),
    Uints(Vec<u32>),
}
impl Meta {
    pub fn s(x: &str) -> Self {
        Self::S(x.into())
    }
    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::U(x) => {
                u32v(out, 4);
                u32v(out, *x);
            }
            Self::F(x) => {
                u32v(out, 6);
                out.extend(x.to_le_bytes());
            }
            Self::B(x) => {
                u32v(out, 7);
                out.push(u8::from(*x));
            }
            Self::S(s) => {
                u32v(out, 8);
                string(out, s);
            }
            Self::Strings(items) => {
                u32v(out, 9);
                u32v(out, 8);
                u64v(out, items.len());
                for s in items {
                    string(out, s);
                }
            }
            Self::Scores(items) => {
                u32v(out, 9);
                u32v(out, 6);
                u64v(out, items.len());
                for x in items {
                    out.extend(x.to_le_bytes());
                }
            }
            Self::Ints(items) => {
                u32v(out, 9);
                u32v(out, 5);
                u64v(out, items.len());
                for x in items {
                    out.extend(x.to_le_bytes());
                }
            }
            Self::Uints(items) => {
                u32v(out, 9);
                u32v(out, 4);
                u64v(out, items.len());
                for x in items {
                    u32v(out, *x);
                }
            }
        }
    }
}
#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub dtype: u32,
    pub values: Vec<f32>,
}
#[derive(Clone, Debug)]
pub struct Fixture {
    pub meta: BTreeMap<String, Meta>,
    pub tensors: BTreeMap<String, Tensor>,
    pub kv_heads: usize,
}

fn u32v(out: &mut Vec<u8>, n: u32) {
    out.extend(n.to_le_bytes());
}
fn u64v(out: &mut Vec<u8>, n: usize) {
    out.extend((n as u64).to_le_bytes());
}
fn string(out: &mut Vec<u8>, s: &str) {
    u64v(out, s.len());
    out.extend(s.as_bytes());
}
fn pad(out: &mut Vec<u8>) {
    out.resize(out.len().div_ceil(32) * 32, 0);
}

fn param(shape: &[usize], seed: usize, is_norm: bool) -> Tensor {
    let size = shape.iter().product();
    let values = (0..size)
        .map(|j| {
            if is_norm {
                0.75 + ((j * 3 + seed) % 9) as f32 / 16.
            } else {
                // Nonzero nonsymmetric Q/K, projection and FFN weights.
                let z = (j * 13 + seed * 7 + (j / shape[0]) * 5) % 23;
                (z as f32 - 11.) / 32.
            }
        })
        .collect();
    Tensor {
        shape: shape.to_vec(),
        dtype: 0,
        values,
    }
}

/// "none" tokenizer: the standard upstream loader creates dummy token IDs
/// from llama.vocab_size; no text tokenization required. Optional vocabulary
/// variant tests the actual string-array cardinality path separately.
pub fn fixture(tied: bool, kv_heads: usize) -> Fixture {
    let mut meta = BTreeMap::new();
    let mut s = |k: &str, v: &str| {
        meta.insert(k.to_string(), Meta::s(v));
    };
    s("general.architecture", "llama");
    s("general.name", "Aixr generated GQA conformance");
    s("general.type", "model");
    s("llama.rope.scaling.type", "none");
    s("tokenizer.ggml.model", "none");
    for (key, val) in [
        ("general.alignment", 32),
        ("general.file_type", 0),
        ("llama.vocab_size", V),
        ("llama.embedding_length", D),
        ("llama.block_count", L),
        ("llama.attention.head_count", Q),
        ("llama.attention.head_count_kv", kv_heads),
        ("llama.feed_forward_length", H),
        ("llama.context_length", T),
        ("llama.rope.dimension_count", D / Q),
        ("llama.attention.key_length", D / Q),
        ("llama.attention.value_length", D / Q),
    ] {
        meta.insert(key.into(), Meta::U(val as u32));
    }
    for (key, val) in [
        ("llama.attention.layer_norm_rms_epsilon", EPS as f32),
        ("llama.rope.freq_base", BASE as f32),
        ("llama.rope.scaling.factor", 1.),
    ] {
        meta.insert(key.into(), Meta::F(val));
    }
    let mut tensors = BTreeMap::from([
        ("token_embd.weight".to_string(), param(&[D, V], 1, false)),
        ("output_norm.weight".to_string(), param(&[D], 2, true)),
    ]);
    if !tied {
        tensors.insert("output.weight".into(), param(&[D, V], 3, false));
    }
    let kw = D / Q * kv_heads;
    for i in 0..L {
        for (j, (name, shape)) in [
            ("attn_norm", vec![D]),
            ("attn_q", vec![D, D]),
            ("attn_k", vec![D, kw]),
            ("attn_v", vec![D, kw]),
            ("attn_output", vec![D, D]),
            ("ffn_norm", vec![D]),
            ("ffn_gate", vec![D, H]),
            ("ffn_up", vec![D, H]),
            ("ffn_down", vec![H, D]),
        ]
        .into_iter()
        .enumerate()
        {
            let val = param(&shape, i * 9 + j + 4, shape.len() == 1);
            tensors.insert(format!("blk.{i}.{name}.weight"), val);
        }
    }
    Fixture {
        meta,
        tensors,
        kv_heads,
    }
}
impl Fixture {
    pub fn set(&mut self, key: &str, value: Meta) {
        self.meta.insert(key.into(), value);
    }
    pub fn token_array(&mut self) {
        let tokens = ["<unk>", "<s>", "</s>", "▁a", "b", "c", "d", "e", "f"];
        self.set("tokenizer.ggml.model", Meta::s("llama"));
        self.set(
            "tokenizer.ggml.tokens",
            Meta::Strings(tokens.into_iter().map(str::to_string).collect()),
        );
        self.set("tokenizer.ggml.scores", Meta::Scores(vec![0.; V]));
        self.set(
            "tokenizer.ggml.token_type",
            Meta::Ints(vec![2, 3, 3, 1, 1, 1, 1, 1, 1]),
        );
        self.set("tokenizer.ggml.bos_token_id", Meta::U(1));
        self.set("tokenizer.ggml.eos_token_id", Meta::U(2));
        self.set("tokenizer.ggml.unknown_token_id", Meta::U(0));
        self.set("tokenizer.ggml.add_bos_token", Meta::B(true));
    }
    pub fn mixed_precision(&mut self) {
        self.tensors.get_mut("token_embd.weight").unwrap().dtype = 1;
        self.tensors.get_mut("output_norm.weight").unwrap().dtype = 30;
        self.tensors.get_mut("blk.0.attn_q.weight").unwrap().dtype = 1;
        self.tensors.get_mut("blk.1.ffn_down.weight").unwrap().dtype = 30;
    }
    pub fn encoded_payload_bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|t| t.values.len() * if t.dtype == 0 { 4 } else { 2 })
            .sum()
    }
    pub fn encoded_elements(&self) -> usize {
        self.tensors.values().map(|t| t.values.len()).sum()
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        u32v(&mut out, 3);
        u64v(&mut out, self.tensors.len());
        u64v(&mut out, self.meta.len());
        for (key, value) in &self.meta {
            string(&mut out, key);
            value.encode(&mut out);
        }
        let mut offset = 0;
        for (name, tensor) in &self.tensors {
            string(&mut out, name);
            u32v(&mut out, tensor.shape.len() as u32);
            for &d in &tensor.shape {
                u64v(&mut out, d);
            }
            u32v(&mut out, tensor.dtype);
            u64v(&mut out, offset);
            offset +=
                (tensor.values.len() * if tensor.dtype == 0 { 4 } else { 2 }).div_ceil(32) * 32;
        }
        pad(&mut out);
        for tensor in self.tensors.values() {
            for &x in &tensor.values {
                match tensor.dtype {
                    0 => out.extend(x.to_le_bytes()),
                    // All fixture values are exactly representable dyadic
                    // F16/BF16; encode the bits independently.
                    1 => {
                        let b = x.to_bits();
                        let sign = ((b >> 31) as u16) << 15;
                        let magnitude = if x == 0. {
                            0
                        } else {
                            let exponent = ((b >> 23) & 255) as i32 - 127 + 15;
                            assert!((1..31).contains(&exponent) && (b & 0x1fff) == 0);
                            (exponent as u16) << 10 | ((b >> 13) as u16 & 0x3ff)
                        };
                        out.extend((sign | magnitude).to_le_bytes());
                    }
                    30 => {
                        assert_eq!(x.to_bits() & 65535, 0);
                        out.extend(((x.to_bits() >> 16) as u16).to_le_bytes());
                    }
                    _ => unreachable!(),
                }
            }
            pad(&mut out);
        }
        out
    }

    /// Scalar F64, layer-major full causal reference. No decoder, tensor
    /// runtime, native matmul, native RoPE, or native KV state is used.
    pub fn oracle(&self, tokens: &[usize], apply_rotary: bool) -> Vec<Vec<f64>> {
        let khd = D / Q;
        let kw = khd * self.kv_heads;
        let eps = match self.meta["llama.attention.layer_norm_rms_epsilon"] {
            Meta::F(eps) => f64::from(eps),
            _ => unreachable!(),
        };
        let base = match self.meta.get("llama.rope.freq_base") {
            Some(Meta::F(base)) => f64::from(*base),
            None => 10000.,
            _ => unreachable!(),
        };
        let mut rows: Vec<Vec<f64>> = tokens
            .iter()
            .map(|&tok| {
                self.tensors["token_embd.weight"].values[tok * D..(tok + 1) * D]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect()
            })
            .collect();
        let rms = |x: &[f64], t: &Tensor| -> Vec<f64> {
            let magnitude =
                (x.iter().map(|v| v.powi(2)).sum::<f64>() / x.len() as f64 + eps).sqrt();
            x.iter()
                .zip(&t.values)
                .map(|(&x, &w)| x / magnitude * f64::from(w))
                .collect()
        };
        let product = |x: &[f64], t: &Tensor| -> Vec<f64> {
            (0..t.shape[1])
                .map(|o| {
                    (0..x.len())
                        .map(|i| x[i] * f64::from(t.values[o * t.shape[0] + i]))
                        .sum()
                })
                .collect()
        };
        let rotate = |x: Vec<f64>, position: usize| -> Vec<f64> {
            if !apply_rotary {
                return x;
            }
            (0..x.len())
                .map(|i| {
                    let in_head = i % khd;
                    let theta = position as f64
                        * base.powf(-(in_head as f64 - (in_head % 2) as f64) / khd as f64);
                    if in_head % 2 == 0 {
                        x[i] * theta.cos() - x[i + 1] * theta.sin()
                    } else {
                        x[i - 1] * theta.sin() + x[i] * theta.cos()
                    }
                })
                .collect()
        };
        for layer in 0..L {
            let t = |key: &str| &self.tensors[&format!("blk.{layer}.{key}.weight")];
            let normalized: Vec<_> = rows.iter().map(|r| rms(r, t("attn_norm"))).collect();
            let queries: Vec<_> = normalized
                .iter()
                .enumerate()
                .map(|(pos, n)| rotate(product(n, t("attn_q")), pos))
                .collect();
            let keys: Vec<_> = normalized
                .iter()
                .enumerate()
                .map(|(pos, n)| rotate(product(n, t("attn_k")), pos))
                .collect();
            let values: Vec<_> = normalized.iter().map(|n| product(n, t("attn_v"))).collect();
            for pos in 0..rows.len() {
                let mut attn = vec![];
                for h in 0..Q {
                    let kh = h * self.kv_heads / Q;
                    let scores: Vec<f64> = (0..=pos)
                        .map(|p| {
                            (0..khd)
                                .map(|i| queries[pos][h * khd + i] * keys[p][kh * khd + i])
                                .sum::<f64>()
                                / (khd as f64).sqrt()
                        })
                        .collect();
                    // Fixture scores are modest; use the direct formula.
                    let sum = scores.iter().map(|s| s.exp()).sum::<f64>();
                    for i in 0..khd {
                        attn.push(
                            (0..=pos)
                                .map(|p| scores[p].exp() / sum * values[p][kh * khd + i])
                                .sum(),
                        );
                    }
                }
                assert_eq!(keys[pos].len(), kw);
                let projected = product(&attn, t("attn_output"));
                let r: Vec<_> = rows[pos]
                    .iter()
                    .zip(projected)
                    .map(|(x, y)| x + y)
                    .collect();
                let n = rms(&r, t("ffn_norm"));
                let gate = product(&n, t("ffn_gate"));
                let up = product(&n, t("ffn_up"));
                let act: Vec<_> = gate
                    .iter()
                    .zip(up)
                    .map(|(a, b)| a / (1. + (-a).exp()) * b)
                    .collect();
                rows[pos] = r
                    .into_iter()
                    .zip(product(&act, t("ffn_down")))
                    .map(|(x, y)| x + y)
                    .collect();
            }
        }
        let output = self
            .tensors
            .get("output.weight")
            .unwrap_or(&self.tensors["token_embd.weight"]);
        rows.iter()
            .map(|r| product(&rms(r, &self.tensors["output_norm.weight"]), output))
            .collect()
    }
}

pub fn assert_oracle(actual: &[Vec<f32>], expected: &[Vec<f64>]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut max: f64 = 0.;
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!(a.len(), e.len());
        for (&a, &e) in a.iter().zip(e) {
            let error = (f64::from(a) - e).abs();
            max = max.max(error);
            assert!(error < 2e-6 + 2e-6 * e.abs(), "{a} != {e}, abs {error}");
        }
    }
    max
}
