use aixr_decoder::{Config, LayerWeights, Weights};
use std::collections::BTreeMap;
pub fn config() -> Config {
    Config {
        vocab: 3,
        width: 2,
        layers: 1,
        query_heads: 1,
        kv_heads: 1,
        hidden: 2,
        max_sequence: 5,
        rope_base: 10000.,
        epsilon: 0.25,
        max_elements: 1000,
    }
}
pub fn weights() -> Weights<f32> {
    let id = vec![1., 0., 0., 1.];
    Weights {
        embedding: vec![1., 0., 0., 2., -1., 1.],
        final_norm: vec![1., 1.],
        output: vec![1., 0., 0., 1., 1., -1.],
        layers: vec![LayerWeights {
            attention_norm: vec![1., 1.],
            query: vec![0.; 4],
            key: vec![0.; 4],
            value: id.clone(),
            attention_out: id.clone(),
            ffn_norm: vec![1., 1.],
            gate: id.clone(),
            up: id,
            down: vec![0.5, 0., 0., 0.5],
        }],
    }
}
pub fn u32v(v: &mut Vec<u8>, n: u32) {
    v.extend(n.to_le_bytes());
}
pub fn u64v(v: &mut Vec<u8>, n: u64) {
    v.extend(n.to_le_bytes());
}
pub fn string(v: &mut Vec<u8>, s: &str) {
    u64v(v, s.len() as u64);
    v.extend(s.as_bytes());
}
fn pad(v: &mut Vec<u8>) {
    v.resize(v.len().div_ceil(32) * 32, 0);
}
pub struct FixtureTensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: u32,
    pub data: Vec<u8>,
}
pub fn tensors() -> Vec<FixtureTensor> {
    let w = weights();
    let l = &w.layers[0];
    let values = BTreeMap::from([
        ("token_embd.weight", w.embedding.as_slice()),
        ("output_norm.weight", &w.final_norm),
        ("output.weight", &w.output),
        ("blk.0.attn_norm.weight", &l.attention_norm),
        ("blk.0.attn_q.weight", &l.query),
        ("blk.0.attn_k.weight", &l.key),
        ("blk.0.attn_v.weight", &l.value),
        ("blk.0.attn_output.weight", &l.attention_out),
        ("blk.0.ffn_norm.weight", &l.ffn_norm),
        ("blk.0.ffn_gate.weight", &l.gate),
        ("blk.0.ffn_up.weight", &l.up),
        ("blk.0.ffn_down.weight", &l.down),
    ]);
    aixr_model_loader::expected_shapes(&config())
        .unwrap()
        .into_iter()
        .map(|(name, dims)| {
            let dtype = match name.as_str() {
                "blk.0.attn_v.weight" => 1,
                "blk.0.ffn_gate.weight" => 30,
                _ => 0,
            };
            let mut data = Vec::new();
            for &f in values[name.as_str()] {
                match dtype {
                    0 => data.extend(f.to_le_bytes()),
                    1 => data.extend((if f == 1. { 0x3c00u16 } else { 0 }).to_le_bytes()),
                    30 => data.extend(((f.to_bits() >> 16) as u16).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            FixtureTensor {
                name,
                dims,
                dtype,
                data,
            }
        })
        .collect()
}
pub fn serialize(tensors: &[FixtureTensor], architecture: &str, rope: &str) -> Vec<u8> {
    serialize_config(tensors, architecture, rope, &config())
}
pub fn serialize_config(
    tensors: &[FixtureTensor],
    architecture: &str,
    rope: &str,
    c: &Config,
) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    u32v(&mut v, 3);
    u64v(&mut v, tensors.len() as u64);
    u64v(&mut v, 13);
    for (key, s) in [
        ("general.architecture", architecture),
        ("aixr.rope_layout", rope),
    ] {
        string(&mut v, key);
        u32v(&mut v, 8);
        string(&mut v, s);
    }
    for (key, n) in [
        ("general.alignment", 32),
        ("aixr.dialect_version", 1),
        ("aixr.vocab_size", c.vocab),
        ("aixr.embedding_length", c.width),
        ("aixr.block_count", c.layers),
        ("aixr.attention.head_count", c.query_heads),
        ("aixr.attention.head_count_kv", c.kv_heads),
        ("aixr.feed_forward_length", c.hidden),
        ("aixr.context_length", c.max_sequence),
    ] {
        string(&mut v, key);
        u32v(&mut v, 4);
        u32v(&mut v, n as u32);
    }
    for (key, x) in [
        ("aixr.rope.freq_base", c.rope_base),
        ("aixr.rms_epsilon", c.epsilon),
    ] {
        string(&mut v, key);
        u32v(&mut v, 12);
        v.extend(x.to_le_bytes());
    }
    let mut offset = 0usize;
    for t in tensors {
        string(&mut v, &t.name);
        u32v(&mut v, t.dims.len() as u32);
        for &dim in &t.dims {
            u64v(&mut v, dim as u64);
        }
        u32v(&mut v, t.dtype);
        u64v(&mut v, offset as u64);
        offset += t.data.len().div_ceil(32) * 32;
    }
    pad(&mut v);
    for t in tensors {
        v.extend(&t.data);
        pad(&mut v);
    }
    v
}
pub fn fixture() -> Vec<u8> {
    serialize(&tensors(), "aixr-decoder", "adjacent-pairs-unscaled")
}
