use aixr_precision::{Bf16, F16};
use std::collections::BTreeMap;
pub const W: usize = 32;
pub const H: usize = 64;
pub const V: usize = 17;
pub const Q: usize = 4;
pub const KV: usize = 2;
pub const L: usize = 2;
pub struct Fixture {
    pub config: Vec<u8>,
    pub index: Vec<u8>,
    pub shards: Vec<(String, Vec<u8>)>,
}
pub fn fixture(tied: bool, mixed: bool) -> Fixture {
    fixture_sharded(tied, mixed, 3, false)
}
pub fn fixture_sharded(
    tied: bool,
    mixed: bool,
    shard_count: usize,
    duplicate_tied: bool,
) -> Fixture {
    let config=format!(r#"{{"model_type":"llama","architectures":["LlamaForCausalLM"],"hidden_size":{W},"vocab_size":{V},"num_hidden_layers":{L},"num_attention_heads":{Q},"num_key_value_heads":{KV},"intermediate_size":{H},"max_position_embeddings":16,"rms_norm_eps":0.125,"rope_theta":10000,"tie_word_embeddings":{tied},"attention_bias":false,"mlp_bias":false,"rope_scaling":null,"hidden_act":"silu"}}"#).into_bytes();
    let mut weights = vec![
        ("model.embed_tokens.weight".to_string(), vec![V, W]),
        ("model.norm.weight".to_string(), vec![W]),
    ];
    if !tied {
        weights.push(("lm_head.weight".into(), vec![V, W]));
    }
    for i in 0..L {
        for (name, shape) in [
            ("input_layernorm.weight", vec![W]),
            ("post_attention_layernorm.weight", vec![W]),
            ("self_attn.q_proj.weight", vec![W, W]),
            ("self_attn.k_proj.weight", vec![W / Q * KV, W]),
            ("self_attn.v_proj.weight", vec![W / Q * KV, W]),
            ("self_attn.o_proj.weight", vec![W, W]),
            ("mlp.gate_proj.weight", vec![H, W]),
            ("mlp.up_proj.weight", vec![H, W]),
            ("mlp.down_proj.weight", vec![W, H]),
        ] {
            weights.push((format!("model.layers.{i}.{name}"), shape));
        }
    }
    if tied && duplicate_tied {
        weights.push(("lm_head.weight".into(), vec![V, W]));
    }
    let mut files = vec![(vec![], vec![]); shard_count];
    let mut map = BTreeMap::new();
    let mut total = 0usize;
    for (i, (name, shape)) in weights.iter().enumerate() {
        let shard = i % shard_count;
        let i = if duplicate_tied && name == "lm_head.weight" {
            0
        } else {
            i
        };
        let (header, data): &mut (Vec<String>, Vec<u8>) = &mut files[shard];
        let start = data.len();
        let dtype = if !mixed || shape.len() == 1 {
            "F32"
        } else if i % 3 == 0 {
            "BF16"
        } else if i % 3 == 1 {
            "F16"
        } else {
            "F32"
        };
        let count: usize = shape.iter().product();
        for j in 0..count {
            let x = if shape.len() == 1 {
                0.875 + ((i + j) % 9) as f32 / 64.
            } else {
                let a = ((i * 41 + j * 17 + j / 11 * 31) % 251) as f32 / 125. - 1.;
                a * if i == 0 { 0.125 } else { 0.0625 }
            };
            match dtype {
                "F32" => data.extend_from_slice(&x.to_le_bytes()),
                "F16" => data.extend_from_slice(&F16::from_f32(x).to_bits().to_le_bytes()),
                _ => data.extend_from_slice(&Bf16::from_f32(x).to_bits().to_le_bytes()),
            }
        }
        let shape = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":[{shape}],"data_offsets":[{start},{}]}}"#,
            data.len()
        ));
        total += data.len() - start;
        map.insert(
            name.clone(),
            format!("model-{:05}-of-{shard_count:05}.safetensors", shard + 1),
        );
    }
    let index = format!(
        r#"{{"metadata":{{"total_size":{total}}},"weight_map":{{{}}}}}"#,
        map.iter()
            .map(|(name, file)| format!(r#""{name}":"{file}""#))
            .collect::<Vec<_>>()
            .join(",")
    )
    .into_bytes();
    let shards = files
        .into_iter()
        .enumerate()
        .map(|(i, (head, data))| {
            let h = format!("{{{}}}", head.join(","));
            let mut file = (h.len() as u64).to_le_bytes().to_vec();
            file.extend(h.as_bytes());
            file.extend(data);
            (
                format!("model-{:05}-of-{shard_count:05}.safetensors", i + 1),
                file,
            )
        })
        .collect();
    Fixture {
        config,
        index,
        shards,
    }
}
