use aixr_gguf::{
    writer::{self, TensorSpec},
    Type, Value,
};
use std::collections::BTreeMap;
pub fn vision_weights(output_width: usize) -> Vec<u8> {
    let mut data = BTreeMap::<String, (Vec<usize>, Vec<f32>)>::new();
    let mut add = |key: &str, shape: &[usize]| {
        let seed = data.len() + 1;
        data.insert(
            key.to_owned(),
            (
                shape.to_vec(),
                (0..shape.iter().product())
                    .map(|i| (((i * 7 + seed * 11) % 19) as f32 - 9.) / 30.)
                    .collect(),
            ),
        );
    };
    add("v.patch_embd.weight", &[2, 2, 3, 4]);
    add("v.patch_embd.bias", &[4]);
    add("v.position_embd.weight", &[4, 4]);
    for norm in ["ln1", "ln2"] {
        add(&format!("v.blk.0.{norm}.weight"), &[4]);
        add(&format!("v.blk.0.{norm}.bias"), &[4]);
    }
    for p in ["attn_q", "attn_k", "attn_v", "attn_out"] {
        add(&format!("v.blk.0.{p}.weight"), &[4, 4]);
        add(&format!("v.blk.0.{p}.bias"), &[4]);
    }
    add("v.blk.0.ffn_up.weight", &[4, 6]);
    add("v.blk.0.ffn_up.bias", &[6]);
    add("v.blk.0.ffn_down.weight", &[6, 4]);
    add("v.blk.0.ffn_down.bias", &[4]);
    add("v.post_ln.weight", &[4]);
    add("v.post_ln.bias", &[4]);
    add("mm.model.fc.weight", &[16, output_width]);
    let mut metadata = BTreeMap::from([
        ("general.architecture", Value::String("clip")),
        ("general.type", Value::String("clip-vision")),
        ("clip.projector_type", Value::String("idefics3")),
        ("clip.has_vision_encoder", Value::Bool(true)),
        ("clip.use_gelu", Value::Bool(true)),
        ("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-5)),
        (
            "clip.vision.image_mean",
            Value::Array {
                kind: 6,
                items: vec![Value::F32(0.5); 3],
            },
        ),
        (
            "clip.vision.image_std",
            Value::Array {
                kind: 6,
                items: vec![Value::F32(0.5); 3],
            },
        ),
    ]);
    for (k, v) in [
        ("image_size", 4),
        ("patch_size", 2),
        ("embedding_length", 4),
        ("attention.head_count", 2),
        ("feed_forward_length", 6),
        ("block_count", 1),
        ("projector.scale_factor", 2),
        ("projection_dim", output_width as u32),
    ] {
        // Build metadata names as static literal via explicit mapping.
        let key = match k {
            "image_size" => "clip.vision.image_size",
            "patch_size" => "clip.vision.patch_size",
            "embedding_length" => "clip.vision.embedding_length",
            "attention.head_count" => "clip.vision.attention.head_count",
            "feed_forward_length" => "clip.vision.feed_forward_length",
            "block_count" => "clip.vision.block_count",
            "projector.scale_factor" => "clip.vision.projector.scale_factor",
            _ => "clip.vision.projection_dim",
        };
        metadata.insert(key, Value::U32(v));
    }
    let specs = data
        .iter()
        .map(|(key, (dims, _))| TensorSpec {
            name: key,
            dimensions: dims.clone(),
            dtype: Type::F32,
        })
        .collect();
    let plan = writer::plan(&metadata, specs, &Default::default(), 1 << 20).unwrap();
    let mut raw = Vec::new();
    plan.write_to(&mut raw, |t, s| {
        for x in &data[t.name].1 {
            s.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    })
    .unwrap();
    raw
}
