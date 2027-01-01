#[path = "../tests/support/safe_fixture.rs"]
mod support;
use aixr_compact_decoder::{load_llama, load_llama_safetensors, Limits};
use aixr_gguf::MappedFiles;
use aixr_model_loader::safetensors::LlamaSafeModel;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let folder = std::path::PathBuf::from(std::env::args_os().nth(1).ok_or("fixture folder")?);
    std::fs::create_dir_all(&folder)?;
    for (tied, mixed, label) in [
        (true, false, "tied"),
        (false, false, "untied"),
        (true, true, "mixed"),
    ] {
        let f = support::fixture(tied, mixed);
        let l = Limits::default();
        let refs = f
            .shards
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_slice()))
            .collect::<Vec<_>>();
        let parsed = LlamaSafeModel::parse(&f.config, Some(&f.index), &refs, &l.loader, 3)?;
        let native = load_llama_safetensors(&parsed, &l)?;
        assert_eq!(native.weight_report().tied_output, tied);
        let ids = [1, 3, 4, 3, 5, 7];
        let a = native.session()?.append(&ids)?;
        let mut inc = native.session()?;
        let mut b = Vec::new();
        for id in ids {
            b.extend(inc.append(&[id])?);
        }
        assert_eq!(a, b);
        let paths = f
            .shards
            .iter()
            .map(|(n, b)| {
                let path = folder.join(format!("{label}-{n}"));
                std::fs::write(&path, b)?;
                Ok(path)
            })
            .collect::<Result<Vec<_>, std::io::Error>>()?;
        // These privately created immutable fixture files are not modified
        // for the entire mapped lifetime, satisfying the API contract.
        let maps = unsafe { MappedFiles::open_immutable(&paths, 3, l.loader.max_file_bytes)? };
        let slices = maps.as_slices();
        let refs = f
            .shards
            .iter()
            .zip(&slices)
            .map(|((name, _), slice)| (name.as_str(), *slice))
            .collect::<Vec<_>>();
        let mapped = LlamaSafeModel::parse(&f.config, Some(&f.index), &refs, &l.loader, 3)?;
        assert_eq!(parsed.fingerprint(), mapped.fingerprint());
        assert_eq!(
            a,
            load_llama_safetensors(&mapped, &l)?
                .session()?
                .append(&ids)?
        );
        let bytes = mapped.payload("token_embd.weight").unwrap().bytes;
        assert!(slices
            .iter()
            .any(|s| bytes.as_ptr() >= s.as_ptr()
                && bytes.as_ptr_range().end <= s.as_ptr_range().end));
        let out = folder.join(format!("{label}.gguf"));
        mapped.write_llama_gguf(&out, &l.loader, 1 << 20)?;
        let g = std::fs::read(out)?;
        let native_export = load_llama(&g, &l)?;
        let c = native_export.session()?.append(&ids)?;
        let mut max = 0f32;
        for (&x, &y) in a.iter().flatten().zip(c.iter().flatten()) {
            max = max.max((x - y).abs());
            assert!((x - y).abs() < 3e-6);
        }
        // Serialize logically exact F32 decoded GGUF for strict external
        // comparison under identical activation precision.
        let parsed_g = aixr_gguf::parse(&g, &l.loader.container)?;
        let specs = parsed_g
            .descriptors()
            .iter()
            .map(|d| aixr_gguf::writer::TensorSpec {
                name: d.name,
                dimensions: d.dimensions.clone(),
                dtype: aixr_gguf::Type::F32,
            })
            .collect();
        let plan =
            aixr_gguf::writer::plan(&parsed_g.metadata, specs, &l.loader.container, 1 << 20)?;
        let f32_out = folder.join(format!("{label}-f32.gguf"));
        plan.write_atomic(&f32_out, |t, w| {
            for v in parsed_g.tensor(t.name)?.decode()? {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        })?;
        let f32bytes = std::fs::read(f32_out)?;
        assert_eq!(c, load_llama(&f32bytes, &l)?.session()?.append(&ids)?);
        println!("HF SafeTensors {label}: {} exact native owned/mapped/full/step logits; mapped matrices={} bytes borrowed; source bytes={}; HF split-half to GGUF adjacent-pair max abs={max:.9e}",ids.len()*support::V,native.weight_report().borrowed_matrix_bytes,mapped.source_payload_bytes());
    }
    Ok(())
}
