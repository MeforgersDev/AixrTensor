use aixr_graph::Limits;
use aixr_typed_graph as tg;
use std::{error::Error, path::Path};
fn usage() -> &'static str {
    "Usage: aixr-onnx import MODEL.onnx OUTPUT.axt.json\n       aixr-onnx run MODEL.onnx [INPUTS.json|INPUTS.safetensors]\n       aixr-onnx run-typed MODEL.onnx INPUTS.json\n       aixr-onnx import-typed MODEL.onnx INPUTS.json OUTPUT.axt.json\n       aixr-onnx run-typed-binary MODEL.onnx INPUTS.axtb OUTPUT.axtb\n       aixr-onnx run-control MODEL.onnx INPUTS.axtb OUTPUT.axtb\n"
}
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("aixr-onnx: {e}");
            std::process::ExitCode::from(2)
        }
    }
}
fn typed_inputs(bytes: &[u8], l: &tg::Limits) -> Result<tg::TensorSet, Box<dyn Error>> {
    use serde::de::{DeserializeSeed, Error as _, MapAccess, Visitor};
    use std::fmt;
    struct Unique<'a>(&'a tg::Limits);
    impl<'de> Visitor<'de> for Unique<'_> {
        type Value = tg::TensorSet;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("unique typed input name mapping")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut out = tg::TensorSet::new();
            while let Some(name) = map.next_key::<String>()? {
                if name.is_empty()
                    || name.len() > self.0.max_id_bytes
                    || name.contains('\0')
                    || out.len() >= self.0.max_inputs
                    || out.contains_key(&name)
                {
                    return Err(A::Error::custom(
                        "invalid/duplicate typed input id or count",
                    ));
                }
                out.insert(name, map.next_value()?);
            }
            Ok(out)
        }
    }
    impl<'de> DeserializeSeed<'de> for Unique<'_> {
        type Value = tg::TensorSet;
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
            d.deserialize_map(self)
        }
    }
    let mut d = serde_json::Deserializer::from_slice(bytes);
    let inputs = Unique(l).deserialize(&mut d)?;
    d.end()?;
    Ok(inputs)
}
fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let cmd = args.first().and_then(|x| x.to_str());
    if args.len() == 1 && cmd == Some("--help") {
        print!("{}", usage());
        return Ok(());
    }
    if cmd == Some("run-control") {
        if args.len() != 4 {
            return Err(usage().into());
        }
        let limits = tg::Limits::default();
        let model = aixr_onnx::load_control(Path::new(&args[1]), &limits, Default::default())?;
        let bytes = aixr_graph::io::read_bounded(Path::new(&args[2]), limits.max_file_bytes)?;
        let inputs = tg::decode_binary(&bytes, &limits)?;
        let report = model.run_binary(&inputs)?;
        let output = tg::encode_binary(&report.outputs, &limits)?;
        aixr_graph::io::write_new(Path::new(&args[3]), &output, limits.max_file_bytes)?;
        println!("{}", serde_json::to_string_pretty(&report.trace)?);
        return Ok(());
    }
    if matches!(cmd, Some("run-typed" | "import-typed" | "run-typed-binary")) {
        if (cmd == Some("run-typed") && args.len() != 3)
            || (cmd != Some("run-typed") && args.len() != 4)
        {
            return Err(usage().into());
        }
        let limits = tg::Limits::default();
        let model = aixr_onnx::load_typed(Path::new(&args[1]), &limits)?;
        let bytes = aixr_graph::io::read_bounded(Path::new(&args[2]), limits.max_file_bytes)?;
        if cmd == Some("run-typed-binary") {
            let inputs = tg::decode_binary(&bytes, &limits)?;
            let mut s =
                aixr_onnx::TypedOnnxSession::new(model, Default::default(), Default::default())?;
            let outputs = s.run_binary(&inputs)?;
            let bytes = tg::encode_binary(&outputs, &limits)?;
            aixr_graph::io::write_new(Path::new(&args[3]), &bytes, limits.max_file_bytes)?;
        } else {
            let inputs = typed_inputs(&bytes, &limits)?;
            if cmd == Some("import-typed") {
                let graph = model.specialize(&inputs, &Default::default())?;
                let bytes = serde_json::to_vec_pretty(&graph)?;
                aixr_graph::io::write_new(Path::new(&args[3]), &bytes, limits.max_file_bytes)?;
            } else {
                let mut s = aixr_onnx::TypedOnnxSession::new(
                    model,
                    Default::default(),
                    Default::default(),
                )?;
                let report = s.run(&inputs)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
        }
        return Ok(());
    }
    if !(2..=3).contains(&args.len()) {
        return Err(usage().into());
    }
    let limits = Limits::default();
    let graph = aixr_onnx::load(Path::new(&args[1]), &limits)?;
    match cmd {
        Some("import") if args.len() == 3 => {
            let bytes = serde_json::to_vec_pretty(&graph)?;
            aixr_graph::io::write_new(Path::new(&args[2]), &bytes, limits.graph_file_bytes)?;
        }
        Some("run") => {
            let inputs = if args.len() == 3 {
                aixr_graph::io::load_inputs(Path::new(&args[2]), &limits)?
            } else {
                Default::default()
            };
            let report = aixr_graph::execute(&graph, &inputs, &limits)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        _ => return Err(usage().into()),
    }
    Ok(())
}
