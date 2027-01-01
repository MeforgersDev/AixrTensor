use aixr_gguf::{
    convert::{prepare, Calibration, ErrorGate, Policy, Rule},
    encoder::EncodeType,
    parse, parse_shards, Limits,
};
use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

const USAGE:&str="Usage: aixr-quantize INPUT OUTPUT FORMATS MAX_ABS MAX_REL_L2 MAX_WEIGHTED_REL_L2 [--fallback] [--max-input-bytes N] [--max-output-bytes N] [--max-elements N] [--max-candidate-elements N] [--shard PATH] [--layer N=FORMATS] [--tensor NAME=FORMATS] [--profile NAME=RAW_F32LE_ROWS]";
type E = Box<dyn std::error::Error>;
fn read(path: &Path, max: usize) -> Result<Vec<u8>, E> {
    let f = File::open(path)?;
    if !f.metadata()?.is_file() {
        return Err("regular file required".into());
    }
    let bound = u64::try_from(max)?
        .checked_add(1)
        .ok_or("byte bound overflow")?;
    let mut out = Vec::new();
    f.take(bound).read_to_end(&mut out)?;
    if out.len() > max {
        return Err("input byte limit".into());
    }
    Ok(out)
}
fn parse_formats(x: &str) -> Result<Vec<EncodeType>, E> {
    Ok(x.split(',')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()?)
}
fn arg<T: std::str::FromStr>(value: Option<String>, message: &str) -> Result<T, E> {
    value
        .ok_or_else(|| message.to_owned())?
        .parse()
        .map_err(|_| message.to_owned().into())
}
fn assignment(s: String) -> Result<(String, String), E> {
    let (a, b) = s.split_once('=').ok_or("expected NAME=VALUE")?;
    if a.is_empty() || b.is_empty() {
        return Err("empty assignment".into());
    }
    Ok((a.into(), b.into()))
}
fn main() -> Result<(), E> {
    let mut a = std::env::args().skip(1);
    let first = a.next().ok_or(USAGE)?;
    if first == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let mut paths = vec![PathBuf::from(first)];
    let output = PathBuf::from(a.next().ok_or(USAGE)?);
    let formats = parse_formats(&a.next().ok_or(USAGE)?)?;
    let gate = ErrorGate {
        max_abs: arg(a.next(), "MAX_ABS")?,
        max_relative_l2: arg(a.next(), "MAX_REL_L2")?,
        max_weighted_relative_l2: arg(a.next(), "MAX_WEIGHTED_REL_L2")?,
    };
    let mut fallback = false;
    let mut max_input = 1024usize * 1024 * 1024;
    let mut max_output = max_input;
    let mut max_elements = 256usize * 1024 * 1024;
    let mut max_work = max_elements * 3;
    let mut layers = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut profiles = BTreeMap::new();
    let mut seen = std::collections::BTreeSet::new();
    while let Some(flag) = a.next() {
        match flag.as_str() {
            "--fallback" => {
                if fallback {
                    return Err("duplicate fallback".into());
                }
                fallback = true;
            }
            "--shard" => {
                if paths.len() >= 1024 {
                    return Err("shard count bound".into());
                }
                paths.push(a.next().ok_or("shard path")?.into());
            }
            "--layer" => {
                let (k, v) = assignment(a.next().ok_or("layer")?)?;
                if layers
                    .insert(k.parse::<usize>()?, parse_formats(&v)?)
                    .is_some()
                {
                    return Err("duplicate layer".into());
                }
            }
            "--tensor" => {
                let (k, v) = assignment(a.next().ok_or("tensor")?)?;
                if tensors.insert(k, parse_formats(&v)?).is_some() {
                    return Err("duplicate tensor".into());
                }
            }
            "--profile" => {
                let (k, v) = assignment(a.next().ok_or("profile")?)?;
                if profiles.insert(k, PathBuf::from(v)).is_some() {
                    return Err("duplicate profile".into());
                }
            }
            "--max-input-bytes"
            | "--max-output-bytes"
            | "--max-elements"
            | "--max-candidate-elements" => {
                if !seen.insert(flag.clone()) {
                    return Err("duplicate bound".into());
                }
                let n = arg(a.next(), "positive limit")?;
                if n == 0 {
                    return Err("positive limit".into());
                }
                match flag.as_str() {
                    "--max-input-bytes" => max_input = n,
                    "--max-output-bytes" => max_output = n,
                    "--max-elements" => max_elements = n,
                    _ => max_work = n,
                }
            }
            _ => return Err(format!("unknown option {flag}\n{USAGE}").into()),
        }
    }
    let mut remain = max_input;
    let mut bytes = Vec::new();
    for p in &paths {
        let b = read(p, remain)?;
        remain -= b.len();
        bytes.push(b);
    }
    let l = Limits {
        max_elements,
        ..Limits::default()
    };
    let refs: Vec<_> = bytes.iter().map(Vec::as_slice).collect();
    let g = if refs.len() == 1 {
        parse(refs[0], &l)?
    } else {
        parse_shards(&refs, &l, 1024, max_input)?
    };
    let mut calibration = BTreeMap::new();
    // All profile files together share a bounded work/input budget. The
    // native API separately accepts caller-owned immutable activation slices.
    let mut profile_remaining = max_input;
    for (name, file) in profiles {
        let t = g.tensor(&name)?;
        let raw = read(&file, profile_remaining)?;
        profile_remaining -= raw.len();
        if !raw.len().is_multiple_of(4) {
            return Err("profile F32 byte length".into());
        }
        let floats: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        calibration.insert(
            name,
            Calibration::from_rows(t.descriptor().dimensions[0], &floats, 1_000_000)?,
        );
    }
    let rule = |candidates| Rule {
        candidates,
        gate,
        preserve_on_failure: fallback,
    };
    let policy = Policy {
        matrix: rule(formats),
        per_tensor: tensors.into_iter().map(|(k, v)| (k, rule(v))).collect(),
        per_layer: layers.into_iter().map(|(k, v)| (k, rule(v))).collect(),
        calibration,
        max_total_elements: max_elements,
        max_candidate_elements: max_work,
        max_output_bytes: max_output,
    };
    let converter = prepare(&g, &policy, &l)?;
    converter.write_atomic(&output)?;
    let r = converter.report();
    println!(
        "payload {} -> {}; file={} bytes; measured candidate elements={}; calibration profiles={}",
        r.input_payload_bytes,
        r.output_payload_bytes,
        r.output_file_bytes,
        r.candidate_elements,
        r.calibration_profiles
    );
    for t in &r.tensors {
        println!(
            "{} {:?} -> {:?}: {} -> {} bytes; {:?}; calibration_samples={}",
            t.name,
            t.input_type,
            t.output_type,
            t.input_bytes,
            t.output_bytes,
            t.decision,
            t.calibration_samples
        );
        for c in &t.candidates {
            println!("  {:?}: {:?}, {:?}", c.format, c.bytes, c.status);
        }
    }
    Ok(())
}
