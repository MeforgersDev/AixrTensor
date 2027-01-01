//! Bounded native compact-matrix execution from explicit JSON inputs.
//! The chosen kernel is strict; use "scalar" only to request the reference.
use aixr_cpu_opt::{
    AffineDotRhs, AffineWeights, Bf16DotRhs, ByteDotLhs, CompactDotCapabilities,
    CompactDotKernel as K, CompactDotLimits, CompactDotReport, VnniDotRhs,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{Read, Write},
};
const MAX_INPUT_BYTES: u64 = 16 * 1024 * 1024;
#[derive(Deserialize)]
#[serde(tag = "format", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    #[serde(rename = "u8i8")]
    U8I8 {
        rows: usize,
        inner: usize,
        cols: usize,
        kernel: String,
        left: Vec<u8>,
        right: Vec<i8>,
    },
    #[serde(rename = "i8i8")]
    I8I8 {
        rows: usize,
        inner: usize,
        cols: usize,
        kernel: String,
        left: Vec<i8>,
        right: Vec<i8>,
    },
    AffineU8 {
        rows: usize,
        inner: usize,
        cols: usize,
        kernel: String,
        left: Vec<u8>,
        left_scales: Vec<f32>,
        left_zeros: Vec<u8>,
        right_nk: Vec<u8>,
        right_scales: Vec<f32>,
        right_zeros: Vec<u8>,
    },
    Bf16 {
        rows: usize,
        inner: usize,
        cols: usize,
        kernel: String,
        left: Vec<u16>,
        right: Vec<u16>,
    },
}
fn kernel(s: &str) -> Result<K, Box<dyn std::error::Error>> {
    match s {
        "scalar" => Ok(K::ScalarReference),
        "vnni" => Ok(K::Avx512Vnni),
        "bf16" => Ok(K::Avx512Bf16),
        _ => Err("unknown explicit kernel".into()),
    }
}
fn evidence(r: CompactDotReport) -> Value {
    json!({"kernel":format!("{:?}",r.kernel),"shape":[r.rows,r.inner,r.cols],"logical_products":r.logical_products,"native_instructions":r.native_instructions,"native_lane_products":r.native_lane_products,"packed_bytes":r.packed_bytes,"output_bytes":r.output_bytes,"widened_accumulator_chunks":r.widened_accumulator_chunks,"signed_offset_correction":r.signed_offset_correction})
}
fn execute(request: Request) -> Result<Value, Box<dyn std::error::Error>> {
    let cap = CompactDotLimits::default();
    Ok(match request {
        Request::U8I8 {
            rows,
            inner,
            cols,
            kernel: name,
            left,
            right,
        } => {
            let result = VnniDotRhs::pack(&right, inner, cols, cap)?.multiply(
                ByteDotLhs::Unsigned(&left),
                rows,
                cap,
                kernel(&name)?,
            )?;
            json!({"dtype":"i64","values":result.values,"evidence":evidence(result.report)})
        }
        Request::I8I8 {
            rows,
            inner,
            cols,
            kernel: name,
            left,
            right,
        } => {
            let result = VnniDotRhs::pack(&right, inner, cols, cap)?.multiply(
                ByteDotLhs::Signed(&left),
                rows,
                cap,
                kernel(&name)?,
            )?;
            json!({"dtype":"i64","values":result.values,"evidence":evidence(result.report)})
        }
        Request::AffineU8 {
            rows,
            inner,
            cols,
            kernel: name,
            left,
            left_scales,
            left_zeros,
            right_nk,
            right_scales,
            right_zeros,
        } => {
            let activation = AffineWeights::from_parts(
                rows,
                inner,
                left_scales,
                left_zeros,
                left,
                cap.max_pack_bytes,
            )?;
            let weights = AffineWeights::from_parts(
                cols,
                inner,
                right_scales,
                right_zeros,
                right_nk,
                cap.max_pack_bytes,
            )?;
            let result = AffineDotRhs::from_weights(&weights, cap)?.multiply(
                &activation,
                cap,
                kernel(&name)?,
            )?;
            json!({"dtype":"f32","integer_accumulators":result.integer_accumulators,"values":result.values,"parameter_bytes":result.parameter_bytes,"evidence":evidence(result.report)})
        }
        Request::Bf16 {
            rows,
            inner,
            cols,
            kernel: name,
            left,
            right,
        } => {
            let result = Bf16DotRhs::pack(&right, inner, cols, cap)?.multiply(
                &left,
                rows,
                cap,
                kernel(&name)?,
            )?;
            json!({"dtype":"f32","values":result.values,"evidence":evidence(result.report)})
        }
    })
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let first = args
        .next()
        .ok_or("usage: aixr-dot-isa --capabilities | REQUEST.json")?;
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }
    let value = if first == "--capabilities" {
        let c = CompactDotCapabilities::detect();
        json!({"avx512_vnni":c.avx512_vnni,"avx512_bf16":c.avx512_bf16,"scalar_reference":true})
    } else {
        let file = File::open(first)?;
        if file.metadata()?.len() > MAX_INPUT_BYTES {
            return Err("request byte budget exceeded".into());
        }
        let mut bytes = Vec::new();
        file.take(MAX_INPUT_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_INPUT_BYTES {
            return Err("request byte budget exceeded".into());
        }
        execute(serde_json::from_slice(&bytes)?)?
    };
    // Only publish a complete successful result.
    let mut output = std::io::stdout().lock();
    serde_json::to_writer(&mut output, &value)?;
    writeln!(output)?;
    Ok(())
}
