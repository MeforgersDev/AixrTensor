//! Small native command line for pointwise formula experiments.
use aixr_core::Tensor;
use aixr_formula::{Bindings, Formula};
use std::process::ExitCode;

const MAX_VALUES: usize = 1_000_000;
fn parse_binding(arg: &str) -> Result<(String, Tensor), String> {
    let (name, values) = arg
        .split_once('=')
        .ok_or("binding must be NAME=VALUE[,VALUE...]")?;
    if name.is_empty()
        || !name
            .bytes()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    {
        return Err(format!("invalid name: {name}"));
    }
    let mut data = Vec::new();
    for token in values.split(',') {
        if data.len() >= MAX_VALUES {
            return Err("too many input values".into());
        }
        let n = token
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("invalid number: {token}"))?;
        if !n.is_finite() {
            return Err("input values must be finite".into());
        }
        data.push(n);
    }
    let shape = [data.len()];
    let tensor = Tensor::from_f64(data, &shape).map_err(|e| e.to_string())?;
    Ok((name.to_owned(), tensor))
}
fn usage() {
    eprintln!("Usage: aixr-formula EXPR NAME=VALUE[,VALUE...] [--direction NAME=VALUE[,VALUE...]]");
    eprintln!("Example: aixr-formula 'x/(1+abs(x))' x=-2,-1,0,1,2 --direction x=1,1,1,1,1");
}
fn write_tensor(t: &Tensor) -> Result<String, String> {
    let values = t.to_vec_f64().map_err(|e| e.to_string())?;
    let data = values
        .into_iter()
        .map(|n| {
            if n.is_nan() {
                String::from("\"NaN\"")
            } else if n == f64::INFINITY {
                String::from("\"Infinity\"")
            } else if n == f64::NEG_INFINITY {
                String::from("\"-Infinity\"")
            } else {
                n.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    Ok(format!(
        "{{\"shape\":{:?},\"dtype\":\"{:?}\",\"data\":[{}]}}",
        t.shape(),
        t.dtype(),
        data
    ))
}
fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let expr = args.next().ok_or("missing formula")?;
    if expr == "--help" || expr == "-h" {
        usage();
        return Ok(());
    }
    let formula = Formula::parse(&expr).map_err(|e| e.to_string())?;
    let mut inputs = Bindings::new();
    let mut directions = Bindings::new();
    let mut want_jvp = false;
    while let Some(arg) = args.next() {
        let (target, text) = if arg == "--direction" {
            want_jvp = true;
            (
                &mut directions,
                args.next().ok_or("missing direction binding")?,
            )
        } else {
            (&mut inputs, arg)
        };
        let (name, tensor) = parse_binding(&text)?;
        if target.insert(name.clone(), tensor).is_some() {
            return Err(format!("duplicate binding: {name}"));
        }
    }
    if want_jvp {
        let x = formula
            .jvp(&inputs, &directions)
            .map_err(|e| e.to_string())?;
        println!(
            "{{\"device\":\"cpu\",\"value\":{},\"jvp\":{}}}",
            write_tensor(&x.value)?,
            write_tensor(&x.tangent)?
        );
    } else {
        let value = formula.evaluate(&inputs).map_err(|e| e.to_string())?;
        println!("{{\"device\":\"cpu\",\"value\":{}}}", write_tensor(&value)?);
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("aixr-formula: {error}");
            usage();
            ExitCode::from(2)
        }
    }
}
