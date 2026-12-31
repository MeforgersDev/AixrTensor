//! Native formula graph CLI. Small bounded data inputs only; no scripts,
//! executable model contents or foreign providers.
use aixr_formula_compiler::{graph_tensor as tg, parse_formula, InputSpec, Limits, Type};
use aixr_runtime::{Runtime, RuntimeConfig};
use std::process::ExitCode;

const HELP: &str = "usage: aixr-formula-graph SOURCE SHAPE [NAME:TYPE=VALUES ...]\n\
     SHAPE: scalar or x-separated dimensions; e.g. 2x3 or 0x2\n\
     TYPE: f32, f64, bool. VALUES: comma-separated finite numbers or true/false.\n\
     All inputs use SHAPE, max 4096 rows. No Python or alternate evaluator.";
type CliResult<T> = Result<T, Box<dyn std::error::Error>>;

fn parse_shape(text: &str) -> CliResult<Vec<usize>> {
    if text == "scalar" {
        return Ok(vec![]);
    }
    let mut shape = Vec::new();
    for d in text.split('x') {
        if shape.len() >= 16 || d.is_empty() {
            return Err("invalid/beyond rank-16 shape".into());
        }
        shape.push(d.parse::<usize>()?);
    }
    Ok(shape)
}
fn parse_arg(arg: &str, shape: &[usize], rows: usize) -> CliResult<(InputSpec, tg::Literal)> {
    if arg.len() > 1024 * 1024 {
        return Err("input argument too large".into());
    }
    let (signature, data) = arg.split_once('=').ok_or("input has no = separator")?;
    let (name, ty) = signature
        .split_once(':')
        .ok_or("input has no : separator")?;
    let values: Vec<&str> = if data.is_empty() {
        vec![]
    } else {
        // Count before collecting so malformed data cannot allocate a huge
        // array beyond the declared pointwise shape.
        if data.split(',').count() != rows {
            return Err("input value count differs from shape".into());
        }
        data.split(',').collect()
    };
    if values.len() != rows {
        return Err("input value count differs from shape".into());
    }
    let (ty, data) = match ty {
        "f32" => (
            Type::F32,
            tg::Data::F32(
                values
                    .iter()
                    .map(|v| -> CliResult<_> {
                        let x = v.parse::<f32>()?;
                        if !x.is_finite() {
                            return Err("non-finite checked f32 input".into());
                        }
                        Ok(tg::FloatScalar::Number(f64::from(x)))
                    })
                    .collect::<CliResult<_>>()?,
            ),
        ),
        "f64" => (
            Type::F64,
            tg::Data::F64(
                values
                    .iter()
                    .map(|v| -> CliResult<_> {
                        let x = v.parse::<f64>()?;
                        if !x.is_finite() {
                            return Err("non-finite checked f64 input".into());
                        }
                        Ok(tg::FloatScalar::Number(x))
                    })
                    .collect::<CliResult<_>>()?,
            ),
        ),
        "bool" => (
            Type::Bool,
            tg::Data::Bool(
                values
                    .iter()
                    .map(|x| x.parse::<bool>())
                    .collect::<Result<_, _>>()?,
            ),
        ),
        _ => return Err("unsupported input dtype".into()),
    };
    Ok((
        InputSpec::new(name, ty),
        tg::Literal {
            shape: shape.to_vec(),
            data,
        },
    ))
}
fn run() -> CliResult<()> {
    let mut args = std::env::args().skip(1);
    let source = args.next().ok_or("missing source")?;
    if source == "--help" {
        println!("{HELP}");
        return Ok(());
    }
    let shape = parse_shape(&args.next().ok_or("missing shape")?)?;
    let rows = aixr_core::Layout::checked_numel(&shape)?;
    if rows > 4096 {
        return Err("CLI row limit 4096 exceeded".into());
    }
    let mut signature = Vec::new();
    let mut inputs = Vec::new();
    for arg in args {
        if inputs.len() >= 128 {
            return Err("CLI input limit 128 exceeded".into());
        }
        let (spec, value) = parse_arg(&arg, &shape, rows)?;
        signature.push(spec);
        inputs.push(value);
    }
    let limits = Limits {
        max_batch_rows: 4096,
        max_inputs: 128,
        max_nodes: 4096,
        max_outputs: 128,
        ..Default::default()
    };
    let formula = parse_formula(&source, signature, limits)?.compile(Default::default(), limits)?;
    let graph_limits = tg::Limits {
        max_elements: 4096,
        max_logical_bytes: 64 * 1024 * 1024,
        ..Default::default()
    };
    let plan = formula.lower_typed_graph(&shape, &graph_limits)?;
    let runtime = Runtime::new(RuntimeConfig::bounded(64 * 1024 * 1024, 1))?;
    let session = plan.open(
        &runtime,
        tg::SessionConfig {
            workers: tg::WorkerConfig {
                workers: 1,
                queue_capacity: 1,
            },
            max_inflight_jobs: 1,
            max_inflight_logical_bytes: 64 * 1024 * 1024,
        },
    )?;
    let run = session.execute(inputs)?;
    session.close()?;
    runtime.validate_accounting()?;
    println!(
        "device={} fallback={} nodes={} work={} logical_admission_bytes={} worker={} job={}",
        run.device,
        run.fallback_used,
        run.executed_nodes,
        run.validated_scalar_work,
        run.logical_admission_bytes,
        run.worker_thread.as_deref().unwrap_or("missing"),
        run.job_sequence.unwrap_or(0)
    );
    for (i, x) in run.outputs.iter().enumerate() {
        let data = match &x.data {
            tg::Data::F32(v) | tg::Data::F64(v) => {
                v.iter().map(|x| x.value().to_string()).collect::<Vec<_>>()
            }
            tg::Data::Bool(v) => v.iter().map(bool::to_string).collect::<Vec<_>>(),
            _ => return Err("unexpected output dtype".into()),
        };
        println!(
            "output[{i}] {:?} {:?} = [{}]",
            x.data.dtype(),
            x.shape,
            data.join(", ")
        );
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}\n{HELP}");
            ExitCode::from(2)
        }
    }
}
