use aixr_bench::{run_benchmark, run_conformance, BenchError, Config, Result, Workload};
use aixr_core::DType;
use std::collections::HashSet;
use std::process::ExitCode;

const HELP: &str = "aixr-bench - actual native CPU benchmark and F64 conformance

USAGE:
  aixr-bench matmul [--m N --n N --k N]
  aixr-bench reduce [--rows N --cols N]
  aixr-bench elementwise [--elements N]

OPTIONS:
  --dtype f32|f64    candidate dtype (default f32)
  --seed N           SplitMix64 seed (default 42)
  --warmup N         warmup executions per engine (default 3)
  --samples N        measured executions per engine (default 31)
  --format json|csv  report format (default json)
  --verify-only      compare candidate and oracle without timing
  --help, -h         show help

Timing is synchronous CPU wall time, not GPU performance.
Memory fields are logical input/output byte lower bounds, not measured peak.
The reference always uses F64 and the identical rounded input values.";

#[derive(Debug, Clone, Copy)]
enum Format {
    Json,
    Csv,
}

struct Options {
    config: Config,
    format: Format,
    verify_only: bool,
}

fn invalid(message: impl Into<String>) -> BenchError {
    BenchError::InvalidConfig(message.into())
}

fn number(value: &str, flag: &str) -> Result<usize> {
    value
        .parse()
        .map_err(|_| invalid(format!("{flag} expects a nonnegative integer")))
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Options>> {
    let mut args = args.into_iter();
    let Some(command) = args.next() else {
        return Ok(None);
    };
    if command == "--help" || command == "-h" {
        return Ok(None);
    }
    let workload = match command.as_str() {
        "matmul" => Workload::Matmul {
            m: 32,
            n: 32,
            k: 32,
        },
        "reduce" => Workload::ReduceRows {
            rows: 32,
            cols: 128,
        },
        "elementwise" => Workload::Elementwise { elements: 4096 },
        _ => return Err(invalid(format!("unknown workload {command:?}"))),
    };
    let mut options = Options {
        config: Config {
            workload,
            ..Config::default()
        },
        format: Format::Json,
        verify_only: false,
    };
    let mut seen = HashSet::new();
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        if !seen.insert(flag.clone()) {
            return Err(invalid(format!("repeated option {flag}")));
        }
        if flag == "--verify-only" {
            options.verify_only = true;
            continue;
        }
        if !matches!(
            flag.as_str(),
            "--m"
                | "--n"
                | "--k"
                | "--rows"
                | "--cols"
                | "--elements"
                | "--dtype"
                | "--seed"
                | "--warmup"
                | "--samples"
                | "--format"
        ) {
            return Err(invalid(format!("unknown option {flag}")));
        }
        let value = args
            .next()
            .ok_or_else(|| invalid(format!("missing value for {flag}")))?;
        match flag.as_str() {
            "--dtype" => {
                options.config.dtype = match value.as_str() {
                    "f32" => DType::F32,
                    "f64" => DType::F64,
                    _ => return Err(invalid("--dtype must be f32 or f64")),
                };
            }
            "--seed" => {
                options.config.seed = value
                    .parse::<u64>()
                    .map_err(|_| invalid("invalid u64 seed"))?;
            }
            "--warmup" => options.config.warmup = number(&value, &flag)?,
            "--samples" => options.config.samples = number(&value, &flag)?,
            "--format" => {
                options.format = match value.as_str() {
                    "json" => Format::Json,
                    "csv" => Format::Csv,
                    _ => return Err(invalid("--format must be json or csv")),
                };
            }
            dimension => match (&mut options.config.workload, dimension) {
                (Workload::Matmul { m, .. }, "--m") => *m = number(&value, &flag)?,
                (Workload::Matmul { n, .. }, "--n") => *n = number(&value, &flag)?,
                (Workload::Matmul { k, .. }, "--k") => *k = number(&value, &flag)?,
                (Workload::ReduceRows { rows, .. }, "--rows") => *rows = number(&value, &flag)?,
                (Workload::ReduceRows { cols, .. }, "--cols") => *cols = number(&value, &flag)?,
                (Workload::Elementwise { elements }, "--elements") => {
                    *elements = number(&value, &flag)?;
                }
                _ => {
                    return Err(invalid(format!(
                        "option {flag} does not apply to {command}"
                    )))
                }
            },
        }
    }
    options.config.validate()?;
    Ok(Some(options))
}

fn run(options: Options) -> Result<ExitCode> {
    if options.verify_only {
        let report = run_conformance(options.config)?;
        match options.format {
            Format::Json => println!("{}", report.to_json()?),
            Format::Csv => print!("{}", report.to_csv()),
        }
        Ok(if report.comparison.passed {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        })
    } else {
        let report = run_benchmark(options.config)?;
        match options.format {
            Format::Json => println!("{}", report.to_json()?),
            Format::Csv => print!("{}", report.to_csv()),
        }
        Ok(ExitCode::SUCCESS)
    }
}

fn main() -> ExitCode {
    match parse(std::env::args().skip(1)) {
        Ok(None) => {
            println!("{HELP}");
            ExitCode::SUCCESS
        }
        Ok(Some(options)) => match run(options) {
            Ok(code) => code,
            Err(error) => {
                eprintln!("aixr-bench: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("aixr-bench: {error}\nUse --help for usage.");
            ExitCode::from(2)
        }
    }
}
