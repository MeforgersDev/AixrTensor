use aixr_graph::{
    error::{GraphError as E, Result},
    execute,
    io::{load_graph, load_inputs, write_new, write_outputs},
    oracle::{self, Tolerances},
    schema::{Attributes, FloatType, Graph, Input, Limits, Node, Operation, Scalar, TensorSet},
    validate,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

const HELP: &str = "aixr — native AixrTensor graph runner (CPU and optional Vulkan)\n\n\
commands:\n\
  aixr devices [--json]\n\
  aixr inspect GRAPH [--weights INPUTS]\n\
  aixr run GRAPH [--inputs INPUTS] [--device cpu|vulkan:N] [--strict-device] [--allow-software-vulkan] [--output FILE] [--trace FILE]\n\
  aixr verify GRAPH [--inputs INPUTS] [--candidate cpu|vulkan:N] [--allow-software-vulkan] [--reference cpu-f64] [--atol N --rtol N]\n\
  aixr bench matmul [--m N --n N --k N] [--dtype f32|f64] [--device cpu|vulkan:N] [--allow-software-vulkan] [--warmup N] [--iterations N]\n\
Inputs and outputs support JSON; .safetensors uses the native F32/F64 subset.\n\
A run never silently falls back. Output files must not already exist.\n\
All commands enforce bounded file, tensor, graph, and estimated scalar-work limits.\n";

fn invalid(message: impl Into<String>) -> E {
    E::Validation(message.into())
}

struct Parsed {
    positional: Vec<String>,
    values: BTreeMap<String, String>,
    flags: BTreeSet<String>,
}
impl Parsed {
    fn parse(args: &[String], valued: &[&str], flags: &[&str]) -> Result<Self> {
        let mut result = Self {
            positional: Vec::new(),
            values: BTreeMap::new(),
            flags: BTreeSet::new(),
        };
        let mut i = 0;
        let mut options = true;
        while i < args.len() {
            let token = &args[i];
            i += 1;
            if token == "--" && options {
                options = false;
                continue;
            }
            if options && token.starts_with("--") {
                if valued.contains(&token.as_str()) {
                    let value = args
                        .get(i)
                        .ok_or_else(|| invalid(format!("missing value for {token}")))?;
                    if value.starts_with("--") {
                        return Err(invalid(format!("missing value for {token}")));
                    }
                    i += 1;
                    if result.values.insert(token.clone(), value.clone()).is_some() {
                        return Err(invalid(format!("duplicate option {token}")));
                    }
                } else if flags.contains(&token.as_str()) {
                    if !result.flags.insert(token.clone()) {
                        return Err(invalid(format!("duplicate flag {token}")));
                    }
                } else {
                    return Err(invalid(format!("unknown option {token}")));
                }
            } else {
                result.positional.push(token.clone());
            }
        }
        Ok(result)
    }
    fn require_one(&self, what: &str) -> Result<&str> {
        if self.positional.len() != 1 {
            Err(invalid(format!("expected one {what}")))
        } else {
            Ok(&self.positional[0])
        }
    }
    fn no_positionals(&self) -> Result<()> {
        if self.positional.is_empty() {
            Ok(())
        } else {
            Err(invalid("unexpected positional arguments"))
        }
    }
    fn value(&self, name: &str, default: &str) -> String {
        self.values
            .get(name)
            .cloned()
            .unwrap_or_else(|| default.to_string())
    }
    fn usize(&self, name: &str, default: usize) -> Result<usize> {
        match self.values.get(name) {
            Some(v) => v
                .parse()
                .map_err(|_| invalid(format!("{name} expects a nonnegative integer"))),
            None => Ok(default),
        }
    }
    fn path(&self, name: &str) -> Option<PathBuf> {
        self.values.get(name).map(PathBuf::from)
    }
}

fn require_cpu(device: &str) -> Result<()> {
    if device == "cpu" {
        Ok(())
    } else {
        Err(E::Unsupported(format!(
            "device {device}; this graph CLI currently supports only native CPU execution"
        )))
    }
}

fn execute_selected(
    graph: &Graph,
    inputs: &TensorSet,
    limits: &Limits,
    device: &str,
    allow_software: bool,
) -> Result<aixr_graph::RunReport> {
    if device == "cpu" {
        if allow_software {
            return Err(invalid("--allow-software-vulkan requires a Vulkan device"));
        }
        return execute(graph, inputs, limits);
    }
    if let Some(index) = device.strip_prefix("vulkan:") {
        let index: usize = index
            .parse()
            .map_err(|_| invalid("device must be vulkan:N with a numeric index"))?;
        #[cfg(feature = "vulkan")]
        return aixr_graph::vulkan::execute_vulkan(graph, inputs, limits, index, allow_software);
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = index;
            return Err(E::Unsupported(
                "Vulkan requires aixr-graph build feature vulkan".into(),
            ));
        }
    }
    Err(E::Unsupported(format!(
        "device {device}; no fallback performed"
    )))
}

fn print_json<T: Serialize>(data: &T, cap: usize) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(data)?;
    if bytes.len() > cap {
        return Err(E::Limit("JSON report exceeds byte limit".into()));
    }
    let stdout = io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(&bytes)?;
    lock.write_all(b"\n")?;
    Ok(())
}

fn external(args: &Parsed, key: &str, limits: &Limits) -> Result<TensorSet> {
    match args.path(key) {
        Some(path) => load_inputs(&path, limits),
        None => Ok(TensorSet::new()),
    }
}

#[derive(Serialize)]
struct Device {
    id: String,
    backend: &'static str,
    dtype: Vec<&'static str>,
    physical_gpu: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    adapter: Option<aixr_graph::execute::VulkanAdapterReport>,
}
fn devices(rest: &[String], limits: &Limits) -> Result<bool> {
    let args = Parsed::parse(rest, &[], &["--json"])?;
    args.no_positionals()?;
    #[allow(unused_mut)]
    let mut devices = vec![Device {
        id: "cpu".into(),
        backend: "aixr-core native CPU",
        dtype: vec!["f32", "f64"],
        physical_gpu: false,
        adapter: None,
    }];
    #[cfg(feature = "vulkan")]
    match aixr_vulkan::enumerate_devices() {
        Ok(adapters) => {
            for adapter in adapters {
                devices.push(Device {
                    id: format!("vulkan:{}", adapter.index),
                    backend: "aixr-vulkan native Vulkan",
                    dtype: vec!["f32"],
                    physical_gpu: adapter.kind.is_physical_gpu(),
                    adapter: Some(aixr_graph::vulkan::adapter_report(&adapter)),
                });
            }
        }
        Err(err) => eprintln!("aixr devices: Vulkan discovery unavailable: {err}"),
    }
    if args.flags.contains("--json") {
        print_json(&devices, limits.input_file_bytes)?;
    } else {
        for device in devices {
            println!(
                "{}  {}  dtypes: {}  physical_gpu={}",
                device.id,
                device.backend,
                device.dtype.join(","),
                device.physical_gpu
            );
            if let Some(adapter) = device.adapter {
                println!("  {} ({})", adapter.name, adapter.kind);
            }
        }
        #[cfg(not(feature = "vulkan"))]
        println!("Vulkan graph execution not built (feature vulkan).");
    }
    Ok(true)
}

#[derive(Serialize)]
struct InspectReport {
    version: u32,
    inputs: Vec<InputDescription>,
    outputs: Vec<String>,
    ordered_nodes: Vec<String>,
    validation: aixr_graph::ValidatedGraph,
    external_inputs_checked: bool,
}
#[derive(Serialize)]
struct InputDescription {
    id: String,
    dtype: FloatType,
    shape: Vec<usize>,
    inline: bool,
}
fn inspect(rest: &[String], limits: &Limits) -> Result<bool> {
    let args = Parsed::parse(rest, &["--weights"], &[])?;
    let graph = load_graph(Path::new(args.require_one("graph file")?), limits)?;
    let validation = validate(&graph, limits)?;
    let external_inputs_checked = args.path("--weights").is_some();
    if external_inputs_checked {
        let _ = aixr_graph::execute::resolve_inputs(
            &graph,
            &external(&args, "--weights", limits)?,
            limits,
        )?;
    }
    let report = InspectReport {
        version: graph.version,
        inputs: graph
            .inputs
            .iter()
            .map(|i| InputDescription {
                id: i.id.clone(),
                dtype: i.dtype,
                shape: i.shape.clone(),
                inline: i.data.is_some(),
            })
            .collect(),
        outputs: graph.outputs.clone(),
        ordered_nodes: validation
            .node_order
            .iter()
            .map(|&i| graph.nodes[i].id.clone())
            .collect(),
        validation,
        external_inputs_checked,
    };
    print_json(&report, limits.input_file_bytes)?;
    Ok(true)
}

fn run(rest: &[String], limits: &Limits) -> Result<bool> {
    let args = Parsed::parse(
        rest,
        &["--inputs", "--device", "--output", "--trace"],
        &["--strict-device", "--allow-software-vulkan"],
    )?;
    let graph = load_graph(Path::new(args.require_one("graph file")?), limits)?;
    let result = execute_selected(
        &graph,
        &external(&args, "--inputs", limits)?,
        limits,
        &args.value("--device", "cpu"),
        args.flags.contains("--allow-software-vulkan"),
    )?;
    if let Some(path) = args.path("--output") {
        write_outputs(&path, &result.outputs, limits)?;
    }
    if let Some(path) = args.path("--trace") {
        write_new(
            &path,
            &serde_json::to_vec_pretty(&result.trace)?,
            limits.input_file_bytes,
        )?;
    }
    print_json(&result, limits.input_file_bytes)?;
    Ok(true)
}

fn verify(rest: &[String], limits: &Limits) -> Result<bool> {
    let args = Parsed::parse(
        rest,
        &["--inputs", "--reference", "--candidate", "--atol", "--rtol"],
        &["--allow-software-vulkan"],
    )?;
    let reference = args.value("--reference", "cpu-f64");
    if reference != "cpu-f64" {
        return Err(E::Unsupported(format!(
            "reference {reference}; available: cpu-f64"
        )));
    }
    let tolerance = match (args.values.get("--atol"), args.values.get("--rtol")) {
        (None, None) => None,
        (Some(a), Some(r)) => Some(
            Tolerances {
                atol: a.parse().map_err(|_| invalid("invalid atol"))?,
                rtol: r.parse().map_err(|_| invalid("invalid rtol"))?,
            }
            .validate()?,
        ),
        _ => {
            return Err(invalid(
                "provide both --atol and --rtol for an explicit tolerance",
            ))
        }
    };
    let graph = load_graph(Path::new(args.require_one("graph file")?), limits)?;
    let data = external(&args, "--inputs", limits)?;
    let actual = execute_selected(
        &graph,
        &data,
        limits,
        &args.value("--candidate", "cpu"),
        args.flags.contains("--allow-software-vulkan"),
    )?;
    let expected = oracle::reference_outputs(&graph, &data, limits)?;
    let mut report = oracle::compare_outputs(&actual.outputs, &expected, tolerance)?;
    if let Some(vk) = actual.vulkan {
        report.candidate = format!(
            "{} / {} ({})",
            actual.device, vk.adapter.name, vk.adapter.kind
        );
    }
    let passed = report.passed;
    print_json(&report, limits.input_file_bytes)?;
    Ok(passed)
}

fn random_data(count: usize, mut state: u64) -> Vec<Scalar> {
    // Deterministic, non-cryptographic xorshift fixtures in [-1,1). This is
    // input generation only; timings come from real native execution.
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let v = ((state >> 40) as f64 / 16_777_216.0) * 2.0 - 1.0;
            Scalar::Number(v)
        })
        .collect()
}

#[derive(Serialize)]
struct Timing {
    min_ns: u128,
    median_ns: u128,
    p95_ns: u128,
    max_ns: u128,
}
fn timing(samples: &[u128]) -> Timing {
    let mut s = samples.to_vec();
    s.sort_unstable();
    let n = s.len();
    let p95 = (95 * n).div_ceil(100) - 1;
    Timing {
        min_ns: s[0],
        median_ns: s[(n - 1) / 2],
        p95_ns: s[p95],
        max_ns: s[n - 1],
    }
}
#[derive(Serialize)]
struct BenchReport {
    op: &'static str,
    device: &'static str,
    dtype: FloatType,
    shape: [usize; 3],
    fixture_seed: [u64; 2],
    warmup: usize,
    iterations: usize,
    oracle_verified: bool,
    validation: aixr_graph::ValidatedGraph,
    operator_wall: Timing,
    timing_scope: &'static str,
    graph_run: Timing,
    median_dense_gflops: Option<f64>,
}

fn bench(rest: &[String], limits: &Limits) -> Result<bool> {
    let args = Parsed::parse(
        rest,
        &[
            "--m",
            "--n",
            "--k",
            "--dtype",
            "--device",
            "--warmup",
            "--iterations",
        ],
        &["--allow-software-vulkan"],
    )?;
    let device = args.value("--device", "cpu");
    let allow_software = args.flags.contains("--allow-software-vulkan");
    if device == "cpu" && allow_software {
        return Err(invalid("--allow-software-vulkan requires a Vulkan device"));
    }
    if args.require_one("benchmark operation")? != "matmul" {
        return Err(E::Unsupported(
            "only matmul benchmark is currently supported".into(),
        ));
    }
    let m = args.usize("--m", 64)?;
    let n = args.usize("--n", 64)?;
    let k = args.usize("--k", 64)?;
    if m == 0 || n == 0 || k == 0 {
        return Err(invalid("benchmark dimensions must be positive"));
    }
    let dtype = match args.value("--dtype", "f32").as_str() {
        "f32" => FloatType::F32,
        "f64" => FloatType::F64,
        other => return Err(E::Unsupported(format!("benchmark dtype {other}"))),
    };
    let warmup = args.usize("--warmup", 3)?;
    let iterations = args.usize("--iterations", 10)?;
    if warmup > 100 || !(1..=1000).contains(&iterations) {
        return Err(E::Limit("benchmark warmup/iterations exceed limits".into()));
    }
    let a_count = aixr_graph::validate::shape_elements(&[m, k], limits)?;
    let b_count = aixr_graph::validate::shape_elements(&[k, n], limits)?;
    let graph = Graph {
        version: 1,
        inputs: vec![
            Input {
                id: "A".into(),
                shape: vec![m, k],
                dtype,
                data: None,
            },
            Input {
                id: "B".into(),
                shape: vec![k, n],
                dtype,
                data: None,
            },
        ],
        nodes: vec![Node {
            id: "C".into(),
            op: Operation::Matmul,
            inputs: vec!["A".into(), "B".into()],
            attrs: Attributes::default(),
        }],
        outputs: vec!["C".into()],
    };
    let plan = validate(&graph, limits)?;
    let repeats = (warmup + iterations + 2) as u64;
    if plan
        .estimated_scalar_work
        .checked_mul(repeats)
        .is_none_or(|w| w > limits.max_scalar_work)
    {
        return Err(E::Limit(
            "benchmark aggregate scalar work exceeds limit; reduce dimensions or repeats".into(),
        ));
    }
    let seeds = [42u64, 137u64];
    let data = TensorSet::from([
        (
            "A".into(),
            aixr_graph::TensorData {
                shape: vec![m, k],
                dtype,
                data: random_data(a_count, seeds[0]),
            },
        ),
        (
            "B".into(),
            aixr_graph::TensorData {
                shape: vec![k, n],
                dtype,
                data: random_data(b_count, seeds[1]),
            },
        ),
    ]);
    if let Some(index) = device.strip_prefix("vulkan:") {
        let adapter_index: usize = index
            .parse()
            .map_err(|_| invalid("device must be vulkan:N with numeric index"))?;
        if dtype != FloatType::F32 {
            return Err(E::Unsupported(
                "Vulkan resident benchmark supports F32 only".into(),
            ));
        }
        #[cfg(feature = "vulkan")]
        {
            let result = aixr_graph::vulkan_bench::benchmark_resident_matmul(
                &graph,
                &data,
                limits,
                aixr_graph::vulkan_bench::ResidentConfig {
                    adapter_index,
                    allow_software,
                    m,
                    n,
                    k,
                    warmups: warmup,
                    iterations,
                },
            )?;
            print_json(&result, limits.input_file_bytes)?;
            return Ok(true);
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = adapter_index;
            return Err(E::Unsupported(
                "Vulkan requires aixr-graph build feature vulkan".into(),
            ));
        }
    }
    require_cpu(&device)?;
    let correctness = oracle::verify(&graph, &data, limits, None)?;
    if !correctness.passed {
        print_json(&correctness, limits.input_file_bytes)?;
        return Ok(false);
    }
    let mut kernels = Vec::with_capacity(iterations);
    let mut total = Vec::with_capacity(iterations);
    for i in 0..warmup + iterations {
        let measured = execute(&graph, &data, limits)?;
        if i >= warmup {
            kernels.push(measured.trace[0].elapsed_ns);
            total.push(measured.elapsed_ns);
        }
    }
    let ks = timing(&kernels);
    let gflops = if ks.median_ns == 0 {
        None
    } else {
        // FLOP / nanosecond equals GFLOP/s. Arithmetic count is dense 2MNK.
        Some(plan.estimated_scalar_work as f64 / ks.median_ns as f64)
    };
    let report = BenchReport {
        op: "matmul",
        device: "cpu",
        dtype,
        shape: [m, n, k],
        fixture_seed: seeds,
        warmup,
        iterations,
        oracle_verified: true,
        validation: plan,
        operator_wall: ks,
        timing_scope: "host wall CPU operator including output allocation; graph_run includes native input construction and output collection",
        graph_run: timing(&total),
        median_dense_gflops: gflops,
    };
    print_json(&report, limits.input_file_bytes)?;
    Ok(true)
}

fn command() -> Result<bool> {
    let args: Vec<String> = env::args().skip(1).collect();
    let limits = Limits::default();
    if args.is_empty() || args[0] == "--help" || args[0] == "help" {
        print!("{HELP}");
        return Ok(true);
    }
    match args[0].as_str() {
        "devices" => devices(&args[1..], &limits),
        "inspect" => inspect(&args[1..], &limits),
        "run" => run(&args[1..], &limits),
        "verify" => verify(&args[1..], &limits),
        "bench" => bench(&args[1..], &limits),
        other => Err(invalid(format!("unknown command {other}; see aixr --help"))),
    }
}
fn main() -> ExitCode {
    match command() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(3),
        Err(error) => {
            eprintln!("aixr: {error}");
            ExitCode::from(2)
        }
    }
}
