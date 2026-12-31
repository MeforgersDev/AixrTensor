use aixr_pipeline_runtime::{
    parse, reference, CancellationToken, PipelineLimits, PipelineRuntime, Status,
    VulkanRegistration,
};
use std::path::Path;
fn main() -> std::process::ExitCode {
    match run() {
        Ok(n) => std::process::ExitCode::from(n),
        Err(e) => {
            eprintln!("aixr-pipeline: {e}");
            std::process::ExitCode::from(2)
        }
    }
}
fn run() -> Result<u8, Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.first()
        .is_some_and(|s| matches!(s.as_str(), "partition" | "verify-partition"))
    {
        return partition_command(&a);
    }
    if a.len() < 2 || a.len() > 4 {
        return Err(
            "usage: aixr-pipeline inspect PIPELINE | run|verify PIPELINE INPUTS [DEVICES.json]"
                .into(),
        );
    }
    let l = PipelineLimits::default();
    let p = parse(
        &aixr_graph::io::read_bounded(Path::new(&a[1]), l.pipeline_file_bytes)?,
        &l,
    )?;
    if a[0] == "inspect" && a.len() == 2 {
        println!(
            "{}",
            serde_json::to_string_pretty(&aixr_pipeline_runtime::plan(&p, &l)?)?
        );
        return Ok(0);
    }
    if a.len() < 3 || !matches!(a[0].as_str(), "run" | "verify") {
        return Err("invalid command".into());
    }
    let x = aixr_graph::io::load_inputs(Path::new(&a[2]), &l.graph)?;
    let devices: Vec<VulkanRegistration> = if a.len() == 4 {
        serde_json::from_slice(&aixr_graph::io::read_bounded(
            Path::new(&a[3]),
            l.graph.header_bytes,
        )?)?
    } else {
        vec![]
    };
    let runtime = PipelineRuntime::open(&devices, &l)?;
    let r = runtime.run(&p, &x, &l, &CancellationToken::new())?;
    if r.status != Status::Completed {
        println!("{}", serde_json::to_string_pretty(&r)?);
        return Ok(2);
    }
    if a[0] == "verify" {
        let mut check =
            aixr_graph::oracle::compare_outputs(&r.outputs, &reference(&p, &x, &l)?, None)?;
        check.candidate = "explicit native pipeline".into();
        println!("{}", serde_json::to_string_pretty(&check)?);
        Ok(if check.passed { 0 } else { 3 })
    } else {
        println!("{}", serde_json::to_string_pretty(&r)?);
        Ok(0)
    }
}

fn partition_command(a: &[String]) -> Result<u8, Box<dyn std::error::Error>> {
    use aixr_pipeline_runtime::partition::{partition, verify_original, Policy};
    let verify = a[0] == "verify-partition";
    if (!verify && a.len() != 3) || (verify && !(4..=5).contains(&a.len())) {
        return Err("usage: aixr-pipeline partition GRAPH POLICY.json | verify-partition GRAPH POLICY.json INPUTS [DEVICES.json]".into());
    }
    let l = PipelineLimits::default();
    let g = aixr_graph::io::load_graph(Path::new(&a[1]), &l.graph)?;
    let policy: Policy = serde_json::from_slice(&aixr_graph::io::read_bounded(
        Path::new(&a[2]),
        l.graph.header_bytes,
    )?)?;
    let report = partition(&g, policy, &l)?;
    if !verify {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(0);
    }
    let x = aixr_graph::io::load_inputs(Path::new(&a[3]), &l.graph)?;
    let devices: Vec<VulkanRegistration> = if a.len() == 5 {
        serde_json::from_slice(&aixr_graph::io::read_bounded(
            Path::new(&a[4]),
            l.graph.header_bytes,
        )?)?
    } else {
        vec![]
    };
    let runtime = PipelineRuntime::open(&devices, &l)?;
    let actual = runtime.run(&report.pipeline, &x, &l, &CancellationToken::new())?;
    if actual.status != Status::Completed {
        println!("{}", serde_json::to_string_pretty(&actual)?);
        return Ok(2);
    }
    let check = verify_original(&g, &x, &actual, &l)?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"partition":report,"execution":actual,"verification":check})
        )?
    );
    Ok(if check.passed { 0 } else { 3 })
}
