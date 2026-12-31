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
    if a.first().is_some_and(|s| s == "queue-verify") {
        return queue_command(&a);
    }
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

fn queue_command(a: &[String]) -> Result<u8, Box<dyn std::error::Error>> {
    use aixr_pipeline_runtime::asynchronous::{AsyncPipelineRuntime, Phase, QueueLimits};
    if !(4..=5).contains(&a.len()) {
        return Err(
            "usage: aixr-pipeline queue-verify PIPELINE INPUTS COUNT [DEVICES.json]".into(),
        );
    }
    let count: usize = a[3].parse()?;
    if !(1..=16).contains(&count) {
        return Err("job count must be 1..16".into());
    }
    let l = PipelineLimits::default();
    let p = parse(
        &aixr_graph::io::read_bounded(Path::new(&a[1]), l.pipeline_file_bytes)?,
        &l,
    )?;
    let x = aixr_graph::io::load_inputs(Path::new(&a[2]), &l.graph)?;
    let devices: Vec<VulkanRegistration> = if a.len() == 5 {
        serde_json::from_slice(&aixr_graph::io::read_bounded(
            Path::new(&a[4]),
            l.graph.header_bytes,
        )?)?
    } else {
        vec![]
    };
    let charge = aixr_pipeline_runtime::plan(&p, &l)?
        .total_elements
        .checked_mul(8)
        .and_then(|n| n.checked_mul(count))
        .ok_or("queue estimate overflow")?
        .max(1);
    let mut q = QueueLimits::bounded(charge);
    q.max_inflight = count;
    q.max_session_inflight = count;
    q.max_jobs = count;
    let runtime = AsyncPipelineRuntime::open(&devices, l.clone(), q)?;
    let s = runtime.open_session()?;
    runtime.pause_dispatch()?;
    let mut jobs = vec![];
    for _ in 0..count {
        jobs.push(runtime.submit(s, p.clone(), x.clone())?);
    }
    runtime.resume_dispatch()?;
    let expected = reference(&p, &x, &l)?;
    for e in jobs {
        let status = runtime.wait(s, e, std::time::Duration::from_secs(120))?;
        let done = runtime.take_result(s, e)?;
        if status.phase != Phase::Completed {
            println!("{}", serde_json::to_string(&done)?);
            return Ok(2);
        }
        let report = done.report.as_ref().ok_or("completed job missing report")?;
        let mut checked = aixr_graph::oracle::compare_outputs(&report.outputs, &expected, None)?;
        checked.candidate = "queued native pipeline".into();
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({"completion":done,"verification":checked}))?
        );
        if !checked.passed {
            return Ok(3);
        }
    }
    runtime.close_session(s)?;
    runtime.shutdown()?;
    println!(
        "{}",
        serde_json::to_string(
            &serde_json::json!({"queue":runtime.stats()?,"staging_pools":runtime.staging_pool_stats()?,"device_pools":runtime.device_pool_stats()?,"suballocation":runtime.suballocation_stats()?})
        )?
    );
    Ok(0)
}
