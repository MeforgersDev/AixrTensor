//! Explicit native collective qualification across selected adapters.
use aixr_vulkan::{
    AdapterPolicy, NativeCollectiveLimits, NativeCollectiveRoute, NativeRankGroup, VulkanBackend,
};
use std::collections::BTreeSet;
fn parse_uuid(value: &str) -> Result<[u8; 16], Box<dyn std::error::Error>> {
    if value.len() != 32 || !value.bytes().all(|x| x.is_ascii_hexdigit()) {
        return Err("expected 32 hex UUID chars".into());
    }
    let mut result = [0; 16];
    for (i, b) in result.iter_mut().enumerate() {
        *b = u8::from_str_radix(&value[2 * i..2 * i + 2], 16)?;
    }
    if result == [0; 16] {
        return Err("zero UUID forbidden".into());
    }
    Ok(result)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut uuids = Vec::new();
    let mut route = None;
    let mut allow_software = false;
    let mut elements = 4097usize;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--uuid" => uuids.push(parse_uuid(&args.next().ok_or("missing UUID")?)?),
            "--route" => {
                route = Some(match args.next().ok_or("missing route")?.as_str() {
                    "external-compatible" => NativeCollectiveRoute::ExternalCompatible,
                    "host-staged" => NativeCollectiveRoute::ExplicitHostStaged,
                    _ => return Err("route must be external-compatible or host-staged".into()),
                })
            }
            "--allow-software" => allow_software = true,
            "--elements" => elements = args.next().ok_or("missing elements")?.parse()?,
            _ => return Err(format!("unsupported option {arg}").into()),
        }
    }
    if !(2..=8).contains(&uuids.len()) || elements < uuids.len() || elements > 1_048_576 {
        return Err("2..8 explicit UUIDs and rank_count..1048576 elements required".into());
    }
    let route = route.ok_or("explicit --route required")?;
    let distinct = uuids.iter().copied().collect::<BTreeSet<_>>().len();
    if !allow_software && distinct != uuids.len() {
        return Err("physical qualification requires distinct device UUIDs".into());
    }
    let policy = if allow_software {
        AdapterPolicy::AnyVulkan
    } else {
        AdapterPolicy::PhysicalGpuOnly
    };
    let mut sessions = Vec::new();
    for uuid in uuids {
        let session = VulkanBackend::new_by_uuid(uuid, policy)?;
        println!(
            "rank {} {:?} {} driver={} UUID={:02x?}",
            sessions.len(),
            session.info().kind,
            session.info().name,
            session.info().driver_version,
            session.info().uuid
        );
        sessions.push(session);
    }
    let n = sessions.len();
    let group = NativeRankGroup::new(
        &sessions,
        route,
        NativeCollectiveLimits {
            max_ranks: n,
            max_logical_live_bytes: 256 * 1024 * 1024,
            max_transfer_bytes: 256 * 1024 * 1024,
            max_compute_dispatches: 128,
        },
    )?;
    let inputs = (0..n)
        .map(|r| {
            (0..elements)
                .map(|i| ((r * 19 + i * 7) % 127) as f32 / 8. - 8.)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let resident = sessions
        .iter()
        .enumerate()
        .map(|(r, s)| Ok((r, s.upload(&inputs[r])?)))
        .collect::<Result<Vec<_>, aixr_vulkan::Error>>()?;
    let expected = (0..elements)
        .map(|i| inputs.iter().fold(0f64, |a, v| a + f64::from(v[i])) as f32)
        .collect::<Vec<_>>();
    let all = group.all_reduce_sum(&resident, 0, || false)?;
    for (r, o) in all.rank_outputs.iter().enumerate() {
        if sessions[r].download(o)? != expected {
            return Err("all-reduce mismatch".into());
        }
    }
    println!(
        "all-reduce PASS {} exact scalars, {:?}",
        elements * n,
        all.report
    );
    let mut splits = vec![elements / n; n];
    splits[n - 1] += elements % n;
    let scatter = group.reduce_scatter_sum(&resident, &splits, || false)?;
    let mut start = 0;
    for (r, o) in scatter.rank_outputs.iter().enumerate() {
        if sessions[r].download(o)? != expected[start..start + splits[r]] {
            return Err("reduce-scatter mismatch".into());
        }
        start += splits[r];
    }
    println!(
        "reduce-scatter PASS {} exact scalars, {:?}",
        elements, scatter.report
    );
    let root = n - 1;
    let broad = group.broadcast(root, &resident[root].1, || false)?;
    for (r, o) in broad.rank_outputs.iter().enumerate() {
        if sessions[r].download(o)? != inputs[root] {
            return Err("broadcast mismatch".into());
        }
    }
    println!(
        "broadcast PASS {} exact scalars, {:?}",
        elements * n,
        broad.report
    );
    println!("summary: distinct UUIDs {distinct}, logical contexts {n}, selected route {route:?}, no physical P2P claim");
    Ok(())
}
