use aixr_text_session::{
    Budget, ContinuousConfig, ContinuousScheduler, Engine, Finish, Limits, Sampling,
};
use aixr_tokenizer::EncodeSpecial;
use std::io::Read;
fn read(path: &std::ffi::OsStr, limit: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut data = Vec::new();
    std::fs::File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() > limit {
        return Err("input too large".into());
    }
    Ok(data)
}
fn number(s: &std::ffi::OsStr) -> Result<usize, Box<dyn std::error::Error>> {
    Ok(s.to_str().ok_or("invalid UTF-8 number")?.parse()?)
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let limits = Limits::default();
    if args.len() < 2 {
        return Err(
            "usage: start FILE PROMPT MAX_NEW STEPS OUTPUT | start-sample FILE PROMPT MAX_NEW STEPS OUTPUT TEMP TOP_K TOP_P SEED | resume FILE STATE STEPS OUTPUT".into(),
        );
    }
    let bytes = read(&args[1], limits.runtime.decoder.loader.max_file_bytes)?;
    let engine = Engine::load(&bytes, limits.clone())?;
    if args[0] == "continuous" {
        if args.len() < 7 {
            return Err(
                "usage: continuous FILE MAX_NEW CHUNK CACHE_BYTES MAX_TICKS PROMPT...".into(),
            );
        }
        let budget = Budget {
            max_new_tokens: number(&args[2])?,
            max_new_bytes: limits.runtime.max_generated_bytes,
        };
        let mut scheduler = ContinuousScheduler::new(
            &engine,
            ContinuousConfig {
                prefill_chunk: number(&args[3])?,
                max_kv_bytes: number(&args[4])?,
                ..Default::default()
            },
        )?;
        let ticks = number(&args[5])?;
        if ticks > 1_000_000 {
            return Err("tick limit".into());
        }
        let mut ids = Vec::new();
        for p in &args[6..] {
            ids.push(scheduler.admit_text(
                p.to_str().ok_or("invalid prompt UTF-8")?,
                EncodeSpecial::Reject,
                budget,
                Sampling::Greedy,
                None,
            )?);
        }
        let mut rows = 0usize;
        let mut dispatches = 0usize;
        for _ in 0..ticks {
            let Some(tick) = scheduler.tick()? else {
                break;
            };
            rows = rows
                .checked_add(tick.stats.decoded_tokens)
                .ok_or("row overflow")?;
            dispatches = dispatches
                .checked_add(tick.stats.actual_projection_dispatches)
                .ok_or("dispatch overflow")?;
            for event in tick.events {
                println!("{event:?}");
            }
        }
        let mut complete = true;
        for id in ids {
            let r = scheduler.request(id)?;
            println!(
                "id={} finish={:?} generated={:?} bytes={:?} error={:?}",
                id.get(),
                r.finish(),
                r.generated(),
                r.generated_bytes(),
                r.error()
            );
            complete &= matches!(
                r.finish(),
                Some(Finish::Eos | Finish::TokenLimit | Finish::ByteLimit)
            ) && r.error().is_none();
        }
        println!(
            "native_rows={rows} projection_dispatches={dispatches} resident_backing_bytes={}",
            scheduler.resident_backing_bytes()?
        );
        if !complete {
            return Err("incomplete or failed continuous generation".into());
        }
        return Ok(());
    }
    let (mut session, steps, output) =
        match args[0].to_str() {
            Some("start") if args.len() == 6 => {
                let budget = Budget {
                    max_new_tokens: number(&args[3])?,
                    max_new_bytes: limits.runtime.max_generated_bytes,
                };
                (
                    engine.start_text(
                        args[2].to_str().ok_or("invalid prompt UTF-8")?,
                        EncodeSpecial::Reject,
                        budget,
                    )?,
                    number(&args[4])?,
                    &args[5],
                )
            }
            Some("start-sample") if args.len()==10=>{
                let budget=Budget{max_new_tokens:number(&args[3])?,max_new_bytes:limits.runtime.max_generated_bytes};
                let temperature=args[6].to_str().ok_or("invalid temperature")?.parse::<f64>()?;
                let k=number(&args[7])?;let top_p=args[8].to_str().ok_or("invalid top-p")?.parse::<f64>()?;
                let seed=args[9].to_str().ok_or("invalid seed")?.parse::<u64>()?;
                let sampling=Sampling::Sample{temperature,top_k:(k!=0).then_some(k),top_p,seed};
                (engine.start_text_with_sampling(args[2].to_str().ok_or("invalid prompt UTF-8")?,EncodeSpecial::Reject,budget,sampling)?,number(&args[4])?,&args[5])
            }
            Some("resume") if args.len() == 5 => {
                let state = read(&args[2], limits.max_checkpoint_bytes)?;
                (engine.restore(&state)?, number(&args[3])?, &args[4])
            }
            _ => return Err(
                "usage: start FILE PROMPT MAX_NEW STEPS OUTPUT | start-sample FILE PROMPT MAX_NEW STEPS OUTPUT TEMP TOP_K TOP_P SEED | resume FILE STATE STEPS OUTPUT"
                    .into(),
            ),
        };
    if steps > limits.runtime.max_generated_tokens {
        return Err("step limit".into());
    }
    for _ in 0..steps {
        if session.step()?.is_none() {
            break;
        }
    }
    let state = session.checkpoint()?;
    // Never silently overwrite an existing checkpoint.
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    file.write_all(&state)?;
    println!(
        "status={:?} generated={:?} bytes={:?} cache_payload_bytes={} checkpoint_bytes={}",
        session.status(),
        session.generated(),
        session.generated_bytes(),
        session.cache_bytes()?,
        state.len()
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
