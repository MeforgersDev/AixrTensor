//! Native bounded token-ID CLI for the advanced standard model profile.
use aixr_compact_decoder::advanced::{self, CacheType, Limits};
use std::{io::Read, path::PathBuf};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut context = None;
    let mut cache = None;
    let mut page_tokens = None;
    let mut gemma_half = false;
    let file = loop {
        let arg=args.next().ok_or("usage: aixr-advanced-decoder [--context N] [--cache-types f32,f16,bf16] [--page-tokens N] [--gemma-fp16-gelu] MODEL TOKEN...")?;
        let s = arg.to_str().ok_or("UTF-8 argument")?;
        match s {
            "--gemma-fp16-gelu" => {
                if gemma_half {
                    return Err("duplicate Gemma activation policy".into());
                }
                gemma_half = true;
            }
            "--context" => {
                if context.is_some() {
                    return Err("duplicate context".into());
                }
                context = Some(
                    args.next()
                        .ok_or("context")?
                        .to_str()
                        .ok_or("context UTF-8")?
                        .parse::<usize>()?,
                );
            }
            "--page-tokens" => {
                if page_tokens.is_some() {
                    return Err("duplicate page size".into());
                }
                page_tokens = Some(
                    args.next()
                        .ok_or("page size")?
                        .to_str()
                        .ok_or("page UTF-8")?
                        .parse::<usize>()?,
                );
            }
            "--cache-types" => {
                if cache.is_some() {
                    return Err("duplicate cache types".into());
                }
                let x = args.next().ok_or("cache dtypes")?;
                cache = Some(
                    x.to_str()
                        .ok_or("cache UTF-8")?
                        .split(',')
                        .map(|s| match s {
                            "f32" => Ok(CacheType::F32),
                            "f16" => Ok(CacheType::F16),
                            "bf16" => Ok(CacheType::Bf16),
                            _ => Err("unknown cache dtype"),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            _ if s.starts_with('-') => return Err("unknown option".into()),
            _ => break PathBuf::from(arg),
        }
    };
    let tokens = args
        .take(4097)
        .map(|x| {
            x.to_str()
                .ok_or("token UTF-8")?
                .parse::<usize>()
                .map_err(|_| "invalid token")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if tokens.is_empty() || tokens.len() > 4096 {
        return Err("token count".into());
    }
    let limits = Limits::default();
    let mut bytes = Vec::new();
    std::fs::File::open(file)?
        .take(
            u64::try_from(limits.loader.max_file_bytes)?
                .checked_add(1)
                .ok_or("file limit")?,
        )
        .read_to_end(&mut bytes)?;
    if bytes.len() > limits.loader.max_file_bytes {
        return Err("file limit".into());
    }
    let model = advanced::load(&bytes, &limits)?;
    let model = if gemma_half {
        model.with_gemma_fp16_gelu()?
    } else {
        model
    };
    let mut config = model.default_session_config();
    if let Some(context) = context {
        config.context = context;
    }
    if let Some(cache) = cache {
        config.cache_types = cache;
    }
    if let Some(page_tokens) = page_tokens {
        config.page_tokens = page_tokens;
    }
    let mut session = model.session_with(config)?;
    for (i, logits) in session.append(&tokens)?.iter().enumerate() {
        print!("step,{i}");
        for x in logits {
            print!(",{x:.9e}");
        }
        println!();
    }
    eprintln!(
        "family={}, layer_geometry={:?}, weights={:?}, stats={:?}, cache={:?}",
        model.layout().family.name(),
        model.layout().layers,
        model.weight_report(),
        session.stats(),
        session.cache_report()?
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
