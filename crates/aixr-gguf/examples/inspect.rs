use aixr_gguf::{parse, Limits};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("usage: inspect FILE")?;
    // Limit diagnostic input before loading it into memory.
    let file = std::fs::File::open(path)?;
    use std::io::Read;
    let mut bytes = Vec::new();
    file.take(512 * 1024 * 1024 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > 512 * 1024 * 1024 {
        return Err("diagnostic file size limit".into());
    }
    let g = parse(&bytes, &Limits::default())?;
    println!(
        "version={} metadata={} tensors={} alignment={} data_offset={}",
        g.version,
        g.metadata.len(),
        g.descriptors().len(),
        g.alignment,
        g.data_offset()
    );
    for d in g.descriptors() {
        let decoded = g.tensor(d.name)?.decode()?;
        print!(
            "{} {:?} {:?} {} {}",
            d.name, d.dtype, d.dimensions, d.offset, d.bytes
        );
        for v in decoded {
            print!(" {:08x}", v.to_bits());
        }
        println!();
    }
    Ok(())
}
