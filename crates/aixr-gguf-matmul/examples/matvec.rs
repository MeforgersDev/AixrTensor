use aixr_gguf_matmul::{Config, Limits, Matrix};
use std::io::Read;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("usage: matvec FILE TENSOR X0 [X1...]")?;
    let name = args.next().ok_or("missing tensor name")?;
    let name = name.to_str().ok_or("tensor name must be UTF-8")?;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(512 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 512 * 1024 * 1024 {
        return Err("file byte limit".into());
    }
    let container = aixr_gguf::parse(&bytes, &aixr_gguf::Limits::default())?;
    let data = container.tensor(name)?;
    let matrix = Matrix::from_tensor(&data, Limits::default())?;
    let mut x = Vec::new();
    for arg in args {
        if x.len() == matrix.shape()[1] {
            return Err("too many activations".into());
        }
        x.push(
            arg.to_str()
                .ok_or("activation must be UTF-8")?
                .parse::<f32>()?,
        );
    }
    let y = matrix.matvec(&x, Config::default())?;
    println!(
        "dtype={:?} output={:?} stats={:?}",
        matrix.dtype(),
        y.values,
        y.stats
    );
    Ok(())
}
