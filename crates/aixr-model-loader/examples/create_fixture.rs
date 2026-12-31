#[path = "../tests/support/mod.rs"]
mod support;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: create_fixture FILE")?;
    std::fs::write(path, support::fixture())?;
    Ok(())
}
