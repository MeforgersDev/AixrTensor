fn main() -> aixr_core::Result<()> {
    let report = aixr_transformer::train_tiny_context(42, 180)?;
    println!("{report:#?}");
    Ok(())
}
