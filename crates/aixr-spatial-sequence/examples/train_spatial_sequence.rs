fn main() -> aixr_core::Result<()> {
    let conv = aixr_spatial_sequence::train_conv_fixture(600)?;
    let gru = aixr_spatial_sequence::train_gru_context(42, 150)?;
    println!("Native spatial training: {conv:#?}");
    println!("Native recurrent training: {gru:#?}");
    Ok(())
}
