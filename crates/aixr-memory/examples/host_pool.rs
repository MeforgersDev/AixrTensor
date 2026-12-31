use aixr_memory::{BufferPool, PoolConfig, Request};
fn main() -> aixr_memory::Result<()> {
    let p = BufferPool::new(PoolConfig::bounded(4096))?;
    let mut source = p.from_bytes(&[1, 2, 3, 4], 64)?;
    assert_eq!(source.as_ptr() as usize % 64, 0);
    let event = p.begin_event()?;
    p.hold_for_event(event, &source)?;
    let old_id = source.id();
    source.write(1, &[99])?;
    assert_ne!(source.id(), old_id);
    let old = p.event_read(event, old_id)?;
    assert_eq!(old.as_slice(), &[1, 2, 3, 4]);
    let mut destination = p.allocate(Request::new(4, 1))?;
    destination.write(0, old.as_slice())?;
    p.complete_event(event)?;
    drop(old);
    assert_eq!(destination.as_slice(), &[1, 2, 3, 4]);
    println!(
        "current={:?}, event_copy={:?}",
        source.as_slice(),
        destination.as_slice()
    );
    println!(
        "live capacity={}, pending={}, charged={}",
        p.stats().live_capacity_bytes,
        p.stats().pending_capacity_bytes,
        p.stats().charged_bytes()
    );
    drop(source);
    drop(destination);
    p.purge();
    p.validate_accounting()?;
    assert_eq!(p.stats().charged_bytes(), 0);
    println!("final charged={}", p.stats().charged_bytes());
    Ok(())
}
