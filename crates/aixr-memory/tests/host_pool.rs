use aixr_memory::{BufferPool, Error, PoolConfig, Request};
use std::sync::{Arc, Barrier};
use std::thread;

fn pool(budget: usize, cache: usize) -> BufferPool {
    BufferPool::new(PoolConfig {
        budget_bytes: budget,
        max_cached_bytes: cache,
        min_cached_class: 1,
        max_cached_block: cache,
        max_alignment: 4096,
    })
    .unwrap()
}
fn check(p: &BufferPool) {
    p.validate_accounting().unwrap();
    let s = p.stats();
    assert!(s.charged_bytes() <= p.config().budget_bytes);
    assert!(s.physical_capacity_bytes() <= s.charged_bytes());
    assert!(s.peak_charged_bytes <= p.config().budget_bytes);
    assert!(s.peak_physical_capacity_bytes <= s.peak_charged_bytes);
}
#[test]
fn actual_alignment_and_initialized_bytes() {
    let p = pool(32_768, 16_384);
    for alignment in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096] {
        let mut b = p.allocate(Request::new(257, alignment)).unwrap();
        assert_eq!(b.len(), 257);
        assert!(b.capacity_bytes() >= 257);
        assert_eq!(b.as_ptr() as usize % alignment, 0);
        assert!(b.iter().all(|&x| x == 0));
        b.fill(0xa5).unwrap();
        assert!(b.iter().all(|&x| x == 0xa5));
        check(&p);
    }
    assert!(p.stats().new_allocations > 0);
    assert!(p.stats().cached_blocks > 0);
    p.purge();
    assert_eq!(p.stats().physical_capacity_bytes(), 0);
}
#[test]
fn checked_range_and_alignment() {
    let p = pool(512, 128);
    let mut b = p.allocate(Request::new(16, 8)).unwrap();
    assert!(matches!(
        p.allocate(Request::new(1, 3)),
        Err(Error::InvalidAlignment { .. })
    ));
    assert!(matches!(
        p.allocate(Request::new(1, 8192)),
        Err(Error::InvalidAlignment { .. })
    ));
    assert!(matches!(
        p.allocate(Request::new(usize::MAX, 2)),
        Err(Error::ArithmeticOverflow)
    ));
    assert!(matches!(
        b.read(usize::MAX, 1),
        Err(Error::ArithmeticOverflow)
    ));
    assert!(matches!(b.read(15, 2), Err(Error::Bounds { .. })));
    assert!(b.write(17, &[]).is_err());
    assert!(b.read(16, 0).unwrap().is_empty());
    assert!(b.copy_within(14, 2, 15).is_err());
    assert!(b.view(16, 1).is_err());
    check(&p);
}
#[test]
fn read_write_copy_and_nested_view_real_data() {
    let p = pool(1024, 256);
    let mut a = p.from_bytes(&[1, 2, 3, 4, 5, 6, 7, 8], 8).unwrap();
    let mut b = p.allocate(Request::new(10, 4)).unwrap();
    b.copy_from_buffer(2, &a, 1, 4).unwrap();
    assert_eq!(b.as_slice(), &[0, 0, 2, 3, 4, 5, 0, 0, 0, 0]);
    b.copy_within(2, 4, 4).unwrap();
    assert_eq!(b.as_slice(), &[0, 0, 2, 3, 2, 3, 4, 5, 0, 0]);
    let v = a.view(2, 5).unwrap();
    let nested = v.subview(1, 3).unwrap();
    assert_eq!(nested.as_slice(), &[4, 5, 6]);
    assert_eq!(nested.storage_id(), a.id());
    let old = a.id();
    a.write(3, &[42, 43]).unwrap();
    assert_ne!(a.id(), old);
    assert_eq!(nested.as_slice(), &[4, 5, 6]);
    assert_eq!(a.as_slice(), &[1, 2, 3, 42, 43, 6, 7, 8]);
    check(&p);
}
#[test]
fn immutable_aliases_share_charged_capacity_and_cow() {
    let p = pool(256, 64);
    let mut a = p.from_bytes(&[7; 32], 1).unwrap();
    let cap = a.capacity_bytes();
    let alias = a.clone();
    let v = alias.view(5, 8).unwrap();
    assert!(a.shares_storage_with(&alias));
    assert_eq!(p.stats().live_capacity_bytes, cap);
    assert_eq!(p.stats().live_allocations, 1);
    a.write(0, &[99]).unwrap();
    assert_ne!(a.id(), alias.id());
    assert_eq!(a[0], 99);
    assert_eq!(alias[0], 7);
    assert_eq!(v.as_slice(), &[7; 8]);
    assert_eq!(p.stats().live_allocations, 2);
    assert_eq!(p.stats().live_requested_bytes, 64);
    drop(v);
    drop(alias);
    assert_eq!(p.stats().live_allocations, 1);
    check(&p);
}
#[test]
fn unique_write_does_not_allocate_or_change_id() {
    let p = pool(32, 0);
    let mut b = p.allocate(Request::new(32, 1)).unwrap();
    let id = b.id();
    let allocations = p.stats().new_allocations;
    b.try_make_mut().unwrap()[31] = 11;
    assert_eq!(b.id(), id);
    assert_eq!(b[31], 11);
    assert_eq!(p.stats().new_allocations, allocations);
    check(&p);
}
#[test]
fn cow_oom_does_not_change_existing_handles() {
    let p = pool(32, 0);
    let mut b = p.from_bytes(&[9; 32], 1).unwrap();
    let clone = b.clone();
    let id = b.id();
    assert!(matches!(b.write(0, &[2]), Err(Error::OutOfBudget { .. })));
    assert_eq!(b.id(), id);
    assert_eq!(clone.as_slice(), &[9; 32]);
    assert_eq!(b.as_slice(), &[9; 32]);
    assert_eq!(p.stats().reserved_charge_bytes, 0);
    assert_eq!(p.stats().live_allocations, 1);
    drop(clone);
    b.write(0, &[2]).unwrap();
    assert_eq!(b.id(), id);
    assert_eq!(b[0], 2);
    check(&p);
}
#[test]
fn reservation_prevents_racing_admission_and_rolls_back() {
    let p = pool(64, 0);
    let a = p.reserve(Request::new(40, 1)).unwrap();
    assert_eq!(a.charge_bytes(), 40);
    assert_eq!(p.stats().reserved_charge_bytes, 40);
    assert_eq!(p.stats().physical_capacity_bytes(), 0);
    assert!(p.reserve(Request::new(25, 1)).is_err());
    a.cancel();
    assert_eq!(p.stats().charged_bytes(), 0);
    let r = p.reserve(Request::new(64, 1)).unwrap();
    let b = r.commit().unwrap();
    assert_eq!(p.stats().reserved_charge_bytes, 0);
    assert_eq!(p.stats().live_capacity_bytes, b.capacity_bytes());
    assert!(p.allocate(Request::new(1, 1)).is_err());
    drop(b);
    assert_eq!(p.stats().physical_capacity_bytes(), 0);
    check(&p);
}
#[test]
fn impossible_vec_reserve_rolls_back_without_panic() {
    let p = pool(usize::MAX, 0);
    let request = (isize::MAX as usize).checked_add(1).unwrap();
    let r = p.reserve(Request::new(request, 1)).unwrap();
    assert!(matches!(r.commit(), Err(Error::AllocationFailed { .. })));
    assert_eq!(p.stats().charged_bytes(), 0);
    assert_eq!(p.stats().reservations, 0);
    check(&p);
}
#[test]
fn actual_capacity_cache_reuse_zero_scrub() {
    let p = pool(128, 64);
    let mut b = p.allocate(Request::new(33, 1)).unwrap();
    let ptr = b.as_ptr() as usize;
    let cap = b.capacity_bytes();
    b.fill(255).unwrap();
    drop(b);
    assert_eq!(p.stats().cached_capacity_bytes, cap);
    let r = p.reserve(Request::new(33, 1)).unwrap();
    assert_eq!(p.stats().cached_capacity_bytes, 0);
    assert_eq!(p.stats().reserved_physical_bytes, cap);
    assert_eq!(p.stats().physical_capacity_bytes(), cap);
    r.cancel();
    assert_eq!(p.stats().cached_capacity_bytes, cap);
    let b = p.allocate(Request::new(33, 1)).unwrap();
    assert_eq!(b.as_ptr() as usize, ptr);
    assert!(b.iter().all(|&v| v == 0));
    assert_eq!(p.stats().cache_hits, 1);
    assert_eq!(p.stats().new_allocations, 1);
    check(&p);
}
#[test]
fn idle_cache_purges_under_pressure_without_live_losses() {
    let p = pool(128, 128);
    let a = p.allocate(Request::new(32, 1)).unwrap();
    let b = p.allocate(Request::new(32, 1)).unwrap();
    let cap = a.capacity_bytes();
    drop(a);
    assert_eq!(p.stats().cached_capacity_bytes, cap);
    let c = p.allocate(Request::new(65, 1)).unwrap();
    assert_eq!(c.len(), 65);
    assert_eq!(b.len(), 32);
    assert_eq!(p.stats().cached_capacity_bytes, 0);
    assert!(p.stats().purged_blocks > 0);
    drop(c);
    drop(b);
    assert!(p.trim_cache(32) > 0);
    assert!(p.stats().cached_capacity_bytes <= 32);
    check(&p);
}
#[test]
fn zero_length_buffer_and_zero_budget() {
    let p = pool(0, 0);
    let mut b = p.allocate(Request::new(0, 4096)).unwrap();
    assert!(b.is_empty());
    assert_eq!(b.capacity_bytes(), 0);
    b.fill(8).unwrap();
    assert_eq!(p.stats().live_allocations, 1);
    assert_eq!(p.stats().charged_bytes(), 0);
    assert!(p.allocate(Request::new(1, 1)).is_err());
    drop(b);
    assert_eq!(p.stats().live_allocations, 0);
    check(&p);
}
#[test]
fn event_multiple_holds_prevent_reuse_until_all_complete() {
    let p = pool(64, 64);
    let b = p.from_bytes(&[7; 32], 1).unwrap();
    let cap = b.capacity_bytes();
    let id = b.id();
    let a = p.begin_event().unwrap();
    let c = p.begin_event().unwrap();
    p.hold_for_event(a, &b).unwrap();
    p.hold_for_event(a, &b).unwrap();
    p.hold_for_event(c, &b).unwrap();
    assert_eq!(p.event_info(a).unwrap().allocations, 1);
    assert_eq!(p.event_info(a).unwrap().capacity_bytes, cap);
    drop(b);
    assert_eq!(p.stats().pending_capacity_bytes, cap);
    assert_eq!(p.stats().live_allocations, 0);
    assert_eq!(p.purge(), 0);
    assert!(p.allocate(Request::new(64, 1)).is_err());
    check(&p);
    p.complete_event(c).unwrap();
    assert_eq!(p.stats().pending_capacity_bytes, cap);
    p.complete_event(a).unwrap();
    assert_eq!(p.stats().pending_capacity_bytes, 0);
    assert_eq!(p.stats().cached_capacity_bytes, cap);
    assert_eq!(p.stats().outstanding_events, 0);
    assert_eq!(p.complete_event(a), Err(Error::EventAlreadyCompleted));
    let d = p.allocate(Request::new(32, 1)).unwrap();
    assert_ne!(d.id(), id);
    assert!(d.iter().all(|&v| v == 0));
    check(&p);
}
#[test]
fn mutation_preserves_event_owned_generation() {
    let p = pool(64, 0);
    let mut b = p.from_bytes(&[8; 32], 1).unwrap();
    let old_id = b.id();
    let event = p.begin_event().unwrap();
    p.hold_for_event(event, &b).unwrap();
    assert!(!b.is_unique());
    b.write(0, &[1]).unwrap();
    assert_ne!(b.id(), old_id);
    assert_eq!(p.stats().live_capacity_bytes, 32);
    assert_eq!(p.stats().pending_capacity_bytes, 32);
    p.complete_event(event).unwrap();
    assert_eq!(p.stats().pending_capacity_bytes, 0);
    assert_eq!(b[0], 1);
    check(&p);
}
#[test]
fn wrong_pool_event_and_buffer_rejected() {
    let p = pool(64, 0);
    let q = pool(64, 0);
    let b = p.allocate(Request::new(8, 1)).unwrap();
    let a = p.begin_event().unwrap();
    let c = q.begin_event().unwrap();
    assert_eq!(p.hold_for_event(c, &b), Err(Error::ForeignPool));
    assert_eq!(q.hold_for_event(c, &b), Err(Error::ForeignPool));
    assert_eq!(p.complete_event(c), Err(Error::ForeignPool));
    assert!(q.event_info(c).is_ok());
    p.complete_event(a).unwrap();
    q.complete_event(c).unwrap();
    assert_eq!(p.hold_for_event(a, &b), Err(Error::EventAlreadyCompleted));
    check(&p);
    check(&q);
}
#[test]
fn buffers_survive_pool_drop_without_false_reallocation() {
    let p = pool(64, 0);
    let mut a = p.from_bytes(&[1, 2, 3], 1).unwrap();
    let alias = a.clone();
    drop(p);
    assert_eq!(alias.as_slice(), &[1, 2, 3]);
    assert_eq!(a.write(0, &[99]), Err(Error::PoolClosed));
    drop(alias);
    a.write(0, &[99]).unwrap();
    assert_eq!(a.as_slice(), &[99, 2, 3]);
}
#[test]
fn concurrent_reservations_cannot_overbook() {
    let p = pool(128, 0);
    let ready = Arc::new(Barrier::new(9));
    let release = Arc::new(Barrier::new(9));
    let mut workers = Vec::new();
    for _ in 0..8 {
        let p = p.clone();
        let ready = ready.clone();
        let release = release.clone();
        workers.push(thread::spawn(move || {
            let reservation = p.reserve(Request::new(32, 1)).ok();
            ready.wait();
            release.wait();
            reservation.is_some()
        }));
    }
    ready.wait();
    assert_eq!(p.stats().reservations, 4);
    assert_eq!(p.stats().charged_bytes(), 128);
    check(&p);
    release.wait();
    let success = workers
        .into_iter()
        .map(|w| w.join().unwrap())
        .filter(|&ok| ok)
        .count();
    assert_eq!(success, 4);
    assert_eq!(p.stats().charged_bytes(), 0);
    check(&p);
}
#[test]
fn multithreaded_cow_read_and_drop_stress() {
    let p = pool(16_384, 8192);
    let original = p.from_bytes(&[77; 128], 64).unwrap();
    let mut workers = Vec::new();
    for worker in 0..8u8 {
        let p = p.clone();
        let original = original.clone();
        workers.push(thread::spawn(move || {
            for i in 0..100u8 {
                let mut b = original.clone();
                let v = b.view(32, 32).unwrap();
                b.write(0, &[worker, i]).unwrap();
                assert_eq!(&b[..2], &[worker, i]);
                assert!(v.iter().all(|&x| x == 77));
                let event = p.begin_event().unwrap();
                p.hold_for_event(event, &b).unwrap();
                drop(b);
                p.complete_event(event).unwrap();
                assert!(original.iter().all(|&x| x == 77));
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
    assert_eq!(p.stats().outstanding_events, 0);
    assert_eq!(p.stats().pending_allocations, 0);
    assert_eq!(p.stats().live_allocations, 1);
    assert!(original.iter().all(|&x| x == 77));
    assert!(p.stats().cache_hits > 0);
    drop(original);
    p.purge();
    assert_eq!(p.stats().charged_bytes(), 0);
    check(&p);
}
#[test]
fn event_completion_and_handle_drop_race_is_deadlock_free() {
    let p = pool(4096, 1024);
    for _ in 0..100 {
        let b = p.allocate(Request::new(64, 1)).unwrap();
        let event = p.begin_event().unwrap();
        p.hold_for_event(event, &b).unwrap();
        let p1 = p.clone();
        let gate = Arc::new(Barrier::new(2));
        let gate2 = gate.clone();
        let a = thread::spawn(move || {
            gate2.wait();
            drop(b)
        });
        gate.wait();
        p1.complete_event(event).unwrap();
        a.join().unwrap();
    }
    assert_eq!(p.stats().live_allocations, 0);
    assert_eq!(p.stats().pending_allocations, 0);
    check(&p);
}
#[test]
fn deterministic_copy_and_cache_stress() {
    let p = pool(4096, 2048);
    let mut x = 0x123456789abcdefu64;
    for iter in 0..1000usize {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let n = 1 + (x as usize % 512);
        let align = 1 << (x as usize % 7);
        let mut b = p.allocate(Request::new(n, align)).unwrap();
        assert!(b.iter().all(|&x| x == 0));
        assert_eq!(b.as_ptr() as usize % align, 0);
        let v = iter as u8;
        b.fill(v).unwrap();
        let v1 = b.view(0, n).unwrap();
        let index = x as usize % n;
        b.write(index, &[v.wrapping_add(1)]).unwrap();
        assert_eq!(b[index], v.wrapping_add(1));
        assert!(v1.iter().all(|&byte| byte == v));
        drop(v1);
        drop(b);
        if iter % 17 == 0 {
            p.trim_cache(512);
        }
        check(&p);
    }
    p.purge();
    assert_eq!(p.stats().charged_bytes(), 0);
}
#[test]
fn descriptor_quotas_bound_zero_length_buffers_and_event_records() {
    use aixr_memory::PoolLimits;
    let p = BufferPool::new_with_limits(
        PoolConfig::bounded(32),
        PoolLimits {
            max_buffer_records: 2,
            max_events: 2,
            max_event_holds: 1,
        },
    )
    .unwrap();
    let a = p.allocate(Request::new(0, 1)).unwrap();
    let b = p.reserve(Request::new(0, 1)).unwrap();
    assert!(matches!(
        p.allocate(Request::new(0, 1)),
        Err(Error::RecordLimit {
            kind: "buffer",
            limit: 2
        })
    ));
    b.cancel();
    let c = p.allocate(Request::new(1, 1)).unwrap();
    let e = p.begin_event().unwrap();
    let f = p.begin_event().unwrap();
    assert!(matches!(
        p.begin_event(),
        Err(Error::RecordLimit {
            kind: "event",
            limit: 2
        })
    ));
    p.hold_for_event(e, &a).unwrap();
    p.hold_for_event(e, &a).unwrap();
    assert!(matches!(
        p.hold_for_event(f, &c),
        Err(Error::RecordLimit {
            kind: "event hold",
            limit: 1
        })
    ));
    assert_eq!(p.cancel_empty_event(e), Err(Error::EventHasHolds));
    p.cancel_empty_event(f).unwrap();
    assert_eq!(p.stats().outstanding_events, 1);
    p.complete_event(e).unwrap();
    assert_eq!(p.stats().outstanding_event_holds, 0);
    drop(a);
    drop(c);
    check(&p);
}
#[test]
fn asynchronous_event_reader_preserves_old_bytes_after_completion() {
    let p = pool(64, 0);
    let mut b = p.from_bytes(&[5; 32], 1).unwrap();
    let old = b.id();
    let e = p.begin_event().unwrap();
    p.hold_for_event(e, &b).unwrap();
    let reader = p.event_read(e, old).unwrap();
    b.write(0, &[8]).unwrap();
    assert_eq!(reader.read(0, 4).unwrap(), &[5; 4]);
    p.complete_event(e).unwrap();
    assert_eq!(p.stats().pending_capacity_bytes, 32);
    assert!(p.allocate(Request::new(1, 1)).is_err());
    assert!(p.event_read(e, old).is_err());
    drop(reader);
    assert_eq!(p.stats().pending_capacity_bytes, 0);
    assert_eq!(b[0], 8);
    check(&p);
}
