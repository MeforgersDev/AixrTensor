use aixr_memory::*;

fn cfg(size_bytes: u64, max_allocations: usize, fit: VirtualFit) -> VirtualConfig {
    VirtualConfig {
        size_bytes,
        max_allocations,
        max_alignment: 1 << 63,
        fit,
    }
}
fn empty_runs(occupied: &[bool]) -> Vec<std::ops::Range<u64>> {
    let mut output = vec![];
    let mut i = 0;
    while i < occupied.len() {
        if occupied[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < occupied.len() && !occupied[i] {
            i += 1;
        }
        output.push(start as u64..i as u64);
    }
    output
}
fn verify(
    block: &VirtualBlock,
    host: &[bool],
    handles: &[(VirtualHandle, VirtualPlacement)],
    stats: &VirtualStats,
) {
    let expected_runs = empty_runs(host);
    assert_eq!(block.free_intervals().collect::<Vec<_>>(), expected_runs);
    let expected_available = host.iter().filter(|v| !**v).count() as u64;
    let actual = block.stats();
    assert_eq!(actual.capacity_bytes, host.len() as u64);
    assert_eq!(actual.available_bytes, expected_available);
    assert_eq!(actual.live_bytes, host.len() as u64 - expected_available);
    assert_eq!(actual.free_ranges, expected_runs.len());
    assert_eq!(
        actual.largest_free_range,
        expected_runs
            .iter()
            .map(|r| r.end - r.start)
            .max()
            .unwrap_or(0)
    );
    assert_eq!(actual.live_allocations, handles.len());
    assert_eq!(actual.payload_backing_bytes, 0);
    assert_eq!(
        actual.metadata_slot_capacity,
        block.config().max_allocations
    );
    assert_eq!(
        actual.metadata_range_capacity,
        block.config().max_allocations + 1
    );
    assert_eq!(actual.allocation_attempts, stats.allocation_attempts);
    assert_eq!(actual.allocations, stats.allocations);
    assert_eq!(actual.rejected_allocations, stats.rejected_allocations);
    assert_eq!(actual.range_probes, stats.range_probes);
    assert_eq!(actual.frees, stats.frees);
    assert_eq!(actual.peak_live_bytes, stats.peak_live_bytes);
    assert_eq!(actual.peak_live_allocations, stats.peak_live_allocations);
    assert_eq!(actual.interior_splits, stats.interior_splits);
    assert_eq!(actual.coalesced_neighbors, stats.coalesced_neighbors);
    assert_eq!(actual.reused_slots, stats.reused_slots);
    assert_eq!(actual.reused_slot_offsets, stats.reused_slot_offsets);
    let mut live = block.placements().collect::<Vec<_>>();
    let mut expected = handles.to_vec();
    live.sort_by_key(|(_, p)| p.offset);
    expected.sort_by_key(|(_, p)| p.offset);
    assert_eq!(live, expected);
    for &(handle, p) in handles {
        assert_eq!(block.inspect(handle), Ok(p));
        assert!(host[p.offset as usize..p.end() as usize].iter().all(|v| *v));
    }
}

#[test]
fn independently_enumerated_occupancy_and_exact_counters() {
    let mut seed = 0x86e4_4d7a_1190_13f2u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize
    };
    let mut events = 0;
    for fit in [VirtualFit::FirstFit, VirtualFit::BestFit] {
        for size in [31usize, 129, 1025] {
            let slots = 11;
            let mut block = VirtualBlock::new(cfg(size as u64, slots, fit)).unwrap();
            let mut host = vec![false; size];
            let mut handles: Vec<(VirtualHandle, VirtualPlacement)> = vec![];
            // Independent slot occupancy model. Track lowest free abstract
            // slot and last offset solely to verify exact reported reuse.
            let mut slot_model = vec![(None::<VirtualHandle>, None::<u64>); slots];
            let mut stats = VirtualStats::default();
            for _ in 0..4000 {
                events += 1;
                if !handles.is_empty() && next() % 3 == 0 {
                    let i = next() % handles.len();
                    let (handle, p) = handles.swap_remove(i);
                    let start = p.offset as usize;
                    let end = p.end() as usize;
                    if start > 0 && !host[start - 1] {
                        stats.coalesced_neighbors += 1;
                    }
                    if end < size && !host[end] {
                        stats.coalesced_neighbors += 1;
                    }
                    let idx = slot_model
                        .iter()
                        .position(|(h, _)| *h == Some(handle))
                        .unwrap();
                    slot_model[idx] = (None, Some(p.offset));
                    host[start..end].fill(false);
                    assert_eq!(block.free(handle), Ok(p));
                    let prior = block.stats();
                    assert_eq!(block.free(handle), Err(VirtualError::StaleHandle));
                    assert_eq!(block.stats(), prior);
                    stats.frees += 1;
                } else {
                    stats.allocation_attempts += 1;
                    let length = 1 + (next() % (size.min(63)));
                    let alignment = 1 << (next() % 7);
                    let fixed = if next() % 4 == 0 {
                        Some(next() % size)
                    } else {
                        None
                    };
                    let slot = slot_model.iter().position(|(h, _)| h.is_none());
                    let expected = if slot.is_none() {
                        Err(VirtualError::MetadataLimit)
                    } else if let Some(offset) = fixed {
                        if offset % alignment != 0 {
                            Err(VirtualError::FixedOffsetAlignment)
                        } else if offset + length > size {
                            Err(VirtualError::NoFittingRange)
                        } else {
                            let runs = empty_runs(&host);
                            let found = runs.iter().position(|r| {
                                r.start <= offset as u64 && r.end >= (offset + length) as u64
                            });
                            stats.range_probes += found.map_or(runs.len(), |i| i + 1) as u64;
                            found.map(|_| offset).ok_or(VirtualError::NoFittingRange)
                        }
                    } else {
                        let runs = empty_runs(&host);
                        // Independent exhaustive byte-start enumeration;
                        // do not call production alignment math.
                        let mut candidates = vec![];
                        for run in &runs {
                            stats.range_probes += 1;
                            let found = (run.start as usize..run.end as usize)
                                .find(|p| p % alignment == 0 && p + length <= run.end as usize);
                            if let Some(p) = found {
                                candidates.push((run.end - run.start, p));
                                if fit == VirtualFit::FirstFit {
                                    break;
                                }
                            }
                        }
                        if fit == VirtualFit::BestFit {
                            candidates.sort_unstable();
                        }
                        candidates
                            .first()
                            .map(|(_, p)| *p)
                            .ok_or(VirtualError::NoFittingRange)
                    };
                    let actual = match fixed {
                        Some(offset) => {
                            block.allocate_at(offset as u64, length as u64, alignment as u64)
                        }
                        None => block.allocate(length as u64, alignment as u64),
                    };
                    match expected {
                        Ok(offset) => {
                            let (handle, p) = actual.unwrap();
                            assert_eq!(
                                p,
                                VirtualPlacement {
                                    offset: offset as u64,
                                    size_bytes: length as u64,
                                    alignment: alignment as u64
                                }
                            );
                            if offset > 0
                                && !host[offset - 1]
                                && offset + length < size
                                && !host[offset + length]
                            {
                                stats.interior_splits += 1;
                            }
                            assert!(host[offset..offset + length].iter().all(|v| !*v));
                            host[offset..offset + length].fill(true);
                            let slot_index = slot.unwrap();
                            if let Some(last) = slot_model[slot_index].1 {
                                stats.reused_slots += 1;
                                if last == offset as u64 {
                                    stats.reused_slot_offsets += 1;
                                }
                            }
                            slot_model[slot_index].0 = Some(handle);
                            handles.push((handle, p));
                            stats.allocations += 1;
                        }
                        Err(error) => {
                            assert_eq!(actual, Err(error));
                            stats.rejected_allocations += 1;
                        }
                    }
                }
                stats.peak_live_allocations = stats.peak_live_allocations.max(handles.len());
                stats.peak_live_bytes = stats
                    .peak_live_bytes
                    .max(host.iter().filter(|v| **v).count() as u64);
                verify(&block, &host, &handles, &stats);
            }
            for (handle, p) in handles {
                block.free(handle).unwrap();
                assert_eq!(block.inspect(handle), Err(VirtualError::StaleHandle));
                host[p.offset as usize..p.end() as usize].fill(false);
            }
            assert_eq!(
                block.free_intervals().collect::<Vec<_>>(),
                vec![0..size as u64]
            );
            assert_eq!(block.stats().live_bytes, 0);
            assert_eq!(block.stats().payload_backing_bytes, 0);
        }
    }
    println!("independent virtual byte occupancy {events} randomized events, exact counters and generations");
}

#[test]
fn huge_offset_spaces_use_no_payload_and_check_overflow() {
    let mut b = VirtualBlock::new(cfg(u64::MAX, 3, VirtualFit::BestFit)).unwrap();
    let (tail, p) = b.allocate_at(u64::MAX - 1, 1, 1).unwrap();
    assert_eq!(p.end(), u64::MAX);
    let (front, p) = b.allocate(u64::MAX - 1, 1).unwrap();
    assert_eq!(p.offset, 0);
    assert_eq!(b.stats().available_bytes, 0);
    assert_eq!(b.stats().payload_backing_bytes, 0);
    assert_eq!(b.allocate(1, 1), Err(VirtualError::NoFittingRange));
    b.free(front).unwrap();
    b.free(tail).unwrap();
    assert_eq!(b.free_intervals().collect::<Vec<_>>(), vec![0..u64::MAX]);
    assert_eq!(
        b.allocate_at(u64::MAX, 1, 1),
        Err(VirtualError::ArithmeticOverflow)
    );
    let (middle, p) = b.allocate_at(1 << 63, 1, 1 << 63).unwrap();
    assert_eq!(p.offset, 1 << 63);
    assert_eq!(b.stats().free_ranges, 2);
    b.free(middle).unwrap();
    assert_eq!(b.stats().largest_free_range, u64::MAX);
}

#[test]
fn strict_generation_owner_alignment_and_metadata_bounds() {
    for c in [
        cfg(0, 1, VirtualFit::BestFit),
        cfg(64, 0, VirtualFit::BestFit),
        cfg(64, 1_048_577, VirtualFit::BestFit),
        VirtualConfig {
            max_alignment: 3,
            ..cfg(64, 1, VirtualFit::BestFit)
        },
    ] {
        assert!(matches!(
            VirtualBlock::new(c),
            Err(VirtualError::InvalidConfig)
        ));
    }
    let mut a = VirtualBlock::new(cfg(64, 2, VirtualFit::FirstFit)).unwrap();
    let mut b = VirtualBlock::new(cfg(64, 2, VirtualFit::FirstFit)).unwrap();
    assert_eq!(a.allocate(0, 1), Err(VirtualError::InvalidSize));
    assert_eq!(a.allocate(1, 3), Err(VirtualError::InvalidAlignment));
    assert_eq!(
        a.allocate_at(1, 2, 2),
        Err(VirtualError::FixedOffsetAlignment)
    );
    let (x, _) = a.allocate(1, 16).unwrap();
    let (y, _) = a.allocate_at(63, 1, 1).unwrap();
    let before = a.stats();
    assert_eq!(a.allocate(1, 1), Err(VirtualError::MetadataLimit));
    assert_eq!(a.stats().range_probes, before.range_probes);
    assert_eq!(b.inspect(x), Err(VirtualError::ForeignHandle));
    assert_eq!(b.free(y), Err(VirtualError::ForeignHandle));
    a.free(x).unwrap();
    let (z, _) = a.allocate(1, 16).unwrap();
    assert_ne!(z, x);
    assert_eq!(a.inspect(x), Err(VirtualError::StaleHandle));
    assert_eq!(a.stats().reused_slots, 1);
    assert_eq!(a.stats().reused_slot_offsets, 1);
    a.free(z).unwrap();
    a.free(y).unwrap();
    assert_eq!(a.stats().available_bytes, 64);
    assert_eq!(a.stats().free_ranges, 1);
}
