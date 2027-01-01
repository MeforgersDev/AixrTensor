//! Independent two-level segregated free-range index. First-level classes
//! encode the highest size bit. Eight second-level classes partition each
//! power-of-two span; occupancy bitsets skip empty lists. Every node also
//! has a stable address-order entry used for adjacent coalescing. No tree
//! insertion or allocation occurs on release: metadata capacity for the
//! maximum number of returning live leases is reserved beforehand.
use super::{align_up, Range};
use crate::{Error, Result};

const NONE: usize = usize::MAX;
const MAJOR_CLASSES: usize = 64;
const MINOR_CLASSES: usize = 8;
const TOTAL_CLASSES: usize = MAJOR_CLASSES * MINOR_CLASSES;

fn class(size: u64) -> usize {
    debug_assert!(size != 0);
    let major = 63 - size.leading_zeros() as usize;
    let base = 1u64 << major;
    let residual = size - base;
    let minor = if major >= 3 {
        (residual >> (major - 3)) as usize
    } else {
        (residual << (3 - major)) as usize
    };
    major * MINOR_CLASSES + minor
}

#[derive(Clone, Copy)]
struct Node {
    range: Range,
    next: usize,
    prev: usize,
    live: bool,
}
impl Node {
    fn free(range: Range) -> Self {
        Self {
            range,
            next: NONE,
            prev: NONE,
            live: true,
        }
    }
}

pub(super) struct SegregatedBook {
    capacity: u64,
    nodes: Vec<Node>,
    recycled: usize,
    by_address: Vec<usize>,
    heads: Vec<usize>,
    minor_bitmap: [u8; MAJOR_CLASSES],
    major_bitmap: u64,
    pub(super) live: u64,
    pub(super) live_bytes: u64,
    pub(super) probes: u64,
}
impl SegregatedBook {
    pub(super) fn new(capacity: u64) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::Internal(
                "zero-capacity segregated range book".into(),
            ));
        }
        let mut book = Self {
            capacity,
            nodes: Vec::new(),
            recycled: NONE,
            by_address: Vec::new(),
            heads: Vec::new(),
            minor_bitmap: [0; MAJOR_CLASSES],
            major_bitmap: 0,
            live: 0,
            live_bytes: 0,
            probes: 0,
        };
        book.heads
            .try_reserve_exact(TOTAL_CLASSES)
            .map_err(|_| Error::Internal("segregated list heads".into()))?;
        book.heads.resize(TOTAL_CLASSES, NONE);
        book.reserve_metadata(3)?;
        book.insert(Range {
            offset: 0,
            size: capacity,
        });
        Ok(book)
    }
    fn reserve_metadata(&mut self, additional: usize) -> Result<()> {
        self.nodes
            .try_reserve(additional)
            .map_err(|_| Error::Internal("segregated node metadata".into()))?;
        self.by_address
            .try_reserve(additional)
            .map_err(|_| Error::Internal("segregated address metadata".into()))?;
        Ok(())
    }
    fn set_class(&mut self, class: usize) {
        let major = class / MINOR_CLASSES;
        let minor = class % MINOR_CLASSES;
        self.minor_bitmap[major] |= 1 << minor;
        self.major_bitmap |= 1 << major;
    }
    fn clear_class(&mut self, class: usize) {
        let major = class / MINOR_CLASSES;
        let minor = class % MINOR_CLASSES;
        self.minor_bitmap[major] &= !(1 << minor);
        if self.minor_bitmap[major] == 0 {
            self.major_bitmap &= !(1 << major);
        }
    }
    /// Find the next occupied class >= start, without examining address
    /// intervals or empty size classes.
    fn occupied_class(&self, start: usize) -> Option<usize> {
        if start >= TOTAL_CLASSES {
            return None;
        }
        let major = start / MINOR_CLASSES;
        let minor = start % MINOR_CLASSES;
        let same = self.minor_bitmap[major] & (u8::MAX << minor);
        if same != 0 {
            return Some(major * MINOR_CLASSES + same.trailing_zeros() as usize);
        }
        if major == MAJOR_CLASSES - 1 {
            return None;
        }
        let later = self.major_bitmap & (u64::MAX << (major + 1));
        if later == 0 {
            return None;
        }
        let next = later.trailing_zeros() as usize;
        Some(next * MINOR_CLASSES + self.minor_bitmap[next].trailing_zeros() as usize)
    }
    fn insert(&mut self, range: Range) {
        debug_assert!(range.size > 0 && range.end() <= self.capacity);
        let node = if self.recycled == NONE {
            debug_assert!(self.nodes.len() < self.nodes.capacity());
            let id = self.nodes.len();
            self.nodes.push(Node::free(range));
            id
        } else {
            let id = self.recycled;
            debug_assert!(!self.nodes[id].live);
            self.recycled = self.nodes[id].next;
            self.nodes[id] = Node::free(range);
            id
        };
        let c = class(range.size);
        let head = self.heads[c];
        self.nodes[node].next = head;
        if head != NONE {
            self.nodes[head].prev = node;
        }
        self.heads[c] = node;
        self.set_class(c);
        let idx = self
            .by_address
            .partition_point(|&id| self.nodes[id].range.offset < range.offset);
        debug_assert!(idx == 0 || self.nodes[self.by_address[idx - 1]].range.end() < range.offset);
        debug_assert!(
            idx == self.by_address.len()
                || range.end() < self.nodes[self.by_address[idx]].range.offset
        );
        debug_assert!(self.by_address.len() < self.by_address.capacity());
        self.by_address.insert(idx, node);
    }
    fn detach_at(&mut self, idx: usize) -> Range {
        let id = self.by_address.remove(idx);
        let node = self.nodes[id];
        debug_assert!(node.live);
        let c = class(node.range.size);
        if node.prev == NONE {
            self.heads[c] = node.next;
        } else {
            self.nodes[node.prev].next = node.next;
        }
        if node.next != NONE {
            self.nodes[node.next].prev = node.prev;
        }
        if self.heads[c] == NONE {
            self.clear_class(c);
        }
        self.nodes[id].live = false;
        self.nodes[id].next = self.recycled;
        self.nodes[id].prev = NONE;
        self.recycled = id;
        node.range
    }
    /// Select exactly the smallest raw fitting range, then lowest aligned
    /// offset for ties, consistent with the original checked best-fit. Size
    /// classes are disjoint sorted spans, so later classes cannot improve a
    /// found fit. Alignment holes may require searching additional classes.
    fn candidate(&mut self, size: u64, alignment: u64) -> Option<(usize, u64)> {
        let mut start = class(size);
        while let Some(c) = self.occupied_class(start) {
            let mut id = self.heads[c];
            let mut best: Option<(usize, u64, u64)> = None;
            while id != NONE {
                let n = self.nodes[id];
                debug_assert!(n.live);
                self.probes = self.probes.saturating_add(1);
                if let Some(offset) = align_up(n.range.offset, alignment) {
                    if offset
                        .checked_add(size)
                        .is_some_and(|end| end <= n.range.end())
                        && best.is_none_or(|(_, bs, bo)| (n.range.size, offset) < (bs, bo))
                    {
                        best = Some((id, n.range.size, offset));
                    }
                }
                id = n.next;
            }
            if let Some((id, _, offset)) = best {
                return Some((id, offset));
            }
            start = c + 1;
        }
        None
    }
    pub(super) fn reserve(&mut self, size: u64, alignment: u64) -> Result<Option<Range>> {
        if size == 0 || !alignment.is_power_of_two() {
            return Err(Error::Internal(
                "invalid segregated range requirement".into(),
            ));
        }
        let Some((node, offset)) = self.candidate(size, alignment) else {
            return Ok(None);
        };
        let live = self.live.checked_add(1).ok_or(Error::Overflow)?;
        let live_bytes = self.live_bytes.checked_add(size).ok_or(Error::Overflow)?;
        // One old range may split into two. Each live lease must be able to
        // return a range even if no adjacent interval exists at release.
        // Reserve for all current future returns *before* any mutation.
        let reserve = usize::try_from(live)
            .map_err(|_| Error::Overflow)?
            .checked_add(2)
            .ok_or(Error::Overflow)?;
        self.reserve_metadata(reserve)?;
        let prior = self.nodes[node].range;
        let idx = self
            .by_address
            .binary_search_by_key(&prior.offset, |&id| self.nodes[id].range.offset)
            .map_err(|_| Error::Internal("segregated address index disagrees".into()))?;
        self.detach_at(idx);
        let end = offset.checked_add(size).ok_or(Error::Overflow)?;
        if prior.offset < offset {
            self.insert(Range {
                offset: prior.offset,
                size: offset - prior.offset,
            });
        }
        if end < prior.end() {
            self.insert(Range {
                offset: end,
                size: prior.end() - end,
            });
        }
        self.live = live;
        self.live_bytes = live_bytes;
        Ok(Some(Range { offset, size }))
    }
    pub(super) fn release(&mut self, mut range: Range) {
        debug_assert!(
            range.size > 0
                && range.end() <= self.capacity
                && self.live > 0
                && self.live_bytes >= range.size
        );
        self.live -= 1;
        self.live_bytes -= range.size;
        let mut idx = self
            .by_address
            .partition_point(|&id| self.nodes[id].range.offset < range.offset);
        if idx > 0 {
            let prev = self.nodes[self.by_address[idx - 1]].range;
            debug_assert!(prev.end() <= range.offset);
            if prev.end() == range.offset {
                self.detach_at(idx - 1);
                idx -= 1;
                range.offset = prev.offset;
                range.size += prev.size;
            }
        }
        if idx < self.by_address.len() {
            let next = self.nodes[self.by_address[idx]].range;
            debug_assert!(range.end() <= next.offset);
            if range.end() == next.offset {
                self.detach_at(idx);
                range.size += next.size;
            }
        }
        self.insert(range);
    }
    pub(super) fn free_bytes(&self) -> u64 {
        self.capacity - self.live_bytes
    }
    pub(super) fn largest(&self) -> u64 {
        if self.major_bitmap == 0 {
            return 0;
        }
        let major = 63 - self.major_bitmap.leading_zeros() as usize;
        let minor = 7 - self.minor_bitmap[major].leading_zeros() as usize;
        let mut id = self.heads[major * MINOR_CLASSES + minor];
        let mut size = 0;
        while id != NONE {
            let n = self.nodes[id];
            size = size.max(n.range.size);
            id = n.next;
        }
        size
    }
    #[cfg(test)]
    fn validate(&self) {
        let mut live_nodes = vec![false; self.nodes.len()];
        let mut listed_nodes = vec![false; self.nodes.len()];
        for &id in &self.by_address {
            assert!(!live_nodes[id]);
            live_nodes[id] = true;
            assert!(self.nodes[id].live);
        }
        let mut sum = 0;
        let mut prior: Option<Range> = None;
        for &id in &self.by_address {
            let r = self.nodes[id].range;
            if let Some(p) = prior {
                assert!(p.end() < r.offset);
            }
            prior = Some(r);
            sum += r.size;
        }
        assert_eq!(sum, self.free_bytes());
        for c in 0..TOTAL_CLASSES {
            let mut id = self.heads[c];
            let mut prev = NONE;
            assert_eq!(
                id != NONE,
                (self.minor_bitmap[c / MINOR_CLASSES] & (1 << (c % MINOR_CLASSES))) != 0
            );
            while id != NONE {
                assert!(!listed_nodes[id]);
                listed_nodes[id] = true;
                let n = self.nodes[id];
                assert_eq!(n.prev, prev);
                assert_eq!(class(n.range.size), c);
                prev = id;
                id = n.next;
            }
        }
        assert_eq!(live_nodes, listed_nodes);
        for major in 0..MAJOR_CLASSES {
            assert_eq!(
                self.minor_bitmap[major] != 0,
                (self.major_bitmap & (1 << major)) != 0
            );
        }
        let mut recycled = self.recycled;
        let mut dead = vec![false; self.nodes.len()];
        while recycled != NONE {
            assert!(!dead[recycled] && !live_nodes[recycled]);
            dead[recycled] = true;
            recycled = self.nodes[recycled].next;
        }
        for i in 0..self.nodes.len() {
            assert_ne!(live_nodes[i], dead[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suballocation::RangeBook;
    use std::time::Instant;
    #[test]
    fn all_class_boundaries_and_size_order() {
        let mut last = 0;
        for n in 1..1_048_576 {
            let c = class(n);
            assert!(c >= last);
            last = c;
        }
        for major in 3..64 {
            let base = 1u64 << major;
            let step = base / 8;
            for minor in 0..8 {
                let lower = base + minor * step;
                assert_eq!(class(lower), major * 8 + minor as usize);
                assert_eq!(class(lower + (step - 1)), major * 8 + minor as usize);
            }
        }
        assert_eq!(class(u64::MAX), 511);
    }
    #[test]
    fn independent_occupied_bytes_and_original_best_fit_7500_events() {
        for capacity in [127u64, 513, 8192] {
            let mut indexed = SegregatedBook::new(capacity).unwrap();
            let mut plain = RangeBook::new(capacity).unwrap();
            let mut occupied = vec![false; capacity as usize];
            let mut active: Vec<Range> = vec![];
            let mut seed = 0x7bdb_f0da_b142_f4c2u64;
            for _ in 0..2500 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                if !active.is_empty() && (seed >> 60) < 6 {
                    let at = seed as usize % active.len();
                    let r = active.swap_remove(at);
                    for b in &mut occupied[r.offset as usize..r.end() as usize] {
                        assert!(*b);
                        *b = false;
                    }
                    plain.release(r);
                    indexed.release(r);
                } else {
                    let size = (seed >> 12) % 79 + 1;
                    let align = 1u64 << ((seed >> 25) % 8);
                    let a = plain.reserve(size, align).unwrap();
                    let b = indexed.reserve(size, align).unwrap();
                    assert_eq!(a, b);
                    let valid = (0..=capacity - size.min(capacity))
                        .step_by(align as usize)
                        .any(|begin| {
                            begin + size <= capacity
                                && occupied[begin as usize..(begin + size) as usize]
                                    .iter()
                                    .all(|v| !*v)
                        });
                    assert_eq!(b.is_some(), valid);
                    if let Some(r) = b {
                        for v in &mut occupied[r.offset as usize..r.end() as usize] {
                            assert!(!*v);
                            *v = true;
                        }
                        active.push(r);
                    }
                }
                indexed.validate();
                assert_eq!(indexed.live, active.len() as u64);
                assert_eq!(
                    indexed.live_bytes,
                    occupied.iter().filter(|&&v| v).count() as u64
                );
                assert_eq!(indexed.largest(), plain.largest());
            }
            for r in active {
                indexed.release(r);
                plain.release(r);
            }
            indexed.validate();
            assert_eq!(indexed.free_bytes(), capacity);
            assert_eq!(indexed.largest(), capacity);
        }
    }
    #[test]
    fn metadata_reservation_no_growth_on_release_and_upper_bound() {
        let mut b = SegregatedBook::new(u64::MAX).unwrap();
        let a = b.reserve(u64::MAX - 2, 1).unwrap().unwrap();
        assert!(b.reserve(1, 4).unwrap().is_none());
        assert!(b.reserve(0, 1).is_err());
        assert!(b.reserve(1, 3).is_err());
        let capacity = (b.nodes.capacity(), b.by_address.capacity());
        b.release(a);
        assert_eq!(capacity, (b.nodes.capacity(), b.by_address.capacity()));
        b.validate();
        assert_eq!(b.largest(), u64::MAX);
        let mut b = SegregatedBook::new(32768).unwrap();
        let runs = (0..2048)
            .map(|_| b.reserve(16, 16).unwrap().unwrap())
            .collect::<Vec<_>>();
        let capacity = (b.nodes.capacity(), b.by_address.capacity());
        for r in runs.iter().step_by(2).chain(runs.iter().skip(1).step_by(2)) {
            b.release(*r);
        }
        assert_eq!(capacity, (b.nodes.capacity(), b.by_address.capacity()));
        b.validate();
        assert_eq!(b.largest(), 32768);
    }
    #[test]
    fn measured_size_class_probe_count_and_allocation_metadata_time() {
        // A large range plus many small holes. Requests skip every small
        // hole by bitmap and still choose exactly the original best fit.
        let capacity = 256 * 1024;
        let count = 2048;
        let mut original = RangeBook::new(capacity).unwrap();
        let mut indexed = SegregatedBook::new(capacity).unwrap();
        let runs = (0..count)
            .map(|_| {
                let r = original.reserve(32, 1).unwrap().unwrap();
                assert_eq!(indexed.reserve(32, 1).unwrap(), Some(r));
                r
            })
            .collect::<Vec<_>>();
        for r in runs.iter().step_by(2) {
            original.release(*r);
            indexed.release(*r);
        }
        let probes0 = indexed.probes;
        let original0 = original.probes;
        let start = Instant::now();
        for _ in 0..1000 {
            let r = original.reserve(1024, 64).unwrap().unwrap();
            original.release(r);
        }
        let plain_time = start.elapsed();
        let start = Instant::now();
        for _ in 0..1000 {
            let r = indexed.reserve(1024, 64).unwrap().unwrap();
            indexed.release(r);
        }
        let indexed_time = start.elapsed();
        let plain_probes = original.probes - original0;
        let index_probes = indexed.probes - probes0;
        assert!(index_probes * 100 < plain_probes);
        println!("fragmentation 1000 matched best fits: sorted {plain_probes} probes/{plain_time:?}, segregated {index_probes} probes/{indexed_time:?}; metadata only (not physical GPU)");
    }
}
