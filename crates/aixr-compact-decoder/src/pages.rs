//! Resident CPU KV pages. Full committed pages are shared by reference; the
//! only mutable state is a session's visible prefix and its unique tail.
use crate::{add, mul, Error, Result};
use std::sync::Arc;

pub(crate) const PAGE_TOKENS: usize = 16;

pub(crate) struct Page {
    keys: Vec<f32>,
    values: Vec<f32>,
    capacity_elements: usize,
}
impl Page {
    fn new(capacity_elements: usize) -> Result<Self> {
        let mut keys = Vec::new();
        let mut values = Vec::new();
        keys.try_reserve_exact(capacity_elements)
            .map_err(|_| Error::Allocation)?;
        values
            .try_reserve_exact(capacity_elements)
            .map_err(|_| Error::Allocation)?;
        Ok(Self {
            keys,
            values,
            capacity_elements,
        })
    }
    pub(crate) fn bytes(&self) -> Result<usize> {
        mul(add(self.keys.capacity(), self.values.capacity())?, 4)
    }
}
pub(crate) struct Cache {
    pages: Vec<Arc<Page>>,
    visible: usize,
}
impl Cache {
    pub(crate) fn empty() -> Self {
        Self {
            pages: Vec::new(),
            visible: 0,
        }
    }
    pub(crate) fn fork(&self) -> Result<Self> {
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(self.pages.len())
            .map_err(|_| Error::Allocation)?;
        pages.extend(self.pages.iter().cloned());
        Ok(Self {
            pages,
            visible: self.visible,
        })
    }
    pub(crate) fn reserve_tokens(&mut self, end: usize) -> Result<()> {
        let n = end.div_ceil(PAGE_TOKENS);
        self.pages
            .try_reserve(n.saturating_sub(self.pages.len()))
            .map_err(|_| Error::Allocation)
    }
    pub(crate) fn append(
        &mut self,
        k: &[f32],
        v: &[f32],
        width: usize,
        max_sequence: usize,
    ) -> Result<()> {
        if width == 0 || k.len() != width || v.len() != width || self.visible >= max_sequence {
            return Err(Error::Metadata("page append geometry"));
        }
        let index = self.visible / PAGE_TOKENS;
        let slot = self.visible % PAGE_TOKENS;
        let length = mul(slot, width)?;
        if index == self.pages.len() {
            if slot != 0 {
                return Err(Error::Metadata("page sequence"));
            }
            let cap = mul(PAGE_TOKENS.min(max_sequence - self.visible), width)?;
            let mut page = Page::new(cap)?;
            page.keys.extend_from_slice(k);
            page.values.extend_from_slice(v);
            self.pages.try_reserve(1).map_err(|_| Error::Allocation)?;
            self.pages.push(Arc::new(page));
        } else {
            let existing = self
                .pages
                .get_mut(index)
                .ok_or(Error::Metadata("page sequence"))?;
            // On a fork, copying the shared tail only is necessary; complete
            // previous pages retain the exact same Arc backing. A rewind
            // changes visibility, not shared page memory.
            if Arc::get_mut(existing).is_none() {
                let mut page = Page::new(existing.capacity_elements)?;
                page.keys.extend_from_slice(
                    existing
                        .keys
                        .get(..length)
                        .ok_or(Error::Metadata("page key size"))?,
                );
                page.values.extend_from_slice(
                    existing
                        .values
                        .get(..length)
                        .ok_or(Error::Metadata("page value size"))?,
                );
                *existing = Arc::new(page);
            }
            let writable = Arc::get_mut(existing).expect("unique tail page");
            if length > writable.keys.len()
                || length > writable.values.len()
                || add(length, width)? > writable.capacity_elements
            {
                return Err(Error::Metadata("page capacity"));
            }
            writable.keys.truncate(length);
            writable.values.truncate(length);
            writable.keys.extend_from_slice(k);
            writable.values.extend_from_slice(v);
        }
        self.visible += 1;
        Ok(())
    }
    pub(crate) fn truncate(&mut self, position: usize) {
        debug_assert!(position <= self.visible);
        if position > self.visible {
            return;
        }
        self.visible = position;
        self.pages.truncate(position.div_ceil(PAGE_TOKENS));
    }
    pub(crate) fn keys(&self, width: usize) -> impl Iterator<Item = &[f32]> {
        self.pages
            .iter()
            .flat_map(move |page| page.keys.chunks_exact(width))
            .take(self.visible)
    }
    pub(crate) fn values(&self, width: usize) -> impl Iterator<Item = &[f32]> {
        self.pages
            .iter()
            .flat_map(move |page| page.values.chunks_exact(width))
            .take(self.visible)
    }
    pub(crate) fn visible(&self) -> usize {
        self.visible
    }
    pub(crate) fn pages(&self) -> &[Arc<Page>] {
        &self.pages
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageReport {
    pub page_tokens: usize,
    pub page_count: usize,
    pub shared_pages: usize,
    /// Bytes of actual Vec capacities referenced by this session. Shared
    /// pages count once here even when concurrently referenced by others.
    pub backing_bytes: usize,
    pub logical_payload_bytes: usize,
}
