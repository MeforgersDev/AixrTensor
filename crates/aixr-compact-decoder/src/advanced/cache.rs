//! Heterogeneous compact native KV page ownership.
use crate::{add, mul, Error, Result};
use aixr_precision::{Bf16, F16};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheType {
    F32,
    F16,
    Bf16,
}
impl CacheType {
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            _ => 2,
        }
    }
}
#[derive(Debug)]
enum Storage {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Bf16(Vec<u16>),
}
impl Storage {
    fn new(dtype: CacheType, capacity: usize) -> Result<Self> {
        let mut words = Vec::<u16>::new();
        Ok(match dtype {
            CacheType::F32 => {
                let mut x = Vec::new();
                x.try_reserve_exact(capacity)
                    .map_err(|_| Error::Allocation)?;
                Self::F32(x)
            }
            _ => {
                words
                    .try_reserve_exact(capacity)
                    .map_err(|_| Error::Allocation)?;
                if dtype == CacheType::F16 {
                    Self::F16(words)
                } else {
                    Self::Bf16(words)
                }
            }
        })
    }
    fn dtype(&self) -> CacheType {
        match self {
            Self::F32(_) => CacheType::F32,
            Self::F16(_) => CacheType::F16,
            Self::Bf16(_) => CacheType::Bf16,
        }
    }
    fn capacity(&self) -> usize {
        match self {
            Self::F32(x) => x.capacity(),
            Self::F16(x) | Self::Bf16(x) => x.capacity(),
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::F32(x) => x.len(),
            Self::F16(x) | Self::Bf16(x) => x.len(),
        }
    }
    fn truncate(&mut self, len: usize) {
        match self {
            Self::F32(x) => x.truncate(len),
            Self::F16(x) | Self::Bf16(x) => x.truncate(len),
        }
    }
    fn bytes(&self) -> Result<usize> {
        mul(self.capacity(), self.dtype().bytes())
    }
    fn write(&mut self, values: &[f32]) -> Result<()> {
        if add(self.len(), values.len())? > self.capacity() {
            return Err(Error::Limit("KV storage"));
        }
        if values.iter().any(|x| !x.is_finite()) {
            return Err(Error::Nonfinite);
        }
        match self {
            Self::F32(x) => x.extend_from_slice(values),
            Self::F16(x) => {
                for &v in values {
                    let enc = F16::from_f32(v);
                    if !enc.to_f32().is_finite() {
                        return Err(Error::Nonfinite);
                    }
                    x.push(enc.to_bits());
                }
            }
            Self::Bf16(x) => {
                for &v in values {
                    let enc = Bf16::from_f32(v);
                    if !enc.to_f32().is_finite() {
                        return Err(Error::Nonfinite);
                    }
                    x.push(enc.to_bits());
                }
            }
        }
        Ok(())
    }
    fn prefix(&self, len: usize) -> Result<Self> {
        if len > self.len() {
            return Err(Error::Metadata("KV prefix length"));
        }
        let mut out = Self::new(self.dtype(), self.capacity())?;
        match (&mut out, self) {
            (Self::F32(y), Self::F32(x)) => y.extend_from_slice(&x[..len]),
            (Self::F16(y), Self::F16(x)) | (Self::Bf16(y), Self::Bf16(x)) => {
                y.extend_from_slice(&x[..len])
            }
            _ => return Err(Error::Metadata("KV storage type")),
        }
        Ok(out)
    }
    fn at(&self, i: usize) -> f32 {
        match self {
            Self::F32(x) => x[i],
            Self::F16(x) => F16::from_bits(x[i]).to_f32(),
            Self::Bf16(x) => Bf16::from_bits(x[i]).to_f32(),
        }
    }
}
#[derive(Debug)]
struct Page {
    keys: Storage,
    values: Storage,
}
impl Page {
    fn new(dtype: CacheType, entries: usize) -> Result<Self> {
        Ok(Self {
            keys: Storage::new(dtype, entries)?,
            values: Storage::new(dtype, entries)?,
        })
    }
    fn prefix(&self, len: usize) -> Result<Self> {
        Ok(Self {
            keys: self.keys.prefix(len)?,
            values: self.values.prefix(len)?,
        })
    }
    fn bytes(&self) -> Result<usize> {
        add(self.keys.bytes()?, self.values.bytes()?)
    }
}
#[derive(Debug)]
pub(super) struct Cache {
    dtype: CacheType,
    width: usize,
    page_tokens: usize,
    context: usize,
    visible: usize,
    pages: Vec<Arc<Page>>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheReport {
    pub dtype: CacheType,
    pub width: usize,
    pub logical_payload: usize,
    pub backing_bytes: usize,
    pub pages: usize,
    pub shared_pages: usize,
}
impl Cache {
    pub(super) fn new(
        dtype: CacheType,
        width: usize,
        page_tokens: usize,
        context: usize,
    ) -> Result<Self> {
        if width == 0 || page_tokens == 0 || page_tokens > 1024 || context == 0 {
            return Err(Error::Metadata("KV geometry"));
        }
        mul(mul(mul(context, width)?, 2)?, dtype.bytes())?;
        Ok(Self {
            dtype,
            width,
            page_tokens,
            context,
            visible: 0,
            pages: Vec::new(),
        })
    }
    pub(super) fn fork(&self) -> Result<Self> {
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(self.pages.len())
            .map_err(|_| Error::Allocation)?;
        pages.extend(self.pages.iter().cloned());
        Ok(Self {
            pages,
            ..Self::new(self.dtype, self.width, self.page_tokens, self.context)?
        }
        .with_visible(self.visible))
    }
    fn with_visible(mut self, visible: usize) -> Self {
        self.visible = visible;
        self
    }
    pub(super) fn visible(&self) -> usize {
        self.visible
    }
    pub(super) fn rewind(&mut self, n: usize) -> Result<()> {
        if n > self.visible {
            return Err(Error::Rewind);
        }
        self.pages.truncate(n.div_ceil(self.page_tokens));
        self.visible = n;
        Ok(())
    }
    pub(super) fn append(&mut self, k: &[f32], v: &[f32]) -> Result<()> {
        if k.len() != self.width || v.len() != self.width || self.visible >= self.context {
            return Err(Error::Metadata("KV append"));
        }
        let index = self.visible / self.page_tokens;
        let offset = mul(self.visible % self.page_tokens, self.width)?;
        if index == self.pages.len() {
            let cap = mul(
                self.page_tokens.min(self.context - self.visible),
                self.width,
            )?;
            let mut page = Page::new(self.dtype, cap)?;
            page.keys.write(k)?;
            page.values.write(v)?;
            self.pages.try_reserve(1).map_err(|_| Error::Allocation)?;
            self.pages.push(Arc::new(page));
        } else {
            let page = self
                .pages
                .get_mut(index)
                .ok_or(Error::Metadata("KV index"))?;
            if Arc::get_mut(page).is_none() {
                let mut copy = page.prefix(offset)?;
                copy.keys.write(k)?;
                copy.values.write(v)?;
                *page = Arc::new(copy);
            } else {
                let row = Arc::get_mut(page).expect("unique page");
                row.keys.truncate(offset);
                row.values.truncate(offset);
                // This path only mutates a private draft session. Caller
                // never publishes partially written cache after an error.
                row.keys.write(k)?;
                row.values.write(v)?;
            }
        }
        self.visible += 1;
        Ok(())
    }
    pub(super) fn scalar(&self, position: usize, channel: usize, key: bool) -> f32 {
        debug_assert!(position < self.visible && channel < self.width);
        let page = &self.pages[position / self.page_tokens];
        let idx = (position % self.page_tokens) * self.width + channel;
        if key {
            page.keys.at(idx)
        } else {
            page.values.at(idx)
        }
    }
    pub(super) fn charge_pages(
        &self,
        ledger: &mut std::collections::BTreeMap<usize, usize>,
    ) -> Result<()> {
        for page in &self.pages {
            ledger
                .entry(Arc::as_ptr(page) as usize)
                .or_insert(page.bytes()?);
        }
        Ok(())
    }
    pub(super) fn report(&self) -> Result<CacheReport> {
        let mut backing_bytes = 0;
        let mut shared_pages = 0;
        for p in &self.pages {
            backing_bytes = add(backing_bytes, p.bytes()?)?;
            shared_pages += usize::from(Arc::strong_count(p) > 1);
        }
        Ok(CacheReport {
            dtype: self.dtype,
            width: self.width,
            logical_payload: mul(mul(mul(self.width, self.visible)?, 2)?, self.dtype.bytes())?,
            backing_bytes,
            pages: self.pages.len(),
            shared_pages,
        })
    }
}
