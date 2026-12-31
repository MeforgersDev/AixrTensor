use crate::pool::{AllocationId, BufferPool, PoolInner, Request};
use crate::{range, Error, Result};
use std::ops::Deref;
use std::sync::{Arc, Weak};

#[derive(Debug)]
pub(crate) struct BufferInner {
    pub id: AllocationId,
    pub pool_id: u64,
    pub pool: Weak<PoolInner>,
    pub bytes: Vec<u8>,
    pub start: usize,
    pub len: usize,
    pub alignment: usize,
}
impl BufferInner {
    pub fn slice(&self) -> &[u8] {
        &self.bytes[self.start..self.start + self.len]
    }
    pub fn slice_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[self.start..self.start + self.len]
    }
}
impl Drop for BufferInner {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.upgrade() {
            pool.reclaim(self.id, std::mem::take(&mut self.bytes));
        }
    }
}
/// Shared immutable reads; mutation requires exclusive access and performs
/// a real copy-on-write if another handle, view, or incomplete event retains data.
#[derive(Debug)]
pub struct Buffer {
    pub(crate) inner: Arc<BufferInner>,
}
impl Clone for Buffer {
    fn clone(&self) -> Self {
        if let Some(pool) = self.inner.pool.upgrade() {
            pool.add_handle(self.inner.id);
        }
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(pool) = self.inner.pool.upgrade() {
            pool.drop_handle(self.inner.id);
        }
        // Arc is dropped after this body; its final drop returns storage to pool.
    }
}
impl Buffer {
    pub fn id(&self) -> AllocationId {
        self.inner.id
    }
    pub fn pool_id(&self) -> u64 {
        self.inner.pool_id
    }
    pub fn len(&self) -> usize {
        self.inner.len
    }
    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }
    pub fn capacity_bytes(&self) -> usize {
        self.inner.bytes.capacity()
    }
    pub fn alignment(&self) -> usize {
        self.inner.alignment
    }
    /// Host pointer alignment is guaranteed for non-empty buffers.
    /// Empty buffers have no dereferenceable address.
    pub fn as_slice(&self) -> &[u8] {
        self.inner.slice()
    }
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
    }
    pub fn shares_storage_with(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &rhs.inner)
    }
    pub fn read(&self, offset: usize, len: usize) -> Result<&[u8]> {
        Ok(&self.as_slice()[range(offset, len, self.len())?])
    }
    pub fn view(&self, offset: usize, len: usize) -> Result<ReadView> {
        let r = range(offset, len, self.len())?;
        Ok(ReadView {
            buffer: self.clone(),
            offset: r.start,
            len: r.len(),
        })
    }
    /// Return solely mutable storage, retaining the original on budget/allocation failure.
    pub fn try_make_mut(&mut self) -> Result<&mut [u8]> {
        if !self.is_unique() {
            let pool = BufferPool {
                inner: self.inner.pool.upgrade().ok_or(Error::PoolClosed)?,
            };
            let mut new = pool.allocate(Request::new(self.len(), self.alignment()))?;
            Arc::get_mut(&mut new.inner)
                .ok_or(Error::InternalInvariant("new allocation not unique"))?
                .slice_mut()
                .copy_from_slice(self.as_slice());
            *self = new; // old references/event ownership remain unchanged.
        }
        Ok(Arc::get_mut(&mut self.inner)
            .ok_or(Error::InternalInvariant("exclusive handle not unique"))?
            .slice_mut())
    }
    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        let r = range(offset, bytes.len(), self.len())?;
        if r.is_empty() {
            return Ok(());
        }
        self.try_make_mut()?[r].copy_from_slice(bytes);
        Ok(())
    }
    pub fn fill(&mut self, value: u8) -> Result<()> {
        if !self.is_empty() {
            self.try_make_mut()?.fill(value);
        }
        Ok(())
    }
    pub fn copy_within(
        &mut self,
        source_offset: usize,
        len: usize,
        destination_offset: usize,
    ) -> Result<()> {
        let from = range(source_offset, len, self.len())?;
        range(destination_offset, len, self.len())?;
        if len == 0 || source_offset == destination_offset {
            return Ok(());
        }
        self.try_make_mut()?.copy_within(from, destination_offset);
        Ok(())
    }
    pub fn copy_from_buffer(
        &mut self,
        destination_offset: usize,
        source: &Buffer,
        source_offset: usize,
        len: usize,
    ) -> Result<()> {
        self.write(destination_offset, source.read(source_offset, len)?)
    }
}
impl Deref for Buffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Immutable views own a strong external handle. Nested slicing remains checked,
/// shares backing storage and is charged only once.
#[derive(Debug, Clone)]
pub struct ReadView {
    buffer: Buffer,
    offset: usize,
    len: usize,
}
impl ReadView {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn storage_id(&self) -> AllocationId {
        self.buffer.id()
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.buffer.as_slice()[self.offset..self.offset + self.len]
    }
    pub fn subview(&self, offset: usize, len: usize) -> Result<Self> {
        range(offset, len, self.len)?;
        let offset = self
            .offset
            .checked_add(offset)
            .ok_or(Error::ArithmeticOverflow)?;
        Ok(Self {
            buffer: self.buffer.clone(),
            offset,
            len,
        })
    }
}
impl Deref for ReadView {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}
