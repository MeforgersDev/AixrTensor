use crate::{reserved, shape_err, Error, Result};
use aixr_core::Layout;
use std::sync::Arc;
pub(crate) mod private {
    pub trait Sealed {}
}
/// Storage scalar types are sealed to the supported native integer and Boolean types.
pub trait Element:
    private::Sealed + Copy + Send + Sync + std::fmt::Debug + PartialEq + 'static
{
}
macro_rules! elem{($($t:ty),*)=>{$(impl private::Sealed for $t{} impl Element for $t{})*};}
elem!(i8, i16, i32, i64, u8, u16, u32, u64, bool);

/// Read-only typed storage shared between validated nonnegative-stride views.
#[derive(Debug, Clone)]
pub struct TypedTensor<T: Element> {
    pub(crate) storage: Arc<Vec<T>>,
    pub(crate) layout: Layout,
}
impl<T: Element> TypedTensor<T> {
    /// Encode explicit integer indices with this [off,on] payload.
    pub fn one_hot(
        &self,
        indices: &[i64],
        shape: &[usize],
        depth: usize,
        axis: usize,
        max_elements: usize,
    ) -> Result<Self> {
        if self.shape() != [2] {
            return Err(shape_err("one-hot values require [off,on]"));
        }
        let v = self.to_vec()?;
        let (out, s) =
            aixr_core::ops::one_hot_values(indices, shape, depth, axis, v[0], v[1], max_elements)?;
        Self::from_vec(out, &s)
    }

    /// Retain the requested triangle in each trailing matrix and assign the
    /// explicit fill value to excluded positions. No dtype conversion occurs.
    pub fn triangular(&self, diagonal: i64, upper: bool, fill: T) -> Result<Self> {
        let mut data = self.to_vec()?;
        aixr_core::ops::triangular_mask_in_place(&mut data, self.shape(), diagonal, upper, fill)?;
        Self::from_vec(data, self.shape())
    }

    pub fn from_vec(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        let layout = Layout::contiguous(shape)?;
        if data.len() != layout.numel() {
            return Err(shape_err("typed tensor storage length differs from shape"));
        }
        Ok(Self {
            storage: Arc::new(data),
            layout,
        })
    }
    pub fn full(shape: &[usize], value: T) -> Result<Self> {
        Self::from_vec(crate::filled(Layout::checked_numel(shape)?, value)?, shape)
    }
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn shares_storage(&self, b: &Self) -> bool {
        Arc::ptr_eq(&self.storage, &b.storage)
    }
    pub fn storage_bytes(&self) -> Result<usize> {
        self.storage
            .len()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(Error::Overflow)
    }
    /// Borrow the logical contiguous range without allocating. Non-contiguous
    /// views require explicit materialization.
    pub fn as_slice(&self) -> Option<&[T]> {
        if !self.layout.is_contiguous() {
            return None;
        }
        let start = self.layout.offset();
        self.storage.get(start..start.checked_add(self.numel())?)
    }
    pub fn to_vec(&self) -> Result<Vec<T>> {
        let mut v = reserved(self.numel())?;
        v.extend(self.layout.logical_offsets().map(|i| self.storage[i]));
        Ok(v)
    }
    pub fn get(&self, indices: &[usize]) -> Result<T> {
        Ok(self.storage[self.layout.index_offset(indices)?])
    }
    pub fn get_linear(&self, i: usize) -> Result<T> {
        Ok(self.storage[self.layout.linear_offset(i)?])
    }
    fn view(&self, shape: &[usize], strides: &[usize], offset: usize) -> Result<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: Layout::new(shape, strides, offset, self.storage.len())?,
        })
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        if axes.len() != self.rank() {
            return Err(shape_err("permutation rank differs"));
        }
        let mut seen = vec![false; axes.len()];
        let mut shape = Vec::with_capacity(axes.len());
        let mut strides = Vec::with_capacity(axes.len());
        for &a in axes {
            if a >= axes.len() || seen[a] {
                return Err(shape_err("invalid permutation"));
            }
            seen[a] = true;
            shape.push(self.shape()[a]);
            strides.push(self.layout.strides()[a]);
        }
        self.view(&shape, &strides, self.layout.offset())
    }
    pub fn broadcast_to(&self, target: &[usize]) -> Result<Self> {
        Layout::checked_numel(target)?;
        if target.len() < self.rank() {
            return Err(shape_err("broadcast cannot reduce rank"));
        }
        let delta = target.len() - self.rank();
        let mut strides = vec![0; target.len()];
        for i in 0..self.rank() {
            let old = self.shape()[i];
            let new = target[delta + i];
            if old == new {
                strides[delta + i] = self.layout.strides()[i];
            } else if old != 1 {
                return Err(shape_err("incompatible broadcast dimension"));
            }
        }
        self.view(target, &strides, self.layout.offset())
    }
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        if axis >= self.rank() || step == 0 || start > end || end > self.shape()[axis] {
            return Err(Error::Bounds("invalid typed slice".into()));
        }
        let mut shape = self.shape().to_vec();
        let mut strides = self.layout.strides().to_vec();
        shape[axis] = (end - start).div_ceil(step);
        // Empty view performs no addressing; preserve existing validated offset.
        if shape.contains(&0) {
            return self.view(&shape, &strides, self.layout.offset());
        }
        let offset = start
            .checked_mul(strides[axis])
            .and_then(|v| v.checked_add(self.layout.offset()))
            .ok_or(Error::Overflow)?;
        strides[axis] = strides[axis].checked_mul(step).ok_or(Error::Overflow)?;
        self.view(&shape, &strides, offset)
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let layout = Layout::contiguous(shape)?;
        if layout.numel() != self.numel() {
            return Err(shape_err("reshape changes element count"));
        }
        if self.layout.is_contiguous() {
            self.view(shape, layout.strides(), self.layout.offset())
        } else {
            Self::from_vec(self.to_vec()?, shape)
        }
    }
}
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut shape = vec![1; n];
    for i in 0..n {
        let x = if i < n - a.len() {
            1
        } else {
            a[i - (n - a.len())]
        };
        let y = if i < n - b.len() {
            1
        } else {
            b[i - (n - b.len())]
        };
        shape[i] = if x == y {
            x
        } else if x == 1 {
            y
        } else if y == 1 {
            x
        } else {
            return Err(shape_err("incompatible broadcast shapes"));
        };
    }
    Layout::checked_numel(&shape)?;
    Ok(shape)
}
