use crate::math::narrow;
use crate::{arg, reserved, Int, OverflowPolicy, Result, TypedTensor};
use aixr_core::{DType, Tensor};
impl<T: Int> TypedTensor<T> {
    pub fn cast<U: Int>(&self, policy: OverflowPolicy) -> Result<TypedTensor<U>> {
        let mut out = reserved(self.numel())?;
        for i in self.layout.logical_offsets() {
            out.push(narrow(self.storage[i].widen(), policy)?);
        }
        TypedTensor::from_vec(out, self.shape())
    }
    /// Nonzero integer becomes true (explicit truthiness operation).
    pub fn truthy(&self) -> Result<TypedTensor<bool>> {
        let mut out = reserved(self.numel())?;
        out.extend(
            self.layout
                .logical_offsets()
                .map(|i| self.storage[i].widen() != 0),
        );
        TypedTensor::from_vec(out, self.shape())
    }
    /// Exact integer-to-float conversion; rejects loss of integer precision.
    pub fn to_float_exact(&self, dtype: DType) -> Result<Tensor> {
        match dtype {
            DType::F32 => {
                let mut data = reserved(self.numel())?;
                for i in self.layout.logical_offsets() {
                    let x = self.storage[i].widen();
                    let y = x as f32;
                    if y as i128 != x {
                        return Err(arg("integer not exactly representable as F32"));
                    }
                    data.push(y);
                }
                Tensor::from_f32(data, self.shape())
            }
            DType::F64 => {
                let mut data = reserved(self.numel())?;
                for i in self.layout.logical_offsets() {
                    let x = self.storage[i].widen();
                    let y = x as f64;
                    if y as i128 != x {
                        return Err(arg("integer not exactly representable as F64"));
                    }
                    data.push(y);
                }
                Tensor::from_f64(data, self.shape())
            }
        }
    }
    /// Reject nonfinite, fractional or out-of-range values, never round or saturate.
    pub fn from_float_exact(t: &Tensor) -> Result<Self> {
        let mut out = reserved(t.numel())?;
        for i in 0..t.numel() {
            let x = t.get_linear_f64(i)?;
            if !x.is_finite() || x.fract() != 0. || x < T::MIN as f64 || x >= (T::MAX + 1) as f64 {
                return Err(arg("float is not an in-range exact integer"));
            }
            out.push(narrow(x as i128, OverflowPolicy::Checked)?);
        }
        Self::from_vec(out, t.shape())
    }
}
impl TypedTensor<bool> {
    pub fn to_integer<U: Int>(&self) -> Result<TypedTensor<U>> {
        let mut out = reserved(self.numel())?;
        out.extend(
            self.layout
                .logical_offsets()
                .map(|i| U::truncate(i128::from(self.storage[i]))),
        );
        TypedTensor::from_vec(out, self.shape())
    }
}
