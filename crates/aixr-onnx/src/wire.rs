//! Strict non-recursive protobuf wire decoder. Only explicit schema parsers
//! descend into known messages, so arbitrary attacker-controlled nesting
//! cannot increase stack depth.
use crate::{invalid, Result};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Wire<'a> {
    Var(u64),
    F64([u8; 8]),
    Bytes(&'a [u8]),
    F32([u8; 4]),
}

pub(crate) struct Reader<'a> {
    rest: &'a [u8],
}
impl<'a> Reader<'a> {
    pub(crate) fn new(rest: &'a [u8]) -> Self {
        Self { rest }
    }
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.rest.len() {
            return Err(invalid("truncated protobuf payload"));
        }
        let (head, tail) = self.rest.split_at(n);
        self.rest = tail;
        Ok(head)
    }
    pub(crate) fn var(&mut self) -> Result<u64> {
        let mut out = 0u64;
        for shift in (0..=63).step_by(7) {
            let byte = self.take(1)?[0];
            if shift == 63 && byte > 1 {
                return Err(invalid("protobuf varint overflow"));
            }
            out |= u64::from(byte & 127) << shift;
            if byte < 128 {
                return Ok(out);
            }
        }
        Err(invalid("protobuf varint exceeds ten bytes"))
    }
    pub(crate) fn next(&mut self) -> Result<Option<(u32, Wire<'a>)>> {
        if self.rest.is_empty() {
            return Ok(None);
        }
        let key = self.var()?;
        if key >> 3 == 0 || key >> 3 > 0x1fff_ffff {
            return Err(invalid("invalid protobuf field number"));
        }
        let field = match key & 7 {
            0 => Wire::Var(self.var()?),
            1 => Wire::F64(self.take(8)?.try_into().unwrap()),
            2 => {
                let len = usize::try_from(self.var()?)
                    .map_err(|_| invalid("protobuf length overflow"))?;
                Wire::Bytes(self.take(len)?)
            }
            5 => Wire::F32(self.take(4)?.try_into().unwrap()),
            _ => return Err(invalid("unsupported protobuf wire type")),
        };
        Ok(Some(((key >> 3) as u32, field)))
    }
}
impl<'a> Wire<'a> {
    pub(crate) fn bytes(self) -> Result<&'a [u8]> {
        match self {
            Self::Bytes(b) => Ok(b),
            _ => Err(invalid("expected length-delimited field")),
        }
    }
    pub(crate) fn integer(self) -> Result<i64> {
        match self {
            Self::Var(v) => Ok(v as i64),
            _ => Err(invalid("expected integer field")),
        }
    }
    pub(crate) fn text(self) -> Result<&'a str> {
        std::str::from_utf8(self.bytes()?).map_err(|_| invalid("invalid UTF-8"))
    }
    pub(crate) fn ints(self, dest: &mut Vec<i64>, max: usize) -> Result<()> {
        match self {
            Self::Var(v) => push(dest, v as i64, max),
            Self::Bytes(b) => {
                let mut r = Reader::new(b);
                while !r.rest.is_empty() {
                    push(dest, r.var()? as i64, max)?;
                }
                Ok(())
            }
            _ => Err(invalid("expected packed/unpacked integers")),
        }
    }
    pub(crate) fn floats(self, dest: &mut Vec<f64>, width: usize, max: usize) -> Result<()> {
        match (self, width) {
            (Self::F32(v), 4) => push(dest, f64::from(f32::from_le_bytes(v)), max),
            (Self::F64(v), 8) => push(dest, f64::from_le_bytes(v), max),
            (Self::Bytes(b), 4 | 8) => {
                if b.len() % width != 0 {
                    return Err(invalid("misaligned floating-point data"));
                }
                for chunk in b.chunks_exact(width) {
                    let value = if width == 4 {
                        f64::from(f32::from_le_bytes(chunk.try_into().unwrap()))
                    } else {
                        f64::from_le_bytes(chunk.try_into().unwrap())
                    };
                    push(dest, value, max)?;
                }
                Ok(())
            }
            _ => Err(invalid("incorrect floating-point wire type")),
        }
    }
}
pub(crate) fn push<T>(v: &mut Vec<T>, value: T, max: usize) -> Result<()> {
    if v.len() >= max {
        return Err(invalid("protobuf repeated-field limit exceeded"));
    }
    v.push(value);
    Ok(())
}
pub(crate) fn once<T>(v: &mut Option<T>, value: T) -> Result<()> {
    if v.is_some() {
        return Err(invalid("duplicate singular protobuf field"));
    }
    *v = Some(value);
    Ok(())
}
pub(crate) fn required<T>(v: Option<T>, field: &str) -> Result<T> {
    v.ok_or_else(|| invalid(format!("missing {field}")))
}
