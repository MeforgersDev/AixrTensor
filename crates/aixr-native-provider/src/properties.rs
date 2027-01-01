//! Optional V1 factory-scoped property extension, independent of kernel ABI.
use super::{size, status, Error, Factory, Lease, Result};
use libloading::Library;
use std::{collections::BTreeSet, ffi::c_void, sync::atomic::Ordering};
const ABI: u32 = 1;
const MAX: usize = 64;
const SCOPE_FACTORY: u32 = 1;
const READ_WRITE: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct Descriptor {
    size: u32,
    id: u32,
    kind: u32,
    scope: u32,
    flags: u32,
    reserved: u32,
    minimum: u64,
    maximum: u64,
    value: u64,
    name: [u8; 64],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Change {
    size: u32,
    id: u32,
    kind: u32,
    reserved: u32,
    value: u64,
}
type Describe = unsafe extern "C" fn(*mut c_void, u32, *mut Descriptor) -> i32;
type Apply = unsafe extern "C" fn(*mut c_void, *const Change, u32) -> i32;
#[repr(C)]
#[derive(Clone, Copy)]
struct Table {
    size: u32,
    abi: u32,
    count: u32,
    reserved: u32,
    describe: Option<Describe>,
    apply: Option<Apply>,
}
type Get = unsafe extern "C" fn(u32, u32) -> *const Table;
#[derive(Clone, Copy)]
pub(super) struct Extension {
    count: u32,
    describe: Describe,
    apply: Apply,
}
impl Extension {
    /// Optional symbol, same trusted library lifetime as main factory.
    pub(super) unsafe fn load(lib: &Library) -> Result<Option<Self>> {
        let Ok(get) = (unsafe { lib.get::<Get>(b"aixr_provider_get_properties_v1\0") }) else {
            return Ok(None);
        };
        let raw = unsafe { get(ABI, size::<Table>()) };
        if raw.is_null() {
            return Err(Error::Invalid("property extension negotiation"));
        }
        let prefix = raw.cast::<u32>();
        if unsafe { *prefix } != size::<Table>() || unsafe { *prefix.add(1) } != ABI {
            return Err(Error::Invalid("property extension table"));
        }
        let t = unsafe { *raw };
        if t.count == 0 || t.count as usize > MAX || t.reserved != 0 {
            return Err(Error::Invalid("property extension count/reserved"));
        }
        Ok(Some(Self {
            count: t.count,
            describe: t
                .describe
                .ok_or(Error::Invalid("property describe callback"))?,
            apply: t.apply.ok_or(Error::Invalid("property apply callback"))?,
        }))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyValue {
    Count(u64),
    Flag(bool),
}
impl PropertyValue {
    fn decode(kind: u32, raw: u64) -> Result<Self> {
        match (kind, raw) {
            (1, v) => Ok(Self::Count(v)),
            (2, 0) => Ok(Self::Flag(false)),
            (2, 1) => Ok(Self::Flag(true)),
            _ => Err(Error::Invalid("property type/value")),
        }
    }
    fn encode(self) -> (u32, u64) {
        match self {
            Self::Count(v) => (1, v),
            Self::Flag(v) => (2, u64::from(v)),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyScope {
    Factory,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertyDescriptor {
    pub id: u32,
    pub name: String,
    pub mutable: bool,
    pub scope: PropertyScope,
    pub minimum: PropertyValue,
    pub maximum: PropertyValue,
    pub value: PropertyValue,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertySnapshot {
    pub generation: u64,
    /// All extension properties are scoped to this native factory lease.
    pub descriptors: Vec<PropertyDescriptor>,
}
pub(super) fn describe(factory: &Factory) -> Result<Vec<PropertyDescriptor>> {
    let Some(api) = factory.properties else {
        return Ok(vec![]);
    };
    let mut ids = BTreeSet::new();
    let mut names = BTreeSet::new();
    let mut out = Vec::new();
    for index in 0..api.count {
        let mut d = Descriptor {
            size: size::<Descriptor>(),
            id: 0,
            kind: 0,
            scope: 0,
            flags: 0,
            reserved: 0,
            minimum: 0,
            maximum: 0,
            value: 0,
            name: [0; 64],
        };
        status(unsafe { (api.describe)(factory.ptr, index, &mut d) })?;
        let n = d
            .name
            .iter()
            .position(|b| *b == 0)
            .ok_or(Error::Invalid("property name"))?;
        if d.size != size::<Descriptor>()
            || d.id == 0
            || !ids.insert(d.id)
            || d.scope != SCOPE_FACTORY
            || d.flags & !READ_WRITE != 0
            || d.reserved != 0
            || d.minimum > d.maximum
            || d.value < d.minimum
            || d.value > d.maximum
            || n == 0
            || d.name[n..].iter().any(|b| *b != 0)
            || !d.name[..n]
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(b))
        {
            return Err(Error::Invalid("property descriptor"));
        }
        let name = std::str::from_utf8(&d.name[..n])
            .map_err(|_| Error::Invalid("property name"))?
            .to_owned();
        if !names.insert(name.clone()) {
            return Err(Error::Invalid("duplicate property name"));
        }
        out.push(PropertyDescriptor {
            id: d.id,
            name,
            mutable: d.flags == READ_WRITE,
            scope: PropertyScope::Factory,
            minimum: PropertyValue::decode(d.kind, d.minimum)?,
            maximum: PropertyValue::decode(d.kind, d.maximum)?,
            value: PropertyValue::decode(d.kind, d.value)?,
        });
    }
    out.sort_by_key(|d| d.id);
    Ok(out)
}
impl Lease {
    /// Separate revision of factory configuration; monotonic for the lease.
    pub fn property_generation(&self) -> u64 {
        self.0.property_generation.load(Ordering::Acquire)
    }
    /// Old kernel-only providers return an empty property list.
    pub fn properties(&self) -> Result<PropertySnapshot> {
        if !self.is_active() {
            return Err(Error::Stale);
        }
        let f = self.0.factory.try_lock().map_err(|_| Error::Busy)?;
        if !self.is_active() {
            return Err(Error::Stale);
        }
        let descriptors = describe(&f)?;
        if !self.is_active() {
            return Err(Error::Stale);
        }
        Ok(PropertySnapshot {
            generation: self.property_generation(),
            descriptors,
        })
    }
    /// CAS batch update. Host validates every field before calling native
    /// apply; callback's contract is all-or-nothing. A provider violating its
    /// declaration is quarantined rather than returning fabricated success.
    /// A stale/in-flight compiled graph cannot publish mixed-generation output.
    pub fn update_properties(
        &self,
        expected: u64,
        changes: &[(u32, PropertyValue)],
    ) -> Result<PropertySnapshot> {
        if !self.is_active() {
            return Err(Error::Stale);
        }
        let f = self.0.factory.try_lock().map_err(|_| Error::Busy)?;
        if !self.is_active() || expected != self.property_generation() {
            return Err(Error::Stale);
        }
        let api = f.properties.ok_or(Error::Unsupported)?;
        let next = expected
            .checked_add(1)
            .ok_or(Error::Invalid("property generation overflow"))?;
        if changes.is_empty() || changes.len() > MAX {
            return Err(Error::Invalid("property batch length"));
        }
        let before = describe(&f)?;
        let mut after = before.clone();
        let mut native = Vec::new();
        let mut seen = BTreeSet::new();
        for &(id, value) in changes {
            let p = after
                .iter_mut()
                .find(|p| p.id == id)
                .ok_or(Error::Invalid("unknown property"))?;
            let (kind, raw) = value.encode();
            let (expected_kind, min) = p.minimum.encode();
            let (_, max) = p.maximum.encode();
            if !seen.insert(id) || !p.mutable || kind != expected_kind || raw < min || raw > max {
                return Err(Error::Invalid("property update contract"));
            }
            p.value = value;
            native.push(Change {
                size: size::<Change>(),
                id,
                kind,
                reserved: 0,
                value: raw,
            });
        }
        let rc = status(unsafe { (api.apply)(f.ptr, native.as_ptr(), native.len() as u32) });
        let observed = describe(&f);
        let expected_state = if rc.is_ok() { &after } else { &before };
        if observed.as_ref().ok() != Some(expected_state) {
            self.0.active.store(false, Ordering::Release);
            return Err(Error::Invalid("provider violated atomic property contract"));
        }
        rc?;
        self.0.property_generation.store(next, Ordering::Release);
        if !self.is_active() {
            return Err(Error::Stale);
        }
        Ok(PropertySnapshot {
            generation: next,
            descriptors: after,
        })
    }
}
