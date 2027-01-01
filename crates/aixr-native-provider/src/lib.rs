//! Explicitly trusted native provider registry. Only host CPU dense F32 and I32
//! are admitted by this ABI revision. No dynamic library auto-discovery.
//! All plugin calls execute synchronously with caller-owned buffers, under
//! an exclusive factory lock. Foreign native code is trusted, not sandboxed.
#![deny(unsafe_op_in_unsafe_fn)]
use libloading::Library;
mod properties;
pub use properties::{PropertyDescriptor, PropertyScope, PropertySnapshot, PropertyValue};
use std::{
    collections::BTreeMap,
    ffi::c_void,
    fmt,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
};
type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Load(String),
    Duplicate,
    Stale,
    Unsupported,
    Cancelled,
    Busy,
    Plugin(i32),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
const ABI: u32 = 1;
const HOST: u32 = 1;
const DENSE: u32 = 1;
const MAX_RANK: usize = 8;
const MAX_ELEMENTS: u64 = 16_777_216;
static REGISTRY_IDS: AtomicU64 = AtomicU64::new(1);
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32 = 1,
    I32 = 2,
}
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add = 1,
    Mul = 2,
    Relu = 3,
    Matmul = 4,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct TensorDesc {
    size: u32,
    dtype: u32,
    device: u32,
    layout: u32,
    rank: u32,
    reserved: u32,
    dims: [u64; 8],
    elements: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Query {
    size: u32,
    operation: u32,
    input_count: u32,
    reserved: u32,
    inputs: [TensorDesc; 2],
    output: TensorDesc,
}
type Cancel = unsafe extern "C" fn(*mut c_void) -> i32;
#[repr(C)]
struct Call {
    size: u32,
    reserved: u32,
    query: *const Query,
    inputs: [*const c_void; 2],
    output: *mut c_void,
    input_bytes: [u64; 2],
    output_bytes: u64,
    cancelled: Option<Cancel>,
    cancel_context: *mut c_void,
}
type Create = unsafe extern "C" fn() -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type QueryFn = unsafe extern "C" fn(*mut c_void, *const Query) -> i32;
type Execute = unsafe extern "C" fn(*mut c_void, *const Call) -> i32;
#[repr(C)]
#[derive(Clone, Copy)]
struct Api {
    size: u32,
    abi: u32,
    device: u32,
    layout: u32,
    dtype_mask: u64,
    op_mask: u64,
    max_elements: u64,
    max_rank: u32,
    reserved: u32,
    identity: [u8; 64],
    create: Option<Create>,
    destroy: Option<Destroy>,
    query: Option<QueryFn>,
    execute: Option<Execute>,
}
type GetApi = unsafe extern "C" fn(u32, u32) -> *const Api;
fn size<T>() -> u32 {
    std::mem::size_of::<T>() as u32
}
#[derive(Debug, Clone, PartialEq)]
pub enum Values {
    F32(Vec<f32>),
    I32(Vec<i32>),
}
impl Values {
    fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::I32(_) => DType::I32,
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::F32(x) => x.len(),
            Self::I32(x) => x.len(),
        }
    }
    fn ptr(&self) -> *const c_void {
        match self {
            Self::F32(x) => x.as_ptr().cast(),
            Self::I32(x) => x.as_ptr().cast(),
        }
    }
    fn mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::F32(x) => x.as_mut_ptr().cast(),
            Self::I32(x) => x.as_mut_ptr().cast(),
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    values: Values,
}
fn desc(dtype: DType, shape: &[usize]) -> Result<TensorDesc> {
    if shape.len() > MAX_RANK || shape.iter().any(|x| *x as u64 > MAX_ELEMENTS) {
        return Err(Error::Invalid("shape limits"));
    }
    let n = shape.iter().try_fold(1u64, |n, d| {
        n.checked_mul(*d as u64)
            .ok_or(Error::Invalid("shape overflow"))
    })?;
    if n > MAX_ELEMENTS {
        return Err(Error::Invalid("element limit"));
    }
    let mut dims = [0; 8];
    for (d, s) in dims.iter_mut().zip(shape) {
        *d = *s as u64;
    }
    Ok(TensorDesc {
        size: size::<TensorDesc>(),
        dtype: dtype as u32,
        device: HOST,
        layout: DENSE,
        rank: shape.len() as u32,
        reserved: 0,
        dims,
        elements: n,
    })
}
impl Tensor {
    pub fn new(shape: Vec<usize>, values: Values) -> Result<Self> {
        if desc(values.dtype(), &shape)?.elements != values.len() as u64 {
            return Err(Error::Invalid("payload length"));
        }
        Ok(Self { shape, values })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn values(&self) -> &Values {
        &self.values
    }
    pub fn into_values(self) -> Values {
        self.values
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    pub identity: String,
    pub dtype_mask: u64,
    pub op_mask: u64,
    pub max_rank: u32,
    pub max_elements: u64,
}
struct Factory {
    ptr: *mut c_void,
    destroy: Destroy,
    query: QueryFn,
    execute: Execute,
    properties: Option<properties::Extension>,
}
// Native plugin contract requires factory state safe to move between threads;
// calls and destruction are serialized and no pointer escapes host ownership.
unsafe impl Send for Factory {}
impl Drop for Factory {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.ptr) }
    }
}
struct Entry {
    caps: Capabilities,
    factory: Mutex<Factory>,
    active: AtomicBool,
    generation: u64,
    property_generation: AtomicU64,
    registry: u64,
    // Declared after factory: destroy must run before library unload.
    _library: Library,
}
#[derive(Clone)]
pub struct Lease(Arc<Entry>);
impl Lease {
    pub fn capabilities(&self) -> &Capabilities {
        &self.0.caps
    }
    pub fn generation(&self) -> u64 {
        self.0.generation
    }
    pub fn is_active(&self) -> bool {
        self.0.active.load(Ordering::Acquire)
    }
}
pub struct Registry {
    id: u64,
    next: u64,
    entries: BTreeMap<String, Arc<Entry>>,
}
impl Registry {
    pub fn new() -> Self {
        let id = REGISTRY_IDS
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .expect("registry ID exhausted");
        Self {
            id,
            next: 1,
            entries: BTreeMap::new(),
        }
    }
    /// # Safety
    /// Caller explicitly trusts this exact native library and its dependencies
    /// (constructors, exported function pointers and ABI callback behavior).
    /// Loading native code cannot be made safe for untrusted modules.
    pub unsafe fn register_trusted(&mut self, path: &Path) -> Result<Lease> {
        if !path.is_absolute() || !path.is_file() {
            return Err(Error::Invalid("explicit absolute library file required"));
        }
        let canonical = path
            .canonicalize()
            .map_err(|e| Error::Load(e.to_string()))?;
        let lib = unsafe { Library::new(canonical) }.map_err(|e| Error::Load(e.to_string()))?;
        let get = unsafe { lib.get::<GetApi>(b"aixr_provider_get_api_v1\0") }
            .map_err(|e| Error::Load(e.to_string()))?;
        let raw = unsafe { get(ABI, size::<Api>()) };
        if raw.is_null() {
            return Err(Error::Invalid("negotiation rejected"));
        }
        // Read only size/version prefix until checked. Plugin promises valid
        // aligned table pointer and at least prefix length on non-null result.
        let prefix = raw.cast::<u32>();
        if unsafe { *prefix } != size::<Api>() || unsafe { *prefix.add(1) } != ABI {
            return Err(Error::Invalid("ABI table"));
        }
        let api = unsafe { *raw };
        if api.device != HOST
            || api.layout != DENSE
            || api.reserved != 0
            || api.max_rank as usize > MAX_RANK
            || api.max_elements == 0
            || api.max_elements > MAX_ELEMENTS
            || api.dtype_mask == 0
            || api.dtype_mask & !6 != 0
            || api.op_mask == 0
            || api.op_mask & !30 != 0
        {
            return Err(Error::Invalid("capability manifest"));
        }
        let n = api
            .identity
            .iter()
            .position(|b| *b == 0)
            .ok_or(Error::Invalid("identity terminator"))?;
        if n == 0
            || !api.identity[..n]
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(b))
            || api.identity[n..].iter().any(|b| *b != 0)
        {
            return Err(Error::Invalid("identity"));
        }
        let identity = std::str::from_utf8(&api.identity[..n])
            .map_err(|_| Error::Invalid("identity"))?
            .to_owned();
        if self.entries.contains_key(&identity) {
            return Err(Error::Duplicate);
        }
        let create = api.create.ok_or(Error::Invalid("create callback"))?;
        let destroy = api.destroy.ok_or(Error::Invalid("destroy callback"))?;
        let query = api.query.ok_or(Error::Invalid("query callback"))?;
        let execute = api.execute.ok_or(Error::Invalid("execute callback"))?;
        let extension = unsafe { properties::Extension::load(&lib)? };
        let generation = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or(Error::Invalid("generation exhausted"))?;
        let ptr = unsafe { create() };
        if ptr.is_null() {
            return Err(Error::Plugin(-1));
        }
        let factory = Factory {
            ptr,
            destroy,
            query,
            execute,
            properties: extension,
        };
        properties::describe(&factory)?;
        let entry = Arc::new(Entry {
            caps: Capabilities {
                identity: identity.clone(),
                dtype_mask: api.dtype_mask,
                op_mask: api.op_mask,
                max_rank: api.max_rank,
                max_elements: api.max_elements,
            },
            factory: Mutex::new(factory),
            active: AtomicBool::new(true),
            generation,
            property_generation: AtomicU64::new(0),
            registry: self.id,
            _library: lib,
        });
        self.entries.insert(identity, entry.clone());
        Ok(Lease(entry))
    }
    pub fn release(&mut self, lease: &Lease) -> Result<()> {
        if self.id != lease.0.registry
            || !self
                .entries
                .get(&lease.0.caps.identity)
                .is_some_and(|x| Arc::ptr_eq(x, &lease.0))
        {
            return Err(Error::Stale);
        }
        lease.0.active.store(false, Ordering::Release);
        self.entries.remove(&lease.0.caps.identity);
        Ok(())
    }
}
impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}
impl Drop for Registry {
    fn drop(&mut self) {
        for e in self.entries.values() {
            e.active.store(false, Ordering::Release)
        }
    }
}
fn status(n: i32) -> Result<()> {
    match n {
        0 => Ok(()),
        1 => Err(Error::Unsupported),
        2 => Err(Error::Cancelled),
        n => Err(Error::Plugin(n)),
    }
}
unsafe extern "C" fn cancelled(ptr: *mut c_void) -> i32 {
    i32::from(unsafe { &*ptr.cast::<AtomicBool>() }.load(Ordering::Acquire))
}
fn plan_shapes(
    op: Op,
    dtype: DType,
    a: &[usize],
    b: Option<(DType, &[usize])>,
) -> Result<(Query, Vec<usize>)> {
    let ad = desc(dtype, a)?;
    let (bd, shape, n) = match op {
        Op::Relu => {
            if b.is_some() {
                return Err(Error::Invalid("unary arity"));
            }
            (ad, a.to_vec(), 1)
        }
        Op::Add | Op::Mul => {
            let (bdtype, b) = b.ok_or(Error::Invalid("binary arity"))?;
            if b != a || bdtype != dtype {
                return Err(Error::Invalid("binary shape/dtype"));
            }
            (desc(dtype, b)?, a.to_vec(), 2)
        }
        Op::Matmul => {
            let (bdtype, b) = b.ok_or(Error::Invalid("matmul arity"))?;
            if a.len() != 2 || b.len() != 2 || a[1] != b[0] || bdtype != dtype {
                return Err(Error::Invalid("matmul shape/dtype"));
            }
            let shape = vec![a[0], b[1]];
            let work = a[0]
                .checked_mul(a[1])
                .and_then(|x| x.checked_mul(b[1]))
                .ok_or(Error::Invalid("matmul work overflow"))?;
            if work as u64 > MAX_ELEMENTS * 16 {
                return Err(Error::Invalid("matmul work limit"));
            }
            (desc(dtype, b)?, shape, 2)
        }
    };
    Ok((
        Query {
            size: size::<Query>(),
            operation: op as u32,
            input_count: n,
            reserved: 0,
            inputs: [ad, bd],
            output: desc(dtype, &shape)?,
        },
        shape,
    ))
}
impl Lease {
    /// Native shape-only capability check; no tensor allocation or execution.
    pub fn query_shape(
        &self,
        op: Op,
        dtype: DType,
        a: &[usize],
        b: Option<(DType, &[usize])>,
    ) -> Result<Vec<usize>> {
        if !self.0.active.load(Ordering::Acquire) {
            return Err(Error::Stale);
        }
        let (q, shape) = plan_shapes(op, dtype, a, b)?;
        self.check_manifest(&q)?;
        let f = self.0.factory.try_lock().map_err(|_| Error::Busy)?;
        if !self.0.active.load(Ordering::Acquire) {
            return Err(Error::Stale);
        }
        status(unsafe { (f.query)(f.ptr, &q) })?;
        if !self.0.active.load(Ordering::Acquire) {
            return Err(Error::Stale);
        }
        Ok(shape)
    }
    fn check_manifest(&self, q: &Query) -> Result<()> {
        let cap = &self.0.caps;
        if cap.dtype_mask & (1 << q.output.dtype) == 0
            || cap.op_mask & (1 << q.operation) == 0
            || q.inputs
                .iter()
                .chain([&q.output])
                .any(|d| d.rank > cap.max_rank || d.elements > cap.max_elements)
        {
            return Err(Error::Unsupported);
        }
        Ok(())
    }
    pub fn execute(
        &self,
        op: Op,
        a: &Tensor,
        b: Option<&Tensor>,
        cancel: &AtomicBool,
    ) -> Result<Tensor> {
        if !self.0.active.load(Ordering::Acquire) {
            return Err(Error::Stale);
        }
        if cancel.load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }
        let (q, shape) = plan_shapes(
            op,
            a.values.dtype(),
            &a.shape,
            b.map(|x| (x.values.dtype(), x.shape.as_slice())),
        )?;
        self.check_manifest(&q)?;
        // No wait on concurrent call; explicit busy makes admission bounded.
        let f = self.0.factory.try_lock().map_err(|_| Error::Busy)?;
        if !self.0.active.load(Ordering::Acquire) {
            return Err(Error::Stale);
        }
        status(unsafe { (f.query)(f.ptr, &q) })?;
        if cancel.load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }
        let len = q.output.elements as usize;
        let mut out = match a.values.dtype() {
            DType::F32 => {
                let mut v = Vec::new();
                v.try_reserve_exact(len)
                    .map_err(|_| Error::Invalid("output allocation"))?;
                v.resize(len, 0.);
                Values::F32(v)
            }
            DType::I32 => {
                let mut v = Vec::new();
                v.try_reserve_exact(len)
                    .map_err(|_| Error::Invalid("output allocation"))?;
                v.resize(len, 0);
                Values::I32(v)
            }
        };
        let c = Call {
            size: size::<Call>(),
            reserved: 0,
            query: &q,
            inputs: [
                a.values.ptr(),
                b.map_or(std::ptr::null(), |t| t.values.ptr()),
            ],
            output: out.mut_ptr(),
            input_bytes: [
                q.inputs[0].elements * 4,
                b.map_or(0, |t| t.values.len() as u64 * 4),
            ],
            output_bytes: q.output.elements * 4,
            cancelled: Some(cancelled),
            cancel_context: (cancel as *const AtomicBool).cast_mut().cast(),
        };
        status(unsafe { (f.execute)(f.ptr, &c) })?;
        if cancel.load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }
        if !self.0.active.load(Ordering::Acquire) {
            return Err(Error::Stale);
        }
        Tensor::new(shape, out)
    }
}
