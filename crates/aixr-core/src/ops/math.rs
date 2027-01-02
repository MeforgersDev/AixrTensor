use super::*;

#[derive(Clone, Copy)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Equal,
    Greater,
}
impl Binary {
    fn eval<T: Float>(self, a: T, b: T) -> T {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
            Self::Div => a / b,
            Self::Max => max_value(a, b),
            Self::Min => min_value(a, b),
            Self::Equal => {
                if a == b {
                    T::ONE
                } else {
                    T::ZERO
                }
            }
            Self::Greater => {
                if a > b {
                    T::ONE
                } else {
                    T::ZERO
                }
            }
        }
    }
}
fn binary_typed<T: Float>(a: &Tensor, b: &Tensor, shape: &[usize], op: Binary) -> Result<Tensor> {
    let n = checked_numel(shape)?;
    if n == 0 {
        return T::tensor(Vec::new(), shape);
    }
    let av = T::read(a)?;
    let bv = T::read(b)?;
    let a_strides = broadcast_strides(a.shape(), shape)?;
    let b_strides = broadcast_strides(b.shape(), shape)?;
    let mut output = reserve(n)?;
    // Identical logical shapes avoid per-element index conversion.
    if a.shape() == shape && b.shape() == shape {
        output.extend(av.into_iter().zip(bv).map(|(x, y)| op.eval(x, y)));
    } else {
        for i in 0..n {
            output.push(op.eval(
                av[strided_offset(i, shape, &a_strides)],
                bv[strided_offset(i, shape, &b_strides)],
            ));
        }
    }
    T::tensor(output, shape)
}
fn binary(a: &Tensor, b: &Tensor, op: Binary) -> Result<Tensor> {
    let shape = broadcast_shape(a.shape(), b.shape())?;
    match promoted(a, b) {
        DType::F32 => binary_typed::<f32>(a, b, &shape, op),
        DType::F64 => binary_typed::<f64>(a, b, &shape, op),
    }
}
macro_rules! binary_op {
    ($name:ident, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(a: &Tensor, b: &Tensor) -> Result<Tensor> {
            binary(a, b, Binary::$variant)
        }
    };
}
binary_op!(add, Add, "Broadcast addition.");
binary_op!(sub, Sub, "Broadcast subtraction.");
binary_op!(mul, Mul, "Broadcast multiplication.");
binary_op!(
    div,
    Div,
    "Broadcast IEEE floating-point division, including zero divisors."
);
binary_op!(maximum, Max, "Broadcast maximum, propagating NaNs.");
binary_op!(minimum, Min, "Broadcast minimum, propagating NaNs.");
binary_op!(
    equal,
    Equal,
    "Broadcast ordered equality as numeric zero/one masks."
);
binary_op!(
    greater,
    Greater,
    "Broadcast ordered greater-than as numeric zero/one masks."
);

#[derive(Clone, Copy)]
enum Unary {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Relu,
    Sigmoid,
    Tanh,
    Sin,
    Cos,
    Softplus,
    PowI(i32),
    Silu,
    Clamp(f64, f64),
}
impl Unary {
    fn eval<T: Float>(self, x: T) -> T {
        match self {
            Self::Neg => -x,
            Self::Abs => x.abs(),
            Self::Exp => x.exp(),
            Self::Log => x.ln(),
            Self::Sqrt => x.sqrt(),
            Self::Relu => max_value(x, T::ZERO),
            Self::Sigmoid => stable_sigmoid(x),
            Self::Tanh => x.tanh(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Softplus => max_value(x, T::ZERO) + (-x.abs()).exp().ln_1p(),
            Self::PowI(n) => x.powi(n),
            Self::Silu => {
                if x == T::NEG_INF {
                    -T::ZERO
                } else {
                    x * stable_sigmoid(x)
                }
            }
            Self::Clamp(lo, hi) => min_value(max_value(x, T::from_f64(lo)), T::from_f64(hi)),
        }
    }
}
fn stable_sigmoid<T: Float>(x: T) -> T {
    if x >= T::ZERO {
        T::ONE / (T::ONE + (-x).exp())
    } else {
        let e = x.exp();
        e / (T::ONE + e)
    }
}
fn unary_typed<T: Float>(a: &Tensor, op: Unary) -> Result<Tensor> {
    let mut data = T::read(a)?;
    for x in &mut data {
        *x = op.eval(*x);
    }
    T::tensor(data, a.shape())
}
/// Ordered floating-point operations eligible for the native single-buffer
/// unary fusion kernel. Every instruction computes at the storage dtype;
/// no reassociation, precision widening, or hidden finite guard removal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryChainStep {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Relu,
    Sigmoid,
    Tanh,
    Sin,
    Cos,
    Softplus,
    PowI(i32),
}
impl UnaryChainStep {
    fn native(self) -> Unary {
        match self {
            Self::Neg => Unary::Neg,
            Self::Abs => Unary::Abs,
            Self::Exp => Unary::Exp,
            Self::Log => Unary::Log,
            Self::Sqrt => Unary::Sqrt,
            Self::Relu => Unary::Relu,
            Self::Sigmoid => Unary::Sigmoid,
            Self::Tanh => Unary::Tanh,
            Self::Sin => Unary::Sin,
            Self::Cos => Unary::Cos,
            Self::Softplus => Unary::Softplus,
            Self::PowI(n) => Unary::PowI(n),
        }
    }
}
pub const MAX_UNARY_CHAIN_STEPS: usize = 64;

fn unary_chain_typed<T: Float>(a: &Tensor, steps: &[UnaryChainStep]) -> Result<Tensor> {
    // T::read creates one logical row-major buffer. Operate on its lanes
    // in place and transfer ownership once to the final Tensor. There are
    // no per-step output tensors or intermediate allocation copies.
    let mut data = T::read(a)?;
    for element in &mut data {
        let mut value = *element;
        for &step in steps {
            value = step.native().eval(value);
        }
        *element = value;
    }
    T::tensor(data, a.shape())
}
/// Native CPU fused unary kernel, including noncontiguous read-only input
/// through logical materialization. Arithmetic retains the separate
/// operator semantics; explicit graph guards remain separate nodes.
pub fn unary_chain(a: &Tensor, steps: &[UnaryChainStep]) -> Result<Tensor> {
    if steps.len() < 2 || steps.len() > MAX_UNARY_CHAIN_STEPS {
        return Err(Error::InvalidArgument(
            "unary chain requires 2..=64 operations".into(),
        ));
    }
    if steps
        .iter()
        .any(|s| matches!(s, UnaryChainStep::PowI(n) if !(-1025..=1024).contains(n)))
    {
        return Err(Error::InvalidArgument(
            "unary chain powi exponent out of range".into(),
        ));
    }
    match a.dtype() {
        DType::F32 => unary_chain_typed::<f32>(a, steps),
        DType::F64 => unary_chain_typed::<f64>(a, steps),
    }
}
fn unary(a: &Tensor, op: Unary) -> Result<Tensor> {
    match a.dtype() {
        DType::F32 => unary_typed::<f32>(a, op),
        DType::F64 => unary_typed::<f64>(a, op),
    }
}
macro_rules! unary_op {
    ($name:ident, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(a: &Tensor) -> Result<Tensor> {
            unary(a, Unary::$variant)
        }
    };
}
unary_op!(neg, Neg, "Element-wise arithmetic negation.");
unary_op!(abs, Abs, "Element-wise magnitude.");
unary_op!(exp, Exp, "Element-wise natural exponential.");
unary_op!(
    log,
    Log,
    "Element-wise natural logarithm with IEEE domain behavior."
);
unary_op!(
    sqrt,
    Sqrt,
    "Element-wise square root with IEEE domain behavior."
);
unary_op!(relu, Relu, "Rectified linear activation, propagating NaNs.");
unary_op!(sigmoid, Sigmoid, "Numerically stable logistic sigmoid.");
unary_op!(tanh, Tanh, "Hyperbolic tangent.");
unary_op!(sin, Sin, "Elementwise sine at storage precision.");
unary_op!(cos, Cos, "Elementwise cosine at storage precision.");
unary_op!(softplus, Softplus, "Stable elementwise log(1 + exp(x)).");
/// Elementwise integer powers, with IEEE behavior for zeros and overflow.
pub fn powi(a: &Tensor, exponent: i32) -> Result<Tensor> {
    unary(a, Unary::PowI(exponent))
}
unary_op!(silu, Silu, "SiLU activation with stable sigmoid.");
/// Clamp values to an inclusive interval, rejecting NaN or reversed bounds.
pub fn clamp(a: &Tensor, lo: f64, hi: f64) -> Result<Tensor> {
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(Error::InvalidArgument("invalid clamp bounds".into()));
    }
    unary(a, Unary::Clamp(lo, hi))
}

struct MatmulLayout {
    batch: Vec<usize>,
    output: Vec<usize>,
    a_batch: Vec<usize>,
    b_batch: Vec<usize>,
    m: usize,
    n: usize,
    k: usize,
}
fn matmul_layout(a: &[usize], b: &[usize]) -> Result<MatmulLayout> {
    if a.is_empty() || b.is_empty() {
        return Err(Error::Shape("matmul requires rank >= 1".into()));
    }
    let a_vec = a.len() == 1;
    let b_vec = b.len() == 1;
    let (m, k, a_batch) = if a_vec {
        (1, a[0], Vec::new())
    } else {
        (a[a.len() - 2], a[a.len() - 1], a[..a.len() - 2].to_vec())
    };
    let (b_k, n, b_batch) = if b_vec {
        (b[0], 1, Vec::new())
    } else {
        (b[b.len() - 2], b[b.len() - 1], b[..b.len() - 2].to_vec())
    };
    if k != b_k {
        return Err(Error::Shape(format!(
            "matmul contracting dimensions {k} and {b_k} differ"
        )));
    }
    let batch = broadcast_shape(&a_batch, &b_batch)?;
    let mut output = batch.clone();
    if !a_vec {
        output.push(m);
    }
    if !b_vec {
        output.push(n);
    }
    Ok(MatmulLayout {
        batch,
        output,
        a_batch,
        b_batch,
        m,
        n,
        k,
    })
}
fn physical_batch_base(t: &Tensor, output_batch: &[usize], mut flat: usize) -> Result<usize> {
    let source_rank = t.rank().saturating_sub(2);
    let pad = output_batch.len() - source_rank;
    let mut base = t.layout().offset();
    for axis in (0..output_batch.len()).rev() {
        let coord = flat % output_batch[axis];
        flat /= output_batch[axis];
        if axis >= pad && t.shape()[axis - pad] != 1 {
            base = checked_add(base, checked_product(coord, t.strides()[axis - pad])?)?;
        }
    }
    Ok(base)
}
fn matrix_strides(t: &Tensor, left: bool) -> (usize, usize) {
    if t.rank() == 1 {
        if left {
            (0, t.strides()[0])
        } else {
            (t.strides()[0], 0)
        }
    } else {
        (t.strides()[t.rank() - 2], t.strides()[t.rank() - 1])
    }
}
/// Execution policy for the standard native tensor matmul operation.
/// Auto never creates a worker for small contractions. Explicit Threads
/// is a bounded request; it may use fewer partitions when there are fewer rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MatmulExecution {
    #[default]
    Auto,
    Threads(usize),
}
/// Real row partitions executed by a successful invocation; zero for a
/// zero-work contraction. This does not estimate physical core utilization.
#[derive(Debug)]
pub struct MatmulOutcome {
    pub tensor: Tensor,
    pub worker_partitions: usize,
    pub folded_shared_rhs: bool,
}

pub(super) fn worker_limit(
    policy: MatmulExecution,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<usize> {
    if let MatmulExecution::Threads(count) = policy {
        if !(1..=32).contains(&count) {
            return Err(Error::InvalidArgument(
                "matmul worker count must be in 1..=32".into(),
            ));
        }
        return Ok(count.min(rows));
    }
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    // These conservative initial thresholds bound launch and duplicated
    // weight-panel costs. They are not a hardware performance promise.
    let work = rows.saturating_mul(k).saturating_mul(n);
    Ok(available
        .min(4)
        .min((rows / 64).max(1))
        .min((work / 16_777_216).max(1))
        .min(rows))
}

// The automatic eager route shares a bounded process-wide extra-worker
// budget across concurrently executing graphs. Explicit thread requests
// remain caller-owned policy and never masquerade as automatic scheduling.
static AUTO_EXTRA_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) struct AutoWorkerLease(usize);
impl Drop for AutoWorkerLease {
    fn drop(&mut self) {
        if self.0 != 0 {
            AUTO_EXTRA_WORKERS.fetch_sub(self.0, std::sync::atomic::Ordering::AcqRel);
        }
    }
}
pub(super) fn reserve_workers(
    policy: MatmulExecution,
    requested: usize,
) -> (usize, AutoWorkerLease) {
    use std::sync::atomic::Ordering;
    if policy != MatmulExecution::Auto || requested <= 1 {
        return (requested, AutoWorkerLease(0));
    }
    let budget = std::thread::available_parallelism().map_or(0, |n| n.get().saturating_sub(1));
    let mut held = AUTO_EXTRA_WORKERS.load(Ordering::Acquire);
    loop {
        let grant = (requested - 1).min(budget.saturating_sub(held));
        if grant == 0 {
            return (1, AutoWorkerLease(0));
        }
        match AUTO_EXTRA_WORKERS.compare_exchange_weak(
            held,
            held + grant,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return (grant + 1, AutoWorkerLease(grant)),
            Err(actual) => held = actual,
        }
    }
}

pub(super) fn execute_row_partitions<T, F>(
    output: &mut [T],
    n: usize,
    workers: usize,
    execute: F,
) -> Result<usize>
where
    T: Float + Send,
    F: Fn(usize, &mut [T]) -> Result<()> + Sync,
{
    if output.is_empty() {
        return Ok(0);
    }
    let rows = output.len() / n;
    let rows_per = rows.div_ceil(workers.max(1));
    let chunk = checked_product(rows_per, n)?;
    let partitions = rows.div_ceil(rows_per);
    if partitions == 1 {
        execute(0, output)?;
        return Ok(1);
    }
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(partitions - 1);
        let mut first_error = None;
        let (caller_part, tail) = output.split_at_mut(chunk);
        for (index, part) in tail.chunks_mut(chunk).enumerate() {
            let f = &execute;
            let first = (index + 1) * rows_per;
            match std::thread::Builder::new().spawn_scoped(scope, move || f(first, part)) {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    first_error = Some(Error::InvalidArgument(format!("matmul worker spawn: {e}")));
                    break;
                }
            }
        }
        if first_error.is_none() {
            first_error = execute(0, caller_part).err();
        }
        for h in handles {
            let error = match h.join() {
                Ok(result) => result.err(),
                Err(_) => Some(Error::InvalidArgument("matmul worker panicked".into())),
            };
            if first_error.is_none() {
                first_error = error;
            }
        }
        first_error.map_or(Ok(()), Err)
    })?;
    Ok(partitions)
}

fn matmul_typed<T: Float + Send + Sync>(
    a: &Tensor,
    b: &Tensor,
    l: &MatmulLayout,
    policy: MatmulExecution,
) -> Result<MatmulOutcome> {
    let out_len = checked_numel(&l.output)?;
    let total_rows = out_len.checked_div(l.n).unwrap_or(0);
    let (workers, _lease) = reserve_workers(policy, worker_limit(policy, total_rows, l.k, l.n)?);
    let mut output = initialized(out_len, T::ZERO)?;
    if out_len == 0 || l.k == 0 {
        return Ok(MatmulOutcome {
            tensor: T::tensor(output, &l.output)?,
            worker_partitions: 0,
            folded_shared_rhs: false,
        });
    }
    // Native same-dtype strided/broadcast operands remain physical views;
    // a worker takes only a checked disjoint output-row interval.
    if !a.is_contiguous() || !b.is_contiguous() {
        if let (Some(av), Some(bv)) = (T::matmul_storage(a), T::matmul_storage(b)) {
            let (ars, acs) = matrix_strides(a, true);
            let (brs, bcs) = matrix_strides(b, false);
            let parts = execute_row_partitions(&mut output, l.n, workers, |first, part| {
                let mut done = 0;
                let rows = part.len() / l.n;
                while done < rows {
                    let global = first + done;
                    let batch = global / l.m;
                    let row = global % l.m;
                    let take = (l.m - row).min(rows - done);
                    let va = super::matmul_panels::MatrixView::new(
                        av,
                        checked_add(
                            physical_batch_base(a, &l.batch, batch)?,
                            checked_product(row, ars)?,
                        )?,
                        take,
                        l.k,
                        ars,
                        acs,
                    )?;
                    let vb = super::matmul_panels::MatrixView::new(
                        bv,
                        physical_batch_base(b, &l.batch, batch)?,
                        l.k,
                        l.n,
                        brs,
                        bcs,
                    )?;
                    T::matmul_views(va, vb, &mut part[done * l.n..(done + take) * l.n])?;
                    done += take;
                }
                Ok(())
            })?;
            return Ok(MatmulOutcome {
                tensor: T::tensor(output, &l.output)?,
                worker_partitions: parts,
                folded_shared_rhs: false,
            });
        }
    }
    // Dense same-dtype inputs are borrowed; mixed or incompatible layouts are
    // materialized at most once before spawning workers.
    let av = T::matmul_read(a)?;
    let bv = T::matmul_read(b)?;
    let a_batch_strides = broadcast_strides(&l.a_batch, &l.batch)?;
    let b_batch_strides = broadcast_strides(&l.b_batch, &l.batch)?;
    let a_matrix = checked_product(l.m, l.k)?;
    let b_matrix = checked_product(l.k, l.n)?;
    let folded = l.a_batch == l.batch && b_batch_strides.iter().all(|&s| s == 0);
    let parts = execute_row_partitions(&mut output, l.n, workers, |first, part| {
        let rows = part.len() / l.n;
        if folded {
            let start = checked_product(first, l.k)?;
            let len = checked_product(rows, l.k)?;
            return T::matmul_dense(
                &av[start..start + len],
                &bv[..b_matrix],
                part,
                rows,
                l.k,
                l.n,
            );
        }
        let mut done = 0;
        while done < rows {
            let global = first + done;
            let batch = global / l.m;
            let row = global % l.m;
            let take = (rows - done).min(l.m - row);
            let a_base = checked_add(
                checked_product(strided_offset(batch, &l.batch, &a_batch_strides), a_matrix)?,
                checked_product(row, l.k)?,
            )?;
            let b_base =
                checked_product(strided_offset(batch, &l.batch, &b_batch_strides), b_matrix)?;
            let a_count = checked_product(take, l.k)?;
            T::matmul_dense(
                &av[a_base..a_base + a_count],
                &bv[b_base..b_base + b_matrix],
                &mut part[done * l.n..(done + take) * l.n],
                take,
                l.k,
                l.n,
            )?;
            done += take;
        }
        Ok(())
    })?;
    Ok(MatmulOutcome {
        tensor: T::tensor(output, &l.output)?,
        worker_partitions: parts,
        folded_shared_rhs: folded,
    })
}
/// Matrix multiplication with trailing matrix dimensions, broadcast batch
/// dimensions, vector/matrix operands and scalar vector dot-product output.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(matmul_with_execution(a, b, MatmulExecution::Auto)?.tensor)
}

/// Use the standard tensor matmul with an explicit CPU worker policy.
/// All partitions preserve ascending K accumulation order; the output is
/// published only if every worker succeeds.
pub fn matmul_with_execution(
    a: &Tensor,
    b: &Tensor,
    policy: MatmulExecution,
) -> Result<MatmulOutcome> {
    let layout = matmul_layout(a.shape(), b.shape())?;
    match promoted(a, b) {
        DType::F32 => matmul_typed::<f32>(a, b, &layout, policy),
        DType::F64 => matmul_typed::<f64>(a, b, &layout, policy),
    }
}
