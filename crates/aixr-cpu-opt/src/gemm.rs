use crate::layout::{batch_offset, batch_strides, mul, MatmulLayout, MatrixDims};
use crate::packing::PackingState;
use crate::scalar::{self, Float};
use crate::{CpuCapabilities, CpuError, KernelPolicy, ResolvedKernel, Result};
use aixr_core::{DType, Tensor};
use std::borrow::Cow;

/// Positive cache tile sizes and explicit worker limit. All dot products
/// preserve ascending K order regardless of these tile sizes or scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmConfig {
    pub block_m: usize,
    pub block_n: usize,
    pub block_k: usize,
    pub threads: usize,
    pub kernel: KernelPolicy,
}
impl Default for GemmConfig {
    fn default() -> Self {
        Self {
            block_m: 64,
            block_n: 128,
            block_k: 128,
            threads: 1,
            kernel: KernelPolicy::Auto,
        }
    }
}
impl GemmConfig {
    fn validate(self) -> Result<()> {
        if self.block_m == 0 || self.block_n == 0 || self.block_k == 0 {
            return Err(CpuError::InvalidConfig(
                "cache block dimensions must be positive".into(),
            ));
        }
        if !(1..=256).contains(&self.threads) {
            return Err(CpuError::InvalidConfig("threads must be in 1..=256".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Activation {
    #[default]
    Identity,
    Relu,
}
/// In-place output epilogue. The bias is a scalar or exact output-feature
/// vector [N] in the promoted product dtype. With a squeezed right-vector
/// operand, only scalar bias is allowed. Adds bias then applies activation;
/// never materializes a separate result tensor for either operation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Epilogue<'a> {
    pub bias: Option<&'a Tensor>,
    pub activation: Activation,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmReport {
    pub selected_kernel: ResolvedKernel,
    /// True only when at least one full SIMD-width column tile actually
    /// executes. A vector policy may run only scalar tails for narrow shapes.
    pub simd_used: bool,
    pub worker_partitions: usize,
    pub dtype: DType,
    pub borrowed_left: bool,
    pub borrowed_right: bool,
    pub config: GemmConfig,
}
#[derive(Debug)]
pub struct GemmOutcome {
    pub tensor: Tensor,
    pub report: GemmReport,
}

/// Native cache-blocked GEMM, batched matmul and vector forms. This implements
/// the same trailing-dimension broadcast and squeeze rules as aixr-core.
/// No computation is delegated to external frameworks.
pub fn matmul(a: &Tensor, b: &Tensor, config: GemmConfig) -> Result<Tensor> {
    Ok(matmul_with_report(a, b, config, Epilogue::default())?.tensor)
}

pub fn matmul_with_report(
    a: &Tensor,
    b: &Tensor,
    config: GemmConfig,
    epilogue: Epilogue<'_>,
) -> Result<GemmOutcome> {
    matmul_dispatch(a, b, config, epilogue, None)
}
pub(crate) fn matmul_dispatch(
    a: &Tensor,
    b: &Tensor,
    config: GemmConfig,
    epilogue: Epilogue<'_>,
    packing: Option<&PackingState>,
) -> Result<GemmOutcome> {
    config.validate()?;
    let resolved = CpuCapabilities::detect().resolve(config.kernel)?;
    let layout = MatmulLayout::new(a.shape(), b.shape())?;
    let dtype = a.dtype().promote(b.dtype());
    if let Some(bias) = epilogue.bias {
        if bias.dtype() != dtype {
            return Err(CpuError::Shape(
                "bias dtype must equal promoted product dtype".into(),
            ));
        }
        if !(bias.shape().is_empty() || (!layout.right_vector && bias.shape() == [layout.n])) {
            return Err(CpuError::Shape(
                "bias must be scalar or output feature vector [N]".into(),
            ));
        }
    }
    match dtype {
        DType::F32 => run::<f32>(
            a, b, &layout, config, resolved, epilogue, kernel_f32, packing,
        ),
        DType::F64 => run::<f64>(
            a, b, &layout, config, resolved, epilogue, kernel_f64, packing,
        ),
    }
}

type MatrixKernel<T> = fn(
    &[T],
    &[T],
    &mut [T],
    MatrixDims,
    &GemmConfig,
    ResolvedKernel,
    Option<&PackingState>,
) -> Result<()>;
fn kernel_f32(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    dims: MatrixDims,
    cfg: &GemmConfig,
    resolved: ResolvedKernel,
    _packing: Option<&PackingState>,
) -> Result<()> {
    match resolved {
        ResolvedKernel::Scalar => scalar::matrix(a, b, c, dims.m, dims.n, dims.k, cfg),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ResolvedKernel::Avx2 | ResolvedKernel::Avx2Fma => {
            if let Some(state) = _packing {
                if crate::packed_simd::matrix_f32(a, b, c, dims, cfg, resolved, state)? {
                    return Ok(());
                }
            }
            crate::simd::matrix_f32(a, b, c, dims, cfg, resolved)
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        _ => unreachable!("runtime resolver rejects x86-only kernels"),
    }
    Ok(())
}
fn kernel_f64(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    dims: MatrixDims,
    cfg: &GemmConfig,
    resolved: ResolvedKernel,
    _packing: Option<&PackingState>,
) -> Result<()> {
    match resolved {
        ResolvedKernel::Scalar => scalar::matrix(a, b, c, dims.m, dims.n, dims.k, cfg),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ResolvedKernel::Avx2 | ResolvedKernel::Avx2Fma => {
            if let Some(state) = _packing {
                if crate::packed_simd::matrix_f64(a, b, c, dims, cfg, resolved, state)? {
                    return Ok(());
                }
            }
            crate::simd::matrix_f64(a, b, c, dims, cfg, resolved)
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        _ => unreachable!("runtime resolver rejects x86-only kernels"),
    }
    Ok(())
}
fn output_buffer<T: Float>(n: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| CpuError::Allocation { elements: n })?;
    out.resize(n, T::ZERO);
    Ok(out)
}

#[allow(clippy::too_many_arguments)] // Explicit dispatch context; avoid hidden mutable state.
fn run<T: Float>(
    a: &Tensor,
    b: &Tensor,
    layout: &MatmulLayout,
    config: GemmConfig,
    resolved: ResolvedKernel,
    epilogue: Epilogue<'_>,
    kernel: MatrixKernel<T>,
    packing: Option<&PackingState>,
) -> Result<GemmOutcome> {
    let mut output = output_buffer::<T>(layout.output_len)?;
    let dtype = a.dtype().promote(b.dtype());
    let lanes = if dtype == DType::F32 { 8 } else { 4 };
    let simd_used = resolved != ResolvedKernel::Scalar
        && layout.n >= lanes
        && config.block_n >= lanes
        && layout.output_len != 0
        && layout.k != 0;
    let mut report = GemmReport {
        selected_kernel: resolved,
        simd_used,
        worker_partitions: 0,
        dtype,
        borrowed_left: false,
        borrowed_right: false,
        config,
    };
    if output.is_empty() {
        return Ok(GemmOutcome {
            tensor: T::tensor(output, &layout.output)?,
            report,
        });
    }
    let bias = epilogue.bias.map(T::read).transpose()?;
    let bias_values = bias.as_deref();
    // Output is nonempty, so n and m are necessarily positive.
    if layout.k == 0 {
        apply_epilogue(&mut output, layout.n, bias_values, epilogue.activation);
        return Ok(GemmOutcome {
            tensor: T::tensor(output, &layout.output)?,
            report,
        });
    }
    let av = T::read(a)?;
    let bv = T::read(b)?;
    report.borrowed_left = matches!(av, Cow::Borrowed(_));
    report.borrowed_right = matches!(bv, Cow::Borrowed(_));
    let a_strides = batch_strides(&layout.a_batch, &layout.batch)?;
    let b_strides = batch_strides(&layout.b_batch, &layout.batch)?;
    let a_matrix_len = mul(layout.m, layout.k)?;
    let b_matrix_len = mul(layout.k, layout.n)?;
    let total_rows = output.len() / layout.n;
    let requested = config.threads.min(total_rows);
    let rows_per_partition = total_rows.div_ceil(requested);
    let partition_elems = mul(rows_per_partition, layout.n)?;
    report.worker_partitions = total_rows.div_ceil(rows_per_partition);
    let context = WorkerContext {
        a: &av,
        b: &bv,
        a_strides: &a_strides,
        b_strides: &b_strides,
        a_matrix_len,
        b_matrix_len,
        layout,
        config,
        resolved,
        bias: bias_values,
        activation: epilogue.activation,
        kernel,
        packing,
    };
    if report.worker_partitions == 1 {
        context.execute(0, &mut output)?;
    } else {
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(report.worker_partitions);
            let mut spawn_error = None;
            for (i, partition) in output.chunks_mut(partition_elems).enumerate() {
                let start_row = i * rows_per_partition;
                let context = &context;
                match std::thread::Builder::new()
                    .spawn_scoped(scope, move || context.execute(start_row, partition))
                {
                    Ok(handle) => handles.push(handle),
                    Err(e) => {
                        spawn_error = Some(CpuError::WorkerSpawn(e.to_string()));
                        break;
                    }
                }
            }
            let mut first_error = spawn_error;
            for handle in handles {
                let error = match handle.join() {
                    Ok(result) => result.err(),
                    Err(_) => Some(CpuError::WorkerPanic),
                };
                if first_error.is_none() {
                    first_error = error;
                }
            }
            match first_error {
                Some(error) => Err(error),
                None => Ok(()),
            }
        })?;
    }
    Ok(GemmOutcome {
        tensor: T::tensor(output, &layout.output)?,
        report,
    })
}

struct WorkerContext<'a, T: Float> {
    a: &'a [T],
    b: &'a [T],
    a_strides: &'a [usize],
    b_strides: &'a [usize],
    a_matrix_len: usize,
    b_matrix_len: usize,
    layout: &'a MatmulLayout,
    config: GemmConfig,
    resolved: ResolvedKernel,
    bias: Option<&'a [T]>,
    activation: Activation,
    kernel: MatrixKernel<T>,
    packing: Option<&'a PackingState>,
}
impl<T: Float> WorkerContext<'_, T> {
    fn execute(&self, start_row: usize, output: &mut [T]) -> Result<()> {
        let l = self.layout;
        if !output.len().is_multiple_of(l.n) {
            return Err(CpuError::InternalShape(
                "partition is not row aligned".into(),
            ));
        }
        let rows = output.len() / l.n;
        let mut done = 0usize;
        while done < rows {
            let global_row = start_row.checked_add(done).ok_or(CpuError::Overflow)?;
            let batch = global_row / l.m;
            let inner_row = global_row % l.m;
            let count = (l.m - inner_row).min(rows - done);
            let a_batch = batch_offset(batch, &l.batch, self.a_strides);
            let b_batch = batch_offset(batch, &l.batch, self.b_strides);
            let a_base = mul(a_batch, self.a_matrix_len)?
                .checked_add(mul(inner_row, l.k)?)
                .ok_or(CpuError::Overflow)?;
            let b_base = mul(b_batch, self.b_matrix_len)?;
            let a_end = a_base
                .checked_add(mul(count, l.k)?)
                .ok_or(CpuError::Overflow)?;
            let b_end = b_base
                .checked_add(self.b_matrix_len)
                .ok_or(CpuError::Overflow)?;
            let out_start = mul(done, l.n)?;
            let out_end = mul(done + count, l.n)?;
            let a = self
                .a
                .get(a_base..a_end)
                .ok_or_else(|| CpuError::InternalShape("A batch range".into()))?;
            let b = self
                .b
                .get(b_base..b_end)
                .ok_or_else(|| CpuError::InternalShape("B batch range".into()))?;
            let c = output
                .get_mut(out_start..out_end)
                .ok_or_else(|| CpuError::InternalShape("output partition range".into()))?;
            let dims = MatrixDims {
                m: count,
                n: l.n,
                k: l.k,
            };
            (self.kernel)(a, b, c, dims, &self.config, self.resolved, self.packing)?;
            apply_epilogue(c, l.n, self.bias, self.activation);
            done += count;
        }
        Ok(())
    }
}
fn apply_epilogue<T: Float>(
    output: &mut [T],
    n: usize,
    bias: Option<&[T]>,
    activation: Activation,
) {
    if bias.is_none() && activation == Activation::Identity {
        return;
    }
    for row in output.chunks_exact_mut(n) {
        for (j, x) in row.iter_mut().enumerate() {
            if let Some(b) = bias {
                *x = *x + if b.len() == 1 { b[0] } else { b[j] };
            }
            if activation == Activation::Relu {
                *x = x.relu();
            }
        }
    }
}
