//! Native CPU execution for graphs with value-dependent selection shapes.
//! Each invocation recomputes cardinality from actual values. Ordinary
//! downstream operators use the checked typed graph compiler at their
//! concrete runtime shapes; no padded output or reusable stale shape plan.
use super::*;
use tg::{BinaryLiteral, BinaryTensorSet, DType, Data, FloatScalar, Literal};

fn meta(v: &BinaryLiteral, l: &tg::Limits) -> Result<tg::ValueInfo> {
    count(v.shape.len(), l.max_rank, "selection rank")?;
    for &d in &v.shape {
        count(d, l.max_elements, "selection dimension")?;
    }
    let info = tg::native_value_info(v.shape.clone(), v.dtype, l).map_err(err)?;
    if info.logical_bytes != v.bytes.len()
        || (v.dtype == DType::Bool && v.bytes.iter().any(|&v| v > 1))
    {
        return Err(invalid("selection binary payload"));
    }
    Ok(info)
}

fn to_binary(v: &Literal, l: &tg::Limits) -> Result<BinaryLiteral> {
    let info = tg::native_value_info(v.shape.clone(), v.data.dtype(), l).map_err(err)?;
    if info.elements != v.data.len() || info.logical_bytes > l.max_logical_bytes {
        return Err(invalid("selection literal extent"));
    }
    let bytes = match &v.data {
        Data::F32(v) => v
            .iter()
            .flat_map(|x| (x.value() as f32).to_le_bytes())
            .collect(),
        Data::F64(v) => v.iter().flat_map(|x| x.value().to_le_bytes()).collect(),
        Data::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Data::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Data::U8(v) => v.clone(),
        Data::Bool(v) => v.iter().copied().map(u8::from).collect(),
    };
    Ok(BinaryLiteral {
        shape: v.shape.clone(),
        dtype: v.data.dtype(),
        bytes,
    })
}
fn to_literal(v: &BinaryLiteral) -> Literal {
    let b = &v.bytes;
    let data = match v.dtype {
        DType::F32 => Data::F32(
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|x| FloatScalar::from_value(f64::from(f32::from_le_bytes(*x))))
                .collect(),
        ),
        DType::F64 => Data::F64(
            b.as_chunks::<8>()
                .0
                .iter()
                .map(|x| FloatScalar::from_value(f64::from_le_bytes(*x)))
                .collect(),
        ),
        DType::I32 => Data::I32(
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|x| i32::from_le_bytes(*x))
                .collect(),
        ),
        DType::I64 => Data::I64(
            b.as_chunks::<8>()
                .0
                .iter()
                .map(|x| i64::from_le_bytes(*x))
                .collect(),
        ),
        DType::U8 => Data::U8(b.clone()),
        DType::Bool => Data::Bool(b.iter().map(|&x| x != 0).collect()),
    };
    Literal {
        shape: v.shape.clone(),
        data,
    }
}

struct Admission<'a> {
    l: &'a tg::Limits,
    bytes: usize,
    work: u64,
    nodes: usize,
    edges: usize,
}
impl Admission<'_> {
    fn charge(&mut self, bytes: usize, work: u64) -> Result<()> {
        self.bytes = add(self.bytes, bytes)?;
        count(
            self.bytes,
            self.l.max_logical_bytes,
            "dynamic graph cumulative bytes",
        )?;
        self.work = self
            .work
            .checked_add(work)
            .ok_or_else(|| invalid("dynamic graph work overflow"))?;
        if self.work > self.l.max_scalar_work {
            return Err(invalid("dynamic graph cumulative work limit"));
        }
        Ok(())
    }
    fn operations(&mut self, nodes: usize, edges: usize) -> Result<()> {
        self.nodes = add(self.nodes, nodes)?;
        self.edges = add(self.edges, edges)?;
        count(self.nodes, self.l.max_nodes, "dynamic lowered nodes")?;
        count(self.edges, self.l.max_edges, "dynamic lowered edges")
    }
    fn output(&mut self, shape: &[usize], dt: DType) -> Result<tg::ValueInfo> {
        for &d in shape {
            count(d, self.l.max_elements, "selection output dimension")?;
        }
        let info = tg::native_value_info(shape.to_vec(), dt, self.l).map_err(err)?;
        self.charge(info.logical_bytes, info.elements as u64)?;
        Ok(info)
    }
}
fn product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| invalid("selection geometry overflow"))
    })
}
fn nonzero(dt: DType, word: &[u8]) -> bool {
    // IEEE +0 and -0 are zero; infinities and every NaN encoding are nonzero.
    match dt {
        DType::F32 => {
            u32::from_le_bytes(word.try_into().expect("validated F32 word")) & 0x7fff_ffff != 0
        }
        DType::F64 => {
            u64::from_le_bytes(word.try_into().expect("validated F64 word")) & 0x7fff_ffff_ffff_ffff
                != 0
        }
        _ => word.iter().any(|&b| b != 0),
    }
}
fn select_nonzero(x: &BinaryLiteral, a: &mut Admission<'_>) -> Result<BinaryLiteral> {
    let rank = x.shape.len();
    let width = x.dtype.bytes();
    let elements = x.bytes.len() / width;
    a.charge(0, elements as u64)?;
    let hits = x
        .bytes
        .chunks_exact(width)
        .filter(|b| nonzero(x.dtype, b))
        .count();
    let shape = vec![rank, hits];
    let out = a.output(&shape, DType::I64)?;
    if out.elements > 0 {
        a.charge(0, elements as u64)?;
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(out.logical_bytes)
        .map_err(|_| invalid("NonZero output allocation"))?;
    bytes.resize(out.logical_bytes, 0);
    if out.elements > 0 {
        let mut column = 0;
        for (flat, word) in x.bytes.chunks_exact(width).enumerate() {
            if !nonzero(x.dtype, word) {
                continue;
            }
            let mut index = flat;
            for axis in (0..rank).rev() {
                let coordinate = index % x.shape[axis];
                index /= x.shape[axis];
                let offset = (axis * hits + column) * 8;
                bytes[offset..offset + 8].copy_from_slice(
                    &i64::try_from(coordinate)
                        .map_err(|_| invalid("NonZero coordinate overflow"))?
                        .to_le_bytes(),
                );
            }
            column += 1;
        }
    }
    Ok(BinaryLiteral {
        shape,
        dtype: DType::I64,
        bytes,
    })
}
fn select_compress(
    x: &BinaryLiteral,
    condition: &BinaryLiteral,
    axis: Option<usize>,
    a: &mut Admission<'_>,
) -> Result<BinaryLiteral> {
    if condition.dtype != DType::Bool || condition.shape.len() != 1 {
        return Err(invalid("Compress condition must be rank-one BOOL"));
    }
    let width = x.dtype.bytes();
    let axis_len = axis.map_or(x.bytes.len() / width, |i| x.shape[i]);
    let mask = &condition.bytes[..condition.bytes.len().min(axis_len)];
    a.charge(0, mask.len() as u64)?;
    let hits = mask.iter().filter(|&&v| v != 0).count();
    let mut shape = axis.map_or_else(|| vec![hits], |_| x.shape.clone());
    if let Some(i) = axis {
        shape[i] = hits;
    }
    let out = a.output(&shape, x.dtype)?;
    let mut bytes = Vec::new();
    if out.elements != 0 {
        let (outer, inner) = match axis {
            Some(i) => (product(&x.shape[..i])?, product(&x.shape[i + 1..])?),
            None => (1, 1),
        };
        let visits = outer
            .checked_mul(mask.len())
            .ok_or_else(|| invalid("Compress work overflow"))?;
        a.charge(0, visits as u64)?;
        let block = inner
            .checked_mul(width)
            .ok_or_else(|| invalid("Compress block extent"))?;
        bytes
            .try_reserve_exact(out.logical_bytes)
            .map_err(|_| invalid("Compress output allocation"))?;
        for row in 0..outer {
            for (i, &take) in mask.iter().enumerate() {
                if take != 0 {
                    let offset = (row * axis_len + i) * block;
                    bytes.extend_from_slice(&x.bytes[offset..offset + block]);
                }
            }
        }
    }
    Ok(BinaryLiteral {
        shape,
        dtype: x.dtype,
        bytes,
    })
}

/// Runtime values are decoded to lowering literals only when an
/// operator actually consumes value-dependent metadata. Ordinary weight
/// tensors and activations remain in the exact binary representation.
fn lowering_metadata(op: &str, position: usize) -> bool {
    match op {
        "Range" => position < 3,
        "ReduceSum" | "ReduceMean" | "ReduceMin" | "ReduceMax" | "ReduceProd" | "ReduceL1"
        | "ReduceL2" | "ReduceSumSquare" | "ReduceLogSum" | "ReduceLogSumExp" | "Reshape"
        | "Expand" | "Squeeze" | "Unsqueeze" | "TopK" | "Split" | "OneHot" => position == 1,
        "GRU" | "LSTM" => position == 4,
        "Dropout" => matches!(position, 1 | 2),
        "Pad" => matches!(position, 1 | 3),
        "Resize" => (1..=3).contains(&position),
        "Slice" => (1..=4).contains(&position),
        _ => false,
    }
}

impl TypedOnnxModel {
    pub(super) fn dynamic_selection(&self) -> bool {
        self.model
            .nodes
            .iter()
            .any(|n| matches!(n.op.as_str(), "NonZero" | "Compress"))
    }
}
impl TypedOnnxSession {
    pub(super) fn run_selection(
        &mut self,
        external: &tg::TensorSet,
    ) -> Result<tg::ExecutionReport> {
        let l = &self.model.limits;
        if external.len() != self.model.model.inputs.len() {
            return Err(invalid("selection external input count"));
        }
        let mut input = BinaryTensorSet::new();
        let mut bytes = 0;
        for (id, v) in external {
            let info = tg::native_value_info(v.shape.clone(), v.data.dtype(), l).map_err(err)?;
            bytes = add(bytes, info.logical_bytes)?;
            count(bytes, l.max_logical_bytes, "selection input bytes")?;
            input.insert(id.clone(), to_binary(v, l)?);
        }
        let (output, bytes, work) = self.evaluate_selection(&input)?;
        Ok(tg::ExecutionReport {
            device: "cpu:typed_native",
            fallback_used: false,
            executed_nodes: self.model.model.nodes.len(),
            validated_logical_bytes: bytes,
            validated_scalar_work: work,
            outputs: output
                .iter()
                .map(|(k, v)| (k.clone(), to_literal(v)))
                .collect(),
        })
    }
    pub(super) fn run_binary_selection(
        &mut self,
        external: &BinaryTensorSet,
    ) -> Result<BinaryTensorSet> {
        self.evaluate_selection(external).map(|v| v.0)
    }
    fn evaluate_selection(
        &mut self,
        external: &BinaryTensorSet,
    ) -> Result<(BinaryTensorSet, usize, u64)> {
        let m = &self.model.model;
        let l = &self.model.limits;
        if external.len() != m.inputs.len() {
            return Err(invalid("selection external input count"));
        }
        let mut a = Admission {
            l,
            bytes: 0,
            work: 0,
            nodes: 0,
            edges: 0,
        };
        let mut bindings = BTreeMap::new();
        let mut values = BinaryTensorSet::new();
        for d in &m.inputs {
            let v = external
                .get(&d.name)
                .ok_or_else(|| invalid("selection missing input"))?;
            let info = meta(v, l)?;
            declare(d, &info, &mut bindings, &self.bounds)?;
            a.charge(info.logical_bytes, info.elements as u64)?;
            values.insert(d.name.clone(), v.clone());
        }
        for (id, v) in &m.constants {
            let info = tg::native_value_info(v.shape.clone(), v.data.dtype(), l).map_err(err)?;
            a.charge(info.logical_bytes, info.elements as u64)?;
            let value = to_binary(v, l)?;
            meta(&value, l)?;
            values.insert(id.clone(), value);
        }
        for node in &m.nodes {
            let mut n = node.clone();
            if matches!(n.op.as_str(), "NonZero" | "Compress") {
                let expected = if n.op == "NonZero" { 1 } else { 2 };
                Compiler::arity(&n, expected, expected)?;
                let axis = if n.op == "Compress" {
                    match n.attrs.remove("axis") {
                        Some(Attr::Int(i)) => {
                            Some(Compiler::axis(i, values[&n.inputs[0]].shape.len())?)
                        }
                        None => None,
                        _ => return Err(invalid("Compress axis must be INT")),
                    }
                } else {
                    None
                };
                if !n.attrs.is_empty() {
                    return Err(invalid("unsupported dynamic selection attribute"));
                }
                a.operations(1, expected)?;
                let v = if n.op == "NonZero" {
                    select_nonzero(&values[&n.inputs[0]], &mut a)?
                } else {
                    select_compress(&values[&n.inputs[0]], &values[&n.inputs[1]], axis, &mut a)?
                };
                values.insert(n.outputs[0].clone(), v);
            } else {
                // All concrete inputs are external to this checked subgraph.
                // Only lowering metadata is interpreted as literals; the
                // native binary dispatcher retains real payload bits.
                let mut c = Compiler::new(m, l);
                let mut feeds = BinaryTensorSet::new();
                for (position, id) in n.inputs.iter().enumerate().filter(|(_, id)| !id.is_empty()) {
                    let v = values
                        .get(id)
                        .ok_or_else(|| invalid("selection missing node input"))?;
                    if lowering_metadata(&n.op, position) && !c.constants.contains_key(id) {
                        c.constants.insert(id.clone(), to_literal(v));
                    }
                    if !feeds.contains_key(id) {
                        c.input(id.clone(), v.shape.clone(), v.dtype, None)?;
                        feeds.insert(id.clone(), v.clone());
                    }
                }
                c.lower(n.clone())?;
                c.graph.outputs = n
                    .outputs
                    .iter()
                    .filter(|x| !x.is_empty())
                    .cloned()
                    .collect();
                let plan = tg::validate(&c.graph, l).map_err(err)?;
                a.operations(c.graph.nodes.len(), c.edges)?;
                a.charge(plan.total_logical_bytes(), plan.estimated_scalar_work())?;
                values.extend(tg::execute_binary_validated(&plan, &feeds, l).map_err(err)?);
            }
            for d in m
                .intermediates
                .iter()
                .chain(&m.outputs)
                .filter(|d| n.outputs.contains(&d.name))
            {
                let v = values
                    .get(&d.name)
                    .ok_or_else(|| invalid("selection missing declared node output"))?;
                declare(d, &meta(v, l)?, &mut bindings, &self.bounds)?;
            }
        }
        for d in m.intermediates.iter().chain(&m.outputs) {
            let v = values
                .get(&d.name)
                .ok_or_else(|| invalid("selection missing declared value"))?;
            declare(d, &meta(v, l)?, &mut bindings, &self.bounds)?;
        }
        let result = m
            .outputs
            .iter()
            .map(|d| {
                (
                    d.name.clone(),
                    values.remove(&d.name).expect("validated output"),
                )
            })
            .collect();
        self.stats.misses = self.stats.misses.saturating_add(1);
        Ok((result, a.bytes, a.work))
    }
}

#[cfg(feature = "vulkan-coverage")]
impl TypedOnnxModel {
    /// Strict single-node dynamic selection on the chosen native Vulkan
    /// adapter. Admission uses metadata only; the device computes the count
    /// and exact payload. Multi-node graphs use the composed resident path
    /// with metadata-only specialization and no implicit CPU fallback.
    pub fn run_selection_vulkan_binary(
        &self,
        external: &BinaryTensorSet,
        bounds: &BTreeMap<String, ShapeBounds>,
        gpu: &aixr_vulkan::VulkanBackend,
        max_resident_bytes: u64,
    ) -> Result<BinaryTensorSet> {
        if self.model.nodes.len() != 1 {
            return self.run_selection_vulkan_composed(
                external,
                bounds,
                gpu,
                max_resident_bytes,
                &tg::CancellationToken::new(),
            );
        }
        use aixr_vulkan::{TypedDType as G, TypedHostData as H, TypedValues as V};
        let gpu_err = |e: aixr_vulkan::Error| invalid(format!("native selection Vulkan: {e}"));
        self.validate_bounds(bounds)?;
        let m = &self.model;
        let l = &self.limits;
        if m.nodes.len() != 1
            || m.outputs.len() != 1
            || !m.intermediates.is_empty()
            || m.nodes[0].outputs != [m.outputs[0].name.clone()]
            || !self.dynamic_selection()
        {
            return Err(invalid(
                "strict resident selection requires one node and one output",
            ));
        }
        if external.len() != m.inputs.len() {
            return Err(invalid("native selection external count"));
        }
        let mut bindings = BTreeMap::new();
        let mut values = BTreeMap::new();
        let mut total = 0;
        for d in &m.inputs {
            let v = external
                .get(&d.name)
                .ok_or_else(|| invalid("native selection missing input"))?;
            let info = meta(v, l)?;
            declare(d, &info, &mut bindings, bounds)?;
            total = add(total, info.logical_bytes)?;
            count(total, l.max_logical_bytes, "native selection bytes")?;
            values.insert(d.name.clone(), v.clone());
        }
        for (id, v) in &m.constants {
            let info = tg::native_value_info(v.shape.clone(), v.data.dtype(), l).map_err(err)?;
            total = add(total, info.logical_bytes)?;
            count(total, l.max_logical_bytes, "native selection bytes")?;
            let b = to_binary(v, l)?;
            meta(&b, l)?;
            values.insert(id.clone(), b);
        }
        let mut n = m.nodes[0].clone();
        let is_nonzero = n.op == "NonZero";
        Compiler::arity(
            &n,
            if is_nonzero { 1 } else { 2 },
            if is_nonzero { 1 } else { 2 },
        )?;
        let x = &values[&n.inputs[0]];
        let axis = if !is_nonzero {
            match n.attrs.remove("axis") {
                None => None,
                Some(Attr::Int(i)) => Some(Compiler::axis(i, x.shape.len())?),
                _ => return Err(invalid("Compress axis must be INT")),
            }
        } else {
            None
        };
        if !n.attrs.is_empty() {
            return Err(invalid("native selection attributes"));
        }
        let dtype = |dt| match dt {
            DType::F32 => G::F32,
            DType::F64 => G::F64,
            DType::I32 => G::I32,
            DType::I64 => G::I64,
            DType::U8 => G::U8,
            DType::Bool => G::Bool,
        };
        let inputs = meta(x, l)?.elements;
        count(inputs, 65_536, "native selection input elements")?;
        let mut resident = dtype(x.dtype)
            .resident_bytes_for(inputs)
            .map_err(gpu_err)?
            .max(4);
        let mask = if is_nonzero {
            None
        } else {
            let b = &values[&n.inputs[1]];
            if b.dtype != DType::Bool || b.shape.len() != 1 {
                return Err(invalid("Compress mask must be rank-one BOOL"));
            }
            let len = axis.map_or(inputs, |i| x.shape[i]).min(b.bytes.len());
            count(len, 65_536, "native selection mask length")?;
            resident = resident
                .checked_add(
                    G::Bool
                        .resident_bytes_for(b.bytes.len())
                        .map_err(gpu_err)?
                        .max(4),
                )
                .ok_or_else(|| invalid("resident byte overflow"))?;
            Some(b)
        };
        // Conservative work upper bound: count, scan, and coordinate writes
        // (or mask visits and copy). No tensor payload interpreted on CPU.
        let per = if is_nonzero {
            x.shape.len() as u64 + 2
        } else {
            3
        };
        let work = (inputs as u64)
            .checked_mul(per)
            .and_then(|v| v.checked_add(mask.map_or(0, |b| b.bytes.len() as u64)))
            .ok_or_else(|| invalid("native selection work overflow"))?;
        if work > l.max_scalar_work {
            return Err(invalid("native selection work limit"));
        }
        let dt = if is_nonzero { DType::I64 } else { x.dtype };
        let remaining = max_resident_bytes
            .checked_sub(resident)
            .and_then(|v| v.checked_sub(12))
            .ok_or_else(|| invalid("native selection resident budget"))?;
        let max_elements = l
            .max_elements
            .min(l.max_logical_bytes.saturating_sub(total) / dt.bytes())
            .min(usize::try_from((remaining / 4 * 4) / (dt.bytes() as u64)).unwrap_or(usize::MAX));
        let upload = |v: &BinaryLiteral| {
            let b = &v.bytes;
            match v.dtype {
                DType::F32 => gpu.upload_typed(
                    H::F32Bits(
                        &b.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|x| u32::from_le_bytes(*x))
                            .collect::<Vec<_>>(),
                    ),
                    &v.shape,
                ),
                DType::F64 => gpu.upload_typed(
                    H::F64Bits(
                        &b.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|x| u64::from_le_bytes(*x))
                            .collect::<Vec<_>>(),
                    ),
                    &v.shape,
                ),
                DType::I32 => gpu.upload_typed(
                    H::I32(
                        &b.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|x| i32::from_le_bytes(*x))
                            .collect::<Vec<_>>(),
                    ),
                    &v.shape,
                ),
                DType::I64 => gpu.upload_typed(
                    H::I64(
                        &b.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|x| i64::from_le_bytes(*x))
                            .collect::<Vec<_>>(),
                    ),
                    &v.shape,
                ),
                DType::U8 => gpu.upload_typed(H::U8(b), &v.shape),
                DType::Bool => gpu.upload_typed(
                    H::Bool(&b.iter().map(|&x| x != 0).collect::<Vec<_>>()),
                    &v.shape,
                ),
            }
            .map_err(gpu_err)
        };
        let input = upload(x)?;
        let result = if let Some(mask) = mask {
            gpu.typed_compress(&input, &upload(mask)?, axis, max_elements)
        } else {
            gpu.typed_nonzero(&input, max_elements)
        }
        .map_err(gpu_err)?;
        let shape = result.shape().to_vec();
        let info = tg::native_value_info(shape.clone(), dt, l).map_err(err)?;
        declare(&m.outputs[0], &info, &mut bindings, bounds)?;
        for &d in &shape {
            count(d, l.max_elements, "native selection output dimension")?;
        }
        let bytes = match gpu.download_typed(&result).map_err(gpu_err)? {
            V::F32Bits(v) => v.into_iter().flat_map(u32::to_le_bytes).collect(),
            V::F64Bits(v) => v.into_iter().flat_map(u64::to_le_bytes).collect(),
            V::I32(v) => v.into_iter().flat_map(i32::to_le_bytes).collect(),
            V::I64(v) => v.into_iter().flat_map(i64::to_le_bytes).collect(),
            V::U8(v) => v,
            V::Bool(v) => v.into_iter().map(u8::from).collect(),
            _ => return Err(invalid("native selection unexpected output dtype")),
        };
        let value = BinaryLiteral {
            shape,
            dtype: dt,
            bytes,
        };
        meta(&value, l)?;
        Ok(BinaryTensorSet::from([(m.outputs[0].name.clone(), value)]))
    }
}

#[cfg(feature = "vulkan-coverage")]
impl TypedOnnxModel {
    /// Dynamic native GPU composition. Selection counts are read as bounded
    /// control metadata; intermediate tensor payloads never leave the
    /// device. Ordinary operators are lowered using their actual resident
    /// shapes and executed through the validated resident graph dispatcher.
    ///
    /// Runtime shape vectors computed by arbitrary arithmetic are not
    /// downloaded implicitly: only original inputs, immutable initializers
    /// and compiler-derived Shape metadata can specialize ordinary nodes.
    pub fn run_selection_vulkan_composed(
        &self,
        external: &BinaryTensorSet,
        bounds: &BTreeMap<String, ShapeBounds>,
        gpu: &aixr_vulkan::VulkanBackend,
        max_resident_bytes: u64,
        cancel: &tg::CancellationToken,
    ) -> Result<BinaryTensorSet> {
        use aixr_vulkan::{GpuTypedTensor, TypedDType as G};
        fn dtype(t: &GpuTypedTensor) -> Result<DType> {
            Ok(match t.dtype() {
                G::F32 => DType::F32,
                G::F64 => DType::F64,
                G::I32 => DType::I32,
                G::I64 => DType::I64,
                G::U8 => DType::U8,
                G::Bool => DType::Bool,
                _ => return Err(invalid("resident selection graph dtype")),
            })
        }
        fn gpu_dtype(t: DType) -> G {
            match t {
                DType::F32 => G::F32,
                DType::F64 => G::F64,
                DType::I32 => G::I32,
                DType::I64 => G::I64,
                DType::U8 => G::U8,
                DType::Bool => G::Bool,
            }
        }
        fn resident_size(t: &GpuTypedTensor) -> u64 {
            t.resident_bytes().max(4)
        }
        fn resident_sum(values: &BTreeMap<String, GpuTypedTensor>) -> Result<u64> {
            values.values().try_fold(0u64, |v, t| {
                v.checked_add(resident_size(t))
                    .ok_or_else(|| invalid("resident graph live bytes overflow"))
            })
        }
        let checkpoint = || {
            if cancel.is_cancelled() {
                Err(invalid("dynamic resident graph cancelled"))
            } else {
                Ok(())
            }
        };
        let gpu_err = |e: aixr_vulkan::Error| invalid(format!("dynamic native Vulkan: {e}"));
        checkpoint()?;
        self.validate_bounds(bounds)?;
        let m = &self.model;
        let l = &self.limits;
        if !self.dynamic_selection() || self.dynamic_nms() || external.len() != m.inputs.len() {
            return Err(invalid("dynamic resident graph input/operator profile"));
        }
        let mut a = Admission {
            l,
            bytes: 0,
            work: 0,
            nodes: 0,
            edges: 0,
        };
        let mut bindings = BTreeMap::new();
        let mut uses = BTreeMap::<String, usize>::new();
        for n in &m.nodes {
            for id in n.inputs.iter().filter(|id| !id.is_empty()) {
                *uses.entry(id.clone()).or_insert(0) += 1;
            }
        }
        for d in &m.outputs {
            *uses.entry(d.name.clone()).or_insert(0) += 1;
        }
        let declared = m.intermediates.iter().chain(&m.outputs).fold(
            BTreeMap::<&str, Vec<&Declaration>>::new(),
            |mut map, d| {
                map.entry(&d.name).or_default().push(d);
                map
            },
        );
        let mut initial = BTreeMap::new();
        let mut initial_resident = 0u64;
        // Validate complete initial geometry and admission before transfer.
        for d in &m.inputs {
            let v = external
                .get(&d.name)
                .ok_or_else(|| invalid("resident missing external value"))?;
            let info = meta(v, l)?;
            declare(d, &info, &mut bindings, bounds)?;
            if let Some(ds) = declared.get(d.name.as_str()) {
                for d in ds {
                    declare(d, &info, &mut bindings, bounds)?;
                }
            }
            a.charge(info.logical_bytes, info.elements as u64)?;
            if uses.get(&d.name).copied().unwrap_or(0) != 0 {
                initial_resident = initial_resident
                    .checked_add(
                        gpu_dtype(info.dtype)
                            .resident_bytes_for(info.elements.max(1))
                            .map_err(gpu_err)?,
                    )
                    .ok_or_else(|| invalid("initial resident bytes overflow"))?;
                initial.insert(d.name.clone(), std::borrow::Cow::Borrowed(v));
            }
        }
        for (id, v) in &m.constants {
            let info = tg::native_value_info(v.shape.clone(), v.data.dtype(), l).map_err(err)?;
            a.charge(info.logical_bytes, info.elements as u64)?;
            if let Some(ds) = declared.get(id.as_str()) {
                for d in ds {
                    declare(d, &info, &mut bindings, bounds)?;
                }
            }
            if uses.get(id).copied().unwrap_or(0) != 0 {
                let b = to_binary(v, l)?;
                meta(&b, l)?;
                initial_resident = initial_resident
                    .checked_add(
                        gpu_dtype(info.dtype)
                            .resident_bytes_for(info.elements.max(1))
                            .map_err(gpu_err)?,
                    )
                    .ok_or_else(|| invalid("initial resident bytes overflow"))?;
                initial.insert(id.clone(), std::borrow::Cow::Owned(b));
            }
        }
        if initial_resident > max_resident_bytes {
            return Err(invalid("dynamic graph initial resident budget"));
        }
        let mut values = BTreeMap::<String, GpuTypedTensor>::new();
        for (id, v) in initial {
            checkpoint()?;
            values.insert(id, tg::upload_vulkan_binary(gpu, &v, l).map_err(err)?);
        }
        let mut known = BTreeMap::<String, Literal>::new();
        for original in &m.nodes {
            checkpoint()?;
            let mut n = original.clone();
            let live = resident_sum(&values)?;
            if live > max_resident_bytes {
                return Err(invalid("dynamic graph live resident budget"));
            }
            if matches!(n.op.as_str(), "NonZero" | "Compress") {
                let nz = n.op == "NonZero";
                let arity = if nz { 1 } else { 2 };
                Compiler::arity(&n, arity, arity)?;
                a.operations(1, arity)?;
                let x = values
                    .get(&n.inputs[0])
                    .ok_or_else(|| invalid("resident selection input missing"))?;
                let axis = if nz {
                    None
                } else {
                    match n.attrs.remove("axis") {
                        None => None,
                        Some(Attr::Int(i)) => Some(Compiler::axis(i, x.shape().len())?),
                        _ => return Err(invalid("resident Compress axis")),
                    }
                };
                if !n.attrs.is_empty() {
                    return Err(invalid("resident selection attributes"));
                }
                count(x.len(), 65_536, "resident selection element cap")?;
                let mask = if nz {
                    None
                } else {
                    let v = values
                        .get(&n.inputs[1])
                        .ok_or_else(|| invalid("resident Compress mask missing"))?;
                    if v.dtype() != G::Bool || v.shape().len() != 1 {
                        return Err(invalid("resident Compress BOOL mask"));
                    }
                    let len = axis.map_or(x.len(), |i| x.shape()[i]).min(v.len());
                    count(len, 65_536, "resident mask length cap")?;
                    Some(v)
                };
                let work = (x.len() as u64)
                    .checked_mul(if nz { x.shape().len() as u64 + 2 } else { 3 })
                    .and_then(|v| v.checked_add(mask.map_or(0, |x| x.len() as u64)))
                    .ok_or_else(|| invalid("resident selection work overflow"))?;
                a.charge(0, work)?;
                let dt = if nz { DType::I64 } else { dtype(x)? };
                let spare = max_resident_bytes
                    .checked_sub(live)
                    .and_then(|v| v.checked_sub(12))
                    .ok_or_else(|| invalid("dynamic selection resident output budget"))?;
                let max = l
                    .max_elements
                    .min(l.max_logical_bytes.saturating_sub(a.bytes) / dt.bytes())
                    .min(
                        usize::try_from(l.max_scalar_work.saturating_sub(a.work))
                            .unwrap_or(usize::MAX),
                    )
                    .min(
                        usize::try_from((spare / 4 * 4) / dt.bytes() as u64).unwrap_or(usize::MAX),
                    );
                let out = match mask {
                    None => gpu.typed_nonzero(x, max),
                    Some(mask) => gpu.typed_compress(x, mask, axis, max),
                }
                .map_err(gpu_err)?;
                a.output(out.shape(), dt)?;
                values.insert(n.outputs[0].clone(), out);
            } else {
                let mut c = Compiler::new(m, l);
                let mut feeds = BTreeMap::new();
                for (position, id) in n.inputs.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
                    let v = values
                        .get(id)
                        .ok_or_else(|| invalid("resident graph missing node input"))?;
                    if lowering_metadata(&n.op, position) && !c.constants.contains_key(id) {
                        let host = if let Some(x) = known.get(id).or_else(|| m.constants.get(id)) {
                            x.clone()
                        } else if let Some(x) = external.get(id) {
                            to_literal(x)
                        } else {
                            return Err(invalid("resident graph metadata requires an initial value or compiler-known Shape; device tensor readback forbidden"));
                        };
                        c.constants.insert(id.clone(), host);
                    }
                    if !feeds.contains_key(id) {
                        c.input(id.clone(), v.shape().to_vec(), dtype(v)?, None)?;
                        feeds.insert(id.clone(), v.clone());
                    }
                }
                c.lower(n.clone())?;
                c.graph.outputs = n
                    .outputs
                    .iter()
                    .filter(|id| !id.is_empty())
                    .cloned()
                    .collect();
                let plan = tg::validate(&c.graph, l).map_err(err)?;
                a.operations(c.graph.nodes.len(), c.edges)?;
                a.charge(plan.total_logical_bytes(), plan.estimated_scalar_work())?;
                // Segment admission includes the input leases already
                // counted as live. Credit only the exact feed payload sum.
                let credit = resident_sum(&feeds)?;
                let segment_budget = max_resident_bytes
                    .checked_sub(live)
                    .and_then(|v| v.checked_add(credit))
                    .ok_or_else(|| invalid("resident segment budget"))?;
                let report =
                    tg::execute_vulkan_resident(&plan, &feeds, gpu, segment_budget, cancel)
                        .map_err(err)?;
                for id in &c.graph.outputs {
                    if let Some(v) = c.constants.get(id) {
                        known.insert(id.clone(), v.clone());
                    }
                }
                values.extend(report.outputs);
            }
            checkpoint()?;
            for id in n.outputs.iter().filter(|id| !id.is_empty()) {
                let v = values
                    .get(id)
                    .ok_or_else(|| invalid("resident missing node output"))?;
                let info = tg::native_value_info(v.shape().to_vec(), dtype(v)?, l).map_err(err)?;
                for &d in &info.shape {
                    count(d, l.max_elements, "resident output axis")?;
                }
                if let Some(ds) = declared.get(id.as_str()) {
                    for d in ds {
                        declare(d, &info, &mut bindings, bounds)?;
                    }
                }
            }
            // Last consumer retirement; aliases keep their device lease.
            for id in n.inputs.iter().filter(|id| !id.is_empty()) {
                let rem = uses
                    .get_mut(id)
                    .ok_or_else(|| invalid("resident use count missing"))?;
                *rem = rem
                    .checked_sub(1)
                    .ok_or_else(|| invalid("resident use count underflow"))?;
                if *rem == 0 {
                    values.remove(id);
                    known.remove(id);
                }
            }
            for id in &n.outputs {
                if uses.get(id).copied().unwrap_or(0) == 0 {
                    values.remove(id);
                    known.remove(id);
                }
            }
            if resident_sum(&values)? > max_resident_bytes {
                return Err(invalid("dynamic graph live output budget"));
            }
        }
        let mut output = BinaryTensorSet::new();
        for d in &m.outputs {
            checkpoint()?;
            let v = values
                .get(&d.name)
                .ok_or_else(|| invalid("resident missing graph output"))?;
            output.insert(
                d.name.clone(),
                tg::download_vulkan_binary(gpu, v, l).map_err(err)?,
            );
        }
        Ok(output)
    }
}
