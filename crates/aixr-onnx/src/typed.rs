//! Checked symbolic ONNX specialization to the actual native six-dtype graph.
//! Input shape bindings are exact, output declarations independently verified,
//! and a bounded reusable cache is keyed by concrete shapes/dtypes of an
//! immutable parsed model. No external runtime dependency.
use crate::{
    invalid,
    typed_proto::{self, Attr, Declaration, Dimension, Model, Node},
    Result,
};
use aixr_typed_graph as tg;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeBounds {
    pub min: usize,
    pub max: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanLimits {
    pub max_plans: usize,
    pub max_retained_logical_bytes: usize,
}
impl Default for PlanLimits {
    fn default() -> Self {
        Self {
            max_plans: 8,
            max_retained_logical_bytes: 128 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlanStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_plans: usize,
    /// Conservative sum of native graph logical byte admission, not process RSS.
    pub retained_logical_bytes: usize,
}
pub struct TypedOnnxModel {
    model: Model,
    limits: tg::Limits,
    /// External vectors consumed as lowering metadata, not ordinary data.
    /// Their exact contents participate in the specialization key.
    metadata_inputs: BTreeMap<String, tg::DType>,
}
fn err(e: tg::GraphError) -> crate::ImportError {
    invalid(e.to_string())
}
fn count(v: usize, max: usize, label: &str) -> Result<()> {
    if v > max {
        Err(invalid(format!("{label} limit")))
    } else {
        Ok(())
    }
}
fn add(v: usize, w: usize) -> Result<usize> {
    v.checked_add(w)
        .ok_or_else(|| invalid("typed ONNX size overflow"))
}
fn declare(
    d: &Declaration,
    meta: &tg::ValueInfo,
    b: &mut BTreeMap<String, usize>,
    bounds: &BTreeMap<String, ShapeBounds>,
) -> Result<()> {
    if d.dtype != meta.dtype || d.shape.len() != meta.shape.len() {
        return Err(invalid(format!(
            "ONNX declared dtype/rank mismatch: {}",
            d.name
        )));
    }
    for (axis, (expected, &actual)) in d.shape.iter().zip(&meta.shape).enumerate() {
        match expected {
            Dimension::Fixed(n) if *n != actual => {
                return Err(invalid(format!(
                    "ONNX fixed dimension mismatch: {} axis {axis}",
                    d.name
                )))
            }
            Dimension::Symbol(s) => {
                if let Some(r) = bounds.get(s) {
                    if actual < r.min || actual > r.max {
                        return Err(invalid(format!("symbol {s} outside configured range")));
                    }
                }
                match b.get(s) {
                    Some(n) if *n != actual => {
                        return Err(invalid(format!("ONNX symbolic equality mismatch: {s}")))
                    }
                    Some(_) => {}
                    None => {
                        b.insert(s.clone(), actual);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}
fn check_structure(m: &Model, l: &tg::Limits) -> Result<()> {
    let mut all: BTreeSet<_> = m.constants.keys().cloned().collect();
    let mut declarations = BTreeSet::new();
    for x in &m.inputs {
        if !declarations.insert(x.name.clone()) {
            return Err(invalid("duplicate external ONNX input declaration"));
        }
        // Older IR may declare initializers as inputs. This profile refuses
        // overrides rather than treating fixed weights as mutable runtime data.
        if !all.insert(x.name.clone()) {
            return Err(invalid(
                "initializer is also a declared input; overriding unsupported",
            ));
        }
    }
    let supported = [
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Neg",
        "Abs",
        "Relu",
        "Exp",
        "Log",
        "Sqrt",
        "Sin",
        "Cos",
        "Tanh",
        "Sigmoid",
        "Softplus",
        "Equal",
        "Greater",
        "Less",
        "GreaterOrEqual",
        "LessOrEqual",
        "And",
        "Or",
        "Xor",
        "Not",
        "Where",
        "MatMul",
        "Gemm",
        "Softmax",
        "LogSoftmax",
        "LayerNormalization",
        "BatchNormalization",
        "InstanceNormalization",
        "Clip",
        "Min",
        "Max",
        "Identity",
        "Cast",
        "Shape",
        "Reshape",
        "Expand",
        "Transpose",
        "Concat",
        "ReduceSum",
        "ReduceMean",
        "ReduceMin",
        "ReduceMax",
        "ReduceProd",
        "ArgMax",
        "ArgMin",
        "ReduceL2",
        "ReduceL1",
        "ReduceSumSquare",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "Gather",
        "NonZero",
        "Compress",
        "OneHot",
        "Range",
        "CumSum",
        "Trilu",
        "GatherElements",
        "GatherND",
        "ScatterND",
        "ScatterElements",
        "Slice",
        "Squeeze",
        "Unsqueeze",
        "TopK",
        "Split",
        "Dropout",
        "Resize",
        "GridSample",
        "ConvTranspose",
        "Conv",
        "AveragePool",
        "MaxPool",
        "GlobalAveragePool",
        "GlobalMaxPool",
        "Pad",
        "Einsum",
        "NonMaxSuppression",
        "GRU",
        "LSTM",
    ];
    for n in &m.nodes {
        if !supported.contains(&n.op.as_str()) {
            return Err(invalid(format!("unsupported typed operator {}", n.op)));
        }
        let valid_outputs = match n.op.as_str() {
            "NonZero" | "Compress" => n.outputs.len() == 1 && !n.outputs[0].is_empty(),
            "TopK" => n.outputs.len() == 2 && !n.outputs[1].is_empty(),
            "MaxPool" => (1..=2).contains(&n.outputs.len()) && !n.outputs[0].is_empty(),
            "Split" => n.outputs.iter().all(|x| !x.is_empty()),
            "Dropout" => n.outputs.len() <= 2,
            "GRU" => (1..=2).contains(&n.outputs.len()) && n.outputs.iter().any(|x| !x.is_empty()),
            "LSTM" => (1..=3).contains(&n.outputs.len()) && n.outputs.iter().any(|x| !x.is_empty()),
            "LayerNormalization" => (1..=3).contains(&n.outputs.len()) && !n.outputs[0].is_empty(),
            "BatchNormalization" => {
                matches!(n.outputs.len(), 1 | 3) && n.outputs.iter().all(|x| !x.is_empty())
            }
            _ => n.outputs.len() == 1,
        };
        if !valid_outputs {
            return Err(invalid(format!("unsupported output arity of {}", n.op)));
        }
        if n.op == "GridSample" && m.opset < 16 {
            return Err(invalid("GridSample requires opset 16 or later"));
        }
        if n.op == "Trilu" && m.opset < 14 {
            return Err(invalid("Trilu requires opset 14 or later"));
        }
        for (i, input) in n.inputs.iter().enumerate() {
            if input.is_empty()
                && matches!(
                    (n.op.as_str(), i),
                    ("ReduceSum", 1)
                        | (
                            "ReduceMean"
                                | "ReduceMin"
                                | "ReduceMax"
                                | "ReduceProd"
                                | "ReduceL1"
                                | "ReduceL2"
                                | "ReduceSumSquare"
                                | "ReduceLogSum"
                                | "ReduceLogSumExp",
                            1
                        )
                        | ("Squeeze", 1)
                        | ("Slice", 3 | 4)
                        | ("Trilu", 1)
                        | ("Resize", 1..=3)
                        | ("Split", 1)
                        | ("Dropout", 1 | 2)
                        | ("ConvTranspose" | "Conv", 2)
                        | ("Pad", 2 | 3)
                        | ("Gemm" | "LayerNormalization", 2)
                        | ("Clip", 1 | 2)
                        | ("NonMaxSuppression", 2..=4)
                        | ("GRU", 3..=5)
                        | ("LSTM", 3..=7)
                )
            {
                continue;
            }
            if !all.contains(input) {
                return Err(invalid(format!(
                    "unknown or non-topological ONNX input {input}"
                )));
            }
        }
        for output in n.outputs.iter().filter(|x| !x.is_empty()) {
            if !all.insert(output.clone()) {
                return Err(invalid("duplicate ONNX value identifier"));
            }
        }
    }
    if m.nodes.iter().any(|n| n.op == "NonMaxSuppression")
        && (m.nodes.len() != 1
            || m.outputs.len() != 1
            || !m.intermediates.is_empty()
            || m.outputs[0].name != m.nodes[0].outputs[0])
    {
        return Err(invalid(
            "data-dependent NMS currently requires a standalone output graph",
        ));
    }
    let mut outputs = BTreeSet::new();
    for x in &m.outputs {
        if !all.contains(&x.name) || !outputs.insert(&x.name) {
            return Err(invalid("missing or duplicate ONNX output"));
        }
    }
    let mut mids = BTreeSet::new();
    for x in &m.intermediates {
        if !all.contains(&x.name) || !mids.insert(&x.name) {
            return Err(invalid(
                "missing or duplicate ONNX intermediate declaration",
            ));
        }
    }
    count(
        add(m.inputs.len(), m.constants.len())?,
        l.max_inputs,
        "typed ONNX inputs",
    )
}
pub fn import_typed(bytes: &[u8], limits: &tg::Limits) -> Result<TypedOnnxModel> {
    let model = typed_proto::model(bytes, limits)?;
    check_structure(&model, limits)?;
    let names: BTreeSet<_> = model.inputs.iter().map(|d| &d.name).collect();
    let mut metadata_inputs = BTreeMap::new();
    for node in &model.nodes {
        if node.op == "OneHot" {
            if let Some(name) = node.inputs.get(1) {
                if let Some(decl) = model.inputs.iter().find(|d| &d.name == name) {
                    if !matches!(decl.dtype, tg::DType::I32 | tg::DType::I64) {
                        return Err(invalid("OneHot depth input must be I32 or I64"));
                    }
                    if metadata_inputs
                        .insert(name.clone(), decl.dtype)
                        .is_some_and(|old| old != decl.dtype)
                    {
                        return Err(invalid("incompatible ONNX metadata consumers"));
                    }
                }
            }
        }
        if node.op == "Range" {
            for name in &node.inputs {
                if let Some(decl) = model.inputs.iter().find(|d| &d.name == name) {
                    if !matches!(
                        decl.dtype,
                        tg::DType::I32 | tg::DType::I64 | tg::DType::F32 | tg::DType::F64
                    ) {
                        return Err(invalid(
                            "native Range profile requires I32/I64/F32/F64 scalars",
                        ));
                    }
                    if metadata_inputs
                        .insert(name.clone(), decl.dtype)
                        .is_some_and(|old| old != decl.dtype)
                    {
                        return Err(invalid("incompatible ONNX metadata consumers"));
                    }
                }
            }
        }
        let positions: &[(usize, tg::DType)] = match node.op.as_str() {
            "ReduceSum" | "Reshape" | "Expand" | "Squeeze" | "Unsqueeze" | "TopK" | "Split" => {
                &[(1, tg::DType::I64)]
            }
            "ReduceMean" | "ReduceMin" | "ReduceMax" | "ReduceProd" | "ReduceL1" | "ReduceL2"
            | "ReduceSumSquare" | "ReduceLogSum" | "ReduceLogSumExp"
                if model.opset >= 18 =>
            {
                &[(1, tg::DType::I64)]
            }
            "GRU" | "LSTM" => &[(4, tg::DType::I32)],
            "Pad" => &[(1, tg::DType::I64), (3, tg::DType::I64)],
            "Resize" => &[
                (1, tg::DType::F32),
                (2, tg::DType::F32),
                (3, tg::DType::I64),
            ],
            "Slice" => &[
                (1, tg::DType::I64),
                (2, tg::DType::I64),
                (3, tg::DType::I64),
                (4, tg::DType::I64),
            ],
            _ => &[],
        };
        for &(position, dt) in positions {
            if let Some(name) = node.inputs.get(position).filter(|n| names.contains(n)) {
                if metadata_inputs
                    .insert(name.clone(), dt)
                    .is_some_and(|old| old != dt)
                {
                    return Err(invalid("incompatible ONNX metadata consumers"));
                }
            }
        }
    }
    Ok(TypedOnnxModel {
        model,
        limits: limits.clone(),
        metadata_inputs,
    })
}
pub fn load_typed(path: &Path, limits: &tg::Limits) -> Result<TypedOnnxModel> {
    import_typed(
        &aixr_graph::io::read_bounded(path, limits.max_file_bytes)?,
        limits,
    )
}
#[derive(Debug, PartialEq, Eq)]
enum MetaKey {
    I64(Vec<i64>),
    I32(Vec<i32>),
    F32(Vec<u32>),
    F64(Vec<u64>),
}
impl MetaKey {
    fn literal(&self) -> tg::Data {
        match self {
            Self::I64(v) => tg::Data::I64(v.clone()),
            Self::I32(v) => tg::Data::I32(v.clone()),
            Self::F64(bits) => tg::Data::F64(
                bits.iter()
                    .map(|&v| tg::FloatScalar::from_value(f64::from_bits(v)))
                    .collect(),
            ),
            Self::F32(bits) => tg::Data::F32(
                bits.iter()
                    .map(|&v| tg::FloatScalar::from_value(f64::from(f32::from_bits(v))))
                    .collect(),
            ),
        }
    }
}
#[derive(Debug, PartialEq, Eq)]
struct InputKey {
    shape: Vec<usize>,
    dtype: tg::DType,
    metadata: Option<MetaKey>,
}
type ShapeKey = Vec<InputKey>;
impl TypedOnnxModel {
    pub fn inputs(&self) -> &[Declaration] {
        &self.model.inputs
    }
    pub fn outputs(&self) -> &[Declaration] {
        &self.model.outputs
    }
    fn validate_bounds(&self, bounds: &BTreeMap<String, ShapeBounds>) -> Result<()> {
        let symbols: BTreeSet<_> = self
            .model
            .inputs
            .iter()
            .chain(&self.model.outputs)
            .chain(&self.model.intermediates)
            .flat_map(|d| &d.shape)
            .filter_map(|d| {
                if let Dimension::Symbol(s) = d {
                    Some(s)
                } else {
                    None
                }
            })
            .collect();
        for (k, v) in bounds {
            if !symbols.contains(k) || v.min > v.max || v.max > self.limits.max_elements {
                return Err(invalid("unknown symbol or invalid shape range"));
            }
        }
        Ok(())
    }
    fn key_from<'a>(
        &self,
        external: impl Iterator<Item = (&'a String, (&'a [usize], tg::DType))>,
        metadata: impl Fn(&str, usize, tg::DType) -> Result<MetaKey>,
    ) -> Result<ShapeKey> {
        let map: BTreeMap<_, _> = external.collect();
        if map.len() != self.model.inputs.len() {
            return Err(invalid("ONNX external input count mismatch"));
        }
        self.model
            .inputs
            .iter()
            .map(|d| {
                let (shape, dt) = map
                    .get(&d.name)
                    .ok_or_else(|| invalid(format!("missing input {}", d.name)))?;
                if *dt != d.dtype {
                    return Err(invalid("ONNX external input dtype mismatch"));
                }
                if shape.iter().any(|&v| v > self.limits.max_elements) {
                    return Err(invalid("ONNX input axis limit"));
                }
                let metadata = if let Some(expected) = self.metadata_inputs.get(&d.name) {
                    let one_hot_depth = self
                        .model
                        .nodes
                        .iter()
                        .any(|n| n.op == "OneHot" && n.inputs.get(1) == Some(&d.name));
                    let range_scalar = self
                        .model
                        .nodes
                        .iter()
                        .any(|n| n.op == "Range" && n.inputs.contains(&d.name));
                    if dt != expected
                        || (if range_scalar {
                            !shape.is_empty()
                        } else if one_hot_depth {
                            !(shape.is_empty() || *shape == [1])
                        } else {
                            shape.len() != 1
                        })
                    {
                        return Err(invalid("dynamic ONNX metadata dtype/rank mismatch"));
                    }
                    let metadata_len = if shape.is_empty() { 1 } else { shape[0] };
                    // ROI can describe both endpoints of each axis. All
                    // metadata is admitted before copying exact payload bits.
                    let max = match expected {
                        tg::DType::I64
                            if self
                                .model
                                .nodes
                                .iter()
                                .any(|n| n.op == "Pad" && n.inputs.get(1) == Some(&d.name)) =>
                        {
                            add(self.limits.max_rank, self.limits.max_rank)?
                        }
                        tg::DType::I64 => self.limits.max_rank,
                        tg::DType::I32 => self
                            .limits
                            .max_elements
                            .min(self.limits.max_logical_bytes / 4),
                        tg::DType::F32 => add(self.limits.max_rank, self.limits.max_rank)?,
                        tg::DType::F64 if range_scalar => 1,
                        _ => return Err(invalid("unsupported metadata dtype")),
                    };
                    count(metadata_len, max, "metadata vector length")?;
                    Some(metadata(&d.name, metadata_len, *dt)?)
                } else {
                    None
                };
                Ok(InputKey {
                    shape: shape.to_vec(),
                    dtype: *dt,
                    metadata,
                })
            })
            .collect()
    }
    pub fn specialize(
        &self,
        external: &tg::TensorSet,
        bounds: &BTreeMap<String, ShapeBounds>,
    ) -> Result<tg::Graph> {
        self.validate_bounds(bounds)?;
        if self.dynamic_selection() {
            return Err(invalid(
                "data-dependent selection requires TypedOnnxSession",
            ));
        }
        if self.dynamic_nms() {
            return Err(invalid(
                "NMS requires runtime data-dependent output shape; use TypedOnnxSession",
            ));
        }
        if !self.metadata_inputs.is_empty() {
            // A raw exported Graph has no runtime guard for specialization
            // values. Never let a caller reuse a shape-only graph with stale
            // axes/reshape data. The session checks these values on each run.
            return Err(invalid(
                "value-dependent ONNX graph requires TypedOnnxSession",
            ));
        }
        let key = self.key_from(
            external
                .iter()
                .map(|(k, v)| (k, (v.shape.as_slice(), v.data.dtype()))),
            |_, _, _| Err(invalid("unexpected specialization metadata")),
        )?;
        self.compile(&key, bounds).map(|p| p.0)
    }
    fn compile(
        &self,
        key: &ShapeKey,
        bounds: &BTreeMap<String, ShapeBounds>,
    ) -> Result<(tg::Graph, tg::ValidatedGraph)> {
        let mut c = Compiler::new(&self.model, &self.limits);
        let mut bindings = BTreeMap::new();
        for (d, item) in self.model.inputs.iter().zip(key) {
            let info =
                tg::native_value_info(item.shape.clone(), item.dtype, &self.limits).map_err(err)?;
            declare(d, &info, &mut bindings, bounds)?;
            c.input(d.name.clone(), item.shape.clone(), item.dtype, None)?;
            if let Some(data) = &item.metadata {
                // Only compile-time interpretation. The graph still has the
                // true external input, including any ordinary data consumers.
                c.constants.insert(
                    d.name.clone(),
                    tg::Literal {
                        shape: item.shape.clone(),
                        data: data.literal(),
                    },
                );
            }
        }
        for (id, lit) in &self.model.constants {
            c.constant(id.clone(), lit.clone())?;
        }
        for n in &self.model.nodes {
            c.lower(n.clone())?;
        }
        for d in self.model.intermediates.iter().chain(&self.model.outputs) {
            let v = c.info(&d.name)?;
            declare(d, v, &mut bindings, bounds)?;
        }
        c.graph.outputs = self.model.outputs.iter().map(|x| x.name.clone()).collect();
        let v = tg::validate(&c.graph, &self.limits).map_err(err)?;
        Ok((c.graph, v))
    }
}

struct Cached {
    key: ShapeKey,
    plan: Arc<tg::ValidatedGraph>,
}
/// Model and limits are immutable for cache lifetime. LRU is local to one
/// session; failed specialization leaves resident entries unchanged.
pub struct TypedOnnxSession {
    model: TypedOnnxModel,
    bounds: BTreeMap<String, ShapeBounds>,
    config: PlanLimits,
    plans: Vec<Cached>,
    stats: PlanStats,
}
impl TypedOnnxSession {
    pub fn new(
        model: TypedOnnxModel,
        bounds: BTreeMap<String, ShapeBounds>,
        config: PlanLimits,
    ) -> Result<Self> {
        if config.max_plans == 0
            || config.max_plans > 1024
            || config.max_retained_logical_bytes == 0
        {
            return Err(invalid("invalid specialization cache limits"));
        }
        model.validate_bounds(&bounds)?;
        Ok(Self {
            model,
            bounds,
            config,
            plans: vec![],
            stats: PlanStats::default(),
        })
    }
    pub fn stats(&self) -> PlanStats {
        self.stats
    }
    pub fn clear(&mut self) {
        self.plans.clear();
        self.stats.resident_plans = 0;
        self.stats.retained_logical_bytes = 0;
    }
    fn plan(&mut self, key: ShapeKey) -> Result<Arc<tg::ValidatedGraph>> {
        if let Some(i) = self.plans.iter().position(|p| p.key == key) {
            let p = self.plans.remove(i);
            let plan = p.plan.clone();
            self.plans.push(p);
            self.stats.hits = self.stats.hits.saturating_add(1);
            return Ok(plan);
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        let (_, plan) = self.model.compile(&key, &self.bounds)?;
        let bytes = plan.total_logical_bytes();
        if bytes > self.config.max_retained_logical_bytes {
            return Err(invalid("specialized native graph exceeds cache budget"));
        }
        while self.plans.len() >= self.config.max_plans
            || add(self.stats.retained_logical_bytes, bytes)?
                > self.config.max_retained_logical_bytes
        {
            let old = self.plans.remove(0);
            self.stats.retained_logical_bytes -= old.plan.total_logical_bytes();
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        let plan = Arc::new(plan);
        self.stats.retained_logical_bytes = add(self.stats.retained_logical_bytes, bytes)?;
        self.plans.push(Cached {
            key,
            plan: plan.clone(),
        });
        self.stats.resident_plans = self.plans.len();
        Ok(plan)
    }
    pub fn run(&mut self, external: &tg::TensorSet) -> Result<tg::ExecutionReport> {
        if self.model.dynamic_selection() {
            return self.run_selection(external);
        }
        if self.model.dynamic_nms() {
            return self.run_nms(external);
        }
        let key = self.model.key_from(
            external
                .iter()
                .map(|(k, v)| (k, (v.shape.as_slice(), v.data.dtype()))),
            |name, len, _dt| match &external[name].data {
                tg::Data::I64(v) if v.len() == len => Ok(MetaKey::I64(v.clone())),
                tg::Data::I32(v) if v.len() == len => Ok(MetaKey::I32(v.clone())),
                tg::Data::F64(v) if v.len() == len => Ok(MetaKey::F64(
                    v.iter().map(|x| x.value().to_bits()).collect(),
                )),
                tg::Data::F32(v) if v.len() == len => Ok(MetaKey::F32(
                    v.iter().map(|x| (x.value() as f32).to_bits()).collect(),
                )),
                _ => Err(invalid("ONNX metadata element count mismatch")),
            },
        )?;
        let plan = self.plan(key)?;
        tg::execute_validated(&plan, external).map_err(err)
    }
    pub fn run_binary(&mut self, external: &tg::BinaryTensorSet) -> Result<tg::BinaryTensorSet> {
        if self.model.dynamic_selection() {
            return self.run_binary_selection(external);
        }
        if self.model.dynamic_nms() {
            return self.run_binary_nms(external);
        }
        let key = self.model.key_from(
            external
                .iter()
                .map(|(k, v)| (k, (v.shape.as_slice(), v.dtype))),
            |name, len, dt| {
                let b = &external[name].bytes;
                if b.len()
                    != len
                        .checked_mul(dt.bytes())
                        .ok_or_else(|| invalid("metadata byte overflow"))?
                {
                    return Err(invalid("ONNX metadata byte length mismatch"));
                }
                match dt {
                    tg::DType::I64 => Ok(MetaKey::I64(
                        b.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|x| i64::from_le_bytes(*x))
                            .collect(),
                    )),
                    tg::DType::I32 => Ok(MetaKey::I32(
                        b.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|x| i32::from_le_bytes(*x))
                            .collect(),
                    )),
                    tg::DType::F64 => Ok(MetaKey::F64(
                        b.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|x| u64::from_le_bytes(*x))
                            .collect(),
                    )),
                    tg::DType::F32 => Ok(MetaKey::F32(
                        b.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|x| u32::from_le_bytes(*x))
                            .collect(),
                    )),
                    _ => Err(invalid("unsupported metadata dtype")),
                }
            },
        )?;
        let plan = self.plan(key)?;
        tg::execute_binary_validated(&plan, external, &self.model.limits).map_err(err)
    }
}
struct Compiler<'a> {
    graph: tg::Graph,
    opset: i64,
    l: &'a tg::Limits,
    values: BTreeMap<String, tg::ValueInfo>,
    constants: BTreeMap<String, tg::Literal>,
    reserved: BTreeSet<String>,
    generated: usize,
    logical_bytes: usize,
    edges: usize,
}
impl<'a> Compiler<'a> {
    fn new(m: &Model, l: &'a tg::Limits) -> Self {
        let reserved = m
            .inputs
            .iter()
            .chain(&m.outputs)
            .chain(&m.intermediates)
            .map(|x| x.name.clone())
            .chain(m.constants.keys().cloned())
            .chain(m.nodes.iter().flat_map(|n| n.outputs.iter().cloned()))
            .chain(m.nodes.iter().flat_map(|n| n.inputs.iter().cloned()))
            .collect();
        Self {
            opset: m.opset,
            graph: tg::Graph {
                version: 1,
                inputs: vec![],
                nodes: vec![],
                outputs: vec![],
            },
            l,
            values: BTreeMap::new(),
            constants: BTreeMap::new(),
            reserved,
            generated: 0,
            logical_bytes: 0,
            edges: 0,
        }
    }
    fn info(&self, id: &str) -> Result<&tg::ValueInfo> {
        self.values
            .get(id)
            .ok_or_else(|| invalid(format!("missing typed ONNX value {id}")))
    }
    fn generated(&mut self) -> Result<String> {
        loop {
            let id = format!("_aixr_onnx_{}", self.generated);
            self.generated = add(self.generated, 1)?;
            if self.reserved.insert(id.clone()) {
                return Ok(id);
            }
        }
    }
    fn record(&mut self, id: &str, info: tg::ValueInfo) -> Result<()> {
        if info.shape.iter().any(|&x| x > self.l.max_elements) {
            return Err(invalid("specialized ONNX dimension limit"));
        }
        if self.values.contains_key(id) {
            return Err(invalid("duplicate lowered ONNX value"));
        }
        self.logical_bytes = add(self.logical_bytes, info.logical_bytes)?;
        count(
            self.logical_bytes,
            self.l.max_logical_bytes,
            "typed ONNX graph logical bytes",
        )?;
        self.values.insert(id.to_owned(), info);
        Ok(())
    }
    fn input(
        &mut self,
        id: String,
        shape: Vec<usize>,
        dtype: tg::DType,
        constant: Option<tg::Data>,
    ) -> Result<()> {
        count(
            add(self.graph.inputs.len(), 1)?,
            self.l.max_inputs,
            "lowered inputs",
        )?;
        let info = tg::native_value_info(shape.clone(), dtype, self.l).map_err(err)?;
        self.record(&id, info)?;
        self.graph.inputs.push(tg::Input {
            id,
            shape,
            dtype,
            constant,
        });
        Ok(())
    }
    fn constant(&mut self, id: String, lit: tg::Literal) -> Result<()> {
        self.input(
            id.clone(),
            lit.shape.clone(),
            lit.data.dtype(),
            Some(lit.data.clone()),
        )?;
        self.constants.insert(id, lit);
        Ok(())
    }
    fn i64_constant(&mut self, shape: Vec<usize>, data: Vec<i64>) -> Result<String> {
        let id = self.generated()?;
        self.constant(
            id.clone(),
            tg::Literal {
                shape,
                data: tg::Data::I64(data),
            },
        )?;
        Ok(id)
    }
    fn emit(&mut self, id: String, inputs: Vec<String>, op: tg::Op) -> Result<String> {
        count(
            add(self.graph.nodes.len(), 1)?,
            self.l.max_nodes,
            "lowered ONNX nodes",
        )?;
        self.edges = add(self.edges, inputs.len())?;
        count(self.edges, self.l.max_edges, "lowered ONNX edges")?;
        let args: Vec<_> = inputs
            .iter()
            .map(|id| self.info(id))
            .collect::<Result<Vec<_>>>()?;
        let info = tg::infer_native_value(&op, &args, self.l).map_err(err)?;
        self.record(&id, info)?;
        self.graph.nodes.push(tg::Node {
            id: id.clone(),
            inputs,
            op,
        });
        Ok(id)
    }
    fn tmp(&mut self, inputs: Vec<String>, op: tg::Op) -> Result<String> {
        let id = self.generated()?;
        self.emit(id, inputs, op)
    }
    fn const_ints(&self, id: &str) -> Result<Vec<i64>> {
        let v=self.constants.get(id).ok_or_else(||invalid("ONNX shape/axis input must be compile-time I64 vector (including specialized Shape)"))?;
        match &v.data {
            tg::Data::I64(x) if v.shape.len() == 1 => Ok(x.clone()),
            _ => Err(invalid("ONNX shape/axis input must be rank-one I64")),
        }
    }
    fn arity(n: &Node, min: usize, max: usize) -> Result<()> {
        if !(min..=max).contains(&n.inputs.len()) {
            Err(invalid(format!("invalid {} arity", n.op)))
        } else {
            Ok(())
        }
    }
    fn take_int(n: &mut Node, key: &str, default: Option<i64>) -> Result<i64> {
        match n.attrs.remove(key) {
            Some(Attr::Int(v)) => Ok(v),
            None => default.ok_or_else(|| invalid(format!("missing {key} attribute"))),
            _ => Err(invalid(format!("{key} must be INT"))),
        }
    }
    fn flag(n: &mut Node, key: &str, default: bool) -> Result<bool> {
        match Self::take_int(n, key, Some(i64::from(default)))? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid(format!("{key} must be 0 or 1"))),
        }
    }
    fn axes_attr(n: &mut Node, key: &str) -> Result<Option<Vec<i64>>> {
        match n.attrs.remove(key) {
            Some(Attr::Ints(v)) => Ok(Some(v)),
            None => Ok(None),
            _ => Err(invalid(format!("{key} must be INTS"))),
        }
    }
    fn axis(axis: i64, rank: usize) -> Result<usize> {
        let r = i64::try_from(rank).map_err(|_| invalid("rank overflow"))?;
        let a = if axis < 0 {
            axis.checked_add(r)
                .ok_or_else(|| invalid("negative axis overflow"))?
        } else {
            axis
        };
        if !(0..r).contains(&a) {
            return Err(invalid("ONNX axis outside rank"));
        }
        Ok(a as usize)
    }
    fn axes(axes: &[i64], rank: usize) -> Result<Vec<usize>> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for &x in axes {
            let x = Self::axis(x, rank)?;
            if !seen.insert(x) {
                return Err(invalid("duplicate ONNX axis"));
            }
            out.push(x);
        }
        Ok(out)
    }
    fn reshape(&self, source: &[usize], target: &[i64], allowzero: bool) -> Result<Vec<usize>> {
        count(target.len(), self.l.max_rank, "reshape rank")?;
        let count_elements = |s: &[usize]| {
            tg::native_value_info(s.to_vec(), tg::DType::U8, self.l)
                .map(|v| v.elements)
                .map_err(err)
        };
        let n = count_elements(source)?;
        let mut out = vec![];
        let mut inferred = None;
        for (i, &value) in target.iter().enumerate() {
            out.push(match value {
                -1 => {
                    if inferred.replace(i).is_some() {
                        return Err(invalid("multiple inferred reshape dims"));
                    }
                    1
                }
                0 if allowzero => 0,
                0 => *source
                    .get(i)
                    .ok_or_else(|| invalid("reshape copied axis missing"))?,
                v if v > 0 => usize::try_from(v).map_err(|_| invalid("reshape dim overflow"))?,
                _ => return Err(invalid("invalid reshape dimension")),
            });
        }
        let known = count_elements(&out)?;
        if let Some(i) = inferred {
            if known == 0 || n % known != 0 {
                return Err(invalid("ambiguous/nondivisible reshape inference"));
            }
            out[i] = n / known;
        }
        if count_elements(&out)? != n {
            return Err(invalid("reshape element mismatch"));
        }
        Ok(out)
    }
    fn indices64(&mut self, id: String) -> Result<String> {
        match self.info(&id)?.dtype {
            tg::DType::I64 => Ok(id),
            tg::DType::I32 => self.tmp(
                vec![id],
                tg::Op::Cast {
                    to: tg::DType::I64,
                    mode: tg::CastMode::Checked,
                },
            ),
            _ => Err(invalid("ONNX index dtype must be INT32 or INT64")),
        }
    }
    /// Native negative-index normalization for arbitrary tensor indices. The
    /// signed check occurs on device/CPU graph, not during shape specialization.
    fn normalize_indices(&mut self, id: String, dim: usize) -> Result<String> {
        let ix = self.indices64(id)?;
        let zero = self.i64_constant(vec![], vec![0])?;
        let width = self.i64_constant(
            vec![],
            vec![i64::try_from(dim).map_err(|_| invalid("index dimension overflow"))?],
        )?;
        let negative = self.tmp(
            vec![ix.clone(), zero],
            tg::Op::Compare {
                op: tg::Compare::Lt,
            },
        )?;
        let wrapped = self.tmp(
            vec![ix.clone(), width],
            tg::Op::IntegerBinary {
                op: tg::IntegerBinary::Add,
                overflow: tg::Overflow::Wrapping,
            },
        )?;
        self.tmp(vec![negative, wrapped, ix], tg::Op::Select)
    }
    /// Vectorized negative-index normalization for ONNX coordinate indices.
    /// This intentionally does not clamp: out-of-range positive or negative
    /// indices remain invalid for the native coordinate kernel.
    fn normalize_nd_indices(&mut self, ix: String, dims: &[usize]) -> Result<String> {
        let width = dims.len();
        let dims = dims
            .iter()
            .map(|&v| i64::try_from(v).map_err(|_| invalid("coordinate dimension overflow")))
            .collect::<Result<Vec<_>>>()?;
        let zero = self.i64_constant(vec![], vec![0])?;
        let dims = self.i64_constant(vec![width], dims)?;
        let negative = self.tmp(
            vec![ix.clone(), zero],
            tg::Op::Compare {
                op: tg::Compare::Lt,
            },
        )?;
        let wrapped = self.tmp(
            vec![ix.clone(), dims],
            tg::Op::IntegerBinary {
                op: tg::IntegerBinary::Add,
                overflow: tg::Overflow::Wrapping,
            },
        )?;
        self.tmp(vec![negative, wrapped, ix], tg::Op::Select)
    }
    /// ScatterElements maps every update element to a full coordinate in
    /// the destination. The native ScatterNdSet kernel supports all six
    /// dtypes, unlike the legacy axis-set op which is integer-only. Build
    /// the coordinate columns from bounded row-major metadata; the actual
    /// index column is dynamic and normalized in the native graph.
    fn scatter_elements_indices(
        &mut self,
        index: String,
        data_shape: &[usize],
        axis: usize,
    ) -> Result<String> {
        let info = self.info(&index)?.clone();
        let rank = data_shape.len();
        if info.shape.len() != rank
            || info
                .shape
                .iter()
                .enumerate()
                .any(|(i, &d)| i != axis && d > data_shape[i])
        {
            return Err(invalid("ScatterElements index shape exceeds destination"));
        }
        let mut output_shape = info.shape.clone();
        output_shape.push(rank);
        let coord_info =
            tg::native_value_info(output_shape, tg::DType::I64, self.l).map_err(err)?;
        count(
            add(self.logical_bytes, coord_info.logical_bytes)?,
            self.l.max_logical_bytes,
            "ScatterElements coordinate bytes",
        )?;
        let mut strides = vec![1usize; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1]
                .checked_mul(info.shape[i + 1])
                .ok_or_else(|| invalid("ScatterElements index strides overflow"))?;
        }
        let normalized = self.normalize_indices(index, data_shape[axis])?;
        let mut expanded_shape = info.shape.clone();
        expanded_shape.push(1);
        let mut columns = Vec::with_capacity(rank);
        for i in 0..rank {
            let id = if i == axis {
                self.tmp(
                    vec![normalized.clone()],
                    tg::Op::Reshape {
                        shape: expanded_shape.clone(),
                    },
                )?
            } else {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(info.elements)
                    .map_err(|_| invalid("ScatterElements coordinate allocation failed"))?;
                for flat in 0..info.elements {
                    let c = (flat / strides[i]) % info.shape[i];
                    values.push(
                        i64::try_from(c)
                            .map_err(|_| invalid("ScatterElements coordinate overflow"))?,
                    );
                }
                self.i64_constant(expanded_shape.clone(), values)?
            };
            columns.push(id);
        }
        self.tmp(columns, tg::Op::Concat { axis: rank })
    }
    fn reduce(&mut self, n: &mut Node, shape: &[usize], dt: tg::DType) -> Result<tg::Op> {
        let rank = shape.len();
        let keepdim = Self::flag(n, "keepdims", true)?;
        let axes = if n.op == "ReduceSum" || self.opset >= 18 {
            Self::arity(n, 1, 2)?;
            let noop = Self::flag(n, "noop_with_empty_axes", false)?;
            let x = if n.inputs.len() == 2 && !n.inputs[1].is_empty() {
                self.const_ints(&n.inputs[1])?
            } else {
                vec![]
            };
            n.inputs.truncate(1);
            if x.is_empty() && !noop {
                (0..rank).collect()
            } else {
                Self::axes(&x, rank)?
            }
        } else {
            Self::arity(n, 1, 1)?;
            match Self::axes_attr(n, "axes")? {
                None => (0..rank).collect(),
                Some(x) if x.is_empty() => (0..rank).collect(),
                Some(x) => Self::axes(&x, rank)?,
            }
        };
        // Native reductions reject a min/max lane with zero elements. ONNX
        // defines the empty set identities, so lower such lanes to an actual
        // scalar constant and a native broadcast. Output axes that are not
        // reduced may themselves be zero: these create no output elements
        // and never need an identity.
        if matches!(n.op.as_str(), "ReduceMin" | "ReduceMax") {
            let reduced_shape: Vec<_> = shape
                .iter()
                .enumerate()
                .filter_map(|(axis, &dim)| {
                    if axes.contains(&axis) {
                        keepdim.then_some(1)
                    } else {
                        Some(dim)
                    }
                })
                .collect();
            if axes.iter().any(|&axis| shape[axis] == 0) && !reduced_shape.contains(&0) {
                let min = n.op == "ReduceMin";
                let identity = tg::FloatScalar::from_value(if min {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                });
                let data = match dt {
                    tg::DType::F32 => tg::Data::F32(vec![identity]),
                    tg::DType::F64 => tg::Data::F64(vec![identity]),
                    tg::DType::I32 => tg::Data::I32(vec![if min { i32::MAX } else { i32::MIN }]),
                    tg::DType::I64 => tg::Data::I64(vec![if min { i64::MAX } else { i64::MIN }]),
                    tg::DType::U8 => tg::Data::U8(vec![if min { u8::MAX } else { u8::MIN }]),
                    tg::DType::Bool => return Err(invalid("Bool extrema require opset20")),
                };
                let id = self.generated()?;
                self.constant(
                    id.clone(),
                    tg::Literal {
                        shape: vec![],
                        data,
                    },
                )?;
                n.inputs = vec![id];
                return Ok(tg::Op::Broadcast {
                    shape: reduced_shape,
                });
            }
        }
        if axes.is_empty() {
            // Includes scalar reduction with omitted axes. Validate dtype
            // before changing the opcode, so no-op cannot accept Bool Sum.
            if (dt.is_float() && n.op != "ReduceProd")
                || matches!(dt, tg::DType::I32 | tg::DType::I64) && n.op != "ReduceMean"
                || dt == tg::DType::U8 && matches!(n.op.as_str(), "ReduceMin" | "ReduceMax")
            {
                return Ok(tg::Op::Reshape {
                    shape: shape.to_vec(),
                });
            }
        }
        if dt.is_float() {
            let op = match n.op.as_str() {
                "ReduceSum" => tg::FloatReduce::Sum,
                "ReduceMean" => tg::FloatReduce::Mean,
                "ReduceMin" => tg::FloatReduce::Min,
                "ReduceMax" => tg::FloatReduce::Max,
                _ => return Err(invalid("unsupported floating reduction")),
            };
            Ok(tg::Op::FloatReduceAxes { op, axes, keepdim })
        } else {
            if !(matches!(dt, tg::DType::I32 | tg::DType::I64)
                || dt == tg::DType::U8 && matches!(n.op.as_str(), "ReduceMin" | "ReduceMax"))
            {
                return Err(invalid("unsupported integer reduction dtype"));
            }
            let op = match n.op.as_str() {
                "ReduceSum" => tg::IntegerReduce::Sum,
                "ReduceProd" => tg::IntegerReduce::Product,
                "ReduceMin" => tg::IntegerReduce::Min,
                "ReduceMax" => tg::IntegerReduce::Max,
                _ => return Err(invalid("unsupported integer reduction")),
            };
            Ok(tg::Op::IntegerReduceAxes {
                op,
                axes,
                keepdim,
                overflow: tg::Overflow::Wrapping,
            })
        }
    }
    fn lower(&mut self, mut n: Node) -> Result<()> {
        use tg::{Binary as F, FloatUnary as U, IntegerBinary as I, Op, Overflow};
        if n.inputs.is_empty() {
            return Err(invalid("typed ONNX op requires inputs"));
        }
        let a = self.info(&n.inputs[0])?.clone();
        let dt = a.dtype;
        let rank = a.shape.len();
        match n.op.as_str() {
            "TopK" => return self.lower_topk(n, a),
            "ArgMax" | "ArgMin" => return self.lower_arg_extremum(n, a),
            "ReduceL2" | "ReduceL1" | "ReduceSumSquare" | "ReduceLogSum" | "ReduceLogSumExp" => {
                return self.lower_composite_reduction(n, a)
            }
            "Split" => return self.lower_split(n, a),
            "Dropout" => return self.lower_dropout(n, a),
            "Resize" => return self.lower_resize(n, a),
            "GridSample" => return self.lower_grid_sample(n, a),
            "ConvTranspose" => return self.lower_conv_transpose(n, a),
            "Conv" => return self.lower_conv(n, a),
            "Pad" => return self.lower_pad(n, a),
            "AveragePool" | "MaxPool" | "GlobalAveragePool" | "GlobalMaxPool" => {
                return self.lower_pool(n, a)
            }
            "Einsum" => return self.lower_einsum(n),
            "GRU" | "LSTM" => return self.lower_recurrent(n, a),
            "Gemm" => return self.lower_gemm(n, a),
            "Softmax" | "LogSoftmax" => return self.lower_normalized_exp(n, a),
            "LayerNormalization" => return self.lower_layer_normalization(n, a),
            "BatchNormalization" | "InstanceNormalization" => return self.lower_channel_norm(n, a),
            "Clip" => return self.lower_clip(n, a),
            _ => {}
        }
        if n.outputs.len() != 1 {
            return Err(invalid("unsupported multiple native outputs"));
        }
        let op = match n.op.as_str() {
            "Add" | "Sub" | "Mul" | "Div" => {
                Self::arity(&n, 2, 2)?;
                if dt.is_float() {
                    Op::FloatBinary {
                        op: match n.op.as_str() {
                            "Add" => F::Add,
                            "Sub" => F::Sub,
                            "Mul" => F::Mul,
                            _ => F::Div,
                        },
                    }
                } else {
                    if !matches!(dt, tg::DType::I32 | tg::DType::I64) {
                        return Err(invalid(
                            "typed opset13 arithmetic integer dtype unsupported",
                        ));
                    }
                    Op::IntegerBinary {
                        op: match n.op.as_str() {
                            "Add" => I::Add,
                            "Sub" => I::Sub,
                            "Mul" => I::Mul,
                            _ => I::Div,
                        },
                        overflow: if n.op == "Div" {
                            Overflow::Checked
                        } else {
                            Overflow::Wrapping
                        },
                    }
                }
            }
            "Neg" | "Abs" | "Relu" | "Exp" | "Log" | "Sqrt" | "Sin" | "Cos" | "Tanh"
            | "Sigmoid" | "Softplus" => {
                Self::arity(&n, 1, 1)?;
                if dt.is_float() {
                    Op::FloatUnary {
                        op: match n.op.as_str() {
                            "Neg" => U::Neg,
                            "Abs" => U::Abs,
                            "Relu" => U::Relu,
                            "Exp" => U::Exp,
                            "Log" => U::Log,
                            "Sqrt" => U::Sqrt,
                            "Sin" => U::Sin,
                            "Cos" => U::Cos,
                            "Tanh" => U::Tanh,
                            "Sigmoid" => U::Sigmoid,
                            _ => U::Softplus,
                        },
                    }
                } else if matches!(dt, tg::DType::I32 | tg::DType::I64)
                    && matches!(n.op.as_str(), "Neg" | "Abs")
                {
                    Op::IntegerUnary {
                        op: if n.op == "Neg" {
                            tg::IntegerUnary::Neg
                        } else {
                            tg::IntegerUnary::Abs
                        },
                        overflow: Overflow::Wrapping,
                    }
                } else {
                    return Err(invalid("unsupported typed unary dtype"));
                }
            }
            "Equal" | "Greater" | "Less" | "GreaterOrEqual" | "LessOrEqual" => {
                Self::arity(&n, 2, 2)?;
                Op::Compare {
                    op: match n.op.as_str() {
                        "Equal" => tg::Compare::Eq,
                        "Greater" => tg::Compare::Gt,
                        "Less" => tg::Compare::Lt,
                        "GreaterOrEqual" => tg::Compare::Ge,
                        _ => tg::Compare::Le,
                    },
                }
            }
            "And" | "Or" | "Xor" => {
                Self::arity(&n, 2, 2)?;
                Op::Logical {
                    op: match n.op.as_str() {
                        "And" => tg::Logical::And,
                        "Or" => tg::Logical::Or,
                        _ => tg::Logical::Xor,
                    },
                }
            }
            "Not" => {
                Self::arity(&n, 1, 1)?;
                Op::Not
            }
            "Where" => {
                Self::arity(&n, 3, 3)?;
                Op::Select
            }
            "MatMul" => {
                Self::arity(&n, 2, 2)?;
                if dt.is_float() {
                    Op::FloatMatmul
                } else if matches!(dt, tg::DType::I32 | tg::DType::I64) {
                    Op::IntegerMatmul {
                        overflow: Overflow::Wrapping,
                    }
                } else {
                    return Err(invalid("opset13 MatMul dtype unsupported"));
                }
            }
            "Min" | "Max" => {
                Self::arity(&n, 1, self.l.max_edges)?;
                if !n.attrs.is_empty() {
                    return Err(invalid("unexpected extrema attrs"));
                }
                if n.inputs.len() == 1 {
                    Op::Reshape { shape: a.shape }
                } else {
                    let op = if dt.is_float() {
                        Op::FloatBinary {
                            op: if n.op == "Min" { F::Min } else { F::Max },
                        }
                    } else if dt.is_integer() {
                        Op::IntegerBinary {
                            op: if n.op == "Min" { I::Min } else { I::Max },
                            overflow: Overflow::Wrapping,
                        }
                    } else {
                        return Err(invalid("unsupported extrema dtype"));
                    };
                    let mut prior = n.inputs[0].clone();
                    for input in n.inputs.iter().take(n.inputs.len() - 1).skip(1) {
                        prior = self.tmp(vec![prior, input.clone()], op.clone())?;
                    }
                    n.inputs = vec![prior, n.inputs.last().unwrap().clone()];
                    op
                }
            }
            "Identity" => {
                Self::arity(&n, 1, 1)?;
                Op::Reshape { shape: a.shape }
            }
            "Cast" => {
                Self::arity(&n, 1, 1)?;
                let to = typed_proto::dtype(Self::take_int(&mut n, "to", None)?)?;
                let mode = if dt == to {
                    tg::CastMode::Exact
                } else if dt.is_float() && to.is_float() {
                    tg::CastMode::RoundFloat
                } else if dt.is_integer() && to.is_integer() {
                    tg::CastMode::Wrapping
                } else if dt.is_integer() && to == tg::DType::Bool {
                    tg::CastMode::Truthy
                } else if dt == tg::DType::Bool && to.is_integer() {
                    tg::CastMode::Exact
                } else {
                    return Err(invalid("typed ONNX Cast requires supported exact/wrapping pair; integer-float/truncating cast unsupported"));
                };
                Op::Cast { to, mode }
            }
            "Shape" => {
                Self::arity(&n, 1, 1)?;
                let (start, end) = if self.opset >= 15 {
                    let rank_i = i64::try_from(rank).map_err(|_| invalid("shape rank overflow"))?;
                    let endpoint = |x: i64| {
                        if x < 0 {
                            x.saturating_add(rank_i).max(0) as usize
                        } else {
                            x.min(rank_i) as usize
                        }
                    };
                    (
                        endpoint(Self::take_int(&mut n, "start", Some(0))?),
                        endpoint(Self::take_int(&mut n, "end", Some(rank_i))?),
                    )
                } else {
                    (0, rank)
                };
                if !n.attrs.is_empty() {
                    return Err(invalid("unsupported Shape attributes"));
                }
                let end = end.max(start);
                let data = a.shape[start..end]
                    .iter()
                    .map(|&d| i64::try_from(d).map_err(|_| invalid("shape metadata overflow")))
                    .collect::<Result<Vec<_>>>()?;
                self.constant(
                    n.output,
                    tg::Literal {
                        shape: vec![data.len()],
                        data: tg::Data::I64(data),
                    },
                )?;
                return Ok(());
            }
            "Reshape" => {
                Self::arity(&n, 2, 2)?;
                let allowzero = if self.opset >= 14 {
                    Self::flag(&mut n, "allowzero", false)?
                } else {
                    false
                };
                let shape = self.reshape(&a.shape, &self.const_ints(&n.inputs[1])?, allowzero)?;
                n.inputs.truncate(1);
                Op::Reshape { shape }
            }
            "Expand" => {
                Self::arity(&n, 2, 2)?;
                let dims = self
                    .const_ints(&n.inputs[1])?
                    .into_iter()
                    .map(|v| usize::try_from(v).map_err(|_| invalid("negative Expand dimension")))
                    .collect::<Result<Vec<_>>>()?;
                let shape = aixr_graph::validate::broadcast_shape(&a.shape, &dims)?;
                n.inputs.truncate(1);
                Op::Broadcast { shape }
            }
            "Transpose" => {
                Self::arity(&n, 1, 1)?;
                let axes = match Self::axes_attr(&mut n, "perm")? {
                    Some(v) => Self::axes(&v, rank)?,
                    None => (0..rank).rev().collect(),
                };
                Op::Permute { axes }
            }
            "Concat" => {
                Self::arity(&n, 1, self.l.max_edges)?;
                Op::Concat {
                    axis: Self::axis(Self::take_int(&mut n, "axis", None)?, rank)?,
                }
            }
            "ReduceSum" | "ReduceMean" | "ReduceMin" | "ReduceMax" | "ReduceProd" => {
                self.reduce(&mut n, &a.shape, dt)?
            }
            "Range" => {
                Self::arity(&n, 3, 3)?;
                let scalar = |id: &str| -> Result<&tg::Data> {
                    let v = self
                        .constants
                        .get(id)
                        .ok_or_else(|| invalid("Range inputs require scalar specialization"))?;
                    if !v.shape.is_empty() || v.data.dtype() != dt {
                        return Err(invalid("Range input must be matching scalar dtype"));
                    }
                    Ok(&v.data)
                };
                let values = [
                    scalar(&n.inputs[0])?,
                    scalar(&n.inputs[1])?,
                    scalar(&n.inputs[2])?,
                ];
                match values {
                    [tg::Data::I32(a), tg::Data::I32(b), tg::Data::I32(d)]
                        if a.len() == 1 && b.len() == 1 && d.len() == 1 =>
                    {
                        Op::IntegerRange {
                            len: tg::integer_range_len(
                                i64::from(a[0]),
                                i64::from(b[0]),
                                i64::from(d[0]),
                                self.l.max_elements,
                            )
                            .map_err(|e| invalid(e.to_string()))?,
                        }
                    }
                    [tg::Data::I64(a), tg::Data::I64(b), tg::Data::I64(d)]
                        if a.len() == 1 && b.len() == 1 && d.len() == 1 =>
                    {
                        Op::IntegerRange {
                            len: tg::integer_range_len(a[0], b[0], d[0], self.l.max_elements)
                                .map_err(|e| invalid(e.to_string()))?,
                        }
                    }
                    [tg::Data::F32(a), tg::Data::F32(b), tg::Data::F32(d)]
                        if a.len() == 1 && b.len() == 1 && d.len() == 1 =>
                    {
                        let [a, b, d] = [
                            a[0].value() as f32,
                            b[0].value() as f32,
                            d[0].value() as f32,
                        ];
                        Op::FloatRange {
                            len: tg::f32_range_len(a, b, d, self.l.max_elements)
                                .map_err(|e| invalid(e.to_string()))?,
                            bits: [a, b, d].map(|v| u64::from(v.to_bits())),
                        }
                    }
                    [tg::Data::F64(a), tg::Data::F64(b), tg::Data::F64(d)]
                        if a.len() == 1 && b.len() == 1 && d.len() == 1 =>
                    {
                        let [a, b, d] = [a[0].value(), b[0].value(), d[0].value()];
                        Op::FloatRange {
                            len: tg::f64_range_len(a, b, d, self.l.max_elements)
                                .map_err(|e| invalid(e.to_string()))?,
                            bits: [a, b, d].map(f64::to_bits),
                        }
                    }
                    _ => {
                        return Err(invalid(
                            "native Range profile requires matching I32/I64/F32/F64 inputs",
                        ))
                    }
                }
            }
            "OneHot" => {
                Self::arity(&n, 3, 3)?;
                let depth = self
                    .constants
                    .get(&n.inputs[1])
                    .ok_or_else(|| invalid("OneHot depth requires scalar specialization"))?;
                if !(depth.shape.is_empty() || depth.shape == [1]) {
                    return Err(invalid("OneHot depth must be scalar or length one"));
                }
                let value = match &depth.data {
                    tg::Data::I32(v) if v.len() == 1 => i64::from(v[0]),
                    tg::Data::I64(v) if v.len() == 1 => v[0],
                    _ => return Err(invalid("OneHot depth must be scalar I32/I64")),
                };
                let depth = usize::try_from(value).map_err(|_| invalid("negative OneHot depth"))?;
                if depth == 0 || depth > self.l.max_elements {
                    return Err(invalid("OneHot depth outside limit"));
                }
                let axis = Self::axis(Self::take_int(&mut n, "axis", Some(-1))?, rank + 1)?;
                n.inputs.remove(1);
                Op::OneHot { depth, axis }
            }
            "CumSum" => {
                Self::arity(&n, 2, 2)?;
                // ONNX numeric types represented by this dialect; U8 and Bool
                // are not in the CumSum type constraint.
                if !matches!(
                    dt,
                    tg::DType::F32 | tg::DType::F64 | tg::DType::I32 | tg::DType::I64
                ) {
                    return Err(invalid("unsupported ONNX CumSum dtype"));
                }
                Op::CumulativeSum {
                    leading_axes: 0,
                    exclusive: Self::flag(&mut n, "exclusive", false)?,
                    reverse: Self::flag(&mut n, "reverse", false)?,
                    overflow: Overflow::Wrapping,
                }
            }
            "Trilu" => {
                Self::arity(&n, 1, 2)?;
                if n.inputs.len() == 1 || n.inputs[1].is_empty() {
                    n.inputs.truncate(1);
                    n.inputs.push(self.i64_constant(vec![], vec![0])?);
                }
                Op::Triangular {
                    upper: Self::flag(&mut n, "upper", true)?,
                }
            }
            "Gather" | "GatherElements" => {
                Self::arity(&n, 2, 2)?;
                let axis = Self::axis(Self::take_int(&mut n, "axis", Some(0))?, rank)?;
                n.inputs[1] = self.normalize_indices(n.inputs[1].clone(), a.shape[axis])?;
                if n.op == "Gather" {
                    Op::GatherAxis { axis }
                } else {
                    Op::Gather { axis }
                }
            }
            "GatherND" | "ScatterND" => {
                let scatter = n.op == "ScatterND";
                let arity = if scatter { 3 } else { 2 };
                Self::arity(&n, arity, arity)?;
                let batch_dims = if scatter {
                    0
                } else {
                    usize::try_from(Self::take_int(&mut n, "batch_dims", Some(0))?)
                        .map_err(|_| invalid("negative GatherND batch_dims"))?
                };
                let indices = self.info(&n.inputs[1])?.clone();
                if indices.dtype != tg::DType::I64 || indices.shape.is_empty() {
                    return Err(invalid("GatherND indices must be rank>=1 I64"));
                }
                let width = *indices.shape.last().unwrap();
                if batch_dims > rank || width > rank - batch_dims || width == 0 {
                    return Err(invalid("GatherND coordinate width"));
                }
                n.inputs[1] = self.normalize_nd_indices(
                    n.inputs[1].clone(),
                    &a.shape[batch_dims..batch_dims + width],
                )?;
                if scatter {
                    Op::ScatterNdSet { batch_dims }
                } else {
                    Op::GatherNd { batch_dims }
                }
            }
            "ScatterElements" => {
                Self::arity(&n, 3, 3)?;
                let axis = Self::axis(Self::take_int(&mut n, "axis", Some(0))?, rank)?;
                n.inputs[1] = self.scatter_elements_indices(n.inputs[1].clone(), &a.shape, axis)?;
                Op::ScatterNdSet { batch_dims: 0 }
            }
            "Slice" => {
                Self::arity(&n, 3, 5)?;
                if !n.attrs.is_empty() {
                    return Err(invalid("Slice-13 unexpected attrs"));
                }
                let starts = self.const_ints(&n.inputs[1])?;
                let ends = self.const_ints(&n.inputs[2])?;
                if starts.len() != ends.len() {
                    return Err(invalid("Slice starts/ends mismatch"));
                }
                let axes = if let Some(v) = n.inputs.get(3).filter(|x| !x.is_empty()) {
                    Self::axes(&self.const_ints(v)?, rank)?
                } else {
                    (0..starts.len()).collect()
                };
                let steps = if let Some(v) = n.inputs.get(4).filter(|x| !x.is_empty()) {
                    self.const_ints(v)?
                } else {
                    vec![1; starts.len()]
                };
                if starts.len() != axes.len()
                    || starts.len() != steps.len()
                    || axes.iter().any(|&i| i >= rank)
                {
                    return Err(invalid("Slice axis/step length mismatch"));
                }
                if starts.is_empty() {
                    n.inputs.truncate(1);
                    Op::Reshape { shape: a.shape }
                } else {
                    let mut prior = n.inputs[0].clone();
                    for ix in 0..starts.len() {
                        let axis = axes[ix];
                        let dim = i64::try_from(a.shape[axis])
                            .map_err(|_| invalid("slice dim overflow"))?;
                        if steps[ix] < 0 {
                            // Reverse step: ONNX has different start/end clipping
                            // (exclusive -1 sentinel). Native gather of the exact
                            // selected coordinates implements reverse slicing
                            // without negative-stride storage or scalar host data.
                            let adjust = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
                            let mut indices = vec![];
                            if dim != 0 {
                                let first = adjust(starts[ix]).clamp(0, dim - 1);
                                let last = adjust(ends[ix]).clamp(-1, dim - 1);
                                let distance = i128::from(first) - i128::from(last);
                                if distance > 0 {
                                    let step = -i128::from(steps[ix]);
                                    let len = usize::try_from((distance + step - 1) / step)
                                        .map_err(|_| invalid("reverse Slice count overflow"))?;
                                    count(len, self.l.max_elements, "reverse Slice indices")?;
                                    let bytes = len
                                        .checked_mul(8)
                                        .ok_or_else(|| invalid("reverse Slice bytes overflow"))?;
                                    count(
                                        add(self.logical_bytes, bytes)?,
                                        self.l.max_logical_bytes,
                                        "reverse Slice index bytes",
                                    )?;
                                    indices.try_reserve_exact(len).map_err(|_| {
                                        invalid("reverse Slice index allocation failed")
                                    })?;
                                    for j in 0..len {
                                        let value = i128::from(first) - step * j as i128;
                                        indices.push(i64::try_from(value).map_err(|_| {
                                            invalid("reverse Slice index overflow")
                                        })?);
                                    }
                                }
                            }
                            let indices = self.i64_constant(vec![indices.len()], indices)?;
                            let op = Op::GatherAxis { axis };
                            if ix + 1 == starts.len() {
                                self.emit(n.output, vec![prior, indices], op)?;
                                return Ok(());
                            }
                            prior = self.tmp(vec![prior, indices], op)?;
                            continue;
                        }
                        let clip=|v:i64|if v<0{v.saturating_add(dim).clamp(0,dim)}else{v.clamp(0,dim)} as usize;
                        let start = clip(starts[ix]);
                        let end = clip(ends[ix]).max(start);
                        let step = usize::try_from(steps[ix])
                            .map_err(|_| invalid("negative slice steps unsupported"))?;
                        if step == 0 {
                            return Err(invalid("zero slice step"));
                        }
                        let op = Op::Slice {
                            axis,
                            start,
                            end,
                            step,
                        };
                        if ix + 1 == starts.len() {
                            n.inputs = vec![prior];
                            self.emit(n.output, n.inputs, op)?;
                            return Ok(());
                        }
                        prior = self.tmp(vec![prior], op)?;
                    }
                    unreachable!()
                }
            }
            "Squeeze" => {
                Self::arity(&n, 1, 2)?;
                let axes = if let Some(v) = n.inputs.get(1).filter(|x| !x.is_empty()) {
                    Self::axes(&self.const_ints(v)?, rank)?
                } else {
                    a.shape
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &d)| (d == 1).then_some(i))
                        .collect()
                };
                if axes.iter().any(|&i| a.shape[i] != 1) {
                    return Err(invalid("Squeeze axes must be singleton"));
                }
                let shape = a
                    .shape
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &d)| (!axes.contains(&i)).then_some(d))
                    .collect();
                n.inputs.truncate(1);
                Op::Reshape { shape }
            }
            "Unsqueeze" => {
                Self::arity(&n, 2, 2)?;
                let axes = self.const_ints(&n.inputs[1])?;
                let new_rank = add(rank, axes.len())?;
                count(new_rank, self.l.max_rank, "Unsqueeze rank")?;
                let axes = Self::axes(&axes, new_rank)?;
                let mut src = a.shape.into_iter();
                let shape = (0..new_rank)
                    .map(|i| {
                        if axes.contains(&i) {
                            1
                        } else {
                            src.next().unwrap()
                        }
                    })
                    .collect();
                n.inputs.truncate(1);
                Op::Reshape { shape }
            }
            _ => return Err(invalid("unsupported typed ONNX operator")),
        };
        if !n.attrs.is_empty() {
            return Err(invalid(format!("unexpected attrs of {}", n.op)));
        }
        self.emit(n.output, n.inputs, op)?;
        Ok(())
    }
}

mod control;
#[cfg(feature = "vulkan-coverage")]
pub use control::ResidentRegionReport;
mod dynamic_nms;
mod dynamic_selection;
mod spatial_multi;
#[cfg(feature = "vulkan-coverage")]
mod vulkan_graph;
#[cfg(feature = "vulkan-coverage")]
mod vulkan_spatial;
#[cfg(feature = "vulkan-coverage")]
mod vulkan_topk;
pub use control::{
    import_control, load_control, RegionLimits, RegionOptimizationTrace, RegionReport, RegionTrace,
    TypedControlModel,
};

/// Execute a single bounded tensor region using the existing native compiler.
/// Concrete values (including shape operands) are refreshed every invocation.
pub(crate) fn execute_dynamic_tensor_node(
    node: &Node,
    opset: i64,
    inputs: &tg::TensorSet,
    limits: &tg::Limits,
) -> Result<tg::ExecutionReport> {
    let m = Model {
        opset,
        nodes: vec![node.clone()],
        ..Default::default()
    };
    if node.op == "NonMaxSuppression" {
        let mut model = m;
        model.inputs = inputs
            .iter()
            .map(|(name, v)| Declaration {
                name: name.clone(),
                dtype: v.data.dtype(),
                shape: v.shape.iter().copied().map(Dimension::Fixed).collect(),
            })
            .collect();
        model.outputs = vec![Declaration {
            name: node.output.clone(),
            dtype: tg::DType::I64,
            shape: vec![Dimension::Unknown, Dimension::Fixed(3)],
        }];
        check_structure(&model, limits)?;
        let mut session = TypedOnnxSession::new(
            TypedOnnxModel {
                model,
                limits: limits.clone(),
                metadata_inputs: BTreeMap::new(),
            },
            BTreeMap::new(),
            PlanLimits::default(),
        )?;
        return session.run_nms(inputs);
    }
    let mut c = Compiler::new(&m, limits);
    for (name, value) in inputs {
        c.constant(name.clone(), value.clone())?;
    }
    c.lower(node.clone())?;
    c.graph.outputs = node
        .outputs
        .iter()
        .filter(|x| !x.is_empty())
        .cloned()
        .collect();
    tg::execute(&c.graph, &tg::TensorSet::new(), limits).map_err(err)
}
