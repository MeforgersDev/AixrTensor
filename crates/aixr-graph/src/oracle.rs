//! Independent coordinate-based scalar F64 reference implementation. No
//! aixr-core Tensor or ops are used here. Input storage precision and explicit
//! casts are honored, but arithmetic is evaluated at F64 to expose F32 drift.
use crate::{
    error::{GraphError as E, Result},
    execute::{execute, resolve_inputs},
    schema::*,
    validate::{validate, ValueInfo},
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[path = "oracle_advanced.rs"]
mod advanced;

#[derive(Clone)]
struct Dense {
    shape: Vec<usize>,
    values: Vec<f64>,
}

fn coord(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        out[i] = flat % shape[i];
        flat /= shape[i];
    }
    out
}

fn offset(shape: &[usize], coordinates: &[usize]) -> usize {
    shape
        .iter()
        .zip(coordinates)
        .fold(0, |flat, (&d, &i)| flat * d + i)
}

fn broadcast_indices(input: &[usize], output: &[usize]) -> Vec<usize> {
    let start = output.len() - input.len();
    input
        .iter()
        .enumerate()
        .map(|(i, &d)| if d == 1 { 0 } else { output[start + i] })
        .collect()
}

fn read_at(a: &Dense, coordinates: &[usize]) -> f64 {
    a.values[offset(&a.shape, coordinates)]
}

fn max_ieee(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b || (a == b && !a.is_sign_negative()) {
        a
    } else {
        b
    }
}
fn min_ieee(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b || (a == b && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

fn matmul(a: &Dense, b: &Dense, output: &ValueInfo) -> Vec<f64> {
    let av = a.shape.len() == 1;
    let bv = b.shape.len() == 1;
    let contraction = a.shape[a.shape.len() - 1];
    let abatch = if av {
        &[][..]
    } else {
        &a.shape[..a.shape.len() - 2]
    };
    let bbatch = if bv {
        &[][..]
    } else {
        &b.shape[..b.shape.len() - 2]
    };
    let output_batch = output.shape.len() - usize::from(!av) - usize::from(!bv);
    let mut values = Vec::with_capacity(output.elements);
    for i in 0..output.elements {
        let c = coord(i, &output.shape);
        let mut ac = broadcast_indices(abatch, &c[..output_batch]);
        let mut bc = broadcast_indices(bbatch, &c[..output_batch]);
        if !av {
            ac.push(c[output_batch]);
        }
        ac.push(0);
        bc.push(0);
        if !bv {
            bc.push(c[c.len() - 1]);
        }
        let ak = ac.len() - 1;
        let bk = bc.len() - 1 - usize::from(!bv);
        // A single scalar product; no shared CPU kernel or layout mapper.
        let mut sum = 0.0;
        for k in 0..contraction {
            ac[ak] = k;
            bc[bk] = k;
            sum += read_at(a, &ac) * read_at(b, &bc);
        }
        values.push(sum);
    }
    values
}

fn reduce(a: &Dense, output: &ValueInfo, op: Operation, axes: &[usize], keepdim: bool) -> Vec<f64> {
    if axes.is_empty() {
        return a.values.clone();
    }
    let selected: BTreeSet<_> = axes.iter().copied().collect();
    let initial = match op {
        Operation::Max | Operation::LogSumExp => f64::NEG_INFINITY,
        Operation::Min => f64::INFINITY,
        _ => 0.0,
    };
    let mut out = vec![initial; output.elements];
    let mut counts = vec![0usize; output.elements];
    for (index, &value) in a.values.iter().enumerate() {
        let c = coord(index, &a.shape);
        let reduced: Vec<_> = c
            .into_iter()
            .enumerate()
            .filter_map(|(i, d)| {
                if selected.contains(&i) {
                    keepdim.then_some(0)
                } else {
                    Some(d)
                }
            })
            .collect();
        let dest = offset(&output.shape, &reduced);
        out[dest] = match op {
            Operation::Max | Operation::LogSumExp => max_ieee(out[dest], value),
            Operation::Min => min_ieee(out[dest], value),
            _ => out[dest] + value,
        };
        counts[dest] += 1;
    }
    if op == Operation::Mean {
        for (v, count) in out.iter_mut().zip(counts) {
            *v = if count == 0 {
                f64::NAN
            } else {
                *v / count as f64
            };
        }
    }
    if op == Operation::LogSumExp {
        let mut sums = vec![0.0; output.elements];
        for (index, &value) in a.values.iter().enumerate() {
            let reduced: Vec<_> = coord(index, &a.shape)
                .into_iter()
                .enumerate()
                .filter_map(|(i, d)| {
                    if selected.contains(&i) {
                        keepdim.then_some(0)
                    } else {
                        Some(d)
                    }
                })
                .collect();
            let dest = offset(&output.shape, &reduced);
            if out[dest].is_finite() {
                sums[dest] += (value - out[dest]).exp();
            }
        }
        for (value, sum) in out.iter_mut().zip(sums) {
            if value.is_finite() {
                *value += sum.ln();
            }
        }
    }
    out
}

fn softmax(a: &Dense, axis: usize, logarithmic: bool) -> Vec<f64> {
    if a.values.is_empty() {
        return Vec::new();
    }
    let width = a.shape[axis];
    let mut lanes_shape = a.shape.clone();
    lanes_shape.remove(axis);
    let lane_count = a.values.len() / width;
    let mut result = vec![0.0; a.values.len()];
    for lane in 0..lane_count {
        let mut indices = coord(lane, &lanes_shape);
        indices.insert(axis, 0);
        let mut positions = Vec::with_capacity(width);
        for k in 0..width {
            indices[axis] = k;
            positions.push(offset(&a.shape, &indices));
        }
        let max = positions
            .iter()
            .map(|&i| a.values[i])
            .fold(f64::NEG_INFINITY, max_ieee);
        if max.is_nan() || max == f64::NEG_INFINITY {
            for i in positions {
                result[i] = f64::NAN;
            }
        } else if max == f64::INFINITY {
            let count = positions
                .iter()
                .filter(|&&i| a.values[i] == f64::INFINITY)
                .count() as f64;
            for i in positions {
                result[i] = if a.values[i] == f64::INFINITY {
                    if logarithmic {
                        -count.ln()
                    } else {
                        1.0 / count
                    }
                } else {
                    if logarithmic {
                        f64::NEG_INFINITY
                    } else {
                        0.0
                    }
                };
            }
        } else {
            let normalizer = positions
                .iter()
                .map(|&i| (a.values[i] - max).exp())
                .sum::<f64>();
            for i in positions {
                result[i] = if logarithmic {
                    a.values[i] - max - normalizer.ln()
                } else {
                    (a.values[i] - max).exp() / normalizer
                };
            }
        }
    }
    result
}

fn node_values(node: &Node, args: &[&Dense], output: &ValueInfo) -> Result<Vec<f64>> {
    use Operation::*;
    let a = args[0];
    let attr = &node.attrs;
    let missing = |field: &str| E::Validation(format!("oracle missing {field} in {}", node.id));
    let values = match node.op {
        Add | Sub | Mul | Div | Maximum | Minimum | Equal | Greater => {
            let b = args[1];
            (0..output.elements)
                .map(|i| {
                    let c = coord(i, &output.shape);
                    let x = read_at(a, &broadcast_indices(&a.shape, &c));
                    let y = read_at(b, &broadcast_indices(&b.shape, &c));
                    match node.op {
                        Add => x + y,
                        Sub => x - y,
                        Mul => x * y,
                        Maximum => max_ieee(x, y),
                        Minimum => min_ieee(x, y),
                        Equal => {
                            if x == y {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        Greater => {
                            if x > y {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        _ => x / y,
                    }
                })
                .collect()
        }
        Matmul => matmul(a, args[1], output),
        Neg | Abs | Exp | Log | Sqrt | Relu | Sigmoid | Tanh | Silu => a
            .values
            .iter()
            .map(|&x| match node.op {
                Neg => -x,
                Abs => x.abs(),
                Exp => x.exp(),
                Log => x.ln(),
                Sqrt => x.sqrt(),
                Relu => max_ieee(x, 0.0),
                Sigmoid => {
                    if x >= 0.0 {
                        1.0 / (1.0 + (-x).exp())
                    } else {
                        let e = x.exp();
                        e / (1.0 + e)
                    }
                }
                Silu => {
                    if x == f64::NEG_INFINITY {
                        -0.0
                    } else if x >= 0.0 {
                        x / (1.0 + (-x).exp())
                    } else {
                        let e = x.exp();
                        x * (e / (1.0 + e))
                    }
                }
                _ => x.tanh(),
            })
            .collect(),
        Sum | Mean | Max | Min | LogSumExp => reduce(
            a,
            output,
            node.op,
            attr.axes.as_deref().ok_or_else(|| missing("axes"))?,
            attr.keepdim.unwrap_or(false),
        ),
        Softmax | LogSoftmax => softmax(
            a,
            attr.axis.ok_or_else(|| missing("axis"))?,
            node.op == LogSoftmax,
        ),
        Reshape | Contiguous => a.values.clone(),
        Permute | Transpose => {
            let specified = attr.axes.as_deref().ok_or_else(|| missing("axes"))?;
            let axes = if node.op == Transpose {
                let mut p: Vec<_> = (0..a.shape.len()).collect();
                p.swap(specified[0], specified[1]);
                p
            } else {
                specified.to_vec()
            };
            (0..output.elements)
                .map(|i| {
                    let c = coord(i, &output.shape);
                    let mut src = vec![0; a.shape.len()];
                    for (dst, &axis) in axes.iter().enumerate() {
                        src[axis] = c[dst];
                    }
                    read_at(a, &src)
                })
                .collect()
        }
        BroadcastTo => (0..output.elements)
            .map(|i| {
                let c = coord(i, &output.shape);
                read_at(a, &broadcast_indices(&a.shape, &c))
            })
            .collect(),
        Slice => {
            let axis = attr.axis.ok_or_else(|| missing("axis"))?;
            let start = attr.start.ok_or_else(|| missing("start"))?;
            let step = attr.step.unwrap_or(1);
            (0..output.elements)
                .map(|i| {
                    let mut c = coord(i, &output.shape);
                    c[axis] = start + c[axis] * step;
                    read_at(a, &c)
                })
                .collect()
        }
        Cast => {
            let dtype = attr.dtype.ok_or_else(|| missing("dtype"))?;
            a.values.iter().map(|&v| dtype.round(v)).collect()
        }
        Clamp | Concat | Stack | IndexSelect | Gather | ScatterAdd | LayerNorm | RmsNorm
        | Conv2d | MaxPool2d | AvgPool2d | Attention => advanced::evaluate(node, args, output)?,
    };
    Ok(values)
}

pub fn reference_outputs(
    graph: &Graph,
    external: &TensorSet,
    limits: &Limits,
) -> Result<TensorSet> {
    let plan = validate(graph, limits)?;
    let mut dense = BTreeMap::new();
    for (id, data) in resolve_inputs(graph, external, limits)? {
        dense.insert(
            id,
            Dense {
                shape: data.shape,
                values: data
                    .data
                    .into_iter()
                    .map(|v| data.dtype.round(v.value()))
                    .collect(),
            },
        );
    }
    let keep: BTreeSet<_> = graph.outputs.iter().map(String::as_str).collect();
    let mut uses: BTreeMap<String, usize> = BTreeMap::new();
    for node in &graph.nodes {
        for id in &node.inputs {
            *uses.entry(id.clone()).or_default() += 1;
        }
    }
    for i in plan.node_order {
        let node = &graph.nodes[i];
        let args: Vec<_> = node
            .inputs
            .iter()
            .map(|id| {
                dense
                    .get(id)
                    .ok_or_else(|| E::Validation("missing oracle tensor".into()))
            })
            .collect::<Result<_>>()?;
        let output = plan
            .values
            .get(&node.id)
            .ok_or_else(|| E::Validation("missing oracle shape".into()))?;
        let values = node_values(node, &args, output)?;
        if values.len() != output.elements {
            return Err(E::Verification(format!(
                "oracle shape mismatch at {}",
                node.id
            )));
        }
        if keep.contains(node.id.as_str()) || uses.contains_key(&node.id) {
            dense.insert(
                node.id.clone(),
                Dense {
                    shape: output.shape.clone(),
                    values,
                },
            );
        }
        for id in &node.inputs {
            if let Some(n) = uses.get_mut(id) {
                *n -= 1;
                if *n == 0 && !keep.contains(id.as_str()) {
                    dense.remove(id);
                }
            }
        }
    }
    let mut result = TensorSet::new();
    for id in &graph.outputs {
        let tensor = dense
            .get(id)
            .ok_or_else(|| E::Verification(format!("missing oracle output {id}")))?;
        let dtype = plan
            .values
            .get(id)
            .ok_or_else(|| E::Verification("missing oracle dtype".into()))?
            .dtype;
        result.insert(
            id.clone(),
            TensorData {
                shape: tensor.shape.clone(),
                dtype,
                data: tensor
                    .values
                    .iter()
                    .copied()
                    .map(Scalar::from_value)
                    .collect(),
            },
        );
    }
    Ok(result)
}

#[derive(Debug, Copy, Clone, Serialize)]
pub struct Tolerances {
    pub atol: f64,
    pub rtol: f64,
}
impl Tolerances {
    pub fn validate(self) -> Result<Self> {
        if !self.atol.is_finite() || !self.rtol.is_finite() || self.atol < 0.0 || self.rtol < 0.0 {
            return Err(E::Validation(
                "atol/rtol must be finite and nonnegative".into(),
            ));
        }
        Ok(self)
    }
    pub fn default_for(dtype: FloatType) -> Self {
        match dtype {
            FloatType::F32 => Self {
                atol: 1e-5,
                rtol: 1e-4,
            },
            FloatType::F64 => Self {
                atol: 1e-10,
                rtol: 1e-10,
            },
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Mismatch {
    pub index: usize,
    pub candidate: Scalar,
    pub reference: Scalar,
}
#[derive(Debug, Serialize)]
pub struct OutputCheck {
    pub shape: Vec<usize>,
    pub dtype: FloatType,
    pub tolerance: Tolerances,
    pub checked: usize,
    pub mismatches: usize,
    pub first_mismatch: Option<Mismatch>,
    pub max_abs_error: Scalar,
    pub max_relative_error: Scalar,
}

#[derive(Debug, Serialize)]
pub struct VerifyReport {
    pub passed: bool,
    pub candidate: String,
    pub reference: &'static str,
    pub checks: BTreeMap<String, OutputCheck>,
}

/// Compare independent output sets. NaN must be paired with NaN, infinity
/// must match sign, and finite values must satisfy the explicit tolerance.
/// For exact zero-versus-zero comparisons, the IEEE zero sign must match.
pub fn compare_outputs(
    candidate: &TensorSet,
    reference: &TensorSet,
    tolerance: Option<Tolerances>,
) -> Result<VerifyReport> {
    if candidate.keys().ne(reference.keys()) {
        return Err(E::Verification(
            "candidate/reference output ids differ".into(),
        ));
    }
    let mut checks = BTreeMap::new();
    let mut passed = true;
    for (id, c) in candidate {
        let r = reference
            .get(id)
            .ok_or_else(|| E::Verification("missing reference".into()))?;
        if c.shape != r.shape || c.dtype != r.dtype || c.data.len() != r.data.len() {
            return Err(E::Verification(format!("metadata mismatch for {id}")));
        }
        let tol = tolerance
            .unwrap_or(Tolerances::default_for(c.dtype))
            .validate()?;
        let mut mismatches = 0usize;
        let mut first = None;
        let mut max_abs = 0.0f64;
        let mut max_rel = 0.0f64;
        for (index, (&a, &b)) in c.data.iter().zip(&r.data).enumerate() {
            let x = a.value();
            let y = b.value();
            let same = if x.is_nan() || y.is_nan() {
                x.is_nan() && y.is_nan()
            } else if x.is_infinite() || y.is_infinite() {
                x == y
            } else {
                let error = (x - y).abs();
                max_abs = max_abs.max(error);
                // Relative error denominator is floored only for reporting.
                max_rel = max_rel.max(error / y.abs().max(f64::MIN_POSITIVE));
                if x == 0.0 && y == 0.0 {
                    x.is_sign_negative() == y.is_sign_negative()
                } else {
                    error <= tol.atol + tol.rtol * y.abs()
                }
            };
            if !same {
                mismatches += 1;
                if first.is_none() {
                    first = Some(Mismatch {
                        index,
                        candidate: a,
                        reference: b,
                    });
                }
            }
        }
        passed &= mismatches == 0;
        checks.insert(
            id.clone(),
            OutputCheck {
                shape: c.shape.clone(),
                dtype: c.dtype,
                tolerance: tol,
                checked: c.data.len(),
                mismatches,
                first_mismatch: first,
                max_abs_error: Scalar::from_value(max_abs),
                max_relative_error: Scalar::from_value(max_rel),
            },
        );
    }
    Ok(VerifyReport {
        passed,
        candidate: "aixr-core native CPU".into(),
        reference: "independent scalar F64 oracle",
        checks,
    })
}

pub fn verify(
    graph: &Graph,
    external: &TensorSet,
    limits: &Limits,
    tolerance: Option<Tolerances>,
) -> Result<VerifyReport> {
    let candidate = execute(graph, external, limits)?.outputs;
    let reference = reference_outputs(graph, external, limits)?;
    compare_outputs(&candidate, &reference, tolerance)
}
