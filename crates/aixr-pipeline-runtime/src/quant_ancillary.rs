//! Canonical owned quantized sections: signed byte weight payload, signed
//! column zero points, F32 positive scales and checked I32 column sums.
//! Native typed graph computes corrected affine integer dot products; no
//! silent conversion fallback.
use crate::{
    bad, ext,
    owned_layout::{LayoutLimits, OwnedTensor},
    typed_provider::{Feeds, Policy, RunOutput, Session},
    Result,
};
use aixr_typed_graph as tg;
use std::ops::Range;
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sections {
    pub weights: Range<usize>,
    pub zero_points: Range<usize>,
    pub scales: Range<usize>,
    pub sums: Range<usize>,
}
#[derive(Debug, Clone, Copy)]
pub struct QuantRequest {
    pub rows: usize,
    pub activation_zero: u8,
    /// Exact integer-to-F32 conversion and column scale on the selected
    /// provider; an unrepresentable accumulator rejects, not rounds silently.
    pub scaled: bool,
}
pub struct QuantMatrix {
    k: usize,
    n: usize,
    bytes: Vec<u8>,
    sections: Sections,
}
fn count(k: usize, n: usize) -> Result<usize> {
    if k == 0 || n == 0 || k > 8192 || n > 8192 {
        return Err(bad("quant ancillary dimensions"));
    }
    k.checked_mul(n)
        .filter(|x| *x <= 16_777_216)
        .ok_or_else(|| bad("quant ancillary element bound"))
}
fn sections(k: usize, n: usize) -> Result<Sections> {
    let w = count(k, n)?;
    let z = w.checked_add(n).ok_or_else(|| bad("quant size"))?;
    let s = z.checked_add(3).ok_or_else(|| bad("quant alignment"))? & !3;
    let e = s.checked_add(n * 4).ok_or_else(|| bad("quant scales"))?;
    let end = e.checked_add(n * 4).ok_or_else(|| bad("quant sums"))?;
    Ok(Sections {
        weights: 0..w,
        zero_points: w..z,
        scales: s..e,
        sums: e..end,
    })
}
impl QuantMatrix {
    pub fn encode(
        k: usize,
        n: usize,
        weights: &[i8],
        zero_points: &[i8],
        scales: &[f32],
    ) -> Result<Self> {
        let s = sections(k, n)?;
        if weights.len() != s.weights.len() || zero_points.len() != n || scales.len() != n {
            return Err(bad("quant ancillary payload shape"));
        }
        let mut bytes = vec![0; s.sums.end];
        for (i, &v) in weights.iter().enumerate() {
            bytes[i] = v as u8;
        }
        for (i, &v) in zero_points.iter().enumerate() {
            bytes[s.zero_points.start + i] = v as u8;
        }
        for (i, &v) in scales.iter().enumerate() {
            bytes[s.scales.start + i * 4..s.scales.start + i * 4 + 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        for col in 0..n {
            let sum: i32 = (0..k).map(|r| weights[r * n + col] as i32).sum();
            bytes[s.sums.start + col * 4..s.sums.start + col * 4 + 4]
                .copy_from_slice(&sum.to_le_bytes());
        }
        Self::decode(k, n, bytes, s)
    }
    pub fn decode(k: usize, n: usize, bytes: Vec<u8>, provided: Sections) -> Result<Self> {
        let s = sections(k, n)?;
        if provided != s || bytes.len() != s.sums.end {
            return Err(bad("quant ancillary overlapping/noncanonical sections"));
        }
        if bytes[s.zero_points.end..s.scales.start]
            .iter()
            .any(|b| *b != 0)
        {
            return Err(bad("quant ancillary noncanonical padding"));
        }
        for col in 0..n {
            let scale = f32::from_le_bytes(
                bytes[s.scales.start + col * 4..s.scales.start + col * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            if !(scale > 0. && scale.is_finite()) {
                return Err(bad("quant scale invalid"));
            }
            let sum: i32 = (0..k).map(|r| bytes[r * n + col] as i8 as i32).sum();
            let stored = i32::from_le_bytes(
                bytes[s.sums.start + col * 4..s.sums.start + col * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            if sum != stored {
                return Err(bad("quant ancillary compensation mismatch"));
            }
        }
        Ok(Self {
            k,
            n,
            bytes,
            sections: s,
        })
    }
    pub fn sections(&self) -> &Sections {
        &self.sections
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn scales(&self) -> Vec<f32> {
        self.bytes[self.sections.scales.clone()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }
    pub fn execute(
        &self,
        session: &Session,
        policy: Policy,
        activations: &[u8],
        request: QuantRequest,
        limits: &LayoutLimits,
        cancel: &tg::CancellationToken,
    ) -> Result<RunOutput> {
        let m = request.rows;
        let zp = request.activation_zero;
        if m == 0
            || m.checked_mul(self.k) != Some(activations.len())
            || m.checked_mul(self.n).is_none_or(|v| v > 16_777_216)
            || m.checked_mul(self.k)
                .and_then(|v| v.checked_mul(self.n))
                .is_none_or(|v| v > 268_435_456)
        {
            return Err(bad("quant activation/work cap"));
        }
        let z: Vec<i32> = self.bytes[self.sections.zero_points.clone()]
            .iter()
            .map(|v| *v as i8 as i32)
            .collect();
        let sums: Vec<i32> = self.bytes[self.sections.sums.clone()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let correction: Vec<i32> = z
            .iter()
            .zip(sums)
            .map(|(&z, s)| zp as i32 * (self.k as i32 * z - s))
            .collect();
        let a: Vec<i32> = activations.iter().map(|x| *x as i32).collect();
        let w: Vec<i32> = self.bytes[self.sections.weights.clone()]
            .iter()
            .map(|v| *v as i8 as i32)
            .collect();
        let fields = [
            ("a", vec![m, self.k], a),
            ("w", vec![self.k, self.n], w),
            ("z", vec![1, self.n], z),
            ("c", vec![1, self.n], correction),
        ];
        let mut feeds = Feeds::new();
        let mut inputs = Vec::new();
        for (id, shape, values) in fields {
            feeds.insert(
                id.into(),
                OwnedTensor::host_binary(
                    tg::BinaryLiteral {
                        shape: shape.clone(),
                        dtype: tg::DType::I32,
                        bytes: values.into_iter().flat_map(i32::to_le_bytes).collect(),
                    },
                    limits,
                )?,
            );
            inputs.push(tg::Input {
                id: id.into(),
                shape,
                dtype: tg::DType::I32,
                constant: None,
            });
        }
        let node = |id: &str, ins: &[&str], op| tg::Node {
            id: id.into(),
            inputs: ins.iter().map(|x| (*x).into()).collect(),
            op,
        };
        let bin = |op| tg::Op::IntegerBinary {
            op,
            overflow: tg::Overflow::Checked,
        };
        let mut graph = tg::Graph {
            version: 1,
            inputs,
            nodes: vec![
                node(
                    "raw",
                    &["a", "w"],
                    tg::Op::IntegerMatmul {
                        overflow: tg::Overflow::Checked,
                    },
                ),
                node(
                    "row",
                    &["a"],
                    tg::Op::IntegerReduceAxes {
                        op: tg::IntegerReduce::Sum,
                        axes: vec![1],
                        keepdim: true,
                        overflow: tg::Overflow::Checked,
                    },
                ),
                node("subtract", &["row", "z"], bin(tg::IntegerBinary::Mul)),
                node("center", &["raw", "subtract"], bin(tg::IntegerBinary::Sub)),
                node("result", &["center", "c"], bin(tg::IntegerBinary::Add)),
            ],
            outputs: vec!["result".into()],
        };
        if request.scaled {
            let shape = vec![1, self.n];
            feeds.insert(
                "scales".into(),
                OwnedTensor::host_binary(
                    tg::BinaryLiteral {
                        shape: shape.clone(),
                        dtype: tg::DType::F32,
                        bytes: self.bytes[self.sections.scales.clone()].to_vec(),
                    },
                    limits,
                )?,
            );
            graph.inputs.push(tg::Input {
                id: "scales".into(),
                shape,
                dtype: tg::DType::F32,
                constant: None,
            });
            graph.nodes.push(node(
                "float_acc",
                &["result"],
                tg::Op::Cast {
                    to: tg::DType::F32,
                    mode: tg::CastMode::Exact,
                },
            ));
            graph.nodes.push(node(
                "scaled",
                &["float_acc", "scales"],
                tg::Op::FloatBinary {
                    op: tg::Binary::Mul,
                },
            ));
            graph.outputs.push("scaled".into());
        }
        let plan = session.compile(&graph, policy, &feeds)?;
        session.execute(&plan, &feeds, cancel).map_err(ext)
    }
}
