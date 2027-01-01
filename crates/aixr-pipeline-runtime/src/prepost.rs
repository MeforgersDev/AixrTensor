//! Explicit model-port image preprocessing lowered to an ordinary typed DAG.
//! All operators execute in the selected native graph backend.
use crate::{bad, ext, Result};
use aixr_typed_graph::{
    self as tg, Binary, CastMode, DType, Data, FloatScalar, Graph, Input, Node, Op,
};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Nchw,
    Nhwc,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    Rgb {
        stride: usize,
    },
    Bgr {
        stride: usize,
    },
    /// BT.601 limited-range NV12, interleaved UV, explicit separate plane stride.
    Nv12 {
        y_stride: usize,
        uv_stride: usize,
    },
}
#[derive(Debug, Clone)]
pub struct ImagePort {
    pub model_input: String,
    pub raw_input: String,
    pub source: [usize; 2], // height, width
    pub target: [usize; 2],
    pub color: Color,
    pub layout: Layout,
    /// Channel order is RGB after conversion. (pixel - mean)/scale.
    pub mean: [f32; 3],
    pub scale: [f32; 3],
}
#[derive(Debug, Clone)]
pub struct OutputAffine {
    pub model_output: String,
    pub public_output: String,
    pub multiply: f32,
    pub add: f32,
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| bad("image size overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| bad("image size overflow"))
}
impl ImagePort {
    pub fn raw_bytes(&self) -> Result<usize> {
        let [h, w] = self.source;
        if h == 0 || w == 0 {
            return Err(bad("empty image"));
        }
        match self.color {
            Color::Rgb { stride } | Color::Bgr { stride } => {
                if stride < mul(w, 3)? {
                    return Err(bad("RGB row stride"));
                }
                mul(h, stride)
            }
            Color::Nv12 {
                y_stride,
                uv_stride,
            } => {
                if y_stride < w || uv_stride < mul(w.div_ceil(2), 2)? {
                    return Err(bad("NV12 row stride"));
                }
                add(mul(h, y_stride)?, mul(h.div_ceil(2), uv_stride)?)
            }
        }
    }
    pub fn model_shape(&self) -> Vec<usize> {
        let [h, w] = self.target;
        match self.layout {
            Layout::Nchw => vec![1, 3, h, w],
            Layout::Nhwc => vec![1, h, w, 3],
        }
    }
}
struct Builder {
    taken: BTreeSet<String>,
    graph: Graph,
    next: usize,
}
impl Builder {
    fn name(&mut self) -> String {
        loop {
            let n = format!("__image_prepost_{}", self.next);
            self.next += 1;
            if self.taken.insert(n.clone()) {
                return n;
            }
        }
    }
    fn node(&mut self, op: Op, inputs: Vec<String>) -> String {
        let id = self.name();
        self.graph.nodes.push(Node {
            id: id.clone(),
            op,
            inputs,
        });
        id
    }
    fn constant(&mut self, shape: Vec<usize>, data: Data) -> String {
        let id = self.name();
        self.graph.inputs.push(Input {
            id: id.clone(),
            shape,
            dtype: data.dtype(),
            constant: Some(data),
        });
        id
    }
    fn f32(&mut self, x: f32) -> String {
        self.constant(
            vec![],
            Data::F32(vec![FloatScalar::from_value(f64::from(x))]),
        )
    }
    fn binary(&mut self, op: Binary, a: &str, b: &str) -> String {
        self.node(Op::FloatBinary { op }, vec![a.into(), b.into()])
    }
    fn scalar(&mut self, op: Binary, a: &str, x: f32) -> String {
        let b = self.f32(x);
        self.binary(op, a, &b)
    }
    fn read_channel(&mut self, port: &ImagePort, channel: usize, n: usize) -> Result<String> {
        let [h, w] = port.source;
        let [th, tw] = port.target;
        let mut indices = Vec::new();
        indices.try_reserve_exact(n).map_err(ext)?;
        for y in 0..th {
            let sy = mul(y, h)? / th;
            for x in 0..tw {
                let sx = mul(x, w)? / tw;
                let index = match port.color {
                    Color::Rgb { stride } | Color::Bgr { stride } => {
                        let c = if matches!(port.color, Color::Bgr { .. }) {
                            2 - channel
                        } else {
                            channel
                        };
                        add(add(mul(sy, stride)?, mul(sx, 3)?)?, c)?
                    }
                    Color::Nv12 {
                        y_stride,
                        uv_stride,
                    } => {
                        if channel == 0 {
                            add(mul(sy, y_stride)?, sx)?
                        } else {
                            add(
                                add(
                                    add(mul(h, y_stride)?, mul(sy / 2, uv_stride)?)?,
                                    mul(sx / 2, 2)?,
                                )?,
                                channel - 1,
                            )?
                        }
                    }
                };
                indices.push(i64::try_from(index).map_err(ext)?);
            }
        }
        let index = self.constant(vec![n], Data::I64(indices));
        let raw = self.node(
            Op::IndexSelect { axis: 0 },
            vec![port.raw_input.clone(), index],
        );
        Ok(self.node(
            Op::Cast {
                to: DType::F32,
                mode: CastMode::Exact,
            },
            vec![raw],
        ))
    }
    fn clamp_byte(&mut self, v: &str) -> String {
        let v = self.scalar(Binary::Max, v, 0.);
        self.scalar(Binary::Min, &v, 255.)
    }
    fn preprocess(&mut self, port: &ImagePort, n: usize) -> Result<String> {
        let a = self.read_channel(port, 0, n)?;
        let b = self.read_channel(port, 1, n)?;
        let c = self.read_channel(port, 2, n)?;
        let rgb = if matches!(port.color, Color::Nv12 { .. }) {
            let y = self.scalar(Binary::Sub, &a, 16.);
            let y = self.scalar(Binary::Mul, &y, 1.1643836);
            let u = self.scalar(Binary::Sub, &b, 128.);
            let v = self.scalar(Binary::Sub, &c, 128.);
            let r = self.scalar(Binary::Mul, &v, 1.5960268);
            let r = self.binary(Binary::Add, &y, &r);
            let gu = self.scalar(Binary::Mul, &u, 0.3917623);
            let gv = self.scalar(Binary::Mul, &v, 0.8129677);
            let g = self.binary(Binary::Sub, &y, &gu);
            let g = self.binary(Binary::Sub, &g, &gv);
            let b = self.scalar(Binary::Mul, &u, 2.0172322);
            let b = self.binary(Binary::Add, &y, &b);
            [
                self.clamp_byte(&r),
                self.clamp_byte(&g),
                self.clamp_byte(&b),
            ]
        } else {
            [a, b, c]
        };
        let mut normalized = Vec::new();
        for (channel, id) in rgb.iter().enumerate() {
            let centered = self.scalar(Binary::Sub, id, port.mean[channel]);
            normalized.push(self.scalar(Binary::Div, &centered, port.scale[channel]));
        }
        // Strict typed Vulkan does not implement Stack. Lift each finite
        // channel into [3,N] with a one-hot column, then add the disjoint
        // rows; all operations remain explicit native float graph ops.
        let mut rows = Vec::new();
        for (c, id) in normalized.into_iter().enumerate() {
            let row = self.node(Op::Reshape { shape: vec![1, n] }, vec![id]);
            let basis = self.constant(
                vec![3, 1],
                Data::F32(
                    (0..3)
                        .map(|i| FloatScalar::from_value(if i == c { 1. } else { 0. }))
                        .collect(),
                ),
            );
            rows.push(self.binary(Binary::Mul, &basis, &row));
        }
        let flat = self.binary(Binary::Add, &rows[0], &rows[1]);
        let flat = self.binary(Binary::Add, &flat, &rows[2]);
        let [h, w] = port.target;
        let chw = self.node(
            Op::Reshape {
                shape: vec![1, 3, h, w],
            },
            vec![flat],
        );
        if port.layout == Layout::Nhwc {
            Ok(self.node(
                Op::Permute {
                    axes: vec![0, 2, 3, 1],
                },
                vec![chw],
            ))
        } else {
            Ok(chw)
        }
    }
}
/// Compile a new validated graph without mutating the original model. Exactly
/// one existing nonconstant F32 input is replaced with a raw U8 byte port.
/// All original model nodes keep their IDs and operation order, and only
/// references to the replaced input are rewritten. Postprocessing explicitly
/// maps selected F32 output IDs to new public output IDs.
pub fn wrap_model(
    model: &Graph,
    port: &ImagePort,
    outputs: &[OutputAffine],
    limits: &tg::Limits,
) -> Result<Graph> {
    let checked = tg::validate(model, limits).map_err(ext)?;
    let mut taken = model
        .inputs
        .iter()
        .map(|i| i.id.clone())
        .chain(model.nodes.iter().map(|n| n.id.clone()))
        .collect::<BTreeSet<_>>();
    let input = model
        .inputs
        .iter()
        .find(|i| i.id == port.model_input)
        .ok_or_else(|| bad("unknown image model port"))?;
    if input.constant.is_some()
        || input.dtype != DType::F32
        || input.shape != port.model_shape()
        || port.target.contains(&0)
        || port.mean.iter().any(|x| !x.is_finite())
        || port.scale.iter().any(|x| !x.is_finite() || *x == 0.)
        || port.mean.iter().zip(port.scale).any(|(m, s)| {
            let bound = 255. + f64::from(m.abs());
            bound > f64::from(f32::MAX) / 2.
                || bound / f64::from(s.abs()) > f64::from(f32::MAX) / 2.
        })
        || !taken.insert(port.raw_input.clone())
    {
        return Err(bad("invalid image model port contract"));
    }
    let raw = port.raw_bytes()?;
    let n = mul(port.target[0], port.target[1])?;
    if raw > limits.max_elements
        || raw > i32::MAX as usize
        || mul(n, 3)? > limits.max_elements
        || mul(mul(n, 3)?, 8)? > limits.max_logical_bytes
        || raw > limits.max_logical_bytes
    {
        return Err(bad("image admission budget"));
    }
    let mut public = BTreeSet::new();
    for o in outputs {
        if !model.outputs.contains(&o.model_output)
            || !public.insert(o.model_output.clone())
            || !taken.insert(o.public_output.clone())
            || !o.multiply.is_finite()
            || !o.add.is_finite()
            || checked.values()[&o.model_output].dtype != DType::F32
        {
            return Err(bad("invalid output contract"));
        }
    }
    let mut b = Builder {
        taken,
        graph: Graph {
            version: model.version,
            inputs: model
                .inputs
                .iter()
                .filter(|i| i.id != port.model_input)
                .cloned()
                .collect(),
            nodes: vec![],
            outputs: vec![],
        },
        next: 0,
    };
    b.graph.inputs.push(Input {
        id: port.raw_input.clone(),
        shape: vec![raw],
        dtype: DType::U8,
        constant: None,
    });
    let image = b.preprocess(port, n)?;
    let map = |id: &str| {
        if id == port.model_input {
            image.clone()
        } else {
            id.to_owned()
        }
    };
    for node in &model.nodes {
        b.graph.nodes.push(Node {
            id: node.id.clone(),
            inputs: node.inputs.iter().map(|i| map(i)).collect(),
            op: node.op.clone(),
        });
    }
    for id in &model.outputs {
        let base = map(id);
        if let Some(o) = outputs.iter().find(|o| o.model_output == *id) {
            let scaled = b.scalar(Binary::Mul, &base, o.multiply);
            let bias = b.f32(o.add);
            b.graph.nodes.push(Node {
                id: o.public_output.clone(),
                inputs: vec![scaled, bias],
                op: Op::FloatBinary { op: Binary::Add },
            });
            b.graph.outputs.push(o.public_output.clone());
        } else {
            b.graph.outputs.push(base);
        }
    }
    tg::validate(&b.graph, limits).map_err(ext)?;
    Ok(b.graph)
}
