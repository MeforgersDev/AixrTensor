//! ONNX NMS returns data-dependent output rows. This standalone native CPU
//! entrypoint evaluates actual typed values on every call. No cached shape
//! specialization is reused for selected rows, and no padded result is emitted.
use super::*;
use aixr_spatial_sequence::{non_max_suppression, BoxEncoding, NmsConfig};
use tg::{BinaryLiteral, DType, Data, FloatScalar, Literal};

impl TypedOnnxModel {
    pub(super) fn dynamic_nms(&self) -> bool {
        self.model.nodes.len() == 1 && self.model.nodes[0].op == "NonMaxSuppression"
    }
}
impl TypedOnnxSession {
    pub(super) fn run_nms(&mut self, external: &tg::TensorSet) -> Result<tg::ExecutionReport> {
        let l = &self.model.limits;
        let m = &self.model.model;
        let n = &m.nodes[0];
        if !(2..=5).contains(&n.inputs.len()) || n.outputs.len() != 1 {
            return Err(invalid("NMS input/output arity"));
        }
        let center = match n.attrs.get("center_point_box") {
            None | Some(Attr::Int(0)) => BoxEncoding::CornersYxyx,
            Some(Attr::Int(1)) => BoxEncoding::CenterXywh,
            _ => return Err(invalid("NMS center_point_box must be 0 or 1")),
        };
        if n.attrs.keys().any(|k| k != "center_point_box") {
            return Err(invalid("unexpected NMS attributes"));
        }
        if external.len() != m.inputs.len() {
            return Err(invalid("NMS external input count"));
        }
        let mut bindings = BTreeMap::new();
        let mut total = 0usize;
        let mut validate = |v: &Literal| -> Result<tg::ValueInfo> {
            let info = tg::native_value_info(v.shape.clone(), v.data.dtype(), l).map_err(err)?;
            if v.data.len().checked_mul(v.data.dtype().bytes()) != Some(info.logical_bytes) {
                return Err(invalid("NMS payload extent"));
            }
            total = add(total, info.logical_bytes)?;
            count(total, l.max_logical_bytes, "NMS logical bytes")?;
            Ok(info)
        };
        for d in &m.inputs {
            let v = external
                .get(&d.name)
                .ok_or_else(|| invalid("missing NMS input"))?;
            let info = validate(v)?;
            declare(d, &info, &mut bindings, &self.bounds)?;
        }
        for v in m.constants.values() {
            validate(v)?;
        }
        let get = |i: usize| -> Result<Option<&Literal>> {
            let Some(name) = n.inputs.get(i).filter(|x| !x.is_empty()) else {
                return Ok(None);
            };
            external
                .get(name)
                .or_else(|| m.constants.get(name))
                .map(Some)
                .ok_or_else(|| invalid("missing NMS input"))
        };
        let boxes = get(0)?.ok_or_else(|| invalid("NMS boxes"))?;
        let scores = get(1)?.ok_or_else(|| invalid("NMS scores"))?;
        if boxes.shape.len() != 3
            || boxes.shape[2] != 4
            || scores.shape.len() != 3
            || scores.shape[0] != boxes.shape[0]
            || scores.shape[2] != boxes.shape[1]
        {
            return Err(invalid("NMS box/score shape"));
        }
        let floats = |x: &Literal| -> Result<Vec<f64>> {
            if let Data::F32(v) = &x.data {
                Ok(v.iter().map(|x| f64::from(x.value() as f32)).collect())
            } else {
                Err(invalid("NMS boxes/scores must be F32"))
            }
        };
        let max = match get(2)? {
            None => 0,
            Some(Literal {
                shape,
                data: Data::I64(v),
            }) if (shape.is_empty() || shape == &[1]) && v.len() == 1 => {
                usize::try_from(v[0].max(0)).map_err(|_| invalid("NMS output cap overflow"))?
            }
            _ => return Err(invalid("NMS maximum must be scalar I64")),
        };
        let scalar = |i| -> Result<f64> {
            match get(i)? {
                None => Ok(0.),
                Some(Literal {
                    shape,
                    data: Data::F32(v),
                }) if (shape.is_empty() || shape == &[1]) && v.len() == 1 => {
                    Ok(f64::from(v[0].value() as f32))
                }
                _ => Err(invalid("NMS threshold must be scalar F32")),
            }
        };
        let max_output_rows =
            (l.max_elements / 3).min(l.max_logical_bytes.saturating_sub(total) / 24);
        let groups = boxes.shape[0]
            .checked_mul(scores.shape[1])
            .ok_or_else(|| invalid("NMS groups overflow"))?;
        let candidates = boxes.shape[1];
        let sort_levels = (usize::BITS - candidates.max(1).leading_zeros()) as usize;
        let per_candidate = add(add(1, sort_levels)?, candidates.min(max))?;
        let work = groups
            .checked_mul(candidates)
            .and_then(|v| v.checked_mul(per_candidate))
            .ok_or_else(|| invalid("NMS work overflow"))?;
        if work as u64 > l.max_scalar_work {
            return Err(invalid("NMS work limit"));
        }
        let rows = non_max_suppression(
            &floats(boxes)?,
            &floats(scores)?,
            boxes.shape[0],
            scores.shape[1],
            candidates,
            NmsConfig {
                encoding: center,
                max_per_class: max,
                // The optional score threshold is not the same as an
                // explicit zero score cutoff in ONNX Runtime. Inputs are
                // finite F32 converted to F64, so this finite sentinel admits
                // every score only when the port was actually omitted.
                score_threshold: if get(4)?.is_none() {
                    f64::MIN
                } else {
                    scalar(4)?
                },
                iou_threshold: scalar(3)?,
                max_output_rows,
                max_comparisons: usize::try_from(l.max_scalar_work).unwrap_or(usize::MAX),
            },
        )
        .map_err(|e| invalid(e.to_string()))?;
        let shape = vec![rows.len(), 3];
        let data = rows
            .into_iter()
            .flatten()
            .map(|v| i64::try_from(v).map_err(|_| invalid("NMS index overflow")))
            .collect::<Result<Vec<_>>>()?;
        let value = Literal {
            shape,
            data: Data::I64(data),
        };
        let info = tg::native_value_info(value.shape.clone(), DType::I64, l).map_err(err)?;
        declare(&m.outputs[0], &info, &mut bindings, &self.bounds)?;
        self.stats.misses = self.stats.misses.saturating_add(1);
        Ok(tg::ExecutionReport {
            device: "cpu:typed_native",
            fallback_used: false,
            executed_nodes: 1,
            validated_logical_bytes: add(total, info.logical_bytes)?,
            validated_scalar_work: work as u64,
            outputs: tg::TensorSet::from([(m.outputs[0].name.clone(), value)]),
        })
    }
    pub(super) fn run_binary_nms(
        &mut self,
        external: &tg::BinaryTensorSet,
    ) -> Result<tg::BinaryTensorSet> {
        if external.len() != self.model.model.inputs.len() {
            return Err(invalid("NMS binary external input count"));
        }
        let mut inputs = tg::TensorSet::new();
        let mut total = 0usize;
        for (id, v) in external {
            let info =
                tg::native_value_info(v.shape.clone(), v.dtype, &self.model.limits).map_err(err)?;
            if info.logical_bytes != v.bytes.len() {
                return Err(invalid("NMS binary payload span"));
            }
            total = add(total, info.logical_bytes)?;
            count(
                total,
                self.model.limits.max_logical_bytes,
                "NMS binary logical bytes",
            )?;
            let data = match v.dtype {
                DType::F32 => Data::F32(
                    v.bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| FloatScalar::from_value(f64::from(f32::from_le_bytes(*b))))
                        .collect(),
                ),
                DType::I64 => Data::I64(
                    v.bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|b| i64::from_le_bytes(*b))
                        .collect(),
                ),
                _ => return Err(invalid("NMS binary dtype")),
            };
            inputs.insert(
                id.clone(),
                Literal {
                    shape: v.shape.clone(),
                    data,
                },
            );
        }
        let report = self.run_nms(&inputs)?;
        report
            .outputs
            .into_iter()
            .map(|(id, v)| {
                let Data::I64(values) = v.data else {
                    return Err(invalid("NMS output dtype"));
                };
                Ok((
                    id,
                    BinaryLiteral {
                        shape: v.shape,
                        dtype: DType::I64,
                        bytes: values.into_iter().flat_map(i64::to_le_bytes).collect(),
                    },
                ))
            })
            .collect()
    }
}
