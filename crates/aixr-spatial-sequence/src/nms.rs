//! Native deterministic batched/class-wise nonmaximum suppression. Dynamic
//! selected-index row count is returned explicitly, not padded or guessed.
use aixr_core::{Error, Result};
#[derive(Clone, Copy, Debug)]
pub enum BoxEncoding {
    CornersYxyx,
    CenterXywh,
}
#[derive(Clone, Copy, Debug)]
pub struct NmsConfig {
    pub encoding: BoxEncoding,
    pub max_per_class: usize,
    pub score_threshold: f64,
    pub iou_threshold: f64,
    pub max_output_rows: usize,
    pub max_comparisons: usize,
}
#[derive(Clone, Copy, Debug)]
struct Rect {
    left: f64,
    right: f64,
    top: f64,
    bottom: f64,
}
fn rectangle(v: &[f64], encoding: BoxEncoding) -> Result<Rect> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidArgument("nonfinite bounding box".into()));
    }
    let (x1, x2, y1, y2) = match encoding {
        BoxEncoding::CornersYxyx => (v[1], v[3], v[0], v[2]),
        BoxEncoding::CenterXywh => {
            if v[2] < 0. || v[3] < 0. {
                return Err(Error::InvalidArgument("negative box size".into()));
            }
            (
                v[0] - v[2] * 0.5,
                v[0] + v[2] * 0.5,
                v[1] - v[3] * 0.5,
                v[1] + v[3] * 0.5,
            )
        }
    };
    if [x1, x2, y1, y2].iter().any(|x| !x.is_finite()) {
        return Err(Error::Overflow);
    }
    Ok(Rect {
        left: x1.min(x2),
        right: x1.max(x2),
        top: y1.min(y2),
        bottom: y1.max(y2),
    })
}
fn iou(a: Rect, b: Rect) -> Result<f64> {
    // Rescale all coordinates to prevent overflow in extreme finite boxes.
    let scale = [
        a.left, a.right, a.top, a.bottom, b.left, b.right, b.top, b.bottom,
    ]
    .iter()
    .fold(0f64, |v, &x| v.max(x.abs()));
    if scale == 0. {
        return Ok(0.);
    }
    let scale_rect = |r: Rect| Rect {
        left: r.left / scale,
        right: r.right / scale,
        top: r.top / scale,
        bottom: r.bottom / scale,
    };
    let (a, b) = (scale_rect(a), scale_rect(b));
    let area = |r: Rect| (r.right - r.left) * (r.bottom - r.top);
    let i = (a.right.min(b.right) - a.left.max(b.left)).max(0.)
        * (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.);
    let union = area(a) + area(b) - i;
    if union <= 0. {
        return Ok(0.);
    }
    let v = i / union;
    if !v.is_finite() {
        return Err(Error::Overflow);
    }
    Ok(v)
}
/// Boxes [batch,box,4], scores [batch,class,box]; output rows
/// [batch,class,box_index], descending score and ascending original index
/// for ties. Score must strictly exceed threshold, IoU greater than
/// threshold suppresses; IoU equal to threshold does not.
pub fn non_max_suppression(
    boxes: &[f64],
    scores: &[f64],
    batch: usize,
    classes: usize,
    count: usize,
    cfg: NmsConfig,
) -> Result<Vec<[usize; 3]>> {
    let product = |a: usize, b: usize| a.checked_mul(b).ok_or(Error::Overflow);
    let b = product(batch, count)?;
    let groups = product(batch, classes)?;
    if boxes.len() != product(b, 4)? || scores.len() != product(groups, count)? {
        return Err(Error::Shape("NMS boxes/scores shape mismatch".into()));
    }
    if !cfg.score_threshold.is_finite()
        || !cfg.iou_threshold.is_finite()
        || !(0. ..=1.).contains(&cfg.iou_threshold)
        || scores.iter().any(|x| !x.is_finite())
    {
        return Err(Error::InvalidArgument(
            "NMS threshold or nonfinite scores".into(),
        ));
    }
    let output_bound = product(groups, count.min(cfg.max_per_class))?;
    if output_bound > cfg.max_output_rows {
        return Err(Error::Bounds("NMS output budget".into()));
    }
    let rectangles = boxes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| rectangle(x, cfg.encoding))
        .collect::<Result<Vec<_>>>()?;
    let mut result = Vec::new();
    let mut comparisons = 0usize;
    for n in 0..batch {
        for c in 0..classes {
            let values = &scores[(n * classes + c) * count..(n * classes + c + 1) * count];
            let mut order = (0..count)
                .filter(|&i| values[i] > cfg.score_threshold)
                .collect::<Vec<_>>();
            order.sort_by(|&a, &b| values[b].partial_cmp(&values[a]).unwrap().then(a.cmp(&b)));
            let mut chosen = Vec::<usize>::new();
            for i in order {
                if chosen.len() == cfg.max_per_class {
                    break;
                }
                let mut suppressed = false;
                for &j in &chosen {
                    comparisons = comparisons.checked_add(1).ok_or(Error::Overflow)?;
                    if comparisons > cfg.max_comparisons {
                        return Err(Error::Bounds("NMS comparison budget".into()));
                    }
                    if iou(rectangles[n * count + i], rectangles[n * count + j])?
                        > cfg.iou_threshold
                    {
                        suppressed = true;
                        break;
                    }
                }
                if !suppressed {
                    chosen.push(i);
                    result.push([n, c, i]);
                }
            }
        }
    }
    Ok(result)
}
