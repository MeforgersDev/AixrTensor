use super::{Config, Dataset, Error, Limits, Result, add, finite, mul, reserve, scalar};
use aixr_checkpoint_grad::{LayerGradient, Sequential};
use aixr_core::ops;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GradientStatistics {
    pub microbatches: usize,
    pub forward_layers: usize,
    pub replayed_layers: usize,
    pub backward_layers: usize,
    /// Maximum tracked activation storage across each microbatch. Does not
    /// include accumulated parameter gradients, dataset or optimizer buffers.
    pub peak_activation_bytes: usize,
}
#[derive(Debug, Clone)]
pub struct BatchGradient {
    pub mean_squared_error: f64,
    pub layers: Vec<LayerGradient>,
    pub statistics: GradientStatistics,
}
pub(crate) fn compute(
    model: &Sequential,
    dataset: &Dataset,
    config: Config,
    limits: Limits,
    indices: &[usize],
) -> Result<BatchGradient> {
    if indices.is_empty()
        || indices.len() > config.batch_size
        || indices.len() > dataset.rows()
        || indices.iter().any(|&i| i >= dataset.rows())
    {
        return Err(Error::Invalid("logical batch indices"));
    }
    let elements = mul(indices.len(), dataset.output_width())?;
    let seed_scale = scalar(2. / elements as f64)?;
    let mut result = BatchGradient {
        mean_squared_error: 0.,
        layers: reserve(model.layers().len())?,
        statistics: GradientStatistics::default(),
    };
    let mut sum_squared = 0.;
    for ids in indices.chunks(config.micro_batch_size) {
        let (x, y) = dataset.batch(ids)?;
        let run = model.forward(&x, config.checkpoint_policy, limits.replay)?;
        let delta = ops::sub(run.output(), &y)?;
        finite(&delta, "error residual")?;
        // Accumulate all samples before dividing by the full logical batch.
        for &d in delta
            .as_f64_slice()?
            .ok_or(Error::Invalid("residual layout"))?
        {
            sum_squared += d * d;
        }
        if !sum_squared.is_finite() {
            return Err(Error::NonFinite("loss"));
        }
        let seed = ops::mul(&delta, &seed_scale)?;
        let g = run.backward(&seed)?;
        let s = &mut result.statistics;
        s.microbatches = add(s.microbatches, 1)?;
        s.forward_layers = add(s.forward_layers, g.statistics.forward_layers)?;
        s.replayed_layers = add(s.replayed_layers, g.statistics.replayed_layers)?;
        s.backward_layers = add(s.backward_layers, g.statistics.backward_layers)?;
        s.peak_activation_bytes = s
            .peak_activation_bytes
            .max(g.statistics.peak_activation_bytes());
        if result.layers.is_empty() {
            result.layers = g.layers;
        } else {
            for (a, b) in result.layers.iter_mut().zip(g.layers) {
                a.weight = ops::add(&a.weight, &b.weight)?;
                a.bias = ops::add(&a.bias, &b.bias)?;
                finite(&a.weight, "accumulated weight gradient")?;
                finite(&a.bias, "accumulated bias gradient")?;
            }
        }
    }
    result.mean_squared_error = sum_squared / elements as f64;
    Ok(result)
}
pub(crate) fn clip(layers: &mut [LayerGradient], threshold: Option<f64>) -> Result<(f64, f64)> {
    let mut norm = 0_f64;
    for layer in layers.iter() {
        for t in [&layer.weight, &layer.bias] {
            for &v in t.as_f64_slice()?.ok_or(Error::Invalid("gradient layout"))? {
                norm = norm.hypot(v);
            }
        }
    }
    if !norm.is_finite() {
        return Err(Error::NonFinite("gradient norm"));
    }
    let scale = threshold.map_or(1., |max| if norm > max { max / norm } else { 1. });
    if scale < 1. {
        let scale = scalar(scale)?;
        for layer in layers {
            layer.weight = ops::mul(&layer.weight, &scale)?;
            layer.bias = ops::mul(&layer.bias, &scale)?;
        }
    }
    Ok((norm, scale))
}
