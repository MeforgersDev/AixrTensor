use aixr_core::{ops, Error, Result, Tensor};

/// Targets explicitly distinguish continuous regression from exact integer
/// classification labels. Labels never pass through floating-point casts.
#[derive(Debug, Clone)]
pub enum Targets {
    Regression(Tensor),
    Classes(Vec<usize>),
}

fn validate(input: &Tensor, target: &Targets) -> Result<()> {
    if input.rank() != 2 || input.shape()[0] == 0 || input.shape()[1] == 0 {
        return Err(Error::Shape(
            "dataset features must be nonempty [samples, features]".into(),
        ));
    }
    match target {
        Targets::Regression(y) => {
            if y.rank() != 2 || y.shape()[0] != input.shape()[0] || y.shape()[1] == 0 {
                return Err(Error::Shape(
                    "regression targets require [samples, outputs]".into(),
                ));
            }
            if y.dtype() != input.dtype() {
                return Err(Error::DType(
                    "regression input and targets have different dtype".into(),
                ));
            }
        }
        Targets::Classes(labels) => {
            if labels.len() != input.shape()[0] {
                return Err(Error::Shape(
                    "class label count differs from sample count".into(),
                ));
            }
        }
    }
    Ok(())
}

/// A validated nonempty batch of input and target data.
#[derive(Debug, Clone)]
pub struct Batch {
    features: Tensor,
    targets: Targets,
}
impl Batch {
    pub fn new(features: Tensor, targets: Targets) -> Result<Self> {
        validate(&features, &targets)?;
        Ok(Self { features, targets })
    }
    pub fn features(&self) -> &Tensor {
        &self.features
    }
    pub fn targets(&self) -> &Targets {
        &self.targets
    }
    pub fn len(&self) -> usize {
        self.features.shape()[0]
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Immutable dataset used to construct batches with native gather/select
/// semantics. The caller controls shuffle order via the explicit RNG.
#[derive(Debug, Clone)]
pub struct Dataset {
    full: Batch,
}
impl Dataset {
    pub fn new(features: Tensor, targets: Targets) -> Result<Self> {
        Ok(Self {
            full: Batch::new(features, targets)?,
        })
    }
    pub fn len(&self) -> usize {
        self.full.len()
    }
    pub fn is_empty(&self) -> bool {
        self.full.is_empty()
    }
    pub fn full_batch(&self) -> &Batch {
        &self.full
    }
    pub fn batch(&self, indices: &[usize]) -> Result<Batch> {
        if indices.is_empty() {
            return Err(Error::InvalidArgument(
                "minibatch must contain at least one index".into(),
            ));
        }
        if indices.iter().any(|&i| i >= self.len()) {
            return Err(Error::Bounds("minibatch index outside dataset".into()));
        }
        let features = ops::index_select(self.full.features(), 0, indices)?;
        let targets = match self.full.targets() {
            Targets::Regression(y) => Targets::Regression(ops::index_select(y, 0, indices)?),
            Targets::Classes(labels) => {
                let mut batch = Vec::new();
                batch
                    .try_reserve_exact(indices.len())
                    .map_err(|_| Error::Allocation("batch labels allocation".into()))?;
                batch.extend(indices.iter().map(|&i| labels[i]));
                Targets::Classes(batch)
            }
        };
        Batch::new(features, targets)
    }
}
