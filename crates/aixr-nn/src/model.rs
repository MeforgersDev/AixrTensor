use crate::SeededRng;
use aixr_autograd::{Tape, Var};
use aixr_core::{DType, Error, Layout, Result, Tensor};
use std::sync::Arc;

#[derive(Debug)]
struct StoreKey;

/// A typed parameter handle belongs to one model parameter store.
#[derive(Debug, Clone)]
pub struct ParameterId {
    key: Arc<StoreKey>,
    index: usize,
}

impl PartialEq for ParameterId {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && Arc::ptr_eq(&self.key, &other.key)
    }
}
impl Eq for ParameterId {}

#[derive(Debug, Clone)]
pub struct Parameter {
    name: String,
    value: Tensor,
    trainable: bool,
}

impl Parameter {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn value(&self) -> &Tensor {
        &self.value
    }
    pub fn trainable(&self) -> bool {
        self.trainable
    }
    pub(crate) fn from_parts(name: String, value: Tensor, trainable: bool) -> Self {
        Self {
            name,
            value,
            trainable,
        }
    }
}

/// Ordered immutable tensor values. Replacements require exactly the existing
/// tensor shape and dtype; names/IDs and topology cannot change via assignment.
#[derive(Debug)]
pub struct ParameterStore {
    key: Arc<StoreKey>,
    ordered: Vec<Parameter>,
}

impl Default for ParameterStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ParameterStore {
    pub fn new() -> Self {
        Self {
            key: Arc::new(StoreKey),
            ordered: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.ordered.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ordered.is_empty()
    }

    pub fn get(&self, id: &ParameterId) -> Result<&Parameter> {
        self.checked_index(id).map(|index| &self.ordered[index])
    }

    pub fn find(&self, name: &str) -> Option<ParameterId> {
        self.ordered
            .iter()
            .position(|p| p.name == name)
            .map(|index| self.id(index))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (ParameterId, &Parameter)> {
        self.ordered
            .iter()
            .enumerate()
            .map(|(index, p)| (self.id(index), p))
    }

    fn id(&self, index: usize) -> ParameterId {
        ParameterId {
            key: Arc::clone(&self.key),
            index,
        }
    }

    fn checked_index(&self, id: &ParameterId) -> Result<usize> {
        if !Arc::ptr_eq(&self.key, &id.key) {
            return Err(Error::InvalidArgument(
                "parameter belongs to another store".into(),
            ));
        }
        if id.index >= self.ordered.len() {
            return Err(Error::Bounds("parameter index outside store".into()));
        }
        Ok(id.index)
    }

    pub fn set_trainable(&mut self, id: &ParameterId, trainable: bool) -> Result<()> {
        let index = self.checked_index(id)?;
        self.ordered[index].trainable = trainable;
        Ok(())
    }

    pub fn replace(&mut self, id: &ParameterId, value: Tensor) -> Result<()> {
        let index = self.checked_index(id)?;
        validate_same(&self.ordered[index].value, &value)?;
        self.ordered[index].value = value;
        Ok(())
    }

    pub(crate) fn validate_replacements(&self, values: &[Tensor]) -> Result<()> {
        if values.len() != self.len() {
            return Err(Error::Shape("parameter replacement count mismatch".into()));
        }
        for (p, value) in self.ordered.iter().zip(values) {
            validate_same(&p.value, value)?;
        }
        Ok(())
    }

    pub(crate) fn replace_all(&mut self, values: Vec<Tensor>) -> Result<()> {
        self.validate_replacements(&values)?;
        for (p, value) in self.ordered.iter_mut().zip(values) {
            p.value = value;
        }
        Ok(())
    }

    pub(crate) fn ordered(&self) -> &[Parameter] {
        &self.ordered
    }

    fn insert_many(&mut self, params: Vec<Parameter>) -> Result<Vec<ParameterId>> {
        for (i, p) in params.iter().enumerate() {
            if p.name.is_empty()
                || self.ordered.iter().any(|a| a.name == p.name)
                || params[..i].iter().any(|a| a.name == p.name)
            {
                return Err(Error::InvalidArgument(
                    "empty or duplicate parameter name".into(),
                ));
            }
        }
        let start = self.ordered.len();
        let stop = start.checked_add(params.len()).ok_or(Error::Overflow)?;
        self.ordered
            .try_reserve_exact(params.len())
            .map_err(|_| Error::Allocation("parameter store allocation".into()))?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(params.len())
            .map_err(|_| Error::Allocation("parameter ID allocation".into()))?;
        ids.extend((start..stop).map(|i| self.id(i)));
        self.ordered.extend(params);
        Ok(ids)
    }
}

pub(crate) fn validate_same(reference: &Tensor, value: &Tensor) -> Result<()> {
    if reference.shape() != value.shape() {
        return Err(Error::Shape("parameter shape must remain unchanged".into()));
    }
    if reference.dtype() != value.dtype() {
        return Err(Error::DType("parameter dtype must remain unchanged".into()));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Tanh,
    Sigmoid,
    Silu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Train,
    Eval,
}

/// Explicit sequential layer descriptions, independent of parameter handles,
/// used to reconstruct topology from validated checkpoint metadata.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerSpec {
    Linear { output_features: usize, bias: bool },
    Activation(Activation),
    Dropout { probability: f64 },
}

#[derive(Debug)]
enum Layer {
    Linear {
        weight: ParameterId,
        bias: Option<ParameterId>,
    },
    Activation(Activation),
    Dropout {
        probability: f64,
    },
}

/// A complete tape binding for one model forward pass. Gradients can be
/// queried by the original typed parameter IDs, not by assumed node order.
#[derive(Debug)]
pub struct ForwardPass {
    key: Arc<StoreKey>,
    pub output: Var,
    bindings: Vec<Var>,
}
impl ForwardPass {
    pub fn parameter_var(&self, id: &ParameterId) -> Result<&Var> {
        if !Arc::ptr_eq(&self.key, &id.key) {
            return Err(Error::InvalidArgument(
                "parameter belongs to another forward model".into(),
            ));
        }
        self.bindings
            .get(id.index)
            .ok_or_else(|| Error::Bounds("parameter binding missing".into()))
    }
    pub(crate) fn bindings(&self) -> &[Var] {
        &self.bindings
    }
}

fn validate_probability(probability: f64) -> Result<()> {
    if !probability.is_finite() || !(0.0..1.0).contains(&probability) {
        return Err(Error::InvalidArgument(
            "dropout probability must be in [0, 1)".into(),
        ));
    }
    Ok(())
}

fn alloc_vec<T>(n: usize, what: &str) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .map_err(|_| Error::Allocation(what.into()))?;
    Ok(data)
}

fn random_uniform_weights(
    input: usize,
    output: usize,
    dtype: DType,
    rng: &mut SeededRng,
) -> Result<Tensor> {
    let count = Layout::checked_numel(&[input, output])?;
    let sum = input.checked_add(output).ok_or(Error::Overflow)?;
    let limit = (6.0 / (sum as f64)).sqrt();
    match dtype {
        DType::F64 => {
            let mut data = alloc_vec(count, "linear F64 weights")?;
            data.extend((0..count).map(|_| (2.0 * rng.uniform01() - 1.0) * limit));
            Tensor::from_f64(data, &[input, output])
        }
        DType::F32 => {
            let mut data = alloc_vec(count, "linear F32 weights")?;
            data.extend((0..count).map(|_| ((2.0 * rng.uniform01() - 1.0) * limit) as f32));
            Tensor::from_f32(data, &[input, output])
        }
    }
}

fn dropout_mask(
    shape: &[usize],
    dtype: DType,
    probability: f64,
    rng: &mut SeededRng,
) -> Result<Tensor> {
    let n = Layout::checked_numel(shape)?;
    let scale = 1.0 / (1.0 - probability);
    match dtype {
        DType::F64 => {
            let mut values = alloc_vec(n, "dropout F64 mask")?;
            values.extend((0..n).map(|_| {
                if rng.uniform01() >= probability {
                    scale
                } else {
                    0.0
                }
            }));
            Tensor::from_f64(values, shape)
        }
        DType::F32 => {
            let mut values = alloc_vec(n, "dropout F32 mask")?;
            values.extend((0..n).map(|_| {
                if rng.uniform01() >= probability {
                    scale as f32
                } else {
                    0.0
                }
            }));
            Tensor::from_f32(values, shape)
        }
    }
}

pub(crate) fn linear_names(layer_index: usize, bias: bool) -> Vec<String> {
    let mut names = vec![format!("layers.{layer_index}.weight")];
    if bias {
        names.push(format!("layers.{layer_index}.bias"));
    }
    names
}

/// Native batch-first sequential network. Linear weights use shape
/// [input_features, output_features]. Layers preserve their explicit order.
#[derive(Debug)]
pub struct Sequential {
    input_features: usize,
    output_features: usize,
    dtype: DType,
    pub(crate) init_rng: SeededRng,
    specs: Vec<LayerSpec>,
    layers: Vec<Layer>,
    parameters: ParameterStore,
}
impl Sequential {
    pub fn new(input_features: usize, dtype: DType, seed: u64) -> Result<Self> {
        if input_features == 0 {
            return Err(Error::Shape("input feature count must be positive".into()));
        }
        Ok(Self {
            input_features,
            output_features: input_features,
            dtype,
            init_rng: SeededRng::new(seed),
            specs: Vec::new(),
            layers: Vec::new(),
            parameters: ParameterStore::new(),
        })
    }

    pub fn input_features(&self) -> usize {
        self.input_features
    }
    pub fn output_features(&self) -> usize {
        self.output_features
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn layers(&self) -> &[LayerSpec] {
        &self.specs
    }
    pub fn parameters(&self) -> &ParameterStore {
        &self.parameters
    }
    pub(crate) fn parameters_mut(&mut self) -> &mut ParameterStore {
        &mut self.parameters
    }
    pub fn set_trainable(&mut self, id: &ParameterId, trainable: bool) -> Result<()> {
        self.parameters.set_trainable(id, trainable)
    }
    pub fn replace_parameter(&mut self, id: &ParameterId, value: Tensor) -> Result<()> {
        self.parameters.replace(id, value)
    }

    fn reserve_layer(&mut self) -> Result<()> {
        self.layers
            .try_reserve(1)
            .map_err(|_| Error::Allocation("network layer allocation".into()))?;
        self.specs
            .try_reserve(1)
            .map_err(|_| Error::Allocation("network spec allocation".into()))?;
        Ok(())
    }

    pub fn add_linear(&mut self, output_features: usize, bias: bool) -> Result<()> {
        if output_features == 0 {
            return Err(Error::Shape(
                "linear output feature count must be positive".into(),
            ));
        }
        let mut rng = self.init_rng;
        let names = linear_names(self.layers.len(), bias);
        let weight =
            random_uniform_weights(self.output_features, output_features, self.dtype, &mut rng)?;
        let mut params = vec![Parameter::from_parts(names[0].clone(), weight, true)];
        if bias {
            let value = Tensor::zeros(&[output_features], self.dtype)?;
            params.push(Parameter::from_parts(names[1].clone(), value, true));
        }
        self.append_linear_loaded(output_features, bias, params)?;
        self.init_rng = rng;
        Ok(())
    }

    fn append_linear_loaded(
        &mut self,
        output_features: usize,
        bias: bool,
        params: Vec<Parameter>,
    ) -> Result<()> {
        if output_features == 0 {
            return Err(Error::Shape(
                "linear output feature count must be positive".into(),
            ));
        }
        let names = linear_names(self.layers.len(), bias);
        if params.len() != names.len() {
            return Err(Error::Shape("linear parameter count mismatch".into()));
        }
        for (i, (p, name)) in params.iter().zip(&names).enumerate() {
            let expected = if i == 0 {
                vec![self.output_features, output_features]
            } else {
                vec![output_features]
            };
            if p.name != *name || p.value.shape() != expected || p.value.dtype() != self.dtype {
                return Err(Error::Shape(format!(
                    "invalid linear parameter {}, expected {name} {expected:?}",
                    p.name
                )));
            }
        }
        self.reserve_layer()?;
        let ids = self.parameters.insert_many(params)?;
        self.layers.push(Layer::Linear {
            weight: ids[0].clone(),
            bias: ids.get(1).cloned(),
        });
        self.specs.push(LayerSpec::Linear {
            output_features,
            bias,
        });
        self.output_features = output_features;
        Ok(())
    }

    pub fn add_activation(&mut self, activation: Activation) -> Result<()> {
        self.reserve_layer()?;
        self.layers.push(Layer::Activation(activation));
        self.specs.push(LayerSpec::Activation(activation));
        Ok(())
    }

    pub fn add_dropout(&mut self, probability: f64) -> Result<()> {
        validate_probability(probability)?;
        self.reserve_layer()?;
        self.layers.push(Layer::Dropout { probability });
        self.specs.push(LayerSpec::Dropout { probability });
        Ok(())
    }

    /// Restore validated architecture and exact ordered tensor values without
    /// allocating/initializing random weights from untrusted dimensions.
    pub(crate) fn from_parts(
        input_features: usize,
        dtype: DType,
        init_rng: u64,
        specs: Vec<LayerSpec>,
        params: Vec<Parameter>,
    ) -> Result<Self> {
        let mut model = Self::new(input_features, dtype, init_rng)?;
        let mut params = params.into_iter();
        for spec in specs {
            match spec {
                LayerSpec::Linear {
                    output_features,
                    bias,
                } => {
                    let w = params.next().ok_or_else(|| {
                        Error::InvalidArgument("checkpoint missing weight".into())
                    })?;
                    let mut p = vec![w];
                    if bias {
                        p.push(params.next().ok_or_else(|| {
                            Error::InvalidArgument("checkpoint missing bias".into())
                        })?);
                    }
                    model.append_linear_loaded(output_features, bias, p)?;
                }
                LayerSpec::Activation(a) => model.add_activation(a)?,
                LayerSpec::Dropout { probability } => model.add_dropout(probability)?,
            }
        }
        if params.next().is_some() {
            return Err(Error::InvalidArgument(
                "checkpoint contains extra parameters".into(),
            ));
        }
        Ok(model)
    }

    pub(crate) fn validate_input(&self, input: &Tensor) -> Result<()> {
        if input.rank() != 2 || input.shape()[1] != self.input_features {
            return Err(Error::Shape(format!(
                "expected [batch, {}] input, got {:?}",
                self.input_features,
                input.shape()
            )));
        }
        if input.dtype() != self.dtype {
            return Err(Error::DType("network input dtype mismatch".into()));
        }
        Ok(())
    }

    /// Execute actual tape operations; in train mode only trainable parameter
    /// leaves require gradients. Train dropout consumes the supplied RNG;
    /// evaluation and p=0 leave it unchanged.
    pub fn forward(
        &self,
        tape: &mut Tape,
        input: &Var,
        mode: Mode,
        rng: &mut SeededRng,
    ) -> Result<ForwardPass> {
        self.validate_input(tape.value(input)?)?;
        let mut bindings = alloc_vec(self.parameters.len(), "parameter tape bindings")?;
        for p in self.parameters.ordered() {
            bindings.push(tape.leaf(p.value.clone(), mode == Mode::Train && p.trainable)?);
        }
        let mut output = input.clone();
        let mut next_rng = *rng;
        for layer in &self.layers {
            output = match layer {
                Layer::Linear { weight, bias } => {
                    let y = tape.matmul(&output, &bindings[weight.index])?;
                    if let Some(bias) = bias {
                        tape.add(&y, &bindings[bias.index])?
                    } else {
                        y
                    }
                }
                Layer::Activation(a) => match a {
                    Activation::Relu => tape.relu(&output)?,
                    Activation::Tanh => tape.tanh(&output)?,
                    Activation::Sigmoid => tape.sigmoid(&output)?,
                    Activation::Silu => tape.silu(&output)?,
                },
                Layer::Dropout { probability } => {
                    if mode == Mode::Eval || *probability == 0.0 {
                        output
                    } else {
                        let mask = dropout_mask(
                            tape.value(&output)?.shape(),
                            self.dtype,
                            *probability,
                            &mut next_rng,
                        )?;
                        let mask = tape.constant(mask)?;
                        tape.mul(&output, &mask)?
                    }
                }
            };
        }
        *rng = next_rng;
        Ok(ForwardPass {
            key: Arc::clone(&self.parameters.key),
            output,
            bindings,
        })
    }

    pub fn predict(&self, input: &Tensor) -> Result<Tensor> {
        let mut tape = Tape::new();
        let x = tape.constant(input.clone())?;
        let pass = self.forward(&mut tape, &x, Mode::Eval, &mut SeededRng::new(0))?;
        Ok(tape.value(&pass.output)?.clone())
    }
}
