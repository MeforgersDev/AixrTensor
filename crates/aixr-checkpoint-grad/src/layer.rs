use crate::{Error, Result, add, finite};
use aixr_core::{DType, Tensor, ops};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Tanh,
    Relu,
    Sigmoid,
    Silu,
}
#[derive(Debug, Clone)]
pub struct DenseLayer {
    weight: Tensor,
    bias: Tensor,
    activation: Activation,
}
#[derive(Debug, Clone)]
pub struct LayerGradient {
    pub weight: Tensor,
    pub bias: Tensor,
}
#[derive(Debug)]
pub(crate) struct Frame {
    pub input: Tensor,
    pub pre: Tensor,
    pub output: Tensor,
}
impl Frame {
    pub fn new_bytes(&self) -> Result<usize> {
        let pre = self.pre.storage_bytes();
        if self.pre.shares_storage(&self.output) {
            Ok(pre)
        } else {
            add(pre, self.output.storage_bytes())
        }
    }
}
impl DenseLayer {
    /// W[input_width,output_width], b[output_width], x[batch,input_width].
    pub fn new(weight: Tensor, bias: Tensor, activation: Activation) -> Result<Self> {
        if weight.dtype() != DType::F64 || bias.dtype() != DType::F64 {
            return Err(Error::Invalid("only native F64 is supported"));
        }
        if weight.rank() != 2 || weight.is_empty() || bias.shape() != [weight.shape()[1]] {
            return Err(Error::Invalid("dense weight or bias shape"));
        }
        Ok(Self {
            weight,
            bias,
            activation,
        })
    }
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }
    pub fn activation(&self) -> Activation {
        self.activation
    }
    pub fn input_width(&self) -> usize {
        self.weight.shape()[0]
    }
    pub fn output_width(&self) -> usize {
        self.weight.shape()[1]
    }
    pub(crate) fn forward(&self, input: &Tensor) -> Result<Frame> {
        let pre = ops::add(&ops::matmul(input, &self.weight)?, &self.bias)?;
        finite(&pre, "preactivation")?;
        let output = match self.activation {
            Activation::Identity => pre.clone(),
            Activation::Tanh => ops::tanh(&pre)?,
            Activation::Relu => ops::relu(&pre)?,
            Activation::Sigmoid => ops::sigmoid(&pre)?,
            Activation::Silu => ops::silu(&pre)?,
        };
        finite(&output, "activation")?;
        Ok(Frame {
            input: input.clone(),
            pre,
            output,
        })
    }
    pub(crate) fn backward(
        &self,
        frame: &Frame,
        upstream: &Tensor,
    ) -> Result<(Tensor, LayerGradient)> {
        let dz = if self.activation == Activation::Identity {
            upstream.clone()
        } else {
            let z = frame
                .pre
                .as_f64_slice()?
                .ok_or(Error::Invalid("preactivation not contiguous"))?;
            let y = frame
                .output
                .as_f64_slice()?
                .ok_or(Error::Invalid("activation not contiguous"))?;
            let mut partial = crate::reserve(z.len())?;
            for (&z, &y) in z.iter().zip(y) {
                let p = match self.activation {
                    Activation::Identity => 1.,
                    Activation::Tanh => 1. - y * y,
                    Activation::Relu => {
                        if z > 0. {
                            1.
                        } else {
                            0.
                        }
                    }
                    Activation::Sigmoid => y * (1. - y),
                    Activation::Silu => {
                        let s = if z >= 0. {
                            1. / (1. + (-z).exp())
                        } else {
                            let e = z.exp();
                            e / (1. + e)
                        };
                        s + z * s * (1. - s)
                    }
                };
                partial.push(p);
            }
            ops::mul(upstream, &Tensor::from_f64(partial, frame.pre.shape())?)?
        };
        finite(&dz, "preactivation cotangent")?;
        let weight = ops::matmul(&frame.input.transpose(0, 1)?, &dz)?;
        let bias = ops::sum(&dz, &[0], false)?;
        let input = ops::matmul(&dz, &self.weight.transpose(0, 1)?)?;
        finite(&input, "input cotangent")?;
        finite(&weight, "weight cotangent")?;
        finite(&bias, "bias cotangent")?;
        Ok((input, LayerGradient { weight, bias }))
    }
}
