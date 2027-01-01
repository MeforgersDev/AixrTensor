//! Functionalization of a bounded eager CPU program. Handles denote aliases;
//! writes generate a replacement immutable base, while already-issued
//! snapshots remain immutable. A failed execution publishes no new bases.
use crate::{ops, DType, Error, Layout, Result, Tensor};
use std::collections::BTreeSet;

pub type Value = usize;

#[derive(Clone, Debug)]
pub enum View {
    Slice {
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    },
    Permute(Vec<usize>),
    Reshape(Vec<usize>),
    Broadcast(Vec<usize>),
}
#[derive(Clone, Copy, Debug)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}
impl Binary {
    fn evaluate(self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        match self {
            Self::Add => ops::add(a, b),
            Self::Sub => ops::sub(a, b),
            Self::Mul => ops::mul(a, b),
            Self::Div => ops::div(a, b),
        }
    }
}
#[derive(Clone, Debug)]
pub enum Instruction {
    Alias {
        source: Value,
        view: View,
    },
    Compute {
        left: Value,
        right: Value,
        op: Binary,
    },
    Snapshot {
        source: Value,
    },
    CopyInto {
        target: Value,
        source: Value,
    },
    Update {
        target: Value,
        source: Value,
        op: Binary,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_values: usize,
    pub max_instructions: usize,
    pub max_elements: usize,
    pub max_work: usize,
    /// Logical owned backing plus bounded write materialization; excludes
    /// allocator overhead and metadata.
    pub max_live_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_values: 4096,
            max_instructions: 4096,
            max_elements: 1_048_576,
            max_work: 64 * 1024 * 1024,
            max_live_bytes: 128 * 1024 * 1024,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write {
    pub instruction: usize,
    pub root: usize,
    pub previous_version: u64,
    pub produced_version: u64,
    pub elements: usize,
}
#[derive(Debug)]
pub struct Execution {
    pub outputs: Vec<Tensor>,
    pub input_bases: Vec<Tensor>,
    pub writes: Vec<Write>,
    pub copied_backing_bytes: usize,
    pub regenerated_reads: usize,
    pub logical_work: usize,
}
#[derive(Clone)]
struct Alias {
    root: usize,
    layout: Layout,
}
struct Root {
    tensor: Tensor,
    version: u64,
}
struct Machine {
    roots: Vec<Root>,
    aliases: Vec<Alias>,
    limits: Limits,
    work: usize,
    live: usize,
    reads: usize,
    writes: Vec<Write>,
    copied: usize,
}
fn fail(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}
fn bounded(s: &str) -> Error {
    Error::Allocation(s.into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
impl Machine {
    fn charge(&mut self, n: usize) -> Result<()> {
        self.work = add(self.work, n)?;
        if self.work > self.limits.max_work {
            return Err(bounded("functionalization work"));
        }
        Ok(())
    }
    fn preflight_bytes(&self, bytes: usize) -> Result<()> {
        if add(self.live, bytes)? > self.limits.max_live_bytes {
            return Err(bounded("functionalization live backing"));
        }
        Ok(())
    }
    fn check_shape(&self, shape: &[usize]) -> Result<usize> {
        let n = Layout::checked_numel(shape)?;
        if n > self.limits.max_elements {
            return Err(bounded("functionalization elements"));
        }
        Ok(n)
    }
    fn slot(&self) -> Result<()> {
        if self.aliases.len() >= self.limits.max_values {
            return Err(bounded("functionalization values"));
        }
        Ok(())
    }
    fn root(&mut self, t: Tensor) -> Result<()> {
        self.slot()?;
        self.check_shape(t.shape())?;
        self.preflight_bytes(t.storage_bytes())?;
        self.live = add(self.live, t.storage_bytes())?;
        let layout = t.layout().clone();
        self.aliases.push(Alias {
            root: self.roots.len(),
            layout,
        });
        self.roots.push(Root {
            tensor: t,
            version: 0,
        });
        Ok(())
    }
    fn alias(&self, value: Value) -> Result<Alias> {
        self.aliases
            .get(value)
            .cloned()
            .ok_or_else(|| fail("undefined eager value"))
    }
    fn read(&mut self, value: Value) -> Result<Tensor> {
        let a = self.alias(value)?;
        self.reads = add(self.reads, 1)?;
        self.roots[a.root].tensor.checked_storage_view(&a.layout)
    }
    fn fresh(&mut self, t: &Tensor) -> Result<()> {
        self.slot()?;
        self.check_shape(t.shape())?;
        self.preflight_bytes(t.logical_bytes()?)?;
        self.charge(t.numel())?;
        let owned = match t.dtype() {
            DType::F32 => Tensor::from_f32(t.to_vec_f32()?, t.shape())?,
            DType::F64 => Tensor::from_f64(t.to_vec_f64()?, t.shape())?,
        };
        self.root(owned)
    }
    fn view(&mut self, source: Value, view: &View) -> Result<()> {
        self.slot()?;
        let root = self.alias(source)?.root;
        let t = self.read(source)?;
        // Guard attacker-controlled expanding views before enumerating offsets.
        if let View::Broadcast(shape) | View::Reshape(shape) = view {
            self.check_shape(shape)?;
        }
        let t = match view {
            View::Slice {
                axis,
                start,
                end,
                step,
            } => t.slice(*axis, *start, *end, *step)?,
            View::Permute(axes) => t.permute(axes)?,
            View::Reshape(shape) => t.reshape(shape)?,
            View::Broadcast(shape) => t.broadcast_to(shape)?,
        };
        self.check_shape(t.shape())?;
        self.aliases.push(Alias {
            root,
            layout: t.layout().clone(),
        });
        Ok(())
    }
    fn binary(&mut self, a: &Tensor, b: &Tensor, op: Binary) -> Result<Tensor> {
        if a.dtype() != b.dtype() {
            return Err(fail("functionalization mixed dtype"));
        }
        let rank = a.rank().max(b.rank());
        let mut shape = vec![1; rank];
        for t in [a, b] {
            for (i, &d) in t.shape().iter().enumerate() {
                let p = rank - t.rank() + i;
                if shape[p] == 1 {
                    shape[p] = d;
                } else if d != 1 && d != shape[p] {
                    return Err(fail("functionalization broadcast"));
                }
            }
        }
        let n = self.check_shape(&shape)?;
        self.preflight_bytes(
            n.checked_mul(a.dtype().size_bytes())
                .ok_or(Error::Overflow)?,
        )?;
        self.charge(n)?;
        op.evaluate(a, b)
    }
    fn write(
        &mut self,
        index: usize,
        target: Value,
        source: Value,
        op: Option<Binary>,
    ) -> Result<()> {
        let a = self.alias(target)?;
        let dst = self.read(target)?;
        let src = self.read(source)?;
        if dst.dtype() != src.dtype() {
            return Err(fail("functionalization write dtype"));
        }
        let proof_work = dst
            .numel()
            .checked_mul(1 + dst.numel().checked_ilog2().unwrap_or(0) as usize)
            .ok_or(Error::Overflow)?;
        self.charge(proof_work)?;
        // Reject ambiguous internal overlap; overlapping *source* is safe
        // because all operands are snapshots of pre-write immutable roots.
        let addresses = dst.layout().logical_offsets().collect::<Vec<_>>();
        let unique = addresses.iter().copied().collect::<BTreeSet<_>>();
        if unique.len() != addresses.len() {
            return Err(fail("overlapping destination"));
        }
        let src = src.broadcast_to(dst.shape())?;
        let old = &self.roots[a.root];
        let bytes = old.tensor.storage_bytes();
        let n = old.tensor.storage_len();
        self.preflight_bytes(add(
            bytes,
            dst.logical_bytes()?.checked_mul(2).ok_or(Error::Overflow)?,
        )?)?;
        let next_version = old.version.checked_add(1).ok_or(Error::Overflow)?;
        let old_version = old.version;
        self.charge(n)?;
        let replacement = if let Some(op) = op {
            self.binary(&dst, &src, op)?
        } else {
            src
        };
        let base = &self.roots[a.root].tensor;
        let next = match base.dtype() {
            DType::F32 => {
                let mut data = base.to_vec_f32()?;
                for (i, v) in addresses.into_iter().zip(replacement.to_vec_f32()?) {
                    data[i] = v;
                }
                Tensor::from_f32(data, base.shape())?
            }
            DType::F64 => {
                let mut data = base.to_vec_f64()?;
                for (i, v) in addresses.into_iter().zip(replacement.to_vec_f64()?) {
                    data[i] = v;
                }
                Tensor::from_f64(data, base.shape())?
            }
        };
        self.copied = add(self.copied, bytes)?;
        self.roots[a.root] = Root {
            tensor: next,
            version: next_version,
        };
        self.writes.push(Write {
            instruction: index,
            root: a.root,
            previous_version: old_version,
            produced_version: next_version,
            elements: dst.numel(),
        });
        Ok(())
    }
}
/// Input bases are independent by contract even if callers supplied shared
/// Tensor storage. Outputs refer to the latest version of an alias; request
/// Snapshot in the instruction program to freeze an earlier value.
pub fn execute(
    inputs: &[Tensor],
    instructions: &[Instruction],
    outputs: &[Value],
    limits: Limits,
) -> Result<Execution> {
    if inputs.len() > limits.max_values
        || outputs.len() > limits.max_values
        || instructions.len() > limits.max_instructions
    {
        return Err(bounded("functionalization program"));
    }
    let mut m = Machine {
        roots: vec![],
        aliases: vec![],
        limits,
        work: 0,
        live: 0,
        reads: 0,
        writes: vec![],
        copied: 0,
    };
    for t in inputs {
        m.fresh(t)?;
    }
    for (index, inst) in instructions.iter().enumerate() {
        match inst {
            Instruction::Alias { source, view } => m.view(*source, view)?,
            Instruction::Compute { left, right, op } => {
                m.slot()?;
                let a = m.read(*left)?;
                let b = m.read(*right)?;
                let out = m.binary(&a, &b, *op)?;
                m.root(out)?;
            }
            Instruction::Snapshot { source } => {
                let t = m.read(*source)?;
                m.fresh(&t)?;
            }
            Instruction::CopyInto { target, source } => m.write(index, *target, *source, None)?,
            Instruction::Update { target, source, op } => {
                m.write(index, *target, *source, Some(*op))?
            }
        }
    }
    let outputs = outputs
        .iter()
        .map(|&v| m.read(v))
        .collect::<Result<Vec<_>>>()?;
    Ok(Execution {
        outputs,
        input_bases: m
            .roots
            .into_iter()
            .take(inputs.len())
            .map(|r| r.tensor)
            .collect(),
        writes: m.writes,
        copied_backing_bytes: m.copied,
        regenerated_reads: m.reads,
        logical_work: m.work,
    })
}
