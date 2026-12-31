use crate::util::{finite, native_vec, reserve, scalar};
use aixr_autograd::{Tape, Var};
use aixr_core::{DType, Error, Layout, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentLimits {
    pub max_steps: usize,
    pub max_state_elements: usize,
    pub max_input_elements: usize,
    pub max_parameter_elements: usize,
    /// Bound the total logical gate-state volume of one unrolled pass.
    /// This is not a backend total memory budget.
    pub max_unrolled_gate_elements: usize,
}
impl Default for RecurrentLimits {
    fn default() -> Self {
        Self {
            max_steps: 4096,
            max_state_elements: 4 * 1024 * 1024,
            max_input_elements: 16 * 1024 * 1024,
            max_parameter_elements: 16 * 1024 * 1024,
            max_unrolled_gate_elements: 32 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RecurrentConfig<'a> {
    /// Optional valid sequence lengths per batch. Steps beyond the length
    /// preserve the previous hidden/cell state, and the returned sequence
    /// repeats that final valid hidden state in the padded positions.
    pub lengths: Option<&'a [usize]>,
    pub limits: RecurrentLimits,
}

#[derive(Debug, Clone, Copy)]
pub struct GruParams<'a> {
    /// Input weights [input_width,3*hidden], gate order reset/update/new.
    pub input_weight: &'a Var,
    /// Hidden weights [hidden,3*hidden], gate order reset/update/new.
    pub recurrent_weight: &'a Var,
    pub input_bias: Option<&'a Var>,
    pub recurrent_bias: Option<&'a Var>,
}
#[derive(Debug, Clone, Copy)]
pub struct LstmParams<'a> {
    /// Input weights [input_width,4*hidden], gate order input/forget/new/output.
    pub input_weight: &'a Var,
    pub recurrent_weight: &'a Var,
    pub input_bias: Option<&'a Var>,
    pub recurrent_bias: Option<&'a Var>,
}
#[derive(Debug)]
pub struct GruResult {
    pub sequence: Var,
    pub final_hidden: Var,
}
#[derive(Debug)]
pub struct LstmResult {
    pub sequence: Var,
    pub final_hidden: Var,
    pub final_cell: Var,
}

#[derive(Clone, Copy)]
struct Params<'a> {
    wi: &'a Var,
    wh: &'a Var,
    bi: Option<&'a Var>,
    bh: Option<&'a Var>,
}
#[derive(Clone, Copy)]
struct Shape {
    batch: usize,
    time: usize,
    input: usize,
    hidden: usize,
    dtype: DType,
}

fn validate(
    tape: &Tape,
    input: &Var,
    params: Params<'_>,
    gates: usize,
    config: RecurrentConfig<'_>,
) -> Result<Shape> {
    let x = tape.value(input)?;
    let wi = tape.value(params.wi)?;
    let wh = tape.value(params.wh)?;
    if x.rank() != 3
        || x.shape().contains(&0)
        || wi.rank() != 2
        || wh.rank() != 2
        || wh.shape()[0] == 0
    {
        return Err(Error::Shape(
            "recurrent input requires nonempty [batch,time,input_width] and rank-two weights"
                .into(),
        ));
    }
    let hidden = wh.shape()[0];
    let width = hidden.checked_mul(gates).ok_or(Error::Overflow)?;
    if wi.shape() != [x.shape()[2], width] || wh.shape() != [hidden, width] {
        return Err(Error::Shape(
            "recurrent gate weight dimensions mismatch".into(),
        ));
    }
    let dtype = x.dtype();
    if wi.dtype() != dtype || wh.dtype() != dtype {
        return Err(Error::DType("recurrent weight dtype mismatch".into()));
    }
    for b in [params.bi, params.bh].into_iter().flatten() {
        let bias = tape.value(b)?;
        if bias.shape() != [width] || bias.dtype() != dtype {
            return Err(Error::Shape(
                "recurrent gate bias shape/dtype mismatch".into(),
            ));
        }
        finite(bias, "recurrent bias")?;
    }
    let mut parameters = wi.numel().checked_add(wh.numel()).ok_or(Error::Overflow)?;
    for b in [params.bi, params.bh].into_iter().flatten() {
        parameters = parameters
            .checked_add(tape.value(b)?.numel())
            .ok_or(Error::Overflow)?;
    }
    if x.numel() > config.limits.max_input_elements
        || parameters > config.limits.max_parameter_elements
    {
        return Err(Error::Bounds(
            "recurrent input/parameter limit exceeded".into(),
        ));
    }
    let batch = x.shape()[0];
    let time = x.shape()[1];
    if time > config.limits.max_steps
        || Layout::checked_numel(&[batch, hidden])? > config.limits.max_state_elements
        || Layout::checked_numel(&[batch, time, width])? > config.limits.max_unrolled_gate_elements
    {
        return Err(Error::Bounds(
            "recurrent unroll exceeds configured limits".into(),
        ));
    }
    if let Some(lengths) = config.lengths {
        if lengths.len() != batch || lengths.iter().any(|&l| l > time) {
            return Err(Error::Shape("recurrent sequence lengths mismatch".into()));
        }
    }
    finite(x, "recurrent input")?;
    finite(wi, "recurrent input weights")?;
    finite(wh, "recurrent hidden weights")?;
    Ok(Shape {
        batch,
        time,
        input: x.shape()[2],
        hidden,
        dtype,
    })
}

fn initial_state(tape: &mut Tape, provided: Option<&Var>, shape: Shape) -> Result<Var> {
    if let Some(value) = provided {
        let t = tape.value(value)?;
        if t.shape() != [shape.batch, shape.hidden] || t.dtype() != shape.dtype {
            return Err(Error::Shape(
                "initial hidden/cell state shape or dtype mismatch".into(),
            ));
        }
        finite(t, "initial recurrent state")?;
        Ok(value.clone())
    } else {
        tape.constant(Tensor::zeros(&[shape.batch, shape.hidden], shape.dtype)?)
    }
}

fn time_slice(tape: &mut Tape, x: &Var, step: usize, shape: Shape) -> Result<Var> {
    let slice = tape.slice(x, 1, step, step + 1, 1)?;
    let contig = tape.contiguous(&slice)?;
    tape.reshape(&contig, &[shape.batch, shape.input])
}
fn affine(tape: &mut Tape, x: &Var, w: &Var, b: Option<&Var>) -> Result<Var> {
    let y = tape.matmul(x, w)?;
    let y = if let Some(b) = b { tape.add(&y, b)? } else { y };
    finite(tape.value(&y)?, "recurrent affine intermediate")?;
    Ok(y)
}
fn gate(tape: &mut Tape, value: &Var, index: usize, hidden: usize) -> Result<Var> {
    let start = index.checked_mul(hidden).ok_or(Error::Overflow)?;
    let end = start.checked_add(hidden).ok_or(Error::Overflow)?;
    tape.slice(value, 1, start, end, 1)
}

fn active_mask(
    tape: &mut Tape,
    lengths: Option<&[usize]>,
    step: usize,
    shape: Shape,
) -> Result<Option<Var>> {
    let Some(lengths) = lengths else {
        return Ok(None);
    };
    if lengths.iter().all(|&l| l > step) {
        return Ok(None);
    }
    let mut data = reserve(shape.batch, "recurrent row mask")?;
    data.extend(lengths.iter().map(|&l| if l > step { 1. } else { 0. }));
    Ok(Some(tape.constant(native_vec(
        data,
        &[shape.batch, 1],
        shape.dtype,
    )?)?))
}

fn carry(
    tape: &mut Tape,
    candidate: &Var,
    previous: &Var,
    mask: Option<&Var>,
    one: &Var,
) -> Result<Var> {
    if let Some(mask) = mask {
        let active = tape.mul(candidate, mask)?;
        let remainder = tape.sub(one, mask)?;
        let inactive = tape.mul(previous, &remainder)?;
        tape.add(&active, &inactive)
    } else {
        Ok(candidate.clone())
    }
}

/// Native differentiable GRU sequence, with reset/update/new gate ordering.
/// Uses reset-after-hidden-affine semantics:
/// r=sigmoid(xr+hr), z=sigmoid(xz+hz),
/// n=tanh(xn+r*hn), h'=(1-z)*n+z*h.
/// Input and output are batch-first; optional initial state is differentiable.
pub fn gru(
    tape: &mut Tape,
    input: &Var,
    initial: Option<&Var>,
    params: GruParams<'_>,
    config: RecurrentConfig<'_>,
) -> Result<GruResult> {
    let p = Params {
        wi: params.input_weight,
        wh: params.recurrent_weight,
        bi: params.input_bias,
        bh: params.recurrent_bias,
    };
    let shape = validate(tape, input, p, 3, config)?;
    let one = scalar(tape, 1.0, shape.dtype)?;
    let mut hidden = initial_state(tape, initial, shape)?;
    let mut states = reserve(shape.time, "GRU unrolled states")?;
    for time in 0..shape.time {
        let x = time_slice(tape, input, time, shape)?;
        let xi = affine(tape, &x, p.wi, p.bi)?;
        let hi = affine(tape, &hidden, p.wh, p.bh)?;
        let xr = gate(tape, &xi, 0, shape.hidden)?;
        let hr = gate(tape, &hi, 0, shape.hidden)?;
        let rsum = tape.add(&xr, &hr)?;
        finite(tape.value(&rsum)?, "GRU reset preactivation")?;
        let reset = tape.sigmoid(&rsum)?;
        let xz = gate(tape, &xi, 1, shape.hidden)?;
        let hz = gate(tape, &hi, 1, shape.hidden)?;
        let zsum = tape.add(&xz, &hz)?;
        finite(tape.value(&zsum)?, "GRU update preactivation")?;
        let update = tape.sigmoid(&zsum)?;
        let xn = gate(tape, &xi, 2, shape.hidden)?;
        let hn = gate(tape, &hi, 2, shape.hidden)?;
        let gated = tape.mul(&reset, &hn)?;
        let nsum = tape.add(&xn, &gated)?;
        finite(tape.value(&nsum)?, "GRU new-state preactivation")?;
        let new = tape.tanh(&nsum)?;
        let alpha = tape.sub(&one, &update)?;
        let new_part = tape.mul(&alpha, &new)?;
        let old_part = tape.mul(&update, &hidden)?;
        let candidate = tape.add(&new_part, &old_part)?;
        finite(tape.value(&candidate)?, "GRU candidate state")?;
        let mask = active_mask(tape, config.lengths, time, shape)?;
        hidden = carry(tape, &candidate, &hidden, mask.as_ref(), &one)?;
        states.push(hidden.clone());
    }
    let sequence = tape.stack(&states, 1)?;
    Ok(GruResult {
        sequence,
        final_hidden: hidden,
    })
}

/// Native differentiable LSTM sequence, input/forget/new/output gate order.
/// c'=f*c+i*g; h'=o*tanh(c'). Hidden and cell can be provided independently,
/// otherwise they are zero. Length masking carries both previous states.
pub fn lstm(
    tape: &mut Tape,
    input: &Var,
    initial_hidden: Option<&Var>,
    initial_cell: Option<&Var>,
    params: LstmParams<'_>,
    config: RecurrentConfig<'_>,
) -> Result<LstmResult> {
    let p = Params {
        wi: params.input_weight,
        wh: params.recurrent_weight,
        bi: params.input_bias,
        bh: params.recurrent_bias,
    };
    let shape = validate(tape, input, p, 4, config)?;
    let one = scalar(tape, 1.0, shape.dtype)?;
    let mut hidden = initial_state(tape, initial_hidden, shape)?;
    let mut cell = initial_state(tape, initial_cell, shape)?;
    let mut states = reserve(shape.time, "LSTM unrolled states")?;
    for time in 0..shape.time {
        let x = time_slice(tape, input, time, shape)?;
        let xi = affine(tape, &x, p.wi, p.bi)?;
        let hi = affine(tape, &hidden, p.wh, p.bh)?;
        let all = tape.add(&xi, &hi)?;
        finite(tape.value(&all)?, "LSTM gate preactivations")?;
        let i = gate(tape, &all, 0, shape.hidden)?;
        let i = tape.sigmoid(&i)?;
        let f = gate(tape, &all, 1, shape.hidden)?;
        let f = tape.sigmoid(&f)?;
        let g = gate(tape, &all, 2, shape.hidden)?;
        let g = tape.tanh(&g)?;
        let o = gate(tape, &all, 3, shape.hidden)?;
        let o = tape.sigmoid(&o)?;
        let retained = tape.mul(&f, &cell)?;
        let added = tape.mul(&i, &g)?;
        let new_cell = tape.add(&retained, &added)?;
        let exposed = tape.tanh(&new_cell)?;
        let new_hidden = tape.mul(&o, &exposed)?;
        finite(tape.value(&new_cell)?, "LSTM candidate cell")?;
        finite(tape.value(&new_hidden)?, "LSTM candidate hidden")?;
        let mask = active_mask(tape, config.lengths, time, shape)?;
        cell = carry(tape, &new_cell, &cell, mask.as_ref(), &one)?;
        hidden = carry(tape, &new_hidden, &hidden, mask.as_ref(), &one)?;
        states.push(hidden.clone());
    }
    let sequence = tape.stack(&states, 1)?;
    Ok(LstmResult {
        sequence,
        final_hidden: hidden,
        final_cell: cell,
    })
}
