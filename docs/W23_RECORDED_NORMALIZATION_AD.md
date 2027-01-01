# Recorded normalization derivatives

Recorded forward/reverse transformations now support population LayerNorm
and RMSNorm over arbitrary valid trailing-axis groups, with optional trainable
gain and LayerNorm bias. The optimized native original forward and
first-order reverse paths are unchanged.

The graph constructs a widened F64 primitive decomposition for each row.
A detached anchor, optional power-of-two prescale, and positive row scale
are selected from the finite input and effective output-dtype epsilon.
For shifted/scaled x, the algebraic normalization identity is independent
of these constants locally; the emitted graph preserves derivatives through
the mean, variance, square root and inverse scale. Centering about a frozen
anchor avoids subtracting two huge already-rounded normalized values;
opposite-sign overflow in the unscaled anchor subtraction uses a prescale
of one half. This is a differentiable graph of native primitives, not a
detached numeric gradient.

For normalized z and inverse standard deviation r, the projection is
r * (h - z * mean(h*z) - mean(h)) in LayerNorm and omits the final mean
in RMSNorm. VJP applies it to upstream gradient times gain, accumulates
gain as sum(g*z) over broadcast axes, and bias as sum(g). JVP applies
the same symmetric projection to the input direction, multiplies gain,
adds z times the gain direction and broadcasts the bias direction.
Existing graph machinery handles further JVP/VJP transforms, parent dtype
casts, alias accumulation and transaction-budget rollback.

Focused tests: 16 affine normalization cases (8 each layer/RMS), rank-three
input and two trailing axes, zero/negative/nonzero gains, independent
scalar F64 loss and finite-difference oracle. 256 mixed input/gain/bias
directional Hessian components agreed with the independent oracle; forward
and reverse consistency and first-order parity with the optimized existing
adjoints passed. Four scalar RMS values matched analytic first, second
and third derivatives. A constant 1e308 LayerNorm row retained the expected
nonzero centered JVP. Disconnected branch and derivative budget tests pass.

Finite inputs with representable scaled variance are the admitted scope.
Nonfinite values or a nonrepresentable scaled denominator return a recorded
AD error rather than silently creating an invalid derivative. Widened
F64 intermediate arithmetic means no bit-identical claim for native F32
rounding at all derivative orders; custom-rule differentiation and all
extreme-value/high-order numeric cases remain open.
