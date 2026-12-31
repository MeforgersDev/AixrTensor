# Numerical formula experiments

## Source-only comparison

JAX commit `843c313e5e9b8d30551203a18d9eeb9e28ff83f0`,
[jax/_src/api.py](https://github.com/jax-ml/jax/blob/843c313e5e9b8d30551203a18d9eeb9e28ff83f0/jax/_src/api.py)
(blob `bc963f0015fc1dc644b2199476d493240c0e95f9`), Apache-2.0
([LICENSE](https://github.com/jax-ml/jax/blob/843c313e5e9b8d30551203a18d9eeb9e28ff83f0/LICENSE),
blob `d645695673349e3947e8e5ae42332d0ac3164cd7`).
Inspected source functions jacfwd (704–765), jacrev (789–842), and hessian
(859–918). JAX applies forward differentiation to a reverse Jacobian,
mapping basis vectors through JVP/VJP. This crate implements the comparable
mathematical forward-over-reverse recurrence directly for bounded native F64
scalar DAGs; it uses a single directional sweep for HVP rather than
materializing the full Hessian, with separate dense assembly by basis vectors.
No JAX runtime, copied source, execution, performance or parity claim.

## Recurrence and scope

For a node z=f(a,b) with fixed input direction v, let dot z denote its first
directional dual and ddot z its second. Forward: dot z=sum p_i dot x_i,
ddot z=sum (p_i ddot x_i + dot p_i dot x_i), p_i=partial f/partial x_i.
Reverse: bar x_i += bar z p_i; dot bar x_i += dot bar z p_i + bar z dot p_i.
Seed output adjoints with fixed weights and their derivatives with zero.
The returned gradient and HVP are for the weighted sum, not a nonlinear
function of the outputs. Tests check forward/reverse curvature identity,
analytic derivatives, independently central-differenced first-order gradients,
and Hessian bilinear symmetry without forcing it.

F64-only, smooth classical local derivatives; conservative rejection of
input-dependent piecewise ties, zero abs/ReLU and sqrt boundaries, even
when zero weights or cancellations could make the final expression smooth.
Strict finite derivatives/primal, no bool/select/cast derivatives; declared
interval bounds validated by the compiled primal. No claim about derivatives
of floating rounding, higher than second order, GPU, or full tensor Hessians.
Experimental analytic kernels evaluate known softsign and sigmoid-gate
functions with tail-stable partials; not new inventions nor compiler rewrites.
