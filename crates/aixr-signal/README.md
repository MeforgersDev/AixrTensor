# aixr-signal

Native Rust F64 signal transforms. No external FFT or tensor engine is used.

- Cartesian complex numbers with finite input policy.
- Dense row-major complex tensor preserving logical shape, including scalars and
  empty tensors. Convert native real core tensors using their logical order
  (strided input supported); real and imaginary extraction return F64 tensors.
- Radix-2 Cooley–Tukey FFT for power-of-two lengths with bit reversal and
  butterflies. Unit twiddles are evaluated directly rather than repeatedly
  multiplied.
- Non-power-of-two lengths use a **direct O(N²) DFT**, not Bluestein or a
  general-length fast FFT. Integer modulo phase calculation bounds angles.
- Forward sign is negative; inverse sign is positive and normalization is
  1/N for each transformed axis. Multiple axes form a separable transform,
  including 2D and higher-rank axes. Caller supplies distinct axes in order.
- Real linear convolution and cross-correlation zero-pad to the next power of
  two of the full length and use two forward FFTs, one pointwise product, and
  one inverse FFT. Correlation reverses the second signal. Full, Same and Valid
  define exact output slicing; no circular wrap.
- Work budget checks butterfly/DFT terms before allocation/computation of
  transform results. Axis transforms sum all line costs. Convolution includes
  the three transforms and pointwise products. This is not a time or memory
  guarantee. Payload bytes count logical complex element payload only.

## Policies

Empty 1D transforms are identity, and empty tensors retain shape. Scalar
tensors can be transformed along an empty axis list only. Empty convolution
operands are rejected. Duplicate and invalid axes, shape and work overflow,
allocation failures on numeric buffers, and nonfinite inputs/outputs produce
errors. Arithmetic is F64 with ordinary rounding: extreme finite operands can
overflow intermediate results even when a mathematically normalized result
would be finite; such operations are rejected rather than silently returning
nonfinite values. No scaling or compensated summation promise is made.

Same output length is the first operand length and starts at
floor((second length − 1)/2) in the full output. Valid starts at
min(first length, second length) − 1 and has length
abs(first length − second length) + 1. Full correlation lags run from
−(second length − 1) through first length − 1.

## Conformance

The tests compare forward and inverse against independent scalar formulas,
verify Parseval energy and roundtrips, check Hermitian symmetry, exercise
noncontiguous axis lines and independent direct 2D formulas, check convolution
and correlation against direct nested-loop references for every tested mode,
and cover boundaries, overflow and budget errors. No performance comparisons
are asserted. Non-power-of-two transform sizes incur quadratic cost.
