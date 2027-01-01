# W23 packed native multi-tensor optimizer

The bounded CPU plan records each heterogeneous parameter's shape,
logical ID, group, contiguous packed interval and independent step.
All parameters, first moments and second moments occupy three
contiguous arenas; three equally sized candidate arenas and one
packed gradient arena are allocated before training. The numeric
capacity cap is checked from actual vector capacities. Shape products,
rank, group, IDs and slot lengths are checked. Tensor metadata and
caller's gradient storage are not included in the numeric arena count.

One deterministic parameter-order traversal applies each active
tensor's group algorithm (AdamW or SGD with momentum/Nesterov), using
a tiled scalar kernel with coefficients hoisted out of the inner
loop. No allocation occurs per slot in the step. The stable global
unscaled norm combines active gradients and optional clipping; missing
gradients skip steps and decay while explicit zeros apply the step.
The original packed arenas are not mutated until all candidate
values across all groups are finite; a late overflow discards all
candidate changes, including per-tensor counters. Successful commit
swaps arenas. There are no separate per-parameter optimizer launches.

Targeted tests: 137 heterogeneous tensors, scalar/empty/rank-1/2/3
shapes, 2,311 packed scalars, four mixed algorithm groups, 15 updates,
103,995 independent scalar parameter/moment comparisons, 3,228 active
tiles, 129,416 bytes actual preallocated numeric capacity remaining
constant. Reversed caller gradient ordering, missing slots, dynamic
loss scale, norm clipping, malformed and duplicate gradients, cap
rejection, nonfinite input and late finite-candidate overflow all
tested. Extreme finite gradients with clipping can be admitted.

TRX10 bounded CPU path only: no Vulkan fused kernel, SIMD or
physical device performance claim, no optimizer state checkpoint or
automatic autograd/FSDP integration. The tile counter is CPU scalar
traversal telemetry, not GPU dispatch or performance evidence.
