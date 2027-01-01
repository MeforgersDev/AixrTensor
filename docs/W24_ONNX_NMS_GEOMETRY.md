# ONNX NMS geometry and optional-port qualification

The prior W23 standalone NMS importer treated an omitted score_threshold as
explicit zero. Those are not equivalent in pinned ONNX Runtime: when the
optional score port is absent the runtime does not filter finite signed score
values. The native importer now distinguishes the omitted port; F32 finite
scores converted into F64 are strictly above f64::MIN, which is used only
for the omitted port. Explicit score threshold zero continues to filter
scores <= zero. Negative max_output_boxes_per_class is clamped to zero,
consistent with the actual pinned external implementation; an overflowing
positive platform conversion still rejects.

Reference: Microsoft ONNX Runtime v1.22.0 MIT commit
f217402897f40ebba457e2421bc0a4702771968e
`onnxruntime/core/providers/cpu/object_detection/non_max_suppression.cc`
SHA256 9f28007045f4f733dbdc174d4afb288c110690fe249c1d008321071582c48bb7.
`GetThresholdsFromInputs` and `Compute` distinguish pointer presence for score
filtering and clamp negative maximum. Native existing geometry is independent.

55 new native cases compared to actual same-file official ORT through the
pinned compiled C runner, all 834 selected index components exact with
matching actual output shapes. 54 combinations cover two batches, two
classes, six boxes per batch, duplicated equal-score boxes, contained
half-area IoU boundary, corner order reversal, disjoint and zero-area boxes;
corner and center encoding, IoU 0/0.5/1, absent versus explicit 0/0.5
score threshold, signed scores and negative/one/large max output. Independent
direct rectangle intersection and union oracle computes every expected triplet,
without sharing implementation code. The 55th case has zero boxes and an
actual rank-two zero-row result. Prior W23 standalone same-file nine selected
components and W24 multigraph composition are separate scoped evidence.
Physical device, arbitrary upstream numeric extremes and whole workspace
qualification remain unclaimed.

Reproduce by setting AIXR_TYPED_DYNAMIC_ORT to the pinned official C runner
and running `cargo test -p aixr-onnx --locked --test typed_dynamic w24_nms -- --nocapture`.
