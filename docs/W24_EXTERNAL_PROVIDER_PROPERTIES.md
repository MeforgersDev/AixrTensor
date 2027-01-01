# Trusted external native provider properties (R22-DEP06 partial)

Comparative source: OpenVINO
[properties.hpp](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/inference/include/openvino/runtime/properties.hpp)
(Apache-2.0) describes typed device/runtime properties and mutability.
The existing built-in stateful provider properties already implement
generation-specific sessions and atomic multi-setting updates. This
independent addition brings optional typed configuration to trusted external
native libraries without changing the kernel ABI v1 layout.

A library may export `aixr_provider_get_properties_v1` (independently
negotiated table size/version), with at most 64 factory-scope descriptors.
Each entry has a stable numeric ID and name, count/flag type, minimum/maximum,
current value and read/write or read-only permission. Kernel-only libraries
remain valid and expose no extension properties. The host validates the
manifest and rejects duplicate IDs/names, malformed names/type/ranges,
wrong table size, invalid flags and unsupported scope.

A property update supplies the expected factory revision and a complete
batch. Under the existing exclusive factory lock, the host validates every
ID, type, value, range, mutability and uniqueness before entering the
native callback. The callback's ABI contract requires all-or-nothing
publication; the host re-queries all properties and compares with the
expected state, including unchanged descriptors, before advancing revision.
Failure leaves the original revision/state intact; a trusted plugin that
violates the declared transaction is quarantined (lease inactive).
This cannot protect against arbitrary malicious native code; the existing
explicit trusted-library requirement is unchanged.

The external graph compiler captures the factory property revision.
An old plan rejects on configuration change, including changes during
compile or execution; mixed-generation intermediate results cannot be
published. Recompilation sees the actual new native capability policy.
No change to memory ownership or legacy kernel table.

Actual C fixtures provide mutable maximum-elements and matmul-admission
properties, plus immutable rank. Their callbacks enforce real kernel
query/execute admission, not just metadata. A cross-field invariant
rejects atomically when matmul is enabled and capacity is below four.
The dishonest fixture mutates despite failure and is marked inactive.
The malformed fixture has duplicate descriptors and is refused at load.

Focused native validation: four separately compiled shared libraries,
34 successful configuration revisions including eight racing writers for
one CAS generation, 528 independent exact kernel outputs; wrong type,
range, unknown/read-only/duplicate properties, native cross-field
rollback, stale revisions, malformed descriptors and dishonest-plugin
quarantine. Old v1 C fixture separately revalidated 8,568 exact scalar
outputs and stale/foreign/duplicate/cancel/busy/reload behavior. External
graph fixture performed eight real native configuration cycles, 192 exact
output comparisons; native low cap prevented new compile and old plans
could not execute after revision change.

Dynamic worker-pool replacement, arbitrary provider-specific complex
property types, multi-factory transactions and actual Windows extension
qualification remain open. The audited DEP06 row is partial, not claimed
fully complete. No vendor source or Python dependency.
