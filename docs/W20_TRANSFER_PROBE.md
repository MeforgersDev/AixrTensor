# Explicit native interconnect observations

Reference behavior: NCCL `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`
`src/graph/topo.cc::ncclTopoGetSystem` (1994),
`ncclTopoGetSystemFromXml` (1072), SHA-256
`aa80a24f149281ed4210f6370c06b10a08e5dc35d643c47856dce899aa8a7f8c`.
Apache-2.0 with retained per-file BSD notices; LICENSE.txt SHA-256
`c1f53beabe4dbf05bd87c00f7ca6084c0cb541c3f7bf8edab7913f266018b7be`.
NCCL discovers actual physical links, not a theoretical bandwidth implied
by device names. Aixr uses an independently written native Vulkan/OS
probe (not an NCCL binding or equivalent topology graph).

Enumerate without opening logical device sessions:

```sh
cargo run --release --locked -p aixr-vulkan --example physical_transfer_probe -- --list
```

For **authorized physical adapters**, supply their actual UUIDs in full
32-hex format; no arbitrary ordinal substitution or software fallback.
For example, replace placeholders with two distinct reported UUIDs:

```sh
cargo run --release --locked -p aixr-vulkan --example physical_transfer_probe -- \
  --uuid <first-actual-uuid> --uuid <second-actual-uuid> \
  --samples 5 --max-bytes 8388608
```

The runner records UTC observation time, Vulkan driver/API/vendor/device,
queue family, and actual PCI BDF matched through
`VkPhysicalDeviceIDProperties` and advertised
`VK_EXT_pci_bus_info`, then Linux sysfs link speed/width and maxima only
where available. Missing data is UNOBSERVED, never inferred. Explicit
source/destination UUID and logical-session identifiers scope each size
bucket. Native same-context copies and cross-context explicit host staging
are different paths. Three to fifteen raw completed wall timings exclude
verification readback, but include allocation/submit/wait. All readbacks
must be byte exact (including arbitrary floating raw bits); account buffer
payload and staged legs separately. This does not claim physical P2P,
dedicated transfer queues, or bus bandwidth from host-staged timing.

Actual cloud software regression:
`bash crates/aixr-vulkan/tests/reference/run_transfer_probe.sh`.
Mesa llvmpipe, driver 1, one software adapter and two logical sessions:
3 size buckets (256/4096/65536 B), 3 native same-context and 6 directed
explicit-host-staged records, 3 timed and one warmup per record; 209,664
bit-exact words. Strict physical selection rejects the software adapter.
No PCI BDF/link properties exposed; physical count zero. Actual timing
values vary under load and are not physical performance. Native software
validation and strict Clippy pass.

G11 and D17 remain open for distinct physical adapters/link provenance
and separate actual native physical transfer/queue evidence; G12 and
other physical arithmetic gates are independent. No remote hardware
access was performed.
