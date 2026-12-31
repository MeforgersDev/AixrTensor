# Matched native shared allocation policy comparison

Standalone optional software Vulkan native driver fixture. The four modes
execute identical matrix values, shapes and operations; each result is
checked independently using F64 arithmetic before counters are reported.
The fixture requires a real software Vulkan adapter at index 0 and
explicitly rejects physical adapter selection for this recorded run.

~~~sh
# Set VK_DRIVER_FILES to the actual software Vulkan ICD and enable validation.
cargo run --locked --release --manifest-path comparisons/allocator/Cargo.toml
~~~

No timing is compared. See [actual W15 measurements](../results/w15-device-allocator.txt).
Allocation count is actual driver VkDeviceMemory allocation or reuse;
retained backing is not logical tensor size or physical free VRAM.
