#!/usr/bin/env sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
profile=${1:-debug}
mode=${2:-cpu}
case "$profile" in
  debug) flags="" ;;
  release) flags="--release" ;;
  *) echo "usage: $0 debug|release cpu|vulkan" >&2; exit 2 ;;
esac
case "$mode" in
  cpu) feature="" ;;
  vulkan) feature="--features vulkan"; : "${AIXR_PIPELINE_TEST_UUID:?set actual Vulkan UUID}" ;;
  *) exit 2 ;;
esac
workspace_manifest=$(cargo locate-project --workspace --manifest-path "$root/Cargo.toml" --message-format plain)
workspace_root=$(dirname "$workspace_manifest")
target=${CARGO_TARGET_DIR:-"$workspace_root/target"}
mkdir -p "$target"
target=$(CDPATH= cd -- "$target" && pwd)
export CARGO_TARGET_DIR="$target"
cargo build --locked --manifest-path "$root/Cargo.toml" $flags $feature
"${CC:-cc}" -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$root/include" "$root/tests/c_harness.c" -L"$target/$profile" -Wl,-rpath,"$target/$profile" -laixr_pipeline_capi -pthread -o "$target/pipeline-c-harness-$profile"
if [ "$mode" = vulkan ]; then
  "$target/pipeline-c-harness-$profile" "$root/fixtures/gpu.pipeline.json" "$root/fixtures/inputs.json" "$AIXR_PIPELINE_TEST_UUID"
else
  "$target/pipeline-c-harness-$profile" "$root/fixtures/cpu.pipeline.json" "$root/fixtures/inputs.json"
fi
