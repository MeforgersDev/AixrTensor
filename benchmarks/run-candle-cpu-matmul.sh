#!/usr/bin/env bash
# Reproducible external comparison; no Candle dependency in the runtime.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CANDLE_REV=e3e84bdddd7166561f862054a54a82fa49bde1b8
BASE=a8fcdf87949ad32aaf0ec64f72bebe81bcfb4f78
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
git clone --quiet --filter=blob:none --no-checkout https://github.com/huggingface/candle.git "$WORK/candle"
git -C "$WORK/candle" checkout --quiet "$CANDLE_REV"
mkdir -p "$WORK/baseline" "$WORK/compare/src"
git -C "$ROOT" archive "$BASE" crates/aixr-core | tar -x -C "$WORK/baseline"
sed -i 's/name = "aixr-core"/name = "aixr-core-baseline"/; s/version.workspace = true/version = "0.1.0"/; s/edition.workspace = true/edition = "2021"/; s/license.workspace = true/license = "AGPL-3.0-only"/' "$WORK/baseline/crates/aixr-core/Cargo.toml"
cat >"$WORK/compare/Cargo.toml" <<MANIFEST
[package]
name = "aixr-candle-comparison"
version = "0.1.0"
edition = "2021"
[dependencies]
aixr-core={path="$ROOT/crates/aixr-core"}
aixr-core-baseline={path="../baseline/crates/aixr-core"}
candle-core={path="../candle/candle-core",default-features=false}
MANIFEST
cp "$ROOT/benchmarks/candle_cpu_matmul.rs" "$WORK/compare/src/main.rs"
cp "$ROOT/benchmarks/candle_cpu_matmul.Cargo.lock" "$WORK/compare/Cargo.lock"
echo "Candle $(git -C "$WORK/candle" rev-parse HEAD); baseline $BASE"
rustc --version
(cd "$WORK/compare"; RAYON_NUM_THREADS=1 cargo run --locked --release)
