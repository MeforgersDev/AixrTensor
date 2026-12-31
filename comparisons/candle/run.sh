#!/usr/bin/env sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../.." && pwd -P)
cache=${AIXR_CANDLE_WORK:-"$root/target/reference-candle"}
mkdir -p "$cache/driver/src"
cache=$(CDPATH= cd -- "$cache" && pwd -P)
reference=${AIXR_CANDLE_REFERENCE:-"$cache/upstream"}
rev=e3e84bdddd7166561f862054a54a82fa49bde1b8
if [ ! -e "$reference" ]; then
    git init -q "$reference"
    git -C "$reference" remote add origin https://github.com/huggingface/candle.git
    git -C "$reference" fetch --depth 1 origin "$rev"
    git -C "$reference" checkout --detach "$rev"
fi
reference=$(CDPATH= cd -- "$reference" && pwd -P)
test "$(git -C "$reference" rev-parse HEAD)" = "$rev"
test -z "$(git -C "$reference" status --porcelain)"
# TOML string paths: refuse unusual characters instead of interpolating
# potentially malformed strings. This is a standalone optional comparator.
case "$root$reference" in *\"*|*\\*) echo "unsupported path" >&2; exit 2;; esac
cat > "$cache/driver/Cargo.toml" <<MANIFEST
[package]
name = "aixr-candle-comparison"
version = "0.1.0"
edition = "2021"
publish = false
[workspace]
[dependencies]
aixr-core = { path = "$root/crates/aixr-core" }
aixr-cpu-opt = { path = "$root/crates/aixr-cpu-opt" }
candle-core = { path = "$reference/candle-core" }
candle-nn = { path = "$reference/candle-nn" }
MANIFEST
cp "$here/src/main.rs" "$cache/driver/src/main.rs"
cp "$here/Cargo.lock" "$cache/driver/Cargo.lock"
export CANDLE_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$cache/target"}
cargo run --manifest-path "$cache/driver/Cargo.toml" --release --locked -- "$@"
