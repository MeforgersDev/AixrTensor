#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$here/../../../.." && pwd -P)
: "${DNNL_INCLUDE:?Set oneDNN 3.7.2 public include root}"
: "${DNNL_LIBRARY:?Set actual oneDNN 3.7.2 shared library}"
tmp=$(mktemp -d);trap 'rm -rf "$tmp"' EXIT HUP INT TERM
sha256sum "$DNNL_LIBRARY"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -isystem "$DNNL_INCLUDE" "$here/dot_isa_onednn.c" "$DNNL_LIBRARY" -Wl,-rpath,"$(dirname "$DNNL_LIBRARY")" -o "$tmp/onednn"
export OMP_NUM_THREADS=2
cd "$root"
cargo run --locked --release -p aixr-cpu-opt --example dot_isa_reference -- "$tmp/onednn" "$tmp/fixtures"
