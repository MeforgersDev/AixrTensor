#!/usr/bin/env bash
# Linux native sanitizer and deterministic backed-descriptor corpus.
# Instrument Rust separately from the system C compiler's sanitizer runtime;
# combining runtime implementations in one process can cause false failures.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
: "${DLPACK_INCLUDE:?Set DLPACK_INCLUDE to the pinned official DLPack include directory}"
target=${CARGO_TARGET_DIR:-"$root/target"}
mkdir -p "$target"
target=$(cd "$target" && pwd)
leaks=${AIXR_SANITIZER_DETECT_LEAKS:-1}
case "$leaks" in 0|1) ;; *) echo "AIXR_SANITIZER_DETECT_LEAKS must be 0 or 1" >&2; exit 2;; esac
if [ "$leaks" = 0 ]; then echo "LeakSanitizer disabled explicitly; NOT_RUN (ASan/UBSan remain enabled)"; fi
host=$(rustc -vV | sed -n 's/^host: //p')
case "$host" in x86_64-unknown-linux-gnu|aarch64-unknown-linux-gnu) ;; *) echo "Linux sanitizer host unsupported: $host" >&2; exit 2;; esac
# ASan for Rust tests (requires compiler sanitizer support). No uninstrumented
# fallback: if unavailable, this command fails instead of claiming success.
RUSTC_BOOTSTRAP=1 RUSTFLAGS="-Zsanitizer=address -C force-frame-pointers=yes" \
    CARGO_TARGET_DIR="$target/rust-asan" ASAN_OPTIONS="detect_leaks=$leaks:halt_on_error=1" \
    cargo test --locked --manifest-path "$root/Cargo.toml" -p aixr-dlpack -p aixr-integer --target "$host" --tests -- --nocapture
# ASan/UBSan for actual C consumer, separately linked against normal Rust DLL.
CARGO_TARGET_DIR="$target/c-asan" CFLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -g" \
    LDFLAGS="-fsanitize=address,undefined" ASAN_OPTIONS="detect_leaks=$leaks:halt_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
    bash "$root/tests/run_c_harness.sh" debug
