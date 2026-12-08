#!/bin/sh
# Builds the guest the keys are made for: `CARGO_ZISK=.../cargo-zisk scripts/build-guest.sh`.
#
# Build it on Linux x86_64 with ZisK's Rust toolchain zisk-4.1.0 (`cargo-zisk toolchain install`).
# The toolchain is built separately for each platform, so a macOS build gives a different ELF.
# The ELF also records where cargo keeps its sources (panic messages carry file paths); the
# remap below replaces that folder with /cargo, so the same ELF comes out on any machine.
set -eu
: "${CARGO_ZISK:?set to cargo-zisk built from amiabix/zisk@41c591c}"
cd "$(dirname "$0")/../gpt2"
CARGO_TARGET_RISCV64IMA_ZISK_ZKVM_ELF_RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo" \
    "$CARGO_ZISK" build --release --bin segment
sha256sum target/elf/riscv64ima-zisk-zkvm-elf/release/segment
