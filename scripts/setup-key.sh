#!/bin/sh
# Builds the ZisK proving key with the dot_f32 circuit, then checks it against keys/.
#
#   scripts/setup-key.sh ZISK_CHECKOUT OUT_DIR
#
# ZISK_CHECKOUT is a clone of https://github.com/amiabix/zisk at commit 41c591c. The key files
# take about 18 GB, and ZisK adds about 85 GB of constant trees the first time it uses them, so
# plan for 100 GB. On a 32-core, 30 GB machine the setup took 64 minutes. It's generated the same
# way every time, so your files should hash exactly like keys/proving-key.sha256.
set -eu
zisk=$(cd "$1" && pwd)
out=$(mkdir -p "$2" && cd "$2" && pwd)
here=$(cd "$(dirname "$0")/.." && pwd)

[ "$(git -C "$zisk" rev-parse HEAD)" = 41c591c0131fbeded7e728df9e2fea3d8fede1d5 ] \
    || { echo "check out amiabix/zisk at 41c591c first" >&2; exit 1; }

# Compiles ZisK's circuits (PIL) and runs the full recursive setup with BLAKE3 hashing
(cd "$zisk" && tools/test-env/setup_build.sh --build-dir "$out" --hash-mode blake3 \
    --setup-jobs 2 --recursive-jobs 1)

# Every file of the key, hashed in a fixed order, must match the published list
(cd "$out/provingKey" && find . -type f | LC_ALL=C sort | xargs -d '\n' sha256sum) \
    | diff - "$here/keys/proving-key.sha256" \
    && echo "proving key matches keys/proving-key.sha256"
