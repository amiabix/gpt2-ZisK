#!/bin/sh
# Proves one segment: `prove-segment.sh JOB.stdin OUT_DIR`. The orchestrator (`segments worker`)
# calls this for each segment it's assigned.
#
# It refuses to run anything but our guest, so a proof can't come from a different program by
# accident. The proof is then checked by `verify check-segment` before it's kept.
set -eu
: "${ZISK_PROVER:?set to cargo-zisk-dev built with GPU support from amiabix/zisk@41c591c}"
: "${SEGMENT_ELF:?set to the guest ELF (gpt2/target/elf/.../release/segment)}"
: "${PROVING_KEY:?set to the proving key built by scripts/setup-key.sh}"

# sha256 of the guest built by scripts/build-guest.sh (see README, "Build the guest")
expected=99547af27c3fd3ea0b45587e39cbaca33329714d5c4dd311a38c6c59fcd42ce4
actual=$(sha256sum < "$SEGMENT_ELF")
if [ "${actual%% *}" != "$expected" ]; then
    echo "This isn't the guest this repo pins (sha256 $expected)" >&2
    exit 1
fi

# After running the program, the prover waits for its GPU work to finish. Its default patience is
# 600 s, which a big segment can blow through with the GPU still busy, so allow 2 hours.
export PROOFMAN_SETTLE_TIMEOUT_S="${PROOFMAN_SETTLE_TIMEOUT_S-7200}"
# -u: don't pin the emulator's memory. Rented GPU boxes often cap pinned memory at 8 MB, and the
# prover then fails at start-up; -u needs --asm (the assembly emulator, which is the default).
exec "$ZISK_PROVER" prove --asm --gpu -u -e "$SEGMENT_ELF" -i "$1" -k "$PROVING_KEY" \
    --minimal-memory --max-streams 1 --max-recursive-streams 1 -o "$2"
