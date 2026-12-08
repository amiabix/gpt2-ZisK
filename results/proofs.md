# GPU proofs

All on 1× RTX 5090 (32 GB), rented, with the proving key built from `amiabix/zisk@41c591c` on
that machine (every file the verifier depends on matches `keys/proving-key.sha256`). Every proof
here was checked with `verify check-segment`. A proof is 412,800 bytes, whatever it holds, and
checks in about half a second on a laptop with no GPU.

## Current source, macOS build of the guest (sha256 `07a969cd…b49b`)

These were proven with a macOS build of the guest. The pinned guest is now the Linux build
(`99547af2…2ce4`, `scripts/build-guest.sh`): the same source and the same work, compiled by the Linux
build of ZisK's toolchain, so the times carry over, but these proof files don't verify under the
current program key.

| what | positions | steps | proof time |
|---|---|---|---|
| board prompt #1 | 0 | 95 M | 197.4 s |
| board prompt #1, last position | 1,022 | 303 M | **271.3 s** |
| board prompt #1, 14 positions in one proof | 1,009..1,022 | 3.56 B | 819.4 s |
| board prompt #1, 23 positions, ZisK's GPU chunk cap raised to 2^16 | 1,000..1,022 | 5.79 B | failed: GPU planner's operations pool full (32 GB card) |

## Earlier guest (sha256 `da1f3074…2132`, before the in-place cache and the faster `e^x`/GELU)

| what | positions | steps | proof time |
|---|---|---|---|
| a 1-token test request | 0 | 155 M | 204.1 s |
| board prompt #1 | 0 | 150 M | 199.1 s |
| board prompt #1 | 1,022 | 912 M | 311.9 s |
| board prompt #1, through the full harness (`segments worker`) | 0..8 | 913 M | 313.6 s |
| board prompt #1, through the full harness | 1,015..1,022 | 3.32 B | 589.9 s |
| board prompt #1, 23 positions | 1,000..1,023 | about 20 B | failed: over the 4.3 B-step limit of one proof |

The two late inputs carry key/value caches from an earlier run, not from `segments prepare`; they
time correctly but aren't links of one chained request. The harness rows are real links: their
inputs come from `segments prepare` for board prompt #1.

With the current guest a proof costs roughly 220 s fixed (mostly the hashing) plus about 168 s
per billion steps. A whole reply is about 138 billion steps in about 69 proofs, so about 10 to 11
GPU-hours on this card (an estimate, until a full reply is proven).

Raising ZisK's GPU chunk cap (`MEM_GPU_MAX_META_CHUNKS`) alone doesn't make bigger proofs possible
on a 32 GB card: the next limit is the GPU memory planner's operations pool, sized from what's
left of GPU memory. So on this card one proof stays at about 4.3 billion steps.
