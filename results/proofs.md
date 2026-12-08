# GPU proofs

All on 1× RTX 5090 (32 GB), rented, with the proving key built from `amiabix/zisk@41c591c` on
that machine (every file the verifier depends on matches `keys/proving-key.sha256`). Every proof
here was checked with `verify check-segment`. A proof is 412,800 bytes, whatever it holds, and
checks in about half a second on a laptop with no GPU.

## Current guest (sha256 `07a969cd…b49b`)

| what | positions | steps | proof time |
|---|---|---|---|
| board prompt #1, last position | 1,022 | 303 M | **271.3 s** |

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

From these runs a proof costs roughly 210 s fixed (mostly the hashing) plus about 115 s per
billion steps. That puts a whole reply at about 8 to 10 GPU-hours on this card with the current
guest (an estimate, until a full reply is proven).
