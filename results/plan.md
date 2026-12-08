# What one segment costs (planner, not a timed proof)

`cargo-zisk execute` on the guest (macOS build `07a969cd…b49b`, same source as the pinned Linux build), with ZisK's planner splitting the run
into circuit instances. Trace cells = instances × rows per instance × columns, with columns taken
from the stats of our proving key. These measure work; proof times are in `proofs.md`.

Both rows are board prompt #1, in a segment holding a single position.

| | steps | instances | trace cells | biggest parts |
|---|---|---|---|---|
| position 0 | 94,521,681 | 1,140 | **91 G** | hashing the 498 MB model 68.4 G · DotF32 7.4 G · CPU (Main) 6.2 G |
| position 1,022 | 303,215,602 | 1,525 | **141 G** | hashing model + both caches 89.0 G · CPU 19.5 G · DotF32 12.3 G |

The hashing is paid once per segment, however many positions it holds, so longer segments make
each position cheaper. One segment can hold at most about 4.3 billion steps: ZisK's GPU memory
planner takes 2^14 chunks of 2^18 steps (`MEM_GPU_MAX_META_CHUNKS`).

## Where a position's steps go

Position 1,022, before the two speed-ups below (912 M steps), from `ziskemu -X`:

| | share |
|---|---|
| copying the key/value cache in and out | about 30% |
| `e^x` in softmax (147,312 calls, about 1,190 steps each) | 19% |
| GELU's `tanh` | about 15% |
| SHA-256 | 6% |
| dot products (`dot_f32`) | 1.4% |

What changed:

1. The cache is read where it sits and hashed as it's written, never copied.
2. `e^x` and GELU's `1 + tanh` use whole-number maths (`exp_neg`, `one_plus_tanh` in
   `gpt2/src/lib.rs`), at most 1 and 2 units in the last place off. The replies are unchanged:
   still 512/512 on all 15 prompts, byte for byte the same files.

| | before | after |
|---|---|---|
| position 0 (board prompt #1) | 150,233,985 steps | 94,521,681 |
| position 1,022 | 912,313,105 | 303,215,602 |
| positions 1,000..1,023 (23 at once) | about 9.6 B | about 5.79 B |
