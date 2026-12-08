# What one segment costs (planner, not a timed proof)

`cargo-zisk execute` on the final guest (sha256 `da1f3074…2132`), with ZisK's planner splitting the
run into circuit instances. Trace cells = instances × rows per instance × columns, with columns
taken from the stats of our proving key. These measure work, not seconds: timings come with the
GPU runs.

## A segment holding only position 0

155,013,711 steps, 1,160 instances, **101 G cells**.

| circuit | instances | cells |
|---|---|---|
| Sha256f (hashing the 498 MB model) | 1,069 | 68.4 G |
| DotF32 (the matrix work) | 30 | 10.6 G |
| Main (the CPU) | 10 | 10.3 G |
| InputData | 30 | 3.6 G |

## A segment holding only position 1,022 (the last, with the longest attention)

912,313,105 steps, 1,612 instances, **205 G cells**.

| circuit | instances | cells |
|---|---|---|
| Sha256f (model + incoming and outgoing caches) | 1,392 | 89.0 G |
| Main | 55 | 56.5 G |
| BinaryHuge | 14 | 12.9 G |
| MemAlignLarge | 30 | 12.6 G |

Hashing is paid once per segment, so putting more positions in a segment spreads it out.
