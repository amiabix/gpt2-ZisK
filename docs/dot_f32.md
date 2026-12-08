# How `dot_f32` works

`dot_f32` is a ZisK precompile: a dedicated circuit that proves one thing, a dot product of two
FP32 vectors, much more cheaply than proving the CPU doing it instruction by instruction. The code
lives on our ZisK fork, [`amiabix/zisk@41c591c`](https://github.com/amiabix/zisk/tree/task/dot-fp32-bucket):

| what | where |
|---|---|
| the circuit | `precompiles/dot_bf16/pil/dot_f32.pil` |
| filling in its rows | `precompiles/dot_bf16/src/dot_f32.rs` |
| the exact reference answer | `definitions/src/dot_bf16.rs` (`dot_f32_reference`) |
| the guest call | `ziskos/entrypoint/src/syscalls/dot_f32.rs` (`syscall_dot_f32`) |
| the emulators | `core/src/operations/dot_f32.rs`, `emulator-asm/src/dot_f32/` |
| design notes and test status | `precompiles/dot_bf16/PROVER.md` |

## What it computes

`RNE_f32(Σ x[i]·y[i])`: multiply pairs, add everything up **exactly**, and round to the nearest f32
once at the very end (ties go to the even one). An exact zero comes out as +0.0. It takes up to
4,096 values per call, an even number of them, and only finite numbers with a finite result. GPT-2
never goes near those limits.

Normal float code rounds after every single addition, so its answer depends on the order you add
things in. Here there's one right answer, and it's at least as accurate as the usual one.

## The trick: exact sums without huge numbers

A ZisK proof works over a 64-bit number field (Goldilocks). Exact sums of floats need far more
bits than that: products of two FP32 values range from about 2⁻²⁹⁸ to 2²⁵⁶. So the circuit never
stores the sum as one number.

**Buckets.** A product's position (its exponent) picks a "bucket", one per 16 bits of the giant
exact sum. Each product drops its value into its bucket, and at the end the buckets are added up
with carries, like long addition, and rounded once.

**Splitting products.** The significand product of two FP32 numbers is up to 48 bits. Shifted into
place inside a bucket, that could reach about 2⁶³, and adding thousands of those would wrap around
the 64-bit field and give a wrong answer that still looks valid. So each product is cut into three
16-bit pieces, and each piece goes into its own bucket. Every value sent to a bucket is then below
2³¹, and even 4,096 of them stay below 2⁴³, nowhere near the field's size.

```
 x[i]·y[i] = sig · 2^pos          sig < 2^48, pos = which bit it starts at
                │
   ┌────────────┼────────────┐
 piece 0      piece 1      piece 2       (16 bits each)
   │            │            │
 bucket b     bucket b+1   bucket b+2    (b = pos / 16, each shifted by pos % 16)
```

## Shape of the circuit

- Each row reads one 64-bit word from each vector, which is 2 FP32 values, so **2 multiply-adds
  per row**. A call takes `max(n/2, 34)` rows: 34 is one row per bucket.
- **168 columns** (87 filled in directly, 75 for the lookups, 6 for the constraint check).
- The rows of a call also run the carry chain over the bucket sums, pick the 24-bit window of the
  result, and round it. That part is shared with `dot_bf16`, as is the lookup table for exponents
  and shifts.

## How it was checked

- The reference (`dot_f32_reference`) against exact integer sums, and against a case where
  rounding twice would give a different answer than rounding once.
- The circuit, with a checker that builds rows straight from the PIL, runs every constraint, and
  confirms the Rust code fills in exactly the same rows. It also tries 19 kinds of cheating (a
  result off by one, a wrong bucket, a piece pushed out of range, a NaN input, a wrong length, a
  wrong carry...) and every one is rejected.
- Both emulators (Rust, and the x86 assembly one) on a test program, giving the same step count.
- The emulator's assembly core against the reference on 400 random calls, including subnormals
  and sums that cancel to zero.
- GPT-2 itself: the guest's output equals the native run's, byte for byte, at the first and last
  positions.
