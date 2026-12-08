# gpt2-ZisK

Proving that GPT-2 really wrote a reply, using the [ZisK](https://github.com/0xPolygonHermez/zisk)
zkVM. You give it a prompt, GPT-2 answers, and anyone can check a proof that *this* model, with
*these* weights, picked exactly those tokens, without re-running the model themselves.

This is our entry for the [Inference Proofs](https://www.inferenceproofs.ai) benchmark (level 1,
the GPT-2 rung: 15 prompts, 512 tokens in and 512 tokens out).

A few things worth knowing up front:

- **The weights aren't touched.** GPT-2 small runs on its original FP32 weights, straight from the
  published checkpoint. No quantisation, no BF16, no pruning.
- **The replies match the reference exactly:** 512 out of 512 tokens on all 15 prompts, scored with
  the benchmark's own scorer.
- **The proofs are hash-based (STARKs).** There's no trusted setup and nothing secret: the keys are
  generated from public code, and you can rebuild them yourself and get the same bytes.
- **Status:** real GPU proofs work: one position of the benchmark prompt proves in 3.5 to 4.5
  minutes on an RTX 5090, 14 positions in one proof in under 14 minutes, and the whole pipeline
  (split, prove, check) has run on real segments. A complete 512-token reply hasn't been proven
  end to end yet; we estimate 10 to 11 GPU-hours on one 5090.

## How it works, in one picture

A 512 + 512 token request means running the model at 1,023 positions. That's far too much for
one proof, so we split it into **segments** (a run of positions each) and prove them separately,
in parallel. The segments are linked by fingerprints (SHA-256 hashes) of the model's memory, the
key/value cache, so they can only fit together one way.

```mermaid
flowchart LR
    P[prompt] --> N[run GPT-2 natively<br/>reply + key/value history]
    N --> S1[segment 1<br/>positions 0..k]
    N --> S2[segment 2<br/>positions k..m]
    N --> S3[...]
    S1 --> G1[guest in ZisK<br/>proof 1]
    S2 --> G2[guest in ZisK<br/>proof 2]
    S3 --> G3[proof ...]
    G1 --> V{verify<br/>prompt + reply + proofs}
    G2 --> V
    G3 --> V
    V --> OK[✓ this model wrote this reply]
```

The native run is only there to save time: it hands each segment the cache it starts from. A
proof doesn't trust any of it. The guest recomputes everything in its segment and checks the
incoming cache against the fingerprint the previous segment proved.

## What happens inside the guest

The guest is the program ZisK proves (`gpt2/src/bin/segment.rs` and `gpt2/src/lib.rs`). For one
segment it does this:

```mermaid
flowchart TB
    IN[inputs: model file, prompt, reply,<br/>positions start..end, incoming cache] --> H1[hash the model file<br/>and the incoming cache]
    H1 --> L[for each position in start..end]
    L --> E[token + position embedding]
    E --> B[12 transformer layers]
    B --> R{is this a reply position?}
    R -- yes --> C[score all 50,257 tokens,<br/>check the top one is the next reply token]
    R -- no --> L
    C --> L
    L -- done --> H2[hash the outgoing cache]
    H2 --> OUT[public output: request fingerprint, start, end,<br/>incoming and outgoing cache fingerprints]

    subgraph layer [one transformer layer]
        direction LR
        N1[layer norm] --> QKV[query, key, value<br/>dot_f32] --> A[attention<br/>scores + mixing: dot_f32] --> O[output projection<br/>dot_f32] --> N2[layer norm] --> M[MLP up, GELU, down<br/>dot_f32]
    end
```

| Runs in the guest (proven) | Runs on your machine (not trusted) |
|---|---|
| hashing the model, the prompt and reply, and both caches | converting the checkpoint (`prepare`) |
| every layer of every position in the segment | the full native run that produces the reply |
| checking each reply token is GPT-2's top choice | splitting the work into segments (`segments`) |
| every dot product, through the `dot_f32` precompile | running the prover (`scripts/prove-segment.sh`) |
| | checking proofs (`verify`), which needs no model and no GPU |

## The one new piece: `dot_f32`

Almost all of GPT-2's work is dot products: about 124 million multiply-adds per position (an
estimate from the layer sizes). Doing them as plain RISC-V float code inside a zkVM is very slow,
so we added a ZisK precompile for them: a small dedicated circuit that ZisK proves alongside the
CPU.

`dot_f32` computes `Σ x[i]·y[i]` over FP32 values, keeps every product and the whole sum **exact**,
and rounds once at the end. Ordinary float code rounds after every addition instead. Rounding once
is a little more accurate and gives one well-defined answer, and on the benchmark it chooses
exactly the same tokens as the reference.

Two smaller changes made each position cheaper on top of that, up to 3× at the late positions.
The key/value cache is read where it sits instead of being copied, and `e^x` (in softmax) and GELU's `tanh` are computed with
whole-number maths instead of emulated floats, within 1 and 2 units in the last place. The replies
didn't change by a single byte.

The circuit is built on ZisK's experimental `dot_bf16` design and widened to FP32 inputs. It
handles 2 multiply-adds per row in 168 columns. The details, including how it avoids overflowing
the proof system's number field, are in [`docs/dot_f32.md`](docs/dot_f32.md). The code is on our
ZisK fork: [`amiabix/zisk@41c591c`](https://github.com/amiabix/zisk/tree/task/dot-fp32-bucket).

## How strong is the proof?

ZisK proofs are STARKs hashed with BLAKE3. Their security comes from hash functions alone: no
elliptic curves, no trusted setup ceremony, and no secret anyone could leak. That's also why
they're considered resistant to quantum computers.

ZisK's published soundness analysis for its v1.4.0-alpha release puts the final proof at
**128 bits** under the standard (list-decoding) assumption, and 73 bits under the most
conservative one. Our key uses the same STARK settings, but it's a new setup with an extra
circuit, so we treat 128 bits as the target until that analysis is redone for this exact key.

## Results so far

**Fidelity** (`results/fidelity/`): our replies against the board's reference, scored by the
board's own `iproofs` harness at revision `5063f86`:

| | |
|---|---|
| matched tokens per prompt | 512 on all 15 prompts |
| mean | **512.0** (the bar is 275.03) |
| damaged-control test | held |

These replies come from the native run, which uses the same arithmetic the guest proves.

**Proofs** (`results/proofs.md`), on 1× RTX 5090, each checked by our verifier:

| | |
|---|---|
| first position of the benchmark prompt | 197.4 s |
| last position of the benchmark prompt | **271.3 s** |
| 14 late positions in one proof (1,009..1,022, 3.56 B steps) | 819.4 s |
| proof size | 412,800 bytes, whatever it holds |
| checking a proof | about 0.5 s on a laptop, no GPU, no model |
| full pipeline on real segments (earlier guest) | positions 0..8 in 313.6 s, 1,015..1,022 in 589.9 s |

**Tamper checks** (`results/board-checks.md`): the benchmark's checks, run with our verifier on
our proofs. **13 of 13 pass**: honest proofs are accepted; a proof made with one changed weight,
a changed prompt or reply token, a flipped byte or a cut-short proof are all rejected; and checking
needs no model file and no GPU.

**Cost of one segment** (`results/plan.md`), from ZisK's planner, for a segment holding one position:

| | steps | trace cells | biggest part |
|---|---|---|---|
| position 0 | 94,521,681 | 91 G | hashing the 498 MB model, 68 G |
| position 1,022 | 303,215,602 | 141 G | hashing model + caches, 89 G |

The hashing is paid once per segment, whatever its length, so longer segments make each position
cheaper. One segment holds at most about 4.3 billion steps on a 32 GB card (a limit in ZisK's GPU
prover; raising its chunk cap just hits the next one, the planner's GPU memory).

## Reproduce it

You need Rust, about 600 MB for the model, and for the proving key about 20 GB of disk and an
hour on a 32-core machine. Proving needs an NVIDIA GPU (we use an RTX 5090).

**1. Build the native tools, get the model and convert it.** The converter checks both files'
fingerprints.
```sh
(cd gpt2 && cargo build --release) && (cd verifier && cargo build --release)
curl -fL -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors
gpt2/target/release/prepare model.safetensors model.fp32
# prints: model sha256 c4bad49dbe0d67c054a1d57e9b49b69e9f3d61b8902333954c70e1905eaddb2f
```

**2. Build the guest** on Linux x86_64 with `cargo-zisk` from our fork (same commit as
`gpt2/Cargo.toml`) and ZisK's Rust toolchain `zisk-4.1.0`. ZisK's toolchain differs between
platforms, so a macOS build gives a different ELF that the keys don't accept.
```sh
git clone https://github.com/amiabix/zisk && git -C zisk checkout 41c591c
(cd zisk && cargo build --release --bin cargo-zisk --bin cargo-zisk-dev)
zisk/target/release/cargo-zisk toolchain install
CARGO_ZISK=zisk/target/release/cargo-zisk scripts/build-guest.sh
# 99547af27c3fd3ea0b45587e39cbaca33329714d5c4dd311a38c6c59fcd42ce4
```
We got that same hash on two different Linux machines.

**3. Check fidelity** (native, about 17 minutes per prompt; run them in parallel if you can). The
prompts come from the board: `iproofs level prompts gpt-2`.
```sh
gpt2/target/release/bench model.fp32 prompts.jsonl > replies.jsonl
python scripts/score.py BOARD_CHECKOUT prompts.jsonl replies.jsonl
```

**4. Build the proving key** and check it file by file against `keys/proving-key.sha256`:
```sh
scripts/setup-key.sh zisk keydir
zisk/target/release/cargo-zisk-dev program-setup -e gpt2/target/elf/riscv64ima-zisk-zkvm-elf/release/segment -k keydir/provingKey
# Root hash: [4958832916022408966, 2593207614550308616, 5471926406878376713, 8085265057357259066]
```
That root hash is the program key in `keys/program-key.json`.

**5. Prove and verify.** `segments prepare` runs the request natively and plans the segments;
each `segments worker` proves its share and checks every proof as it goes; `verify` checks the
whole request. Widths of 16 positions per segment for the prompt and 14 for the reply stay under
the 4.3-billion-step limit. The pipeline has run on real segments, but not yet on a whole reply.

On the GPU machine, build `cargo-zisk-dev` there with GPU support, and give ZisK the two paths it
looks for when it prepares a new guest:
```sh
mkdir -p ~/.zisk/bin && ln -s "$PWD/zisk" ~/.zisk/zisk && ln -s "$PWD/zisk/target/release/libziskclib.a" ~/.zisk/bin/
```
```sh
gpt2/target/release/segments prepare model.fp32 prompt.json run 16 14
ZISK_PROVER=zisk/target/release/cargo-zisk-dev SEGMENT_ELF=... PROVING_KEY=keydir/provingKey \
  gpt2/target/release/segments worker model.fp32 run 0 1 scripts/prove-segment.sh verifier/target/release/verify
verifier/target/release/verify request "$(cat gpt2/model.digest)" prompt.json run/reply.json run/segment-*/proof.bin
```
`verify` takes the model's SHA-256 from you rather than from the proofs, so you decide which
weights you trust; `gpt2/model.digest` holds the one for the published GPT-2.

**6. Rerun the tamper checks** on your own proofs with `scripts/board-checks.py` (usage at the
top of the file).

## What's in here

```
gpt2/        the model (lib.rs), the guest (bin/segment.rs) and the native tools:
             prepare (converter), bench (fidelity), segments (orchestrator), check-segment
verifier/    `verify`: checks proofs with the two keys baked in
keys/        the final key, the program key and the hash of every proving-key file
scripts/     key setup, the prover wrapper, the board's scorer, the tamper checks
results/     fidelity replies and score, GPU proof times, tamper checks, step counts and plans
docs/        how dot_f32 works
```

## Where this lands on the benchmark's criteria

| | Status |
|---|---|
| Fidelity | 512/512 natively, with the same arithmetic the proofs check; counts once the proofs are in |
| Integrity | a STARK with a stated soundness target; the exact number for this key is still to be computed |
| Trust assumptions | hashes only: no trusted setup, no secret, keys rebuildable from public code |
| Verify without weights | yes: `verify` needs no model file and no GPU |
| Cost | about 10 to 11 GPU-hours per reply on a 5090 (estimate); well over the rung's $40 session cap today |
| Confidentiality | not provided: the proofs don't hide the weights |
| Formal verification | not attempted |

## Licence

MIT or Apache-2.0, at your choice ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)),
the same as ZisK.
