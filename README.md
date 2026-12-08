# gpt2-ZisK

Proving that GPT-2 really wrote a reply, with the [ZisK](https://github.com/0xPolygonHermez/zisk)
zkVM, so anyone can check that *this* model with *these* weights picked exactly those tokens,
without running the model themselves

It's our entry for the [Inference Proofs](https://www.inferenceproofs.ai) benchmark, level 1,
GPT-2 rung (15 prompts, 512 tokens in, 512 out), tracked in
[issue #474](https://github.com/ai-verification-observatory/inference-proofs/issues/474)

- **original weights**, GPT-2 small on its published FP32 checkpoint, no quantisation, no BF16,
  no pruning
- **exact replies**, 512 of 512 tokens match the reference on all 15 prompts, scored with the
  benchmark's own scorer
- **hash-based proofs**, STARKs with no trusted setup and nothing secret, keys rebuild from public
  code byte for byte
- **where it stands**, one position proves in 197–271 s on an RTX 5090 and 14 positions fit in
  one proof in 819 s, a full 512-token reply hasn't been proven end to end yet, we estimate
  10 to 11 GPU-hours

## How it works

A 512 + 512 token request runs the model at 1,023 positions, far too much for one proof, so it's
split into **segments**, each a run of positions with its own proof, chained by SHA-256 hashes of
the key/value cache so they only fit together one way

```mermaid
flowchart LR
    P(["prompt"]) --> N["native run<br/><small>reply + key/value history</small>"]
    N --> Z
    subgraph Z ["proven in ZisK"]
        direction LR
        S1["segment 1<br/><small>positions 0..16</small>"] -->|cache hash| S2["segment 2<br/><small>16..32</small>"] -->|cache hash| S3["… segment 69<br/><small>..1,023</small>"]
    end
    Z --> V{{"verify<br/><small>no GPU · no weights</small>"}}
    Z -.->|fold, next| F(["one proof<br/>per reply"]) -.-> V
    V --> OK(["✓ GPT-2 wrote<br/>this reply"])

    classDef trusted fill:#e6f7ee,stroke:#1f9d55,color:#0b3d22,stroke-width:1.5px
    classDef untrusted fill:#f1f3f5,stroke:#8a939c,color:#2b3137,stroke-dasharray:4 3
    classDef done fill:#1f9d55,stroke:#1f9d55,color:#ffffff
    class S1,S2,S3,V trusted
    class P,N,F untrusted
    class OK done
    style Z fill:transparent,stroke:#1f9d55,stroke-width:1px,color:#1f9d55
```

The native run just saves time by handing each segment the cache it starts from, a proof trusts
none of it, the guest recomputes its whole segment and checks the incoming cache against the hash
the previous segment proved

## Inside the guest

The guest is the program ZisK proves, `gpt2/src/bin/segment.rs` plus `gpt2/src/lib.rs`

```mermaid
flowchart TB
    IN["inputs<br/><small>model file · prompt · reply · positions · incoming cache</small>"] --> H1["hash the model and the incoming cache<br/><small>ties the proof to these exact weights</small>"]
    H1 --> POS
    subgraph POS ["for each position in the segment"]
        direction LR
        E["embed token"] --> L["12 transformer layers<br/><small>every matmul through dot_f32</small>"] --> C{"reply position?"}
        C -->|yes| T["top token must equal<br/>the next reply token"]
    end
    POS --> H2["hash the outgoing cache"]
    H2 --> OUT(["public output<br/><small>request hash · start · end · cache in · cache out</small>"])

    classDef step fill:#e6f7ee,stroke:#1f9d55,color:#0b3d22,stroke-width:1.5px
    classDef check fill:#fff4e5,stroke:#d97706,color:#5a3200,stroke-width:1.5px
    classDef out fill:#1f9d55,stroke:#1f9d55,color:#ffffff
    class IN,H1,E,L,H2 step
    class C,T check
    class OUT out
    style POS fill:transparent,stroke:#1f9d55,stroke-width:1px,color:#1f9d55
```

| Proven, inside the guest | Not trusted, on your machine |
|---|---|
| hashing the model, prompt, reply and both caches | converting the checkpoint (`prepare`) |
| every layer of every position in the segment | the native run that produces the reply |
| checking each reply token is GPT-2's top pick | splitting the work into segments (`segments`) |
| every dot product, through `dot_f32` | running the prover (`scripts/prove-segment.sh`) |
| | checking proofs (`verify`), no model and no GPU needed |

## The new piece, `dot_f32`

Almost all of GPT-2's work is dot products, about 124 million multiply-adds per position
(estimated from the layer sizes), and doing them as emulated floats in a zkVM is slow, so we added
a ZisK precompile, a small dedicated circuit proven alongside the CPU

It computes `Σ x[i]·y[i]` over FP32 with every product and the whole sum kept **exact**, then
rounds once at the end, where ordinary float code rounds after every addition, so there's one
well-defined answer and on the benchmark it picks exactly the reference's tokens

Two smaller changes cut late positions by up to 3×, the key/value cache is read where it sits
instead of copied, and `e^x` (softmax) and GELU's `tanh` use whole-number maths instead of
emulated floats, within 1 and 2 units in the last place, with the replies unchanged byte for byte

The circuit builds on ZisK's experimental `dot_bf16` design widened to FP32, 2 multiply-adds per
row in 168 columns, details in [`docs/dot_f32.md`](docs/dot_f32.md), code on our fork
[`amiabix/zisk@41c591c`](https://github.com/amiabix/zisk/tree/task/dot-fp32-bucket)

## How strong is the proof

ZisK proofs are STARKs hashed with BLAKE3, so security rests on hash functions alone, no elliptic
curves, no setup ceremony, no secret to leak, and they're considered resistant to quantum
computers

ZisK's published analysis for v1.4.0-alpha puts the final proof at **128 bits** under list
decoding (conjectured) and 73 bits under unique decoding, our key uses the same STARK settings
plus one circuit, and the bound for this exact key is being computed from proofman's `soundness`
export

## Results

**Fidelity** (`results/fidelity/`), scored by the board's `iproofs` harness at `5063f86`

| | |
|---|---|
| matched tokens per prompt | 512 on all 15 prompts |
| mean | **512.0**, the bar is 275.03 |
| damaged-control test | held |

The replies come from the native run, which uses the same arithmetic the guest proves

**Proofs** (`results/proofs.md`), 1× RTX 5090, each checked by our verifier

| | |
|---|---|
| first position of the benchmark prompt | 197.4 s |
| last position | **271.3 s** |
| 14 late positions in one proof (1,009..1,022, 3.56 B steps) | 819.4 s |
| proof size | 412,800 bytes, whatever it holds |
| checking a proof | about 0.5 s on a laptop, no GPU, no model |
| full pipeline on real segments (earlier guest) | positions 0..8 in 313.6 s, 1,015..1,022 in 589.9 s |

**Tamper checks** (`results/board-checks.md`), the benchmark's checks run with our verifier on our
proofs, **13 of 13 pass**, honest proofs are accepted, and a proof made with one changed weight, a
changed prompt or reply token, a flipped byte or a cut-short proof are all rejected

These proofs were made with a macOS build of the guest, the pinned guest is now the Linux build
of the same source, so the times carry over and new proofs of it come next

**Cost of a segment** (`results/plan.md`), from ZisK's planner, one position per segment

| | steps | trace cells | biggest part |
|---|---|---|---|
| position 0 | 94,521,681 | 91 G | hashing the 498 MB model, 68 G |
| position 1,022 | 303,215,602 | 141 G | hashing model + caches, 89 G |

Hashing is paid once per segment however long it is, so longer segments make each position
cheaper, and one segment holds at most about 4.3 billion steps on a 32 GB card, raising ZisK's
chunk cap just hits the next limit, the planner's GPU memory

## Next

- **folding**, one proof per reply, `gpt2/aggregations/` folds segments with ZisK's recurser,
  checking each one starts where the last ended, the fold key is in `keys/`, and `verify` already
  accepts a folded proof, a real fold hasn't been run yet
- **cost**, most of each proof is re-hashing the 498 MB of weights, that's the next thing to cut

## Reproduce it

You need Rust, about 600 MB for the model, and for the proving key about 100 GB of disk (18 GB
of key files plus 85 GB of constant trees ZisK writes on first use) and an hour on a 32-core
machine, proving needs an NVIDIA GPU, we use an RTX 5090

**1. Native tools and the model**, the converter checks both files' hashes
```sh
(cd gpt2 && cargo build --release) && (cd verifier && cargo build --release)
curl -fL -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors
gpt2/target/release/prepare model.safetensors model.fp32
# prints: model sha256 c4bad49dbe0d67c054a1d57e9b49b69e9f3d61b8902333954c70e1905eaddb2f
```

**2. The guest**, on Linux x86_64 with `cargo-zisk` from our fork and ZisK's Rust toolchain
`zisk-4.1.0`, a macOS build gives a different ELF that the keys don't accept
```sh
git clone https://github.com/amiabix/zisk && git -C zisk checkout 41c591c
(cd zisk && cargo build --release --bin cargo-zisk --bin cargo-zisk-dev)
zisk/target/release/cargo-zisk toolchain install
CARGO_ZISK=zisk/target/release/cargo-zisk scripts/build-guest.sh
# 99547af27c3fd3ea0b45587e39cbaca33329714d5c4dd311a38c6c59fcd42ce4
```
Same hash on two different Linux machines

**3. Fidelity**, native, about 17 minutes per prompt, prompts from the board's
`iproofs level prompts gpt-2`
```sh
gpt2/target/release/bench model.fp32 prompts.jsonl > replies.jsonl
python scripts/score.py BOARD_CHECKOUT prompts.jsonl replies.jsonl
```

**4. The proving key**, checked file by file against `keys/proving-key.sha256`
```sh
scripts/setup-key.sh zisk keydir
zisk/target/release/cargo-zisk-dev program-setup -e gpt2/target/elf/riscv64ima-zisk-zkvm-elf/release/segment -k keydir/provingKey
# Root hash: [4958832916022408966, 2593207614550308616, 5471926406878376713, 8085265057357259066]
```
That root hash is the program key in `keys/program-key.json`

**5. Prove and verify**, `segments prepare` runs the request natively and plans the segments,
each `segments worker` proves its share and checks every proof as it goes, and `verify` checks
the whole request, widths of 16 positions for the prompt and 14 for the reply stay under the
4.3-billion-step limit

On the GPU machine build `cargo-zisk-dev` with GPU support, and give ZisK the two paths it looks
for when it prepares a new guest
```sh
mkdir -p ~/.zisk/bin && ln -s "$PWD/zisk" ~/.zisk/zisk && ln -s "$PWD/zisk/target/release/libziskclib.a" ~/.zisk/bin/
```
```sh
gpt2/target/release/segments prepare model.fp32 prompt.json run 16 14
ZISK_PROVER=zisk/target/release/cargo-zisk-dev SEGMENT_ELF=... PROVING_KEY=keydir/provingKey \
  gpt2/target/release/segments worker model.fp32 run 0 1 scripts/prove-segment.sh verifier/target/release/verify
verifier/target/release/verify request "$(cat gpt2/model.digest)" prompt.json run/reply.json run/segment-*/proof.bin
```
`verify` takes the model's SHA-256 from you, not from the proofs, so you decide which weights you
trust, `gpt2/model.digest` holds the one for the published GPT-2

**6. Tamper checks**, rerun them on your own proofs with `scripts/board-checks.py`, usage at the
top of the file

## What's in here

```
gpt2/        the model (lib.rs), the guest (bin/segment.rs), the native tools
             (prepare, bench, segments, check-segment) and the fold definition (aggregations/)
verifier/    verify, checks segment or folded proofs with the keys baked in
keys/        the final key, the program key, the fold key, and the hash of every proving-key file
scripts/     guest build, key setup, the prover wrapper, the board's scorer, the tamper checks
results/     fidelity, GPU proof times, tamper checks, step counts
docs/        how dot_f32 works
```

## On the benchmark's criteria

| | |
|---|---|
| Fidelity | **met**, 512.0 against a bar of 275.03 |
| Trust assumptions | **met**, hashes only, no trusted setup, no secret, keys rebuild from public code |
| Integrity | ZisK's published 128 / 73 bits, the bound for this exact key is being computed |
| Verify without weights | **yes**, `verify` needs no model file and no GPU |
| Confidentiality | not met by design, the proofs don't hide the weights, which are public anyway |
| Formally verified | not attempted |
| Cost | about 10 to 11 GPU-hours per reply on a 5090 (estimate), over the rung's $40 session cap today |

## Licence

MIT or Apache-2.0, your choice ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)),
the same as ZisK
