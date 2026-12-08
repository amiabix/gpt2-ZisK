# Keys

Two small keys pin down exactly what a valid proof is. The verifier has both baked in.

| file | what it is |
|---|---|
| `final-key.json` | The final verification key of the ZisK setup with `dot_f32` (from `provingKey/zisk/vadcop_final/vadcop_final.verkey.json`). A proof made with any other setup won't match it. |
| `program-key.json` | Our guest's program key: the root hash ZisK computes from the guest ELF (sha256 `da1f3074…2132`). A proof of any other program won't match it. |
| `proving-key.sha256` | The sha256 of every file in the 18 GB proving key (922 files). |

The proving key is too big for git, but you don't need ours: it's generated deterministically
from public code. `scripts/setup-key.sh` builds it from `amiabix/zisk@41c591c` and diffs every
file against `proving-key.sha256`. Then `cargo-zisk-dev program-setup` on the guest ELF prints the
program key, which should match `program-key.json`.

Nothing here is secret. The setup has no hidden randomness to throw away, so there's no
"toxic waste" to trust anyone with.

Built 2026-12-07 on a 32-core x86-64 machine with 30 GB of RAM: 64 minutes, exit 0.
