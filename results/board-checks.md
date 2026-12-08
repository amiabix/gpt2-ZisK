# The benchmark's tamper checks, on our proofs

The board checks that a verifier accepts honest proofs and rejects tampered ones: a changed
weight, a changed prompt token, a changed reply token (first, middle, last), and that it works
with no model and no GPU. We ran the same checks with our verifier on our own GPU proofs, using
`scripts/board-checks.py`.

**Scope:** these are segment proofs of board prompt #1 (one position each), not a whole proven
reply, and not the board's harness. The board runs its checks itself on full replies.

Proofs used (1× RTX 5090). They were made with the macOS build of the guest (`07a969cd…b49b`), which
was pinned at the time; the pinned guest is now the Linux build (`99547af2…2ce4`), so rerunning these
checks needs new proofs of it:

| proof | what | proof time |
|---|---|---|
| honest | board prompt #1, position 0 | 197.4 s |
| changed weight | the same, with layer 0's first query/key/value weight changed from -0.47384840 to -0.47284842 | 198.0 s |
| second honest | board prompt #1, position 1,022 | 271.3 s |

| check | verdict | expected |
|---|---|---|
| honest proof, honest claim | accepted | ✓ |
| second honest proof (another position) | accepted | ✓ |
| proof made with one changed weight, honest claim | rejected | ✓ |
| honest proof, changed-weight model's fingerprint | rejected | ✓ |
| prompt token 0 / 255 / 511 changed | rejected | ✓ |
| reply token 0 (first) / 255 (middle) / 511 (last) changed | rejected | ✓ |
| one byte of the proof flipped | rejected | ✓ |
| proof cut short | rejected | ✓ |
| verifier run in an empty folder, no model file, no GPU | ran | ✓ |

**13 of 13 checks pass.**

Control: the changed-weight proof *is* accepted for its own claim (its own model fingerprint and
outputs), and those outputs differ from the honest ones. So it's rejected above because the claim
binds the model, not because the proof is broken.
