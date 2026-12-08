"""The benchmark's tamper checks, run on our segment proofs with our verifier.

    python3 scripts/board-checks.py VERIFY PROMPT.json REPLY.json HONEST.proof HONEST.expected \
        CHANGED_WEIGHT.proof CHANGED_WEIGHT_MODEL_SHA256 OTHER.proof OTHER.expected

Each check builds the outputs a proof *should* have for some claim (model fingerprint, prompt,
reply) and asks `verify check-segment` whether the proof matches. An honest proof must be accepted
for the honest claim and rejected for every changed one; a proof made with a changed weight must be
rejected for the honest claim. The verifier runs from an empty folder: no model file, no GPU.
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

(verify, prompt_path, reply_path, honest_proof, honest_expected,
 changed_proof, changed_model_sha, other_proof, other_expected) = sys.argv[1:]
verify = os.path.abspath(verify)
prompt, reply = json.load(open(prompt_path)), json.load(open(reply_path))
honest_out = open(honest_expected, "rb").read()
model_sha = open(os.path.join(os.path.dirname(__file__), "../gpt2/model.digest")).read().strip()


def request(model_hex, p, r):
    """SHA-256 of the claim, laid out exactly like `gpt2::claim`."""
    b = b"GPT2FP01/greedy" + bytes.fromhex(model_hex)
    for ids in (p, r):
        b += struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}I", *ids)
    return hashlib.sha256(b).digest()


# Our digest must agree with the verifier's own, and with the honest proof's outputs
ours = request(model_sha, prompt, reply)
theirs = subprocess.run([verify, "digest", model_sha, prompt_path, reply_path], capture_output=True, text=True)
assert theirs.stdout.strip() == ours.hex() and honest_out[:32] == ours, "digest mismatch"

work = tempfile.mkdtemp()  # empty folder: no model, nothing else


def accepted(proof, expected_bytes):
    path = os.path.join(work, "expected.public")
    open(path, "wb").write(expected_bytes)
    r = subprocess.run([verify, "check-segment", path, os.path.abspath(proof)], cwd=work,
                       capture_output=True, text=True)
    return r.returncode == 0


def claim_out(model_hex=model_sha, p=prompt, r=reply):
    return request(model_hex, p, r) + honest_out[32:]


def changed(ids, i):
    out = list(ids)
    out[i] = (out[i] + 1) % 50257
    return out


rows = []
def check(name, ok, want):
    rows.append((name, "accepted" if ok else "rejected", "pass" if ok == want else "FAIL"))

check("honest proof, honest claim", accepted(honest_proof, honest_out), True)
check("second honest proof (another position)", accepted(other_proof, open(other_expected, "rb").read()), True)
check("proof made with one changed weight, honest claim", accepted(changed_proof, honest_out), False)
check("honest proof, changed-weight model's fingerprint", accepted(honest_proof, claim_out(changed_model_sha)), False)
for i in (0, 255, 511):
    check(f"prompt token {i} changed", accepted(honest_proof, claim_out(p=changed(prompt, i))), False)
for i, where in ((0, "first"), (255, "middle"), (511, "last")):
    check(f"reply token {i} ({where}) changed", accepted(honest_proof, claim_out(r=changed(reply, i))), False)
data = bytearray(open(honest_proof, "rb").read())
for name, bad in (("one byte of the proof flipped", data[:200000] + bytes([data[200000] ^ 0xFF]) + data[200001:]),
                  ("proof cut short", data[: len(data) // 2])):
    path = os.path.join(work, "bad.proof")
    open(path, "wb").write(bytes(bad))
    check(name, accepted(path, honest_out), False)
os.remove(os.path.join(work, "bad.proof"))
check("(no model file or GPU used: verifier ran in an empty folder)", sorted(os.listdir(work)) == ["expected.public"], True)

width = max(len(r[0]) for r in rows)
for name, verdict, status in rows:
    print(f"{name:<{width}}  {verdict:<9} {status}")
failed = sum(r[2] == "FAIL" for r in rows)
print(f"\n{len(rows) - failed} of {len(rows)} checks pass")
sys.exit(1 if failed else 0)
