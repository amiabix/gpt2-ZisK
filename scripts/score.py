"""Score complete native runs using the pinned Inference Proofs harness."""
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from subprocess import check_output

import yaml
from iproofs.fidelity import SignFlipRule, choose_bar, score_control, score_row, step_tests, thresholds
from iproofs.teacher_forced import agreement

board, prompts, greedy, *teacher = map(Path, sys.argv[1:])
if len(teacher) > 1:
    raise ValueError("expected BOARD PROMPTS GREEDY [TEACHER]")
pin = "5063f86daaa9ca05107632db6ea1382393077c58"
if check_output(["git", "-C", board, "rev-parse", "HEAD"], text=True).strip() != pin:
    raise ValueError("incorrect board revision")

def rows(path, expected_hash=None):
    data = path.read_bytes()
    if expected_hash and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"incorrect digest for {path}")
    result = [json.loads(line) for line in data.splitlines()]
    if len(result) != 15 or any(len(r) != 512 or any(type(t) is not int or not 0 <= t < 50257 for t in r) for r in result):
        raise ValueError(f"{path} must contain 15 complete rows of 512 token IDs")
    return result

rows(prompts, "bd61e348490726b3418533c19a4a2539727fc6bcc0af05dd8905461aa9bb83a9")
directory = board / "preview/fidelity/gpt-2"
reference = rows(directory / "reference.jsonl", "765bd1a99d3771b3ce43b7eae253951a1785b0bcec6be1b37198d53a6c933e49")
level = yaml.safe_load((board / "levels/L1.yaml").read_text())
config = level["fidelity"]
beacon = json.loads((board / "levels/L1-beacon.json").read_text())
rule = SignFlipRule(config["alpha"], config["exact_up_to"], config["resamples"], beacon["randomness"])
rung = next(r for r in level["rungs"] if r["id"] == "gpt-2")
controls = [(s, score_control(s, rows(directory / "replies" / (s["id"] + ".jsonl")), reference)) for s in rung["controls"]]
bar, _ = choose_bar([control for _, control in controls], rule)
result = score_row("zisk", rows(greedy), reference, bar, rule)
steps = step_tests("zisk", result.scores, thresholds(controls, len(reference)), rule)
extra = {}
if teacher:
    extra["teacher_forced_agree"] = sum(agreement(a, b) for a, b in zip(rows(teacher[0]), reference, strict=True))
    extra["teacher_forced_total"] = 15 * 512
print(json.dumps(dict(source="native inference", board_revision=pin, prefix_per_prompt=result.scores,
                      mean_prefix=mean(result.scores), damaged_control_test=result.state,
                      thresholds={k: asdict(v) if v else None for k, v in steps.items()},
                      **extra), indent=2))
