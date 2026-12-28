"""Paired layout comparisons from correct counts and disagreement counts only."""

from __future__ import annotations

import json
import random
from functools import cache
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from prospect import analysis, plan
from prospect.analysis import demand, integers

ORIGINAL = "ef1ecca2b48cc02ba63e886a0b5eb9b0d47ce3fb526cb79111bf30240bc4d977"
MODES = ("original", "bf16", "fp32")
PAIRS = {
    "bf16-original": ("bf16", "original"),
    "fp32-bf16": ("fp32", "bf16"),
    "fp32-original": ("fp32", "original"),
}
EVENTS = ("votes", "actions", "initial", "final", "returns")
RUNS = tuple(plan.runs())
T = len(plan.STUDY)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def original(root=Path(".")):
    """Bind all compared original cells to the public checked-policy release."""
    folder = root / plan.PUBLIC
    release = folder / "release.json"
    demand(sha(release) == ORIGINAL, "Different original study release")
    files = json.loads(release.read_bytes())["files"]
    names = ("large-counts", "large-probes", "large-stats", "large-commitment", "scale")
    inputs = [plan.PUBLIC / (name + ".json") for name in names]
    for path in [Path("prospect/plan.py"), Path("prospect/analysis.py"), *inputs]:
        demand(sha(root / path) == files[path.as_posix()], "Changed " + path.as_posix())
    counts, probes = analysis.read(folder, "large")
    idx = plan.TRAJECTORIES.index("checked")
    result = []
    for score, log in zip(counts["runs"], probes["runs"], strict=True):
        decisions = log["decisions"][idx]
        result.append(
            {
                "panel": score["panel"][idx],
                "return": score["old"][idx][2],
                "votes": [row[0] for row in decisions],
                "actions": [row[1] for row in decisions],
            }
        )
    return result


@cache
def draws():
    rng = random.Random(202612281)
    return [rng.choices(range(T), k=T) for _ in range(10000)]


def contrast(a, b):
    d = [x - y for x, y in zip(a, b, strict=True)]
    values = sorted(fmean(map(d.__getitem__, sample)) for sample in draws())
    return {"delta": fmean(d), "interval": [values[249], values[9749]]}


def feasible(correct, changes):
    """Check existence of a binary joint table, including all three layouts at once."""
    a, b, c = correct
    ab, bc, ac = changes
    # A pair disagrees exactly when one member alone is correct.
    twice = (a + b - ab, b + c - bc, a + c - ac)
    demand(all(n % 2 == 0 for n in twice), "Odd pair intersection")
    x, y, z = (n // 2 for n in twice)
    # The number correct in all three must leave each of the eight cells nonnegative.
    minimum = max(0, x + z - a, x + y - b, y + z - c)
    maximum = min(x, y, z, plan.N - a - b - c + x + y + z)
    demand(minimum <= maximum, "Impossible disagreement counts")


def scores(raw, reference):
    demand(raw["original_release"] == ORIGINAL, "Different source release")
    panel = {m: [[0] * T for _ in plan.CHECKS] for m in MODES}
    end = {m: [0] * T for m in MODES}
    changed = {p: dict.fromkeys(EVENTS, 0) for p in PAIRS}
    cold = {}
    for spec, record, prior in zip(RUNS, raw["runs"], reference, strict=True):
        fold, _, j, held, order = spec
        modes, pairs = record["modes"], record["pairs"]
        demand(set(modes) == set(MODES) and set(pairs) == set(PAIRS), "Wrong layouts")
        demand(modes["original"] == prior, "Original checked counts or actions changed")
        for tag, data in modes.items():
            integers(data["panel"], (5, 11), plan.N)
            integers(data["return"], (44,), plan.N)
            for field in ("votes", "actions"):
                integers(data[field], (44,), 2)
            demand(all(a in (0, v) for v, a in zip(data["votes"], data["actions"])), "Invalid veto")
            for i, task in enumerate(held):
                for r, row in enumerate(data["panel"]):
                    panel[tag][r][task - 5] += row[i]
            for task, n in zip(order, data["return"]):
                end[tag][task - 5] += n
        for p, (a, b) in PAIRS.items():
            for key in ("votes", "actions"):
                changed[p][key] += sum(x != y for x, y in zip(modes[a][key], modes[b][key]))
            for key in EVENTS[2:]:
                integers(pairs[p][key], (44 if key == "returns" else 11,), plan.N)
                changed[p][key] += sum(pairs[p][key])
        for key, step in (("initial", 0), ("final", -1), ("returns", None)):
            correct = [
                modes[m]["return"] if step is None else modes[m]["panel"][step] for m in MODES
            ]
            diff = [pairs[p][key] for p in PAIRS]
            for n, d in zip(zip(*correct, strict=True), zip(*diff, strict=True), strict=True):
                feasible(n, d)
            if step == 0:
                same = cold.setdefault((fold, j), (correct, diff))
                demand(same == (correct, diff), "Initial panel changed with practice order")

    # Pool the repeated observations for a task before giving each task equal weight.
    visits = 2 * plan.ORDERS
    modes, gain, returned = {}, {}, {}
    for tag in MODES:
        checkpoints = [analysis.scaled(row, visits * plan.N) for row in panel[tag]]
        before, after = checkpoints[0], checkpoints[-1]
        returned[tag] = analysis.scaled(end[tag], (plan.FOLDS - 1) * visits * plan.N)
        gain[tag] = [y - x for x, y in zip(before, after)]
        modes[tag] = {
            "panel": [fmean(row) for row in checkpoints],
            "return": fmean(returned[tag]),
            "gain": contrast(after, before),
            "return_gain": contrast(returned[tag], before),
            "fold_gain": [fmean(gain[tag][i :: plan.FOLDS]) for i in range(plan.FOLDS)],
        }
    pairs = {
        p: {
            "gain": contrast(gain[a], gain[b]),
            "return": contrast(returned[a], returned[b]),
            "changed": changed[p],
        }
        for p, (a, b) in PAIRS.items()
    }
    offers, held = len(RUNS) * 44, len(RUNS) * 11 * plan.N
    totals = dict(zip(EVENTS, (offers, offers, held, held, offers * plan.N), strict=True))
    return analysis.rounded({"modes": modes, "pairs": pairs, "totals": totals})
