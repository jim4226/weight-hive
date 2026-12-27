"""Replay reserve selection, paired changes and the fixed pass rule without inference."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from .audit_rejection import SIZES, match, read_json, read_split, require
else:
    sys.path.insert(0, str(ROOT / "tools"))
    from audit_rejection import SIZES, match, read_json, read_split, require

N = 2327
METHODS = ("frozen", "quarter", "full", "scalar")
STRENGTHS = [f"s{i}" for i in range(8)]


def paired(fixed, broken):
    """Accumulate the shorter binomial tail by integer recurrence, then double it."""
    n = fixed + broken
    mass = tail = 1
    for k in range(1, min(fixed, broken) + 1):
        mass = mass * (n - k + 1) // k
        tail += mass
    return min(2 * tail, 1 << n) / (1 << n)


def passed(scores):
    q = scores["quarter"]["correct"]
    return q >= scores["frozen"]["correct"] + 24 and all(
        q > scores[k]["correct"] for k in ("full", "scalar")
    )


def recount(dev, test):
    hits = [sum(row[s] == row["target"] for row in dev) for s in STRENGTHS]
    chosen = hits.index(max(hits))
    if chosen == 0:
        require(all(r["scalar"] == r["frozen"] for r in test), "Zero penalty changed answers")
    sizes = Counter(r["target"] for r in test)
    scores = {}
    for key in METHODS:
        correct = Counter(r["target"] for r in test if r[key] == r["target"])
        scores[key] = dict(
            correct=sum(correct.values()),
            fixed=sum(r["frozen"] != r["target"] == r[key] for r in test),
            broken=sum(r["frozen"] == r["target"] != r[key] for r in test),
            macro=math.fsum(correct[y] / size for y, size in sizes.items()) / len(sizes),
        )
    q = scores["quarter"]
    return dict(
        cases=len(test),
        scalar_index=chosen,
        test=scores,
        paired=paired(q["fixed"], q["broken"]),
        passed=passed(scores),
    )


def verify(results):
    folder = results / "reserve"
    specs = read_json(ROOT / "rejection/holdout.json")
    specs["choice"] = read_json(ROOT / "choice/holdout.json")
    specs["reserve"] = read_json(ROOT / "rejection/reserve.json")["reserve"]
    seen = set()
    for key, count in {**SIZES, "reserve": N}.items():
        ids = specs[key]["rows"]
        require(
            type(ids) is list and len(ids) == count and all(type(i) is int and i >= 0 for i in ids),
            f"{key} IDs",
        )
        require(len(set(ids)) == count and seen.isdisjoint(ids), f"{key} overlapping IDs")
        seen.update(ids)
    dev = read_split(folder / "dev.csv", specs["dev"], STRENGTHS)
    test = read_split(folder / "test.csv", specs["reserve"], METHODS)
    expected = recount(dev, test)
    actual = read_json(folder / "summary.json")
    match(actual, expected)
    require(actual["paired"] == expected["paired"], "Exact binomial probability differs")
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    try:
        result = verify(cli.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print(
        f"Verified {result['cases']} reserve decisions. Scalar index {result['scalar_index']}. "
        f"Paired p={result['paired']:.6g}. Passed: {result['passed']}"
    )
