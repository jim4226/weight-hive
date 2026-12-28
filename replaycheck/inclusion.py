"""Descriptive check over all task subsets and all arrival orders, after scoring.

Every private fit has a fixed practice score and two test scores per mapping.
This exact calculation does not fit or rerank using a test outcome. It changes
the distribution of groups used to evaluate the existing eight-slot rule.
"""

import argparse
import csv
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import StringIO
import json
from math import comb
from pathlib import Path

from . import design as d, reference_audit as ra
from .verify import require


@lru_cache(maxsize=None)
def conditional(population, count, budget, higher, tied):
    """Probability of selection conditional on inclusion in a uniform count-subset.

    With a random ordering of the whole population to break ties, the number
    ahead at the same score is uniform from zero to tied-1. Condition on it
    and sample count-1 other items without replacement.
    """
    if not (1 <= count <= population and 0 <= budget <= count
            and 0 <= higher and 1 <= tied and higher + tied <= population):
        raise ValueError("Invalid ranks, population or capacity")
    numerator = 0
    for h in range(higher, higher+tied):
        for i in range(min(h+1, budget)):
            numerator += comb(h, i) * comb(population-1-h, count-1-i)
    return Fraction(numerator, tied * comb(population-1, count-1))


def chances(scores, count, budget):
    """Return the unconditional probability of retaining each task."""
    n = len(scores)
    if not n:
        raise ValueError("Empty task set")
    p = [
        Fraction(count, n) * conditional(n, count, budget, sum(t > s for t in scores),
                                         scores.count(s))
        for s in scores
    ]
    require(sum(p) == budget, "Each bank must be full")
    return p


def records(root, model):
    entries = ra.gz(root / (model + "-reference-decisions.json.gz"))
    scores = ra.gz(root / (model + "-reference-counts.json.gz"))
    stamp = json.loads((root / "reference-commitment.json").read_bytes())["models"][model]
    require(sha256(d.data(entries)).hexdigest() == stamp["digest"], "Changed rankings")
    ledger = {}
    for (_, _, j, _, order), entry, counts in zip(d.runs(), entries, scores, strict=True):
        for t, key in enumerate(order):
            gains = tuple(counts[1][m][key] - counts[0][m][key] for m in (j, 1-j))
            item = entry["gain"][t], *gains
            require(all(type(x) is int for x in item), "Noninteger result")
            require(abs(item[0]) <= 32 and max(map(abs, gains)) <= d.TEST, "Range")
            require(ledger.setdefault((j, key), item) == item, "One fit should be order-invariant")
    require(len(ledger) == 2*d.FAMILIES, "Missing task or orientation")
    return ledger


def evaluate(ledger, omitted=None):
    keys = [k for k in range(d.FAMILIES) if k != omitted]
    uniform = Fraction(ra.BUDGET, len(keys))
    factor = Fraction(100, 2*d.N*d.TEST)
    total = [Fraction(), Fraction()]
    for j in (0, 1):
        candidates = [ledger[j, k] for k in keys]
        p = chances([u[0] for u in candidates], d.N, ra.BUDGET)
        for i in range(2):
            total[i] += factor * sum((r-uniform)*u[i+1] for r, u in zip(p, candidates, strict=True))
    return total


def contributions(ledger, mapping):
    """Signed percentage points of ranked minus uniform, averaged over fit orders.

    A positive term can mean more use of a helpful patch or less use of
    a harmful one. Only practice scores enter selection probabilities.
    """
    if mapping not in (1, 2):
        raise ValueError("Use test column 1 for fitted or 2 for reversed")
    result = [Fraction()] * d.FAMILIES
    base = Fraction(ra.BUDGET, d.FAMILIES)
    scale = Fraction(100, 2*d.N*d.TEST)
    for j in (0, 1):
        scores = [ledger[j, i][0] for i in range(d.FAMILIES)]
        p = chances(scores, d.N, ra.BUDGET)
        for i, prob in enumerate(p):
            result[i] += scale*(prob-base)*ledger[j, i][mapping]
    return result


def breakdown(root, report):
    manifest = json.loads((root / "tasks.json").read_bytes())
    names = [row["name"] for row in manifest["tasks"]]
    require(len(set(names)) == len(names) == d.FAMILIES, "Expected all 37 families")
    s = StringIO(newline="")
    writer = csv.writer(s, lineterminator="\n")
    writer.writerow(["model", "index", "task", "fitted_pp", "reversed_pp"])
    for model in d.MODELS:
        ledger = records(root, model)
        cols = [contributions(ledger, i) for i in (1, 2)]
        for label, column in zip(ra.FIELD, cols, strict=True):
            total = Fraction(*report["models"][model][label]["fraction"])
            require(sum(column) == total, "Task terms fail to sum")
        for i, task in enumerate(names):
            require(task and task[0].isalnum(), "Unexpected task name")
            writer.writerow([model, i, task, *(f"{float(c[i]):.8f}" for c in cols)])
    return s.getvalue().encode("utf-8")


def analysis(root):
    out = {}
    for model in d.MODELS:
        ledger = records(root, model)
        both = evaluate(ledger)
        omissions = [evaluate(ledger, i) for i in range(d.FAMILIES)]
        out[model] = {}
        for col, label in enumerate(ra.FIELD):
            values = [r[col] for r in omissions]
            out[model][label] = dict(
                difference=round(float(both[col]), 8),
                low=round(float(min(values)), 8), high=round(float(max(values)), 8),
                drop_one=[round(float(a), 8) for a in values],
                fraction=[both[col].numerator, both[col].denominator],
            )
    return dict(capacity=ra.BUDGET, subset=d.N, families=d.FAMILIES,
                combinations=comb(d.FAMILIES, d.N), models=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=d.OUT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report = analysis(args.root)
    target = args.root / "capacity-sensitivity.json"
    if args.write and not target.exists():
        with target.open("xb") as f:
            f.write(d.data(report))
    require(target.read_bytes() == d.data(report), "Check exact subset results")
    csv_path = args.root / "capacity-by-family.csv"
    attribution = breakdown(args.root, report)
    if args.write and not csv_path.exists():
        with csv_path.open("xb") as f:
            f.write(attribution)
    require(csv_path.read_bytes() == attribution, "Changed family terms")
    print("Exact expectation over", report["combinations"], "subsets and all orders")
    for model, results in report["models"].items():
        for name, row in results.items():
            print(model, name, row["difference"], row["low"], row["high"])


if __name__ == "__main__":
    main()
