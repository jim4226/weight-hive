"""Descriptive check over all task subsets and all arrival orders, after scoring.

Every private fit has a fixed practice score and two test scores per mapping.
This exact calculation does not fit or rerank using a test outcome. It changes
the distribution of groups used to evaluate the existing eight-slot rule.
"""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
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
    print("Exact expectation over", report["combinations"], "subsets and all orders")
    for model, results in report["models"].items():
        for name, row in results.items():
            print(model, name, row["difference"], row["low"], row["high"])


if __name__ == "__main__":
    main()
