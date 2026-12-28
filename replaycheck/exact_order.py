"""Post hoc precision check for the paired order bootstrap.

Compute the entire finite resampling distribution, without fitting any model
or changing the pre-specified 10,000-draw analysis. The samples condition on
the scheduled panels and the four observed orders in each. These are not
intervals over draws from a new population of task families.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
from pathlib import Path

from . import design as d
from .verify import require


def convolve(panels):
    """Distribution of the sum, drawing len(panel) orders within each panel."""
    groups = [tuple(g) for g in panels]
    if not groups or any(not g or any(type(x) is not int for x in g) for g in groups):
        raise ValueError("Need at least one integer in each stratum")
    origin = 0
    freq = [1]
    total = 1
    mean = 0
    variance = Fraction()
    for group in groups:
        n = len(group)
        lo, hi = min(group), max(group)
        steps = Counter(x-lo for x in group)
        mean += sum(group)
        variance += sum(x*x for x in group) - Fraction(sum(group)**2, n)
        for _ in group:
            out = [0] * (len(freq) + hi-lo)
            for shift, multiplicity in steps.items():
                if multiplicity == 1:
                    for j, c in enumerate(freq, shift):
                        out[j] += c
                else:
                    for j, c in enumerate(freq, shift):
                        out[j] += c * multiplicity
            freq = out
            origin += lo
            total *= n
    require(sum(freq) == total, "Mass of order resamples")
    require(sum((origin+i-mean)*m for i, m in enumerate(freq)) == 0, "Order mean")
    require(sum((origin+i-mean)**2*m for i, m in enumerate(freq)) == variance*total,
            "Order variance")
    return origin, freq


def endpoints(offset, frequencies):
    """Left inverse of the discrete CDF at 1/40 and 39/40."""
    total = sum(frequencies)
    if total <= 0 or any(x < 0 for x in frequencies):
        raise ValueError("Bad frequencies")
    q = []
    cum = 0
    for i, weight in enumerate(frequencies):
        cum += weight
        if not q and 40*cum >= total:
            q.append(offset+i)
        if 40*cum >= 39*total:
            q.append(offset+i)
            return q
    raise ArithmeticError("Incomplete mass")


def counts(log, run):
    # First coordinate is negative retention loss. Larger is better.
    gain = late = 0
    require(len(log) == len(run["tasks"]) == d.N, "Missing tasks")
    for event, row in zip(log, run["tasks"], strict=True):
        before, candidate = row[:2]
        after = before if event[1] == d.KEEP else candidate
        gain += after-before
        late += row[6]-after
    require(late == sum(r[2] for e, r in zip(log, run["tasks"], strict=True)
                        if e[1] == d.SHARE), "Loss check")
    return late, gain


def distribution(values, reference):
    # One bootstrap unit is the pair of answer mappings for the same order.
    n = d.ORDERS * d.FAMILIES
    require(len(values) == 2*n, "Unexpected number of paired orders")
    unit = [a+b for a, b in zip(values[::2], values[1::2], strict=True)]
    groups = [unit[i:i+d.ORDERS] for i in range(0, n, d.ORDERS)]
    offset, frequency = convolve(groups)
    require(sum(frequency) == d.ORDERS**n, "Unexpected number of resamples")
    scale = Fraction(100, len(values)*d.N*d.TEST)
    require(abs(float(scale*sum(values))-reference[0]) < 5.01e-7, "Primary point estimate")
    bounds = endpoints(offset, frequency)
    return dict(total=sum(values), endpoints=bounds,
                points=[round(float(v*scale), 8) for v in [sum(values), *bounds]],
                recorded=reference)


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def study(root):
    primary = read(root / "summary.json")["models"]
    res = {}
    for model in d.MODELS:
        logs = read(root / f"{model}-decisions.json.gz")
        scores = read(root / f"{model}-counts.json.gz")
        history = [[counts(rows, run) for rows, run in zip(entry["rows"], runs, strict=True)]
                   for entry, runs in zip(logs, scores, strict=True)]
        res[model] = {}
        for other in ("original", "random"):
            key = "exposed-"+other
            refs = primary[model]["paired"][key]
            data = {}
            for k, name in enumerate(("protection", "gain")):
                diffs = [h[d.ARMS.index("exposed")][k] - h[d.ARMS.index(other)][k] for h in history]
                data[name] = distribution(diffs, refs[name]["paired"])
            res[model][key] = data
    return dict(models=res, denominator=2*d.ORDERS*d.FAMILIES*d.N*d.TEST,
                resamples=str(d.ORDERS**(d.ORDERS*d.FAMILIES)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=d.OUT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report = study(args.root)
    target = args.root / "order-precision.json"
    if args.write and not target.exists():
        with target.open("xb") as f:
            f.write(d.data(report))
    require(d.data(report) == target.read_bytes(), "Changed order sensitivity")
    for model, comparisons in report["models"].items():
        for key, result in comparisons.items():
            print(model, key, result["protection"]["points"], result["gain"]["points"])


if __name__ == "__main__":
    main()
