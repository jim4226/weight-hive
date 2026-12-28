"""Conditional paired-order intervals for the prespecified secondary memory budget."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import design as d, reference_audit as a, stats


def paired(records):
    out = {}
    weights = stats.weights()
    orders = np.random.default_rng(stats.SEED).integers(
        d.ORDERS, size=(stats.RESAMPLES, d.FAMILIES, d.ORDERS))
    for m, (_, _, curves) in records.items():
        out[m] = {}
        for b, field in enumerate(a.FIELD):
            deltas = np.array([d.N * c[b][0][a.BUDGET] - c[b][1][a.BUDGET] for c in curves])
            scaled = deltas * (100 / (d.N*d.N*d.TEST))
            answer = stats.interval(scaled, weights)
            # Independent indexing into pair totals, all integer until scaling.
            totals = deltas.reshape(d.FAMILIES, d.ORDERS, 2).sum(axis=2)
            samples = totals[np.arange(d.FAMILIES)[None, :, None], orders].sum(axis=(1, 2))
            alt = np.array([totals.sum(), *np.percentile(samples, (2.5, 97.5))])
            alt *= 100 / (len(deltas)*d.N*d.N*d.TEST)
            if not np.allclose(answer, alt, rtol=0, atol=1e-10):
                raise ValueError("Paired order intervals differ")
            out[m][field] = answer
    return stats.round6(dict(models=out, capacity=a.BUDGET, seed=stats.SEED, draws=stats.RESAMPLES))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=d.OUT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    block = paired(a.publish(args.root))
    out = args.root / "reference-intervals.json"
    if args.write and not out.exists():
        with out.open("xb") as f:
            f.write(d.data(block))
    if d.data(block) != out.read_bytes():
        raise ValueError("Reference interval mismatch")
    print(json.dumps(block))
