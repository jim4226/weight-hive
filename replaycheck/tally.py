"""Reconstruct per-key practice changes at the original proposals, without exam labels."""

import argparse
import gzip
from pathlib import Path

import numpy as np

from prospect import edit
from . import capture, design as d, redraw, sources, verify

# Frobenius norms of the pinned down projections used for the original cap.
NORMS = {"large": 93.91320567240979, "qwen": 37.32808258230122, "smol": 268.32596406576477}


def inputs(model):
    data = []
    axis = None
    for i in range(d.FAMILIES):
        path, recipe = capture.where(model, i)
        with np.load(path, allow_pickle=False) as r:
            if str(r["recipe"]) != recipe:
                raise ValueError("Feature version changed")
            if axis is None:
                axis = r["d"]
            if not np.array_equal(axis, r["d"]):
                raise ValueError("Inconsistent projection")
            raw = {v: r[v][:, :48] for v in ("z", "r")}
            data.append(edit.convert(dict(raw, d=axis, eps=r["eps"])))
    limit = 0.02 * NORMS[model] / np.linalg.norm(edit.axis(axis))
    return data, limit


def extract(x, y, u, v, j, fold, seed, previous, protected, main, shadow):
    changes = {}
    groups = []
    for key in previous:
        if key in protected:
            continue
        view = x[key].part(slice(32, 48))
        before = view.response(u, j) == y[key, 32:48]
        after = view.response(v, j) == y[key, 32:48]
        delta = after.astype(int) - before.astype(int)
        changes[key] = delta
        groups.append([int((delta > 0).sum()), int((delta < 0).sum())])
    priorities = verify.priority(fold, seed)[len(previous)]
    totals = [*main[8:10], *shadow]
    for idx, sample in enumerate(d.samples(priorities, protected)):
        delta = sum(int(changes[k][s]) for k, s in sample if k in changes)
        if totals[2*idx + 1] - totals[2*idx] != delta:
            raise ValueError("The reconstructed practice pool disagrees with a recorded audit")
    return groups


def tally(model):
    logs, _, _ = verify.releases(scored=False)[model]
    x, limit = inputs(model)
    y = np.asarray(sources.source("practice"), dtype="uint8")
    if y.shape != (37, 48):
        raise ValueError("Incorrect practice split")
    out = []
    for h, (fold, seed, j, _, order) in enumerate(d.runs()):
        u = np.zeros(x[0].x.shape[-1], dtype="float64")
        protected = set()
        for t, i in enumerate(order):
            r = logs[h]["rows"][0][t]
            v = edit.propose(x[i].part(slice(16)), y[i, :16], u, j, limit)
            local = x[i].part(slice(32, 48))
            current = [int((local.response(a, j) == y[i, 32:48]).sum()) for a in (u, v)]
            if current != r[6:8]:
                raise ValueError("Mismatch in the current audit")
            if r[0] == d.SHARE and r[7] > r[6] and len(protected) < t:
                rows = extract(x, y, u, v, j, fold, seed, order[:t],
                               protected, r, logs[h]["shadows"][t])
                out.append([h, t, rows])
            if r[1] == d.SHARE:
                u = v
            elif r[1] == d.FORK:
                protected.add(i)
    return dict(model=model, seal=d.digest(d.OUT / "commitment.json"), events=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=d.MODELS)
    parser.add_argument("--root", type=Path, default=d.OUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    target = redraw.path(args.model, args.root)
    record = tally(args.model)
    if args.write:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(gzip.compress(d.data(record), mtime=0))
    if gzip.decompress(target.read_bytes()) != d.data(record):
        raise ValueError("Practice tally mismatch")
    print(args.model, len(record["events"]), "eligible practice pools verified")


if __name__ == "__main__":
    main()
