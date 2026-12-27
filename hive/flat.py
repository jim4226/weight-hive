"""Post-study equivalence check. Recreate a single matrix without using the tools."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .evaluate import support_indices
from .intent_data import SEEDS, examples
from .menus import menus
from .online import Parent
from .online_data import read_cache


def normalize(rows):
    lengths = np.sqrt(np.einsum("nd,nd->n", rows, rows))
    return rows / np.maximum(lengths[:, None], 1e-12)


def predict(matrix, initial, x):
    route = (x @ initial.T).argmax(axis=1)
    pick = (x @ matrix.T).argmax(axis=1)
    return np.where(route >= 16, route, pick)


def replay(initial, train, observed, query, mode):
    """Feature extraction and stream indices are shared with the original study.

    Only the observations on this classifier's own predictions can update it.
    Build all rows in a single matrix, using double precision and indexed sums.
    """
    if mode not in ("confirmed", "trust"):
        raise ValueError("Unknown policy")
    if len(train) != 384 or len(observed) != 384:
        raise ValueError("Expected 384 training records")
    original = initial.astype(np.float64)
    now = original.copy()
    totals = np.zeros_like(original)
    retained = 0
    for n in range(32, 385, 32):
        sample = slice(n - 32, n)
        vec = train[sample].astype(np.float64)
        proposed = predict(now, original, vec)
        approved = proposed == observed[sample]
        keep = proposed < 16
        if mode == "confirmed":
            keep &= approved
        np.add.at(totals, proposed[keep], vec[keep])
        retained += int(keep.sum())
        seen = np.any(totals != 0, axis=1)
        now[seen] = normalize(original[seen] + normalize(totals[seen]))
        row = dict(through=n, correct=int(approved.sum()), retained=retained)
        if n in (96, 384):
            row["answer"] = predict(now, original, query.astype(np.float64))
        yield row


def check(assets, cache, archive):
    with (archive / "predictions.csv").open(encoding="utf-8", newline="") as fp:
        cases = list(csv.DictReader(fp))
    with (archive / "feedback.csv").open(encoding="utf-8", newline="") as fp:
        updates = {
            (int(x["menu"]), int(x["seed"]), x["method"], int(x["through"])): (
                int(x["correct"]),
                int(x["retained"]),
            )
            for x in csv.DictReader(fp)
        }
    modes = ("confirmed", "trust")
    totals = {
        m: dict(training_blocks=0, block_mismatches=0, comparisons=0, differences=0) for m in modes
    }
    for num, names in enumerate(menus(assets), 1):
        model, gamma, anchor, tr, te, *_ = read_cache(cache / f"menu-{num}", names)
        model = Parent.create(model, gamma, anchor)
        train, query = model.embed(tr), model.embed(te)
        truth = np.array(examples(assets, "train", names)[1])
        for seed in SEEDS:
            order = support_indices(seed, len(truth), 384)
            reference = {
                n: [
                    r
                    for r in cases
                    if int(r["menu"]) == num and int(r["seed"]) == seed and int(r["support"]) == n
                ]
                for n in (96, 384)
            }
            for m in modes:
                d = totals[m]
                for row in replay(model.prototypes, train[order], truth[order], query, m):
                    n = row["through"]
                    d["training_blocks"] += 1
                    d["block_mismatches"] += int(
                        updates[num, seed, m, n] != (row["correct"], row["retained"])
                    )
                    if n not in reference:
                        continue
                    records = reference[n]
                    if [int(k["row"]) for k in records] != list(range(600)):
                        raise ValueError("Missing or reordered test rows")
                    expected = np.array([int(k[m]) for k in records])
                    d["comparisons"] += len(expected)
                    d["differences"] += int((row["answer"] != expected).sum())
    return dict(
        description="Post-run, one float64 matrix against grouped float32 heads. "
        "Same embeddings and streams at both checkpoints. Test questions repeat.",
        by_policy=totals,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--cache", type=Path, default=Path("cache/menus"))
    p.add_argument("--archive", type=Path, default=Path("results/coverage"))
    p.add_argument("--out", type=Path, help="Optional new JSON output file")
    args = p.parse_args()
    report = check(args.assets, args.cache, args.archive)
    message = json.dumps(report, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as fp:
            fp.write(message + "\n")
    print(message)
