"""Post-score bias diagnostic. Uses stored outputs only and never selects an edit."""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import numpy as np
from hive.fastweights import Features
from .core import Basis, N, labels, load_rows, pairs, train_examples, test_examples
from .run import paths, write_new


def inspect_margins(margin, target):
    a, b = (margin[target == v] for v in (0, 1))
    if not len(a) or len(a) != len(b) or not np.isfinite(margin).all():
        raise ValueError("Expected finite balanced two-way margins")
    diff = b[:, None] - a[None, :]
    return dict(
        rows=len(target),
        positive=int((margin > 0).sum()),
        median=float(np.median(margin)),
        auc=float((diff > 0).mean() + 0.5 * (diff == 0).mean()),
    )


def summarize(rows, split):
    stats = [r[split] for r in rows]
    return dict(
        rows=sum(s["rows"] for s in stats),
        b_choices=sum(s["positive"] for s in stats),
        mean_pair_auc=float(np.mean([s["auc"] for s in stats])),
        above_chance_ranking=sum(int(s["auc"] > 0.5) for s in stats),
    )


def diagnose(assets, cache):
    train = load_rows(assets, "train")
    test = load_rows(assets, "test")
    rows = []
    counts = np.zeros(3, dtype=int)
    greedy_empty = 0
    total = 0
    zeros = np.zeros(N)
    for j, names in enumerate(pairs(train)):
        src, probe = paths(cache, j)
        with np.load(src, allow_pickle=False) as f, np.load(probe, allow_pickle=False) as q:
            keys = Features(f["z"], f["residual"])
            queries = Features(q["z"], q["residual"])
            basis = Basis.build(f["d"], keys.select(slice(N)), float(f["eps"]))
            proposal = f["proposals"]
            if proposal.shape != (2, 8, N) or not np.isin(proposal, [-1, 0, 1]).all():
                raise ValueError("Invalid proposal log")
            counts += np.bincount(proposal.ravel() + 1, minlength=3)
            greedy_empty += int((proposal[:, 0, :] == 0).all(axis=1).sum())
            total += len(proposal)
            rows.append(
                dict(
                    task=j,
                    train=inspect_margins(
                        basis.table(keys).margin(zeros), labels(train_examples(train, names, j))
                    ),
                    test=inspect_margins(
                        basis.table(queries).margin(zeros), labels(test_examples(test, names))
                    ),
                )
            )
    return dict(
        kind="posthoc",
        train=summarize(rows, "train"),
        test=summarize(rows, "test"),
        directions={"toward_a": int(counts[0]), "keep": int(counts[1]), "toward_b": int(counts[2])},
        greedy_no_op=greedy_empty,
        greedy_total=total,
        by_tool=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--cache", type=Path, default=Path("cache/direct"))
    parser.add_argument("--out", type=Path, help="Optional new diagnostic JSON file")
    opts = parser.parse_args()
    report = diagnose(opts.assets, opts.cache)
    if opts.out:
        write_new(opts.out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "by_tool"}, indent=2))
