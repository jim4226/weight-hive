"""Compare a compact head and three retrieval rules on the frozen classifier's history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hive.compare import ACTIVE
from hive.evaluate import csv_out
from hive.heads import Heads
from hive.intent_data import SEEDS
from hive.online import BLOCK
from .data import N, tasks
from .record import read
from .study import MEMORY, Memory

METHODS = ("frozen", "confirmed", *MEMORY)


def evaluate(initial, train, targets, query, labels):
    """Only the frozen classifier issues training guesses. Test labels stay outside."""
    if (
        train.dtype != np.float32
        or len(train) != N
        or targets.shape != (N,)
        or not np.all((targets >= 0) & (targets < ACTIVE))
    ):
        raise ValueError("Expected 384 active training requests")
    groups = tuple(f"slot-{i}" for i in range(4))
    bank = Heads(SimpleNamespace(prototypes=initial), labels=labels, groups=groups, guard=True)
    memory = Memory(initial)
    for start in range(0, N, BLOCK):
        block = slice(start, start + BLOCK)
        guesses = bank.initial(train[block])
        before = len(memory.labels)
        memory.record(train[block], guesses, guesses == targets[block])
        # The head receives exactly the new, confirmed portion of this shared log.
        for head in bank.tools.values():
            head.learn(memory.vectors[before:], memory.labels[before:])

    pred = dict(frozen=bank.initial(query), confirmed=bank.predict(query))
    pred.update({p: memory.predict(query, p) for p in MEMORY})
    protected = pred["frozen"] >= ACTIVE
    if any(not np.array_equal(v[protected], pred["frozen"][protected]) for v in pred.values()):
        raise ValueError("Protected prediction changed")
    counts = np.concatenate([h.counts for h in bank.tools.values()])
    if not np.array_equal(counts, np.bincount(memory.labels, minlength=ACTIVE)):
        raise ValueError("Inconsistent shared history")
    # Each retrieval policy would store the same log if deployed on its own.
    size = dict(frozen=0, confirmed=bank.nbytes, **{p: memory.nbytes for p in MEMORY})
    return pred, dict(
        retained=len(memory.labels),
        kept_classes=int(np.count_nonzero(counts)),
        extra_bytes=size,
    )


def summarize(rows, draws):
    """Pool repeated draws per intent, then weight all represented active intents equally."""
    menu = np.array([r["menu"] for r in rows])
    target = np.array([r["target"] for r in rows])
    active = target < ACTIVE
    groups = 20 * menu[active] + target[active]
    codes, index = np.unique(groups, return_inverse=True)
    counts = np.bincount(index)
    scores = {}
    for p in METHODS:
        hit = np.array([r[p] for r in rows]) == target
        means = np.bincount(index, weights=hit[active]) / counts
        scores[p] = dict(
            macro=float(means.mean()),
            per_menu=[float(means[codes // 20 == j].mean()) for j in range(1, 4)],
            active=float(hit[active].mean()),
            control=float(hit[~active].mean()),
            mean_extra_bytes=float(np.mean([d["extra_bytes"][p] for d in draws])),
        )
    return dict(
        collector="frozen",
        requests_per_draw=N,
        active_classes=len(codes),
        unique_active=int(active.sum()) // len(SEEDS),
        unique_control=int((~active).sum()) // len(SEEDS),
        scores=scores,
    )


def run(root, cache, out):
    if out.exists():
        raise FileExistsError("Choose a new destination")
    rows, draws = [], []
    for j, task in enumerate(tasks(root), 1):
        a, _ = read(cache / f"menu-{j}", task)
        for seed in SEEDS:
            ids = task.draws[seed]
            train = a["train"][np.searchsorted(task.used, ids)]
            targets = np.array([task.train[i].target for i in ids])
            pred, stats = evaluate(a["initial"], train, targets, a["test"], task.labels)
            draws.append(dict(menu=j, seed=seed, **stats))
            for i, item in enumerate(task.test):
                choices = {p: int(pred[p][i]) for p in METHODS}
                rows.append(dict(menu=j, seed=seed, row=i, target=item.target, **choices))
    summary = summarize(rows, draws)
    data = json.dumps(dict(summary=summary, draws=draws), indent=2, allow_nan=False)
    out.mkdir(parents=True)
    csv_out(out / "predictions.csv", rows)
    (out / "summary.json").write_text(data + "\n", encoding="utf8")
    print({p: round(v["macro"] * 100, 3) for p, v in summary["scores"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/massive"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.assets, args.cache, args.out)
