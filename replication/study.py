"""One-bit adaptation versus open retrieval on a new public corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hive.compare import ACTIVE
from hive.evaluate import csv_out
from hive.head_eval import update
from hive.heads import Heads
from hive.intent_data import SEEDS, normalized
from hive.online import BLOCK
from .data import N, tasks
from .record import read

BASE = ("frozen", "trust", "confirmed")
MEMORY = ("open", "blend", "top3")
MATCHED = tuple("logged_" + k for k in MEMORY)
METHODS = BASE + MEMORY + MATCHED


class Memory:
    """Keep only correctly predicted active vectors and their issued IDs."""

    def __init__(self, initial):
        self.initial = initial
        self.vectors = np.empty((0, initial.shape[1]), dtype=np.float32)
        self.labels = np.empty(0, dtype=np.int32)

    def record(self, features, issued, ok):
        if ok.dtype != bool or issued.shape != ok.shape or len(issued) != len(features):
            raise ValueError("Expected one bit per issued guess")
        keep = ok & (issued < ACTIVE)
        if keep.any():
            self.vectors = np.vstack((self.vectors, features[keep]))
            self.labels = np.concatenate((self.labels, issued[keep].astype(np.int32)))

    def predict(self, features, policy):
        if policy not in MEMORY:
            raise ValueError(policy)
        scores = features @ self.initial.T
        frozen = scores.argmax(1)
        allowed = frozen < ACTIVE
        if not allowed.any() or not len(self.labels):
            return frozen
        matches = features[allowed] @ self.vectors.T
        for c in np.unique(self.labels):
            cols = matches[:, self.labels == c]
            top = min(3, cols.shape[1]) if policy == "top3" else 1
            closest = np.partition(cols, cols.shape[1] - top, axis=1)[:, -top:].mean(1)
            anchor = scores[allowed, c]
            scores[allowed, c] = (
                np.maximum(closest, anchor) if policy == "open" else (closest + anchor) * 0.5
            )
        return scores.argmax(1)

    @property
    def nbytes(self):
        return self.vectors.nbytes + self.labels.nbytes


def evaluate(initial, x, y, queries, labels):
    if (
        x.dtype != np.float32
        or len(y) != N
        or len(x) != len(y)
        or not np.all((y >= 0) & (y < ACTIVE))
    ):
        raise ValueError("Training requires 384 active items")
    parent = SimpleNamespace(prototypes=initial)
    groups = tuple(f"slot-{i}" for i in range(4))
    heads = {p: Heads(parent, guard=True, labels=labels, groups=groups) for p in BASE}
    memories = {p: Memory(initial) for p in (*MEMORY, "logged")}
    issued = {p: [] for p in BASE + MEMORY}
    for i in range(0, N, BLOCK):
        v = x[i : i + BLOCK]
        truth = y[i : i + BLOCK]
        for p, h in heads.items():
            guess = update(h, v, truth, p)
            issued[p].extend(guess.tolist())
            if p == "confirmed":
                memories["logged"].record(v, guess, guess == truth)
        for p in MEMORY:
            memory = memories[p]
            guess = memory.predict(v, p)
            issued[p].extend(guess.tolist())
            memory.record(v, guess, guess == truth)
    scores = {p: h.predict(queries) for p, h in heads.items()}
    for p in MEMORY:
        scores[p] = memories[p].predict(queries, p)
        scores["logged_" + p] = memories["logged"].predict(queries, p)
    if not np.array_equal(
        np.concatenate([h.counts for h in heads["confirmed"].tools.values()]),
        np.bincount(memories["logged"].labels, minlength=ACTIVE),
    ):
        raise ValueError("Mismatch in accepted evidence")
    blocked = scores["frozen"] >= ACTIVE
    stats = []
    for p in METHODS:
        if not np.array_equal(scores[p][blocked], scores["frozen"][blocked]):
            raise ValueError("Guard violation")
        policy = "confirmed" if p in MATCHED else p
        decisions = np.array(issued[policy])
        correct = decisions == y
        kept = (decisions < ACTIVE) if p == "trust" else correct
        if p == "frozen":
            kept = np.zeros_like(correct)
        mem = memories["logged"] if p in MATCHED else memories.get(p)
        storage = mem.nbytes if mem is not None else heads[p].nbytes if p != "frozen" else 0
        stats.append(
            dict(
                method=p,
                train_hits=int(correct.sum()),
                retained=int(kept.sum()),
                kept_classes=len(np.unique(decisions[kept])),
                emitted_classes=len(np.unique(scores[p][scores[p] < ACTIVE])),
                extra_bytes=storage,
            )
        )
    return scores, stats, issued


def summarize(rows):
    """Average within labels before taking the equal-weight comparison."""
    bylabel = np.array([r["target"] for r in rows])
    menu = np.array([r["menu"] for r in rows])
    active = bylabel < ACTIVE
    clean = active & np.array([not (r["seen"] or r["generated"]) for r in rows])
    groups = 20 * menu + bylabel
    bins = np.bincount(groups)
    codes = np.unique(groups[active])
    if not len(codes) or not clean.any():
        raise ValueError("Missing active test data")
    fixed = np.array([r["frozen"] for r in rows]) == bylabel
    scores = {}
    for p in METHODS:
        hit = np.array([r[p] for r in rows]) == bylabel
        per_class = np.bincount(groups, weights=hit)[codes] / bins[codes]
        by_menu = [float(per_class[codes // 20 == j].mean()) for j in range(1, 4)]
        scores[p] = dict(
            macro=float(per_class.mean()),
            per_menu=by_menu,
            active=float(hit[active].mean()),
            control=float(hit[~active].mean()),
            clean=float(hit[clean].mean()),
            fixed=int((active & hit & ~fixed).sum()),
            broken=int((active & ~hit & fixed).sum()),
        )

    def differences(p):
        a, b = scores["confirmed"], scores[p]
        margin = a["macro"] - b["macro"]
        gaps = [x - y for x, y in zip(a["per_menu"], b["per_menu"])]
        return dict(
            delta=margin, by_menu=gaps, passed=bool(margin >= 0.02 - 1e-12 and min(gaps) > 1e-12)
        )

    diffs = {p: differences(p) for p in METHODS if p != "confirmed"}
    return dict(
        scores=scores,
        differences=diffs,
        feedback=all(diffs[p]["passed"] for p in ("frozen", "trust")),
        retrieval=all(diffs[p]["passed"] for p in MEMORY + MATCHED),
        active_classes=len(codes),
        unique_active=int(active.sum()) // len(SEEDS),
        unique_control=int((~active).sum()) // len(SEEDS),
        excluded_records=int((active & ~clean).sum()),
    )


def run(root, cache, out):
    if out.exists():
        raise FileExistsError("Choose a new destination")
    rows, streams, stats, info = [], [], [], []
    for j, t in enumerate(tasks(root), 1):
        a, meta = read(cache / f"menu-{j}", t)
        info.append(meta)
        for seed in SEEDS:
            idx = t.draws[seed]
            train = a["train"][np.searchsorted(t.used, idx)]
            y = np.array([t.train[i].target for i in idx])
            pred, log, issued = evaluate(a["initial"], train, y, a["test"], t.labels)
            stats.extend(dict(menu=j, seed=seed, **entry) for entry in log)
            cache_words = {normalized(t.train[i].text) for i in idx}
            for i, k in enumerate(idx):
                streams.append(
                    dict(
                        menu=j,
                        seed=seed,
                        position=i,
                        row=int(k),
                        target=int(y[i]),
                        **{p: values[i] for p, values in issued.items()},
                    )
                )
            for i, item in enumerate(t.test):
                rows.append(
                    dict(
                        menu=j,
                        seed=seed,
                        row=i,
                        target=item.target,
                        seen=int(normalized(item.text) in cache_words),
                        generated=int(a["overlaps"][i]),
                        **{p: int(pred[p][i]) for p in METHODS},
                    )
                )
    summary = summarize(rows)
    out.mkdir(parents=True)
    for file, table in [("predictions", rows), ("streams", streams), ("memory", stats)]:
        csv_out(out / f"{file}.csv", table)
    data = json.dumps(dict(summary=summary, menus=info), indent=2, allow_nan=False) + "\n"
    (out / "summary.json").write_text(data, encoding="utf8")
    print({p: round(v["macro"] * 100, 3) for p, v in summary["scores"].items()})
    print("Feedback", summary["feedback"], "Retrieval", summary["retrieval"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/massive"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.assets, args.cache, args.out)
