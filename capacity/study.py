"""Fixed-size, class-indexed example memory for one shared source of feedback."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from hive.compare import ACTIVE, unit
from hive.heads import Heads
from hive.online import BLOCK
from replication.study import Memory

METHODS = ("frozen", "head", "latest", "packed", "exact", "all")


class Ring:
    """Store the last k confirmed vectors per class without any external index."""

    def __init__(self, prototypes, width, *, pack):
        if (
            prototypes.ndim != 2
            or prototypes.dtype != np.float32
            or len(prototypes) <= ACTIVE
            or not np.isfinite(prototypes).all()
            or width not in (1, 4)
        ):
            raise ValueError("Expected finite prototypes and either one or four slots.")
        self.initial = prototypes
        self.count = np.zeros(ACTIVE, dtype=np.uint32)
        self.slots = np.zeros(
            (ACTIVE, width, prototypes.shape[1]), dtype=np.int8 if pack else np.float32
        )

    @property
    def nbytes(self):
        return self.slots.nbytes + self.count.nbytes

    def learn(self, x, labels):
        if (
            x.ndim != 2
            or x.dtype != np.float32
            or x.shape[1] != self.initial.shape[1]
            or labels.shape != (len(x),)
            or labels.dtype.kind not in "iu"
            or np.any((labels < 0) | (labels >= ACTIVE))
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected one active slot per finite vector.")
        if not len(x):
            return
        if np.any(
            np.bincount(labels.astype(np.int64), minlength=ACTIVE)
            > np.iinfo(np.uint32).max - self.count
        ):
            raise OverflowError("An insertion counter would overflow.")
        scale = np.abs(x).max(axis=1, keepdims=True)
        if np.any(scale == 0):
            raise ValueError("Empty directions cannot be stored.")
        if self.slots.dtype == np.int8:
            x = np.rint((x / scale) * 127).astype(np.int8)
        for k, v in zip(labels, x):
            self.slots[k, int(self.count[k]) % self.slots.shape[1]] = v
            self.count[k] += 1

    def predict(self, query):
        if (
            query.ndim != 2
            or query.dtype != np.float32
            or query.shape[1] != self.initial.shape[1]
            or not np.isfinite(query).all()
        ):
            raise ValueError("Expected finite query vectors.")
        score = query @ self.initial.T
        open_rows = score.argmax(axis=1) < ACTIVE
        if open_rows.any():
            for k in np.flatnonzero(self.count):
                v = self.slots[k, : int(self.count[k])]
                if self.slots.dtype == np.int8:
                    v = unit(v.astype(np.float32))
                closest = (query[open_rows] @ v.T).max(1)
                score[open_rows, k] = np.maximum(closest, score[open_rows, k])
        return score.argmax(axis=1)


def evaluate(names, initial, x, y, query):
    """Labels enter only as training bits. No test target reaches this function."""
    if (
        x.dtype != np.float32
        or len(x) != 384
        or y.shape != (len(x),)
        or y.dtype.kind not in "iu"
        or not np.all((0 <= y) & (y < ACTIVE))
    ):
        raise ValueError("Expected 384 active training rows.")
    heads = Heads(SimpleNamespace(prototypes=initial), labels=names, guard=True)
    rings = {
        "latest": Ring(initial, 1, pack=False),
        "packed": Ring(initial, 4, pack=True),
        "exact": Ring(initial, 4, pack=False),
    }
    memory = Memory(initial)
    for i in range(0, len(x), BLOCK):
        features = x[i : i + BLOCK]
        issued = heads.initial(features)
        approval = issued == y[i : i + BLOCK]
        memory.record(features, issued, approval)
        selected = features[approval]
        labels = issued[approval]
        for group in (*heads.tools.values(), *rings.values()):
            group.learn(selected, labels)
    expected = np.bincount(memory.labels, minlength=ACTIVE)
    counts = np.concatenate([head.counts for head in heads.tools.values()])
    for c in (counts, *(group.count for group in rings.values())):
        if not np.array_equal(c, expected):
            raise ValueError("The shared history changed.")
    sizes = {
        "frozen": 0,
        "head": heads.nbytes,
        **{m: ring.nbytes for m, ring in rings.items()},
        "all": memory.nbytes,
    }
    if sizes["head"] != sizes["latest"] or sizes["head"] != sizes["packed"]:
        raise ValueError("Unequal budgets.")
    pred = {
        "frozen": heads.initial(query),
        "head": heads.predict(query),
        **{m: ring.predict(query) for m, ring in rings.items()},
        "all": memory.predict(query, "open"),
    }
    protected = pred["frozen"] >= ACTIVE
    if any(not np.array_equal(p[protected], pred["frozen"][protected]) for p in pred.values()):
        raise ValueError("Protected answer changed.")
    return pred, sizes


def score(rows):
    """Average within each represented active intent before averaging across intents."""
    menu = np.array([r["menu"] for r in rows])
    label = np.array([r["target"] for r in rows])
    active = label < ACTIVE
    names, ids = np.unique((menu * 20 + label)[active], return_inverse=True)
    num = np.bincount(ids)
    head = np.array([r["head"] for r in rows]) == label
    scores = {}
    for m in METHODS:
        correct = np.array([r[m] for r in rows]) == label
        accuracy = np.bincount(ids, weights=correct[active]) / num
        scores[m] = dict(
            macro=float(accuracy.mean()),
            micro=float(correct[active].mean()),
            protected=float(correct[~active].mean()),
            menus=[float(accuracy[names // 20 == j].mean()) for j in np.unique(menu)],
            fixed=int(np.sum(correct & active & ~head)),
            lost=int(np.sum(~correct & active & head)),
        )
    return dict(
        scores=scores,
        records=len(rows),
        active_records=int(active.sum()),
        changed=int(sum(r["packed"] != r["exact"] for r in rows)),
    )
