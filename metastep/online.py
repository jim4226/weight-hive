"""Independent deployment of a fitted matrix in the existing one-profile policy."""

from __future__ import annotations

import numpy as np

from handoff import engine
from handoff.policy import Guard

from .fit import advance, trajectory

TYPES = ("fixed", "scalar", "diagonal", "dense", "diagonal_part")
METHODS = [f"{prefix}{m}" for prefix in ("fresh_", "guard_") for m in TYPES]


class Session(Guard):
    def __init__(self, rows, rule, threshold=engine.LIMIT):
        a = np.array(rule, dtype=float, copy=True)
        if a.ndim != 2 or len(a) != a.shape[1] or not np.isfinite(a).all():
            raise ValueError("A square, finite update matrix is required")
        super().__init__(rows, len(a), rate=0.0, threshold=threshold)
        self.rule = a

    def observe(self, labels):
        if self.pending is None:
            raise RuntimeError("No prediction")
        fresh = self.pending[1]
        super().observe(labels)
        self.bias = advance(self.bias, fresh, np.asarray(labels, dtype=np.int64), self.rule)


def measure(order, sample, matrices, period):
    n = len(order) * len(sample.offsets)
    learners = {name: Session(n, matrices[name]) for name in TYPES}
    costs = np.zeros((len(METHODS), 2, 3))
    for i, common, stored, mask, y in engine.feed(sample, order):
        pred = {}

        def fetch(indices):
            return stored[indices]

        for name, learner in learners.items():
            pred["guard_" + name] = learner.predict(common, fetch)
            pred["fresh_" + name] = learner.pending[1]
        for j, k in enumerate(METHODS):
            p = pred[k]
            calls = (
                learners[k[6:]].alive if k.startswith("guard_") else np.zeros(len(y), dtype=bool)
            )
            value = np.stack((-np.log(p[np.arange(n), y]), p.argmax(1) == y, calls), axis=1)
            for arm in range(2):
                costs[j, arm] += value[mask[arm]].sum(axis=0)
        reveal = np.where(mask.any(axis=0) & ((i + 1) % period == 0), y, -1)
        for learner in learners.values():
            learner.observe(reveal)
    out = dict(n=int(np.sum(order >= 0)))
    for j, k in enumerate(METHODS):
        out[k] = [[float(loss), int(hit), int(calls)] for loss, hit, calls in costs[j]]
    for name in TYPES:
        loss, hits = trajectory(sample.common, sample.labels, order, matrices[name], period)
        live = out["fresh_" + name][0]
        if abs(live[0] - loss) > 1e-8 or live[1] != hits:
            raise RuntimeError("Fresh-head mismatch")
    return out
