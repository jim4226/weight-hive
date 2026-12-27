"""Issue a block before observing its correctness bits. Only classifier rows change."""

from __future__ import annotations

import numpy as np

LIVE = ("frozen", "trust", "confirm", "reject", "signed")
KINDS = ("mean", "recent", "scalar")
STRENGTHS = (0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
BLOCK = 32
PRIOR = 16


def features(x, width):
    a = np.asarray(x)
    if (
        a.ndim != 2
        or a.shape[0] == 0
        or a.shape[1] != width
        or a.dtype.kind != "f"
        or not np.isfinite(a).all()
        or not np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-6)
    ):
        raise ValueError("Expected finite unit vectors")
    return a.astype(np.float64, copy=False)


def classify(x, w, offset=0.0):
    score = np.einsum("id,kd->ik", x, w, optimize=False) + offset
    if not np.isfinite(score).all():
        raise ValueError("Invalid class score")
    return score.argmax(axis=1)


class Learner:
    """A callable row for each class, with no possibility of observing a replacement ID."""

    def __init__(self, initial, mode="reject"):
        if mode not in LIVE or initial.ndim != 2 or min(initial.shape) < 2:
            raise ValueError("Invalid initial policy")
        self.mode = mode
        self.parent = features(initial, initial.shape[1]).copy()
        self.parent.setflags(write=False)
        self.total = np.zeros_like(self.parent)
        self.n = np.zeros(len(initial), dtype=np.int64)
        self.recent = np.zeros_like(self.parent) if mode == "reject" else None
        self.pending = None

    def params(self, kind="mean", strength=1.0):
        if (
            kind not in KINDS
            or not (0.0 <= strength <= 1)
            or (kind != "mean" and self.mode != "reject")
        ):
            raise ValueError("Invalid comparison")
        if strength == 0 or self.mode == "frozen":
            return self.parent, 0.0
        scale = strength / (self.n + PRIOR)
        if kind == "scalar":
            return self.parent, -self.n * scale
        total = self.total if kind == "mean" else -self.n[:, None] * self.recent
        return self.parent + scale[:, None] * total, 0.0

    def predict(self, values, kind="mean", strength=1.0):
        x = features(values, self.parent.shape[1])
        return classify(x, *self.params(kind, strength))

    def issue(self, values):
        if self.pending is not None or not (0 < len(values) <= BLOCK):
            raise ValueError("Finish the last block or check block size")
        x = features(values, self.parent.shape[1]).copy()
        ids = classify(x, *self.params())
        self.pending = (x, ids)
        return ids.copy()

    def update(self, ok=None):
        if self.pending is None:
            raise ValueError("No outstanding predictions")
        x, guesses = self.pending
        needs = self.mode not in ("frozen", "trust")
        if needs:
            if not isinstance(ok, np.ndarray) or ok.dtype != bool or ok.shape != guesses.shape:
                raise ValueError("Expected one bit per issued label")
        elif ok is not None:
            raise ValueError("Rule is feedback-free")
        signs = np.full(len(x), int(self.mode == "trust"), dtype=np.int8)
        if self.mode == "reject":
            signs[~ok] = -1
        elif self.mode == "confirm":
            signs[ok] = 1
        elif self.mode == "signed":
            signs = np.where(ok, 1, -1)
        for i in np.flatnonzero(signs):
            k = guesses[i]
            self.total[k] += signs[i] * x[i]
            self.n[k] += 1
            if self.mode == "reject":
                self.recent[k] = x[i]
        self.pending = None


def ridge(refs, labels, classes):
    if (
        refs.ndim != 2
        or labels.shape != (len(refs),)
        or labels.dtype.kind not in "iu"
        or not np.all((labels >= 0) & (labels < classes))
    ):
        raise ValueError("Invalid original reference data")
    x = features(refs, refs.shape[1])
    y = np.eye(classes)[labels]
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y).T


def replay(initial, x, truth):
    if (
        truth.shape != (len(x),)
        or truth.dtype.kind not in "iu"
        or not np.all((truth >= 0) & (truth < len(initial)))
    ):
        raise ValueError("Invalid simulator target")
    policies = {key: Learner(initial, key) for key in LIVE}
    guesses = {key: [] for key in LIVE}
    for i in range(0, len(x), BLOCK):
        current = {key: p.issue(x[i : i + BLOCK]) for key, p in policies.items()}
        for key, p in policies.items():
            a = current[key]
            guesses[key].extend(a.tolist())
            p.update(None if key in ("frozen", "trust") else a == truth[i : i + BLOCK])
    return policies, {k: np.array(a) for k, a in guesses.items()}


def tune(learner, dev, truth):
    choices, index = {}, {}
    for kind in KINDS:
        scores = []
        for i, a in enumerate(STRENGTHS):
            v = learner.predict(dev, kind, a)
            choices[f"{kind}_{i}"] = v
            scores.append(int(np.sum(v == truth)))
        index[kind] = int(np.argmax(scores))
    return choices, index


def frozen_parameters(policies, weights, index):
    p = policies["reject"]
    allparams = {k: v.params() for k, v in policies.items()}
    allparams["ridge"] = weights, 0.0
    for k in KINDS:
        if k != "mean":
            allparams[k] = p.params(k)
    for k in KINDS:
        allparams["tuned_" + k] = p.params(k, STRENGTHS[index[k]])
    return allparams
