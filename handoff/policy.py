"""One prequential decision per round. All rows in a batch are independent sessions."""

from __future__ import annotations

import numpy as np


def softmax(scores):
    e = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def check_logits(scores, shape):
    x = np.asarray(scores, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError("Need finite classifier logits")
    return x


class Guard:
    """Choose between one shared head, a temporary bias, and a supplied specialist.

    predict(logits, fetch) calls fetch with only the active batch indices.
    observe(labels) accepts -1 for an unobserved response. No identities or logs
    are retained. Create a fresh Guard when a new session starts.
    """

    def __init__(self, rows, classes, *, rate, threshold=0.05, learn=True):
        if (
            type(rows) is not int
            or rows < 1
            or type(classes) is not int
            or classes < 2
            or not 0 <= rate <= 3
            or not 0 <= threshold <= 0.5
            or type(learn) is not bool
        ):
            raise ValueError("Check batch size, learning rate and probability cutoff")
        self.bias = np.zeros((rows, classes), dtype=np.float64)
        self.alive = np.ones(rows, dtype=bool)
        self.logmass = np.zeros((rows, 3), dtype=np.float64)
        if learn:
            self.logmass[:, 2] = np.log(2.0)
        else:
            self.logmass[:, 1] = -np.inf
        self.rate = rate if learn else 0.0
        self.threshold = threshold
        self.pending = None

    def predict(self, logits, fetch):
        if self.pending is not None:
            raise RuntimeError("Call observe first")
        start = check_logits(logits, self.bias.shape)
        weights = softmax(self.logmass)
        keep = self.alive & (weights[:, 2] >= self.threshold)
        rows = np.flatnonzero(keep)
        supplied = np.zeros_like(start)
        if rows.size:
            supplied[rows] = check_logits(fetch(rows), (rows.size, start.shape[1]))
        weights[~keep, 2] = 0
        weights /= weights.sum(axis=1, keepdims=True)
        base = softmax(start)
        fresh = softmax(start + self.bias)
        profile = softmax(supplied)
        mixture = (
            weights[:, 0, None] * base + weights[:, 1, None] * fresh + weights[:, 2, None] * profile
        )
        self.logmass[~keep, 2] = -np.inf
        self.alive = keep
        self.pending = (base, fresh, profile)
        return mixture

    def observe(self, labels):
        if self.pending is None:
            raise RuntimeError("No pending prediction")
        y = np.asarray(labels)
        if (
            y.shape != self.alive.shape
            or y.dtype.kind not in "iu"
            or (y < -1).any()
            or (y >= self.bias.shape[1]).any()
        ):
            raise ValueError("Each label must be an index or -1")
        valid = np.flatnonzero(y >= 0)
        _, fresh, _ = self.pending
        for j, p in enumerate(self.pending):
            ix = valid if j != 2 else valid[self.alive[valid]]
            self.logmass[ix, j] += np.log(p[ix, y[ix]].clip(min=np.finfo(float).tiny))
        # Gradient of the negative log probability with respect to a bias
        # is p - one_hot(y). Feedback changes only this session.
        self.bias[valid] -= self.rate * fresh[valid]
        self.bias[valid, y[valid]] += self.rate
        self.pending = None
