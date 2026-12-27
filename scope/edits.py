"""Fit one fixed classifier and calculate reversible edits to Qwen's last MLP.

All sample matrices use row-major examples. Each adapter maps a selected
subvector of the last MLP input into class scores. The same factors give
a physical down_proj edit in the column space seen by the readout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def finite_2d(a):
    x = np.asarray(a, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite matrix")
    return x


def indices(values, size):
    y = np.asarray(values)
    if y.ndim != 1 or y.dtype.kind not in "iu" or not len(y) or y.min() < 0 or y.max() >= size:
        raise ValueError("Invalid category index")
    return y


def design_scale(raw):
    """Scale by the square root of each coordinate's SD and fix mean squared row norm at one."""
    sd = raw.std(axis=0)
    s = np.sqrt(np.maximum(sd, 1e-10))
    return s * max(np.linalg.norm(sd / s), 1e-10)


@dataclass(frozen=True)
class Coordinates:
    center: np.ndarray
    scale: np.ndarray
    slots: np.ndarray
    factors: np.ndarray
    direction: np.ndarray

    @classmethod
    def fit(cls, r, z, width):
        r, z = map(finite_2d, (r, z))
        if len(r) != len(z) or not 0 < width <= z.shape[1]:
            raise ValueError("Invalid initial representation")
        slots = np.argsort(-z.var(axis=0), kind="stable")[:width]
        f = design_scale(z[:, slots])
        v = z[:, slots].mean(axis=0) / f
        v /= max(np.linalg.norm(v), 1e-12)
        return cls(r.mean(axis=0), design_scale(r), slots, f, v)

    def encode(self, r, z):
        r, z = map(finite_2d, (r, z))
        if len(r) != len(z) or r.shape[1] != len(self.scale) or z.shape[1] <= self.slots.max():
            raise ValueError("Mismatched feature matrices")
        a = (r - self.center) / self.scale
        b = z[:, self.slots] / self.factors
        # Remove the mean direction with a LINEAR projection so the edit needs no bias.
        b -= np.outer(b @ self.direction, self.direction)
        return a, b

    def raw_delta(self, head, correction):
        """Return selected input columns of the physical down-projection change."""
        left = finite_2d(head) / self.scale[:, None]
        t = finite_2d(correction)
        if t.shape != (len(self.slots), left.shape[1]):
            raise ValueError("Wrong edit dimensions")
        v = self.direction
        raw = (t - np.outer(v, v @ t)) / self.factors[:, None]
        # The centered readout sums to zero. Common offsets do not change argmax.
        lift = np.linalg.pinv(left, rcond=1e-10)
        if not np.allclose(lift @ left, np.eye(len(lift)) - 1 / len(lift), atol=1e-6):
            raise ValueError("Readout does not span all relative scores")
        return (raw @ lift).T


def ridge(x, y, penalty):
    """Regularized least squares, solving the smaller of primal and dual."""
    x, y = map(finite_2d, (x, y))
    if len(y) != len(x) or not 0 < penalty < np.inf:
        raise ValueError("Invalid ridge fit")
    dual = x.shape[1] > x.shape[0]
    gram = x @ x.T if dual else x.T @ x
    gram.flat[:: len(gram) + 1] += penalty
    out = np.linalg.solve(gram, y if dual else x.T @ y)
    return x.T @ out if dual else out


@dataclass(frozen=True)
class Batch:
    x: np.ndarray
    z: np.ndarray
    group: np.ndarray
    y: np.ndarray

    @classmethod
    def join(cls, *parts):
        return cls(
            *(np.concatenate([getattr(b, k) for b in parts]) for k in ("x", "z", "group", "y"))
        )

    def __len__(self):
        return len(self.group)


@dataclass(frozen=True)
class Head:
    w: np.ndarray
    bias: np.ndarray

    @classmethod
    def train(cls, x, y, penalty):
        bias = y.mean(axis=0)
        return cls(ridge(x, y - bias, penalty), bias)

    def __call__(self, x):
        return x @ self.w + self.bias


def corrections(head, writes, n_groups, penalty, joint=False):
    """One numeric contribution per source. No decision is made here about its scope."""
    groups = indices(writes.group, n_groups)
    d = writes.y - head(writes.x)
    x = writes.z
    if len(groups) != len(x) or len(np.unique(groups)) != n_groups:
        raise ValueError("Each source needs examples")
    if not joint:
        return np.stack([ridge(x[groups == i], d[groups == i], penalty) for i in range(n_groups)])
    # This alternative sums exactly to a pooled residual fit.
    cross = [x[groups == i].T @ d[groups == i] for i in range(n_groups)]
    gram = x.T @ x + penalty * np.eye(x.shape[1])
    table = np.linalg.solve(gram, np.hstack(cross))
    return np.stack(np.split(table, n_groups, axis=1))


def evaluate_deltas(z, group, bank):
    """Two counterfactual scores using identical bank weights."""
    group = indices(group, len(bank))
    if len(z) != len(group):
        raise ValueError("Length mismatch")
    local = np.empty((len(group), bank.shape[2]))
    for g, tool in enumerate(bank):
        mask = group == g
        local[mask] = z[mask] @ tool
    return z @ bank.sum(axis=0), local


@dataclass(frozen=True)
class Program:
    """One shared edit plus a table of optional specialist edits."""

    shared: np.ndarray
    tools: np.ndarray

    @classmethod
    def compile(cls, bank, merge, call):
        merge, call = [np.asarray(m) for m in (merge, call)]
        if any(m.shape != (bank.shape[2],) or not np.isfinite(m).all() for m in (merge, call)):
            raise ValueError("Invalid policy coefficients")
        return cls(bank.sum(axis=0) * merge, bank * call)

    def run(self, base, z, group, threshold=np.inf):
        """Decide from the permanent answer, then evaluate only requested tools."""
        group = indices(group, len(self.tools))
        if len(z) != len(group) or len(base) != len(z) or np.isnan(threshold):
            raise ValueError("Invalid request or call limit")
        scores = base + z @ self.shared
        allowed = np.any(self.tools != 0, axis=(1, 2))[group]
        top = np.partition(scores, -2, axis=1)[:, -2:]
        calls = allowed & ((top[:, 1] - top[:, 0]) <= threshold)
        for k in np.unique(group[calls]):
            m = calls & (group == k)
            scores[m] += z[m] @ self.tools[k]
        return scores, calls
