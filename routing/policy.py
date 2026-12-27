"""Support-only routing, centered scores and replay of reversible numerical edits."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from direct.core import N, JOBS, Basis, baselines, labels, require_finite, select, unit
from hive.fastweights import Features


@dataclass(frozen=True)
class Centered:
    """Fixed offset applied after RMS normalization even if the weights change."""

    table: object
    mu: float

    def margin(self, c):
        return self.table.margin(c) - self.mu

    def __getitem__(self, idx):
        return Centered(self.table[idx], self.mu)

    def hits(self, c, truth):
        return ((self.margin(c) > 0) == truth).sum(-1)


def normalize(residual, gamma, eps):
    x = np.asarray(residual, dtype=np.float64)
    require_finite(x, gamma, eps)
    if x.ndim != 2 or gamma.shape != (x.shape[1],) or not eps > 0:
        raise ValueError("Invalid features")
    return x * gamma / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)


@dataclass
class Router:
    center: np.ndarray
    prototypes: np.ndarray
    references: np.ndarray
    labels: np.ndarray

    @staticmethod
    def fit(v, y):
        require_finite(v)
        if (
            v.ndim != 2
            or y.shape != (len(v),)
            or y.dtype.kind not in "iu"
            or not np.array_equal(np.bincount(y, minlength=JOBS * 2), np.full(JOBS * 2, 16))
        ):
            raise ValueError("Expected 16 support points for each of 76 labels")
        center = v.mean(0, keepdims=True)
        x = unit(v - center)
        p = unit(np.vstack([x[y == k].mean(axis=0) for k in range(2 * JOBS)]))
        return Router(center, p, x, y.copy())

    def predict(self, v):
        require_finite(v)
        x = unit(v - self.center)
        return (x @ self.prototypes.T).argmax(1)

    def nearest(self, v):
        require_finite(v)
        return self.labels[(unit(v - self.center) @ self.references.T).argmax(1)]


@dataclass
class Support:
    key_z: np.ndarray
    basis: Basis
    y: np.ndarray
    raw: object
    adjusted: Centered
    old: np.ndarray

    @staticmethod
    def make(fitted, rows):
        features = Features(fitted["z"], fitted["residual"])
        keys = features.select(slice(N))
        basis = Basis.build(fitted["d"], keys, float(fitted["eps"]))
        raw = basis.table(features)
        y = labels(rows)
        if len(y) != 32 or y[:N].sum() != 4 or y[N:].sum() != 12 or len(features.z) != len(y):
            raise ValueError("Unbalanced pairs")
        mu = float(raw[:N].margin(np.zeros(N)).mean())
        return Support(
            unit(keys.z.astype(float)), basis, y, raw, Centered(raw, mu), fitted["accepted"].copy()
        )

    def write(self, machine, j, blind):
        c = np.zeros(N, dtype=np.int64)
        rng = np.random.default_rng(4000 + j)
        steps = []
        for _ in range(2):
            shown = self.raw if blind else self.adjusted
            candidates = machine.proposals(self.basis, c, shown[:N], self.y[:N], rng)
            machine.restored()
            steps.append(candidates)
            c, _, _ = select(self.adjusted[N:], self.y[N:], c, candidates)
        return np.stack(steps), c

    def replay(self, steps):
        if steps.shape != (2, 8, N):
            raise ValueError("Expected 2 rounds of 8 proposals")
        c = np.zeros(N, dtype=np.int64)
        hits = [int(self.adjusted[N:].hits(c, self.y[N:]))]
        for choices in steps:
            c, i, totals = select(self.adjusted[N:], self.y[N:], c, choices)
            hits.append(int(totals[i]))
        return c, hits

    def rules(self, j, state):
        corrected, _, random = baselines(self.adjusted, self.y, j)
        if not np.isclose(float(state["mu"]), self.adjusted.mu, atol=1e-8, rtol=1e-7):
            raise ValueError("Changed calibration")
        evidence = {}
        values = {"old": self.old, "correction": corrected, "random": random}
        for p in ("writer", "blind"):
            c, hits = self.replay(state[p + "_steps"])
            if not np.array_equal(c, state[p]):
                raise ValueError("Cannot replay " + p)
            values[p] = c
            evidence[p] = hits
        return values, evidence

    def predict(self, x, values):
        m = self.basis.table(x)
        zero = np.zeros(N)
        centered = Centered(m, self.adjusted.mu)
        chosen = (unit(x.z.astype(float)) @ self.key_z.T).argmax(1)
        return {
            "raw": m.margin(zero) > 0,
            "old": m.margin(values["old"]) > 0,
            "center": centered.margin(zero) > 0,
            "nearest": self.y[:N][chosen] == 1,
            **{
                p: centered.margin(values[p]) > 0 for p in ("writer", "blind", "correction", "random")
            },
        }
