"""Learn a shared meaning and store only local differences in how to act on it.

This second approach assumes new actions can be put in one-to-one
correspondence with the old actions. It must infer the correspondence
from past corrections. No office rule table is available when fitting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import softmax

from .edits import Batch, Head, finite_2d, indices
from .selection import N_CONTEXTS

ANCHOR = 0.05
IDENTITY_BIAS = 0.5
ITERATIONS = 64
L2 = 0.005


def features(batch):
    return np.hstack([batch.x, batch.z]) / np.sqrt(2.0)


def assignments(evidence):
    """One action per old class, with no two old classes claiming the same action."""
    a = finite_2d(evidence)
    if a.shape[0] != a.shape[1]:
        raise ValueError("Action table must be square")
    rows, mapping = linear_sum_assignment(a, maximize=True)
    return mapping[np.argsort(rows)]


def mappings(anchor, edits, n_groups=N_CONTEXTS, prior=IDENTITY_BIAS):
    """Only corrected action IDs and features are needed after the initial fit."""
    old = anchor(features(edits))
    region = indices(edits.group, n_groups)
    if old.shape != edits.y.shape or len(old) != len(region) or prior < 0:
        raise ValueError("Mismatched action scores")
    out = []
    for k in range(n_groups):
        keep = region == k
        evidence = old[keep].T @ edits.y[keep] + prior * np.eye(old.shape[1])
        out.append(assignments(evidence))
    return np.stack(out)


def remap(batch, rules):
    """Translate new action IDs back into the anchor coordinates using past evidence."""
    groups = indices(batch.group, len(rules))
    return np.take_along_axis(batch.y, rules[groups], axis=1)


def objective(flat, x, y, penalty):
    w = flat.reshape(x.shape[1], -1)
    z = x @ w
    p = softmax(z, axis=1)
    cost = -np.sum(np.log(p + 1e-200) * y) + penalty * (flat @ flat) / 2
    return cost, (x.T @ (p - y)).ravel() + penalty * flat


def linear(x, y, penalty=L2, iterations=ITERATIONS):
    """A fixed computation budget for multinomial regression with a small intercept."""
    x, y = finite_2d(x), finite_2d(y)
    if len(x) != len(y) or not np.allclose(y.sum(1), 1) or np.min(y) < 0:
        raise ValueError("Invalid supervised examples")
    if penalty <= 0 or iterations < 1:
        raise ValueError("Positive regularization and iteration budget required")
    a = np.hstack([x, np.full((len(x), 1), 0.1)])
    init = np.zeros((a.shape[1], y.shape[1]))
    out = minimize(
        objective,
        init.ravel(),
        args=(a, y, penalty),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": iterations, "ftol": 1e-7, "maxcor": 5},
    )
    if out.status not in (0, 1) or not np.isfinite(out.fun):
        raise RuntimeError("Invalid optimizer result")
    mat = out.x.reshape(init.shape)
    # Center before constructing a low-rank change. Softmax and argmax are invariant.
    mat -= mat.mean(axis=1, keepdims=True)
    return Head(mat[:-1], mat[-1] * 0.1)


@dataclass(frozen=True)
class Switch:
    default: np.ndarray
    local: np.ndarray

    @classmethod
    def learn(cls, maps):
        maps = np.asarray(maps)
        if (
            maps.ndim != 2
            or maps.dtype.kind not in "iu"
            or not maps.size
            or not (np.sort(maps, axis=1) == np.arange(maps.shape[1])).all()
        ):
            raise ValueError("Invalid local permutation")
        eye = np.eye(maps.shape[1])
        # Use a one-to-one majority. Small tie preference for the original meaning.
        winner = assignments(eye[maps].sum(0) + eye * (0.5 / maps.shape[1]))
        return cls(winner, maps)

    @property
    def needed(self):
        return self.local != self.default

    def call(self, semantic, source):
        """Read the one-bit gate first. Only exceptions query the side table."""
        source = indices(source, len(self.local))
        key = indices(semantic, len(self.default))
        if len(source) != len(key):
            raise ValueError("Different number of requests and keys")
        calls = self.needed[source, key]
        out = self.default[key].copy()
        out[calls] = self.local[source[calls], key[calls]]
        return out, calls

    def full(self, scores, source):
        """Always run the local linear map, even if the shared answer is sufficient."""
        source = indices(source, len(self.local))
        if scores.shape != (len(source), len(self.default)):
            raise ValueError("Incorrect score shape")
        out = np.empty_like(scores)
        for k, rule in enumerate(self.local):
            at = source == k
            out[at] = scores[at] @ np.eye(len(rule))[rule]
        return out.argmax(1)


@dataclass(frozen=True)
class Reuse:
    model: Head
    anchor: Head
    switch: Switch

    @classmethod
    def fit(cls, base, recent, penalty=L2):
        anchor = Head.train(features(base), base.y, ANCHOR)
        maps = mappings(anchor, recent)
        data = Batch.join(base, recent)
        y = np.vstack([base.y, remap(recent, maps)])
        return cls(linear(features(data), y, penalty), anchor, Switch.learn(maps))

    def compiled(self, coords):
        """Fold z coefficients into a real last-layer change, retaining the r readout."""
        k = len(coords.scale)
        w, t = self.model.w[:k] / np.sqrt(2), self.model.w[k:] / np.sqrt(2)
        return Head(w, self.model.bias), coords.raw_delta(w, t)

    def predict(self, sample):
        region = sample.group
        logits = self.model(features(sample))
        key = logits.argmax(1)
        asked, calls = self.switch.call(key, region)
        initial = self.anchor(features(sample)).argmax(1)
        mapped, _ = self.switch.call(initial, region)
        full = self.switch.full(logits, region)
        if not np.array_equal(full, asked):
            raise RuntimeError("Full tool disagrees with index lookup")
        return dict(
            start=initial,
            map_only=mapped,
            semantic=key,
            permanent=self.switch.default[key],
            always_map=full,
            reuse=asked,
        ), calls
