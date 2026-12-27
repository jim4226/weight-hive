"""Two questions with different controls. How far should a change travel?
When would a local second opinion alter the answer?"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from scope.edits import Batch, Coordinates, Head, finite_2d, indices
from scope.gate import ask_tools
from scope.reuse import features, linear
from scope.selection import top_margin

from .budget import calibrate, fold, selective

PLACEMENTS = ("leave", "write", "call")


def early(rows, keys):
    """Group recording prefixes within the fit set. Never split a repeated recording."""
    buckets = {}
    for i, row in enumerate(rows):
        k = keys[row.source]
        buckets.setdefault(k, []).append(i)
    # A deterministic coin for every recording, independent of its transcript and intent.
    mask = np.zeros(len(rows), bool)
    for key, idx in buckets.items():
        chosen = hashlib.sha256(f"hive-prior-27/{key}".encode()).digest()[0] < 128
        mask[idx] = chosen
    return mask


def transform(embeddings, early_mask):
    r, z = embeddings
    return Coordinates.fit(r[early_mask], z[early_mask], width=1024)


def as_batch(coords, payload, rows, n, labels=True):
    x, z = coords.encode(*payload)
    source = np.array([r.region for r in rows])
    y = np.eye(n)[[r.label for r in rows]] if labels else None
    return Batch(x, z, source, y)


def subset(data, mask):
    return Batch(
        data.x[mask], data.z[mask], data.group[mask], data.y[mask] if data.y is not None else None
    )


def patch_bank(data, mask, n_groups, penalty):
    """Every placement receives identical candidate matrices.

    A fixed readout starts from early examples. Compute its signed errors on
    later examples. Accumulate their regularized covariance-adjusted contributions
    by source, protecting the original examples with a zero desired change.
    """
    if not 0 < penalty < np.inf or mask.dtype != bool or mask.shape != (len(data),):
        raise ValueError("Need valid penalty and base mask")
    first, recent = subset(data, mask), subset(data, ~mask)
    indices(recent.group, n_groups)
    if len(np.unique(recent.group)) != n_groups or np.any(first.y.sum(0) == 0):
        raise ValueError("Every group needs feedback and every class needs a base example")
    head = Head.train(first.x, first.y, penalty)
    errors = recent.y - head(recent.x)
    curvature = data.z.T @ data.z + penalty * np.eye(data.z.shape[1])
    cross = []
    for g in range(n_groups):
        keep = recent.group == g
        cross.append(recent.z[keep].T @ errors[keep])
    weights = np.linalg.solve(curvature, np.hstack(cross))
    return head, np.stack(np.split(weights, n_groups, axis=1))


def place(head, bank, sample, order, metric="squared"):
    """One irreversible placement decision per batch in a predetermined order.

    The observed fit gradients are fixed. Earlier writes affect later checks.
    The validation rows are distinct from the fit rows and the final queries.
    """
    if sorted(order) != list(range(len(bank))) or metric not in ("squared", "count"):
        raise ValueError("Need complete unambiguous order and scoring rule")
    if not np.array_equal(np.unique(sample.group), np.arange(len(bank))):
        raise ValueError("Missing guard locale")
    answer = head(sample.x)
    route = np.zeros(len(bank), dtype=int)
    record = []
    for region in order:
        patch = sample.z @ bank[region]
        here = sample.group == region
        before = answer
        after = before + patch
        if metric == "squared":
            changes = np.sum((before - sample.y) ** 2 - (after - sample.y) ** 2, axis=1)
        else:
            y = sample.y.argmax(1)
            changes = (after.argmax(1) == y).astype(int) - (before.argmax(1) == y).astype(int)
        effects = [0.0, float(changes.sum()), float(changes[here].sum())]
        if not np.isfinite(effects).all():
            raise ValueError("Unusable validation scores")
        decision = int(np.argmax(effects))
        route[region] = decision
        if decision == 1:
            answer = after
        elif decision == 2:
            answer[here] = after[here]
        record.append(
            dict(
                locale=int(region),
                placement=PLACEMENTS[decision],
                here=effects[2],
                elsewhere=effects[1] - effects[2],
            )
        )
    return route, record


def apply(head, bank, data, route):
    """Emit shared predictions and load only the selected additional update."""
    if len(route) != len(bank) or not np.isin(route, [0, 1, 2]).all():
        raise ValueError("Invalid placement")
    group = indices(data.group, len(route))
    total = bank[route == 1].sum(0)
    scores = head(data.x) + data.z @ total
    calls = route[group] == 2
    for g in np.unique(group[calls]):
        keep = group == g
        scores[keep] += data.z[keep] @ bank[g]
    return scores, calls


def partial_loss(theta, x, y, source, n_groups, strength, reg):
    """Negative log likelihood with a shared head and regularized group residuals."""
    layers = theta.reshape(n_groups + 1, x.shape[1], y.shape[1])
    scores = x @ layers[0]
    for k in range(n_groups):
        mask = source == k
        scores[mask] += strength * (x[mask] @ layers[k + 1])
    logs = log_softmax(scores, axis=1)
    loss = -float((logs * y).sum()) + reg * (theta @ theta) / 2
    diff = np.exp(logs) - y
    grad = np.empty_like(layers)
    grad[0] = x.T @ diff
    for k in range(n_groups):
        mask = source == k
        grad[k + 1] = strength * x[mask].T @ diff[mask]
    return loss, grad.ravel() + reg * theta


def partial(x, y, source, n_groups, strength, reg):
    """Joint fit. Returning zero local scores reproduces a pooled linear model."""
    x, y = finite_2d(x), finite_2d(y)
    source = indices(source, n_groups)
    if (
        not 0 <= strength < np.inf
        or not 0 < reg < np.inf
        or len(x) != len(y)
        or len(y) != len(source)
        or len(np.unique(source)) != n_groups
        or np.any(y < 0)
        or not np.allclose(y.sum(1), 1)
    ):
        raise ValueError("Expected valid data and all training sources")
    if strength == 0:
        h = linear(x, y, reg)
        return h, tuple(Head(np.zeros_like(h.w), np.zeros_like(h.bias)) for _ in range(n_groups))
    aug = np.hstack((x, np.full((len(x), 1), 0.1)))
    size = (n_groups + 1, aug.shape[1], y.shape[1])
    init = np.zeros(np.prod(size))
    solution = minimize(
        partial_loss,
        init,
        args=(aug, y, source, n_groups, strength, reg),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=64, ftol=1e-7, maxcor=5),
    )
    if solution.status not in (0, 1) or not np.isfinite(solution.x).all():
        raise RuntimeError("Could not fit shared and local heads")
    layers = solution.x.reshape(size).copy()
    layers -= layers.mean(2, keepdims=True)
    layers[1:] *= strength
    heads = [Head(mat[:-1], mat[-1] * 0.1) for mat in layers]
    return heads[0], tuple(heads[1:])


@dataclass(frozen=True)
class Ensemble:
    common: Head
    tools: tuple[Head, ...]
    influence: float

    def always(self, x, groups):
        return ask_tools(
            fold(self.common, self.tools, self.influence), x, groups, np.ones(len(x), bool)
        )

    def cutoff(self, x, groups):
        shared = self.common(x)
        return calibrate(top_margin(shared), shared.argmax(1), self.always(x, groups).argmax(1))

    def selective(self, x, groups, rule):
        return selective(self.common(x), x, groups, self.tools, self.influence, rule["threshold"])


def conventional(train, n_groups):
    """Repeat the fixed mix and regularization chosen before the new dataset."""
    x = features(train)
    local = []
    for k in range(n_groups):
        s = train.group == k
        local.append(linear(x[s], train.y[s]))
    return Ensemble(linear(x, train.y), tuple(local), 0.25)


def joint(train, n_groups, strength, reg):
    """Write the shared part into the common head and call a local residual as needed."""
    shared, deltas = partial(features(train), train.y, train.group, n_groups, strength, reg)
    # A half blend with (shared + 2 * delta) gives exactly shared + delta.
    # Re-express the residual this way to reuse the tested gate, not to add a fit.
    tools = tuple(Head(shared.w + 2 * d.w, shared.bias + 2 * d.bias) for d in deltas)
    return Ensemble(shared, tools, 0.5)
