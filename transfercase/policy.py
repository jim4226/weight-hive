"""One starting state and three independent batches of additional labeled evidence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import BOTS

PENALTIES = (3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001)
MARGINS = (0.75, 0.50, 0.25, 0.0, -0.25)
ACTIONS = ("base", "shared", "specialist")
N = len(BOTS)


def stages(y):
    """Within each class, use the precomputed message-hash order, with one base row minimum."""
    group = np.empty(len(y), dtype=np.int8)
    for label in np.unique(y):
        ids = np.flatnonzero(y == label)
        n = len(ids)
        pilot = max(0, min(n - 2, (n + 2) // 5))
        base = (n - pilot + 1) // 2
        group[ids[:base]] = 0
        group[ids[base:n - pilot]] = 1
        group[ids[n - pilot:]] = 2
    return tuple(group == k for k in range(3))


def unit(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length <= 1e-12):
        raise ValueError("A query or training feature has no usable direction")
    return x / length


def ridge(x, y, penalty, weights=None):
    """Multiclass least squares with an unpenalized intercept and class IDs as columns."""
    labels, index = np.unique(y, return_inverse=True)
    t = np.eye(len(labels))[index]
    if weights is None:
        weights = np.ones(len(y))
    mean = np.average(x, axis=0, weights=weights)
    mean_t = np.average(t, axis=0, weights=weights)
    scale = np.sqrt(weights[:, None])
    u, v = (x - mean) * scale, (t - mean_t) * scale
    # Solve the smaller primal or dual system. The bias is the last row.
    if len(u) < u.shape[1]:
        w = u.T @ np.linalg.solve(u @ u.T + penalty * np.eye(len(u)), v)
    else:
        w = np.linalg.solve(u.T @ u + penalty * np.eye(u.shape[1]), u.T @ v)
    return labels, np.vstack((w, mean_t - mean @ w))


def prior_weights(original, pooled):
    """Preserve each class's initial total weight, including all its new examples."""
    return np.bincount(original)[pooled] / np.bincount(pooled)[pooled]


def scores(x, w):
    return x @ w[:-1] + w[-1]


def accuracy(correct, business):
    """Mean of within-business accuracies, then over any repeated continuations."""
    if set(np.unique(business)) != set(range(N)):
        raise ValueError("Need requests for every business")
    return float(np.mean([correct[..., business == k].mean() for k in range(N)]))


@dataclass(frozen=True)
class Continuation:
    shared: np.ndarray
    alternative: np.ndarray
    local: np.ndarray
    labels: np.ndarray
    gate: np.ndarray
    examples: np.ndarray
    targets: np.ndarray

    def predict(self, x, base, focus, threshold):
        # Only the training batch identity is known. No incoming business ID is supplied.
        g = scores(x, self.gate)
        call = g[:, focus] - np.delete(g, focus, axis=1).max(1) >= threshold
        local = base.copy()
        if call.any():
            local[call] = self.labels[scores(x[call], self.local).argmax(1)]
        broad = scores(x, self.shared).argmax(1)
        return dict(base=base, shared=broad, specialist=local,
                    alternative=scores(x, self.alternative).argmax(1),
                    gated_shared=np.where(call, broad, base),
                    nearest=self.targets[(x @ self.examples.T).argmax(1)],
                    calls=call)


@dataclass(frozen=True)
class Model:
    center: np.ndarray
    initial: np.ndarray
    updates: tuple[Continuation, ...]

    def predict(self, vectors, choice):
        x = unit(vectors - self.center)
        base = scores(x, self.initial).argmax(1)
        answers = [
            c.predict(x, base, focus, choice["margin"])
            for focus, c in enumerate(self.updates)
        ]
        result = {k: np.stack([a[k] for a in answers]) for k in answers[0]}
        result[choice["shared_kind"]] = result["shared"]
        other = "ordinary" if choice["shared_kind"] == "reweighted" else "reweighted"
        result[other] = result.pop("alternative")
        result["policy"] = np.stack([a[k] for a, k in zip(answers, choice["actions"], strict=True)])
        return result


def fit(vectors, y, owner):
    """Choose hyperparameters and actions on training-only pilot rows, never refitting on them."""
    base, extra, pilot = stages(y)
    center = vectors[base].mean(0)
    x = unit(vectors - center)
    bot = owner[y]
    q, truth, business = x[pilot], y[pilot], bot[pilot]
    target = np.eye(N)[owner]

    base_scores = []
    initial = None
    curves = {"ordinary": [], "reweighted": []}
    best = {}
    training = [base | (extra & (bot == k)) for k in range(N)]
    weights = [prior_weights(y[base], y[mask]) for mask in training]
    for value in PENALTIES:
        ids, start = ridge(x[base], y[base], value)
        if not np.array_equal(ids, np.arange(len(owner))):
            raise ValueError("Missing starting class")
        start_acc = accuracy(scores(q, start).argmax(1) == truth, business)
        if not base_scores or start_acc > max(base_scores):
            initial = start
        base_scores.append(start_acc)

        for kind, curve in curves.items():
            updates = []
            for focus, include in enumerate(training):
                mass = weights[focus] if kind == "reweighted" else None
                _, shared = ridge(x[include], y[include], value, mass)
                updates.append(shared)
            guesses = np.stack([scores(q, w).argmax(1) for w in updates])
            acc = accuracy(guesses == truth, business)
            if not curve or acc > max(curve):
                best[kind] = updates
            curve.append(acc)

    chosen = max(curves, key=lambda name: max(curves[name]))
    other = "ordinary" if chosen == "reweighted" else "reweighted"
    penalty = PENALTIES[np.argmax(curves[chosen])]
    continuations = []
    for focus, shared in enumerate(best[chosen]):
        include = training[focus]
        local = include & (bot == focus)
        mass = weights[focus][bot[include] == focus] if chosen == "reweighted" else None
        ids, narrow = ridge(x[local], y[local], penalty, mass)
        # Summing class columns gives the same three scores as a business ridge.
        continuations.append(
            Continuation(shared, best[other][focus], narrow, ids, shared @ target,
                         x[include], y[include])
        )
    model = Model(center, initial, tuple(continuations))
    start = scores(q, initial).argmax(1)
    margin_scores = []
    for threshold in MARGINS:
        guesses = np.stack([
            c.predict(q, start, k, threshold)["specialist"]
            for k, c in enumerate(continuations)
        ])
        margin_scores.append(accuracy(guesses == truth, business))
    choice = dict(
        base_penalty=PENALTIES[np.argmax(base_scores)],
        shared_kind=chosen,
        penalty=penalty,
        alternative_penalty=PENALTIES[np.argmax(curves[other])],
        margin=MARGINS[np.argmax(margin_scores)],
        actions=["base"] * N,
    )
    guesses = model.predict(vectors[pilot], choice)
    by_focus = [[accuracy(guesses[k][i] == truth, business) for k in ACTIONS] for i in range(N)]
    choice["actions"] = [ACTIONS[np.argmax(a)] for a in by_focus]
    choice["fixed_action"] = ACTIONS[np.argmax(np.mean(by_focus, axis=0))]
    grid = dict(base=base_scores, **curves, margins=margin_scores, actions=by_focus)
    return model, choice, grid
