"""One pooled classifier, one liftable correction, and small callable calibrators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from scope.edits import Coordinates, design_scale

from .certify import always, make_bounds, route

WIDTH = 1024
# Penalties multiply half the squared norm. Loss is summed over individual responses.
HEAD_GRID = (0.25, 1.0, 4.0, 16.0)
WRITE_GRID = (0.25, 1.0, 4.0, 16.0, 64.0)
BIAS_GRID = (0.5, 2.0, 8.0, 32.0, 128.0)
TOOL_GRID = (0.1, 0.5, 2.0, 8.0, 32.0)
COMMON_GRID = (1.0, 4.0, 16.0, 64.0, 256.0)
MAX_DROP = 0.005
FOLDS = 3


@dataclass(frozen=True)
class Ratings:
    row: np.ndarray
    reader: np.ndarray
    y: np.ndarray
    votes: np.ndarray

    def __len__(self):
        return len(self.reader)


def ratings(items, n, k):
    votes = np.zeros((len(items), k))
    rows, readers, y = [], [], []
    for i, item in enumerate(items):
        visited = set()
        for r, c in item.votes:
            if not (0 <= r < n and 0 <= c < k) or r in visited:
                raise ValueError("Invalid or duplicated reader assignment")
            visited.add(r)
            votes[i, c] += 1
            rows.append(i)
            readers.append(r)
            y.append(c)
        if len(visited) < 2:
            raise ValueError("Need at least two ratings per comment")
    if len(set(readers)) != n or not rows:
        raise ValueError("Expected each reader")
    return Ratings(np.array(rows), np.array(readers), np.array(y), votes)


def join(a, b):
    return Ratings(
        np.r_[a.row, b.row + len(a.votes)],
        np.r_[a.reader, b.reader],
        np.r_[a.y, b.y],
        np.vstack([a.votes, b.votes]),
    )


@dataclass(frozen=True)
class Encoding:
    coords: Coordinates
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, raw, width=WIDTH):
        mid = raw["middle"].astype(float)
        coords = Coordinates.fit(raw["x"], raw["z"], width)
        return cls(coords, mid.mean(axis=0), design_scale(mid))

    def features(self, raw):
        x, z = self.coords.encode(raw["x"], raw["z"])
        mid = (raw["middle"] - self.center) / self.scale
        if mid.shape != x.shape or not np.isfinite(mid).all():
            raise ValueError("Unexpected midpoint features")
        return np.column_stack([x, mid]) / np.sqrt(2), z

    def lift(self, head, update):
        w = head[: len(self.coords.center)] / np.sqrt(2)
        return self.coords.raw_delta(w, update)

    def to_arrays(self):
        return dict(
            center=self.center,
            scale=self.scale,
            **{"coord_" + k: v for k, v in vars(self.coords).items()},
        )

    @classmethod
    def restore(cls, a):
        c = Coordinates(**{k: a["coord_" + k] for k in Coordinates.__annotations__})
        return cls(c, a["center"], a["scale"])


def row_loss(scores, y):
    return logsumexp(scores, axis=1) - scores[np.arange(len(y)), y]


def report(scores, y):
    if len(scores) != len(y) or not len(y) or not np.isfinite(scores).all():
        raise ValueError("Scores and targets must be paired")
    return dict(correct=int((scores.argmax(1) == y).sum()), loss=float(row_loss(scores, y).mean()))


def objective(flat, x, counts, totals, offset, penalty):
    """Multinomial loss in whatever basis the optimizer is using."""
    mat = flat.reshape(x.shape[1], counts.shape[1])
    scores = x @ mat
    if offset is not None:
        scores += offset
    z = logsumexp(scores, axis=1, keepdims=True)
    loss = float((totals * z).sum() - (counts * scores).sum())
    err = np.exp(scores - z) * totals - counts
    grad = x.T @ err
    if np.ndim(penalty) == 2:
        term = penalty @ mat
    else:
        term = penalty * mat
    return loss + float(np.sum(term * mat)) * 0.5, (grad + term).ravel()


def logistic(x, counts, penalty, offset=None, *, intercept=False):
    """Penalized multinomial fit. Precondition feature columns, keeping the penalty equivalent."""
    x = np.asarray(x, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if not (
        x.ndim == counts.ndim == 2
        and len(x) == len(counts)
        and len(x) > 0
        and counts.shape[1] >= 2
        and x.shape[1]
        and np.isfinite(penalty)
        and penalty > 0
        and np.isfinite(x).all()
        and np.isfinite(counts).all()
        and (counts >= 0).all()
        and (counts.sum(axis=1) > 0).all()
    ):
        raise ValueError("Invalid fit arrays or penalty")
    if offset is not None and (offset.shape != counts.shape or not np.isfinite(offset).all()):
        raise ValueError("Invalid starting scores")
    if intercept:
        x = np.column_stack([x, np.ones(len(x))])
    k = counts.shape[1]
    rowcount = counts.sum(axis=1, keepdims=True)
    matrix = None
    if x.shape[1] > 1:
        # Expected softmax curvature at uniform probabilities. Cholesky gives the
        # change of coordinates, with the same quadratic cost in the new basis.
        gram = x.T @ (rowcount * x) / k
        reg = np.full(len(gram), float(penalty))
        if intercept:
            reg[-1] = 0.0
        gram.flat[:: len(gram) + 1] += reg
        factor = cholesky(gram, lower=False, check_finite=False)
        matrix = solve_triangular(factor, np.eye(len(gram)), lower=False, check_finite=False)
        x = x @ matrix
        regularizer = matrix.T @ (reg[:, None] * matrix)
    else:
        if intercept:
            raise ValueError("Need features as well as intercept")
        regularizer = penalty
    sol = minimize(
        objective,
        np.zeros(x.shape[1] * k),
        args=(x, counts, rowcount, offset, regularizer),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-12, gtol=1e-8, maxiter=400, maxls=40),
    )
    if not sol.success or not np.isfinite(sol.x).all():
        raise ArithmeticError(f"Logistic solve did not converge: {sol.message}")
    w = sol.x.reshape(x.shape[1], k)
    if matrix is not None:
        w = matrix @ w
    # Subtract the common score direction. Softmax and all differences are unchanged.
    return w - w.mean(axis=1, keepdims=True)


def classify(x, w):
    if x.shape[1] + 1 != len(w):
        raise ValueError("Head width mismatch")
    return x @ w[:-1] + w[-1]


def select(grid, build, evaluate, label):
    """Prefer lower mean validation log loss, then greater penalty in an exact tie."""
    records = []
    best = None
    for penalty in grid:
        candidate = build(penalty)
        score = evaluate(candidate)
        records.append(dict(penalty=penalty, **score))
        if best is None or (score["loss"], -penalty) < best[0]:
            best = ((score["loss"], -penalty), candidate, records[-1])
        print(label, penalty, score["correct"], round(score["loss"], 6), flush=True)
    if best is None:
        raise ValueError("Empty candidate grid")
    return best[1], dict(grid=records, selected=best[2])


def choose_head(x, counts, tune, target, label):
    return select(
        HEAD_GRID,
        lambda l2: logistic(x, counts, l2, intercept=True),
        lambda w: report(classify(tune, w)[target.row], target.y),
        label,
    )


def choose_update(z, counts, base, tz, untouched, target):
    return select(
        WRITE_GRID,
        lambda l2: logistic(z, counts, l2, offset=base),
        lambda w: report((untouched + tz @ w)[target.row], target.y),
        "write",
    )


def out_of_fold(z, counts, base, penalty, folds=FOLDS):
    """Earlier readout is frozen. No correction is trained on the comment it evaluates."""
    if not 2 <= folds <= len(z) or counts.shape != base.shape:
        raise ValueError("Invalid folds")
    group = np.arange(len(z)) % folds
    result = np.empty_like(base, dtype=np.float64)
    for k in range(folds):
        mask = group != k
        fraction = float(mask.mean())
        w = logistic(z[mask], counts[mask], fraction * penalty, base[mask])
        result[~mask] = base[~mask] + z[~mask] @ w
    return result


def authorize(original, after, n):
    """An edit must improve validation log loss without losing over 0.5 pp accuracy."""
    return bool(
        after["loss"] < original["loss"] and after["correct"] + n * MAX_DROP >= original["correct"]
    )


def personal(scores, data, penalty, n, *, bias):
    """One independent intercept vector or score transform per known reader."""
    if len(scores) != len(data):
        raise ValueError("Need one score vector per judgment")
    x = np.ones((len(scores), 1)) if bias else softmax(scores, axis=1)
    y = np.eye(scores.shape[1])[data.y]
    bank = []
    for g in range(n):
        use = data.reader == g
        bank.append(logistic(x[use], y[use], penalty, scores[use]))
    return np.vstack(bank) if bias else np.stack(bank)


def choose_bias(scores, data, validation, target, n, label):
    return select(
        BIAS_GRID,
        lambda l2: personal(scores, data, l2, n, bias=True),
        lambda b: report(validation + b[target.reader], target.y),
        label,
    )


def personalize(scores, data, validation, target, n, name, *, common=False):
    """Fit all calibrators on historical data and take only permissions from validation."""
    x, t = scores[data.row], validation[target.row]
    b, first = choose_bias(x, data, t, target, n, name + " offset")
    x = x + b[data.reader]
    t = t + b[target.reader]
    matrix, second = select(
        TOOL_GRID,
        lambda l2: personal(x, data, l2, n, bias=False),
        lambda bank: report(always(t, target.reader, bank), target.y),
        name + " tool",
    )
    updated = always(t, target.reader, matrix)
    enabled = np.zeros(n, dtype=bool)
    for g in range(n):
        here = target.reader == g
        enabled[g] = authorize(
            report(t[here], target.y[here]), report(updated[here], target.y[here]), int(here.sum())
        )
    summary = dict(
        bias=first,
        matrix=second,
        enabled=int(enabled.sum()),
        validation=report(np.where(enabled[target.reader, None], updated, t), target.y),
    )
    state = dict(bias=b, bank=matrix, enabled=enabled, bounds=make_bounds(matrix))
    if common:
        features = softmax(x, axis=1)
        # Matrices can hide an additional constant offset. Hold the very same
        # enable decisions fixed and store just the mean training effect.
        average = np.stack([features[data.reader == g].mean(axis=0) for g in range(n)])
        state["average"] = np.einsum("gi,gij->gj", average, state["bank"])
        y = np.eye(x.shape[1])[data.y]
        matrix, summary["common"] = select(
            COMMON_GRID,
            lambda l2: logistic(features, y, l2, x),
            lambda m: report(t + softmax(t, axis=1) @ m, target.y),
            name + " common",
        )
        state["common"] = matrix
    return state, summary


def decide(shared, reader, state, *, tighten=True):
    """Run enabled tools only where the bound fails. Return labels and call flags."""
    a = shared + state["bias"][reader]
    pick = a.argmax(axis=1)
    called = np.zeros(len(a), bool)
    active = state["enabled"][reader]
    if active.any():
        pick[active], called[active] = route(
            a[active], reader[active], state["bank"], state["bounds"], tighten=tighten
        )
    return pick, called


def all_scores(shared, reader, state):
    """Full scores for audits and log loss, including tools skipped by the top-label shortcut."""
    a = shared + state["bias"][reader]
    full = always(a, reader, state["bank"])
    active = state["enabled"][reader]
    outputs = {"table": a, "all": full, "enabled": np.where(active[:, None], full, a)}
    if "common" in state:
        common = a + softmax(a, axis=1) @ state["common"]
        outputs["common"] = common
        outputs["gated_common"] = np.where(active[:, None], common, a)
        outputs["constant"] = a + state["average"][reader] * active[:, None]
    return outputs
