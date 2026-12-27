"""Null the sampled input directions while retaining supervised score changes."""

from __future__ import annotations
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scope.edits import finite_2d

DRAWS, SEED = 10_000, 343921


def protect_inputs(x, samples, desired, penalty=0.01):
    """Minimize ||X(U−T)||² + penalty ||U−T||² with samples @ U = 0."""
    x, g, t = map(finite_2d, (x, samples, desired))
    if not (
        x.shape[1] == g.shape[1] == len(t)
        and len(g) < len(t)
        and np.isfinite(penalty)
        and penalty > 0
    ):
        raise ValueError("Invalid width, constraint count or regularization")
    # Row scaling of an equality constraint does not change the solution.
    norm = np.linalg.norm(g, axis=1, keepdims=True)
    if not (norm > 0).all():
        raise ValueError("Zero constraint row")
    a = g / norm
    d = x.T @ x
    d.flat[:: len(d) + 1] += penalty
    v = cho_solve(cho_factor(d, lower=True), a.T)
    h = a @ v
    multipliers = cho_solve(cho_factor((h + h.T) / 2, lower=True), a @ t)
    delta = v @ multipliers
    updated = t - delta
    change = np.linalg.norm(x @ delta) / max(float(np.linalg.norm(x @ t)), 1e-15)
    err = np.max(np.abs(g @ updated))
    res = d @ delta - a.T @ multipliers
    kkt = float(np.max(np.abs(res))) / max(1.0, float(np.max(np.abs(a.T @ multipliers))))
    if not np.isfinite(updated).all() or not (0 <= err < 1e-7 and 0 <= kkt < 1e-7):
        raise ArithmeticError("Input suppression failed the feasibility or stationarity check")
    return updated, dict(
        equality_max=float(err),
        stationarity_max=kkt,
        train_relative_change=float(change),
        penalty=penalty,
    )


def metric(*matrices):
    """Equal weight for each source after independent trace scaling."""
    terms = []
    for h in matrices:
        h = finite_2d(h)
        if (
            h.shape[1] != len(h)
            or h.trace() <= 0
            or not np.allclose(h, h.T)
            or (terms and terms[0].shape != h.shape)
        ):
            raise ValueError("Expected matching gradient covariance matrices")
        terms.append(h / np.diag(h).mean())
    if not terms:
        raise ValueError("Need at least one calibration source")
    return sum(terms) / len(terms) + 0.25 * np.eye(len(terms[0]))


def intervals(columns, groups, *, draws=DRAWS):
    """Resample blocks together and recompute the row-weighted mean in each draw."""
    if not columns or draws < 2:
        raise ValueError("Empty comparison")
    idx = np.asarray(groups)
    raw = np.column_stack(list(columns.values()))
    if idx.ndim != 1 or len(idx) != len(raw) or len(idx) < 2 or not np.isfinite(raw).all():
        raise ValueError("Mismatched sample groups")
    _, dense = np.unique(idx, return_inverse=True)
    sizes = np.bincount(dense)
    if len(sizes) < 2:
        raise ValueError("At least two clusters required")
    sums = np.zeros((len(sizes), raw.shape[1]))
    np.add.at(sums, dense, raw)
    rng = np.random.default_rng(SEED)
    sample = np.empty((draws, len(columns)))
    for start in range(0, draws, 100):
        size = min(draws - start, 100)
        pick = rng.integers(len(sizes), size=(size, len(sizes)))
        pick += np.arange(size)[:, None] * len(sizes)
        weights = np.bincount(pick.ravel(), minlength=pick.size).reshape(pick.shape).astype(float)
        sample[start : start + size] = (weights @ sums) / (weights @ sizes[:, None])
    ci = np.quantile(sample, [0.025, 0.975], axis=0)
    return {
        key: dict(change=float(raw[:, i].mean()), low=float(ci[0, i]), high=float(ci[1, i]))
        for i, key in enumerate(columns)
    }


def language_summary(out, truth, calls):
    baseline = out["original"]
    changes = {}
    report = {}
    for k, measured in out.items():
        report[k] = dict(
            hits=int((measured["top"] == truth).sum()),
            top_changes=int((measured["top"] != baseline["top"]).sum()),
            mean_kl=float(measured["kl"].mean()),
            max_kl=float(measured["kl"].max()),
            mean_loss=float(measured["loss"].mean()),
            calls=0 if k == "original" else int(calls[k].sum()),
        )
        changes[k + "_loss"] = measured["loss"] - baseline["loss"]
        changes[k + "_divergence"] = measured["kl"] - out["earlier"]["kl"]
    return dict(
        rows=len(truth), methods=report, intervals=intervals(changes, np.arange(len(truth)))
    )


def goals(prose, bank, old):
    result = {}
    for name in ("mixed", "both", "call", "combined"):
        result[name] = dict(
            drift=bool(
                prose["methods"][name]["mean_kl"] <= 0.1 * prose["methods"]["earlier"]["mean_kl"]
                and prose["intervals"][name + "_divergence"]["high"] < 0
            ),
            loss=bool(prose["intervals"][name + "_loss"]["change"] <= 0.01),
            bank=bool(
                bank["methods"][name]["correct"] + 0.005 * bank["rows"]
                >= bank["methods"]["earlier"]["correct"]
            ),
            registered=all(old["methods"][name][key] == 0 for key in ("pooled", "routed")),
        )
        result[name]["passed"] = all(result[name].values())
    return result
