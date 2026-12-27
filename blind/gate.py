"""Decide whether to use a candidate edit from the visible prefix alone."""

import math

import numpy as np


COLUMNS = ("lexical", "activation", "coverage", "bigram", "peak", "probe")
SINGLES = ("lexical", "activation", "probe")
RIDGES = {"ridge": 5, "full": 6}
FIXED = ("leave", "write")
CONDITIONAL = ("lexical", "activation", "ridge", "probe", "full")  # Last tie-break.
PENALTIES = (1.0, 10.0, 100.0, 1000.0)


def _array(a, shape):
    a = np.asarray(a)
    if not a.size or a.dtype.kind not in "fiu" or a.shape != shape:
        raise ValueError("Expected aligned, real, nonempty inputs")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite input or parameter")
    return a


def _features(x):
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("Expected a matrix of prefix features")
    return _array(x, (len(x), len(COLUMNS)))


def _score(gain, mask):
    # Every request contributes. Leaving the model alone earns zero.
    return dict(gain=math.fsum(gain[mask]) / len(gain), calls=int(mask.sum()))


def _rank(score):
    return score["gain"], -score["calls"]


def _calls(x, threshold):
    if isinstance(threshold, str):
        if threshold not in ("never", "always"):
            raise ValueError("Unknown threshold")
        return np.full(len(x), threshold == "always", dtype=bool)
    return x >= _array(threshold, ())


def _threshold(x, gain):
    # Tied scores stay together. The minimum observed score would duplicate
    # the all-write training decision, represented explicitly by "always".
    candidates = ["never", *np.unique(x)[1:].tolist(), "always"]
    return max(candidates, key=lambda t: _rank(_score(gain, _calls(x, t))))


def _ridge(x, gain, penalty):
    fixed = np.all(x == x[0], axis=0)
    center = np.where(fixed, x[0], x.mean(0))
    scale = np.where(fixed, 1.0, x.std(0))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid feature scales")
    z = np.column_stack(((x - center) / scale, np.ones(len(x))))
    reg = np.full(z.shape[1], penalty)
    reg[-1] = 0.0  # Unpenalized intercept.
    w = _array(np.linalg.solve(z.T @ z + np.diag(reg), z.T @ gain), reg.shape)
    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        weights=w[:-1].tolist(),
        intercept=float(w[-1]),
    )


def _positive(model, x):
    d = x.shape[1]
    mean, scale, w = (_array(model[k], (d,)) for k in ("center", "scale", "weights"))
    bias = _array(model["intercept"], ())
    if np.any(scale <= 0):
        raise ValueError("Expected positive feature scales")
    value = ((x - mean) / scale * w).sum(axis=1) + bias
    return _array(value, (len(x),)) > 0


def _fixed(n):
    return dict(leave=np.zeros(n, dtype=bool), write=np.ones(n, dtype=bool))


def predict(model, x):
    """One independent boolean decision per request. True applies the same edit."""
    x = _features(x)
    masks = _fixed(len(x))
    try:
        for name in SINGLES:
            masks[name] = _calls(x[:, COLUMNS.index(name)], model["thresholds"][name])
        for name, width in RIDGES.items():
            masks[name] = _positive(model[name], x[:, :width])
        if model["chosen"] not in CONDITIONAL:
            raise ValueError("Expected a conditional rule")
        masks["chosen"] = masks[model["chosen"]].copy()
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Missing selector parameters") from exc
    return masks


def fit(x, gain, groups):
    """Compare held-out savings by whole pair, then refit each rule on development.

    Each pair supplies four requests. Within each training fold choose the
    best cutoff for each single signal. For each ridge width compare all
    penalties by their pooled out-of-fold gains. Break exact ties by fewer
    writes, then higher penalty or the predeclared conditional order.
    """
    x = _features(x)
    n = len(x)
    gain = _array(gain, (n,))
    groups = np.asarray(groups)
    if groups.shape != (n,) or groups.dtype.kind not in "iu":
        raise ValueError("Supply one integer pair identifier per request")
    ids, rank, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if not 4 <= len(ids) <= 32 or np.any(sizes != 4):
        raise ValueError("Expected 4 to 32 development pairs of four requests each")
    fold = rank % 4
    splits = [(fold != i, fold == i) for i in range(4)]
    cv = {k: _score(gain, mask) for k, mask in _fixed(n).items()}
    thresholds = {}
    oof = np.empty(n, dtype=bool)
    for name in SINGLES:
        values = x[:, COLUMNS.index(name)]
        for train, valid in splits:
            cutoff = _threshold(values[train], gain[train])
            oof[valid] = _calls(values[valid], cutoff)
        cv[name] = _score(gain, oof)
        thresholds[name] = _threshold(values, gain)

    grid, penalties, states = {}, {}, {}
    for name, width in RIDGES.items():
        data = x[:, :width]
        grid[name] = []
        for p in PENALTIES:
            for train, valid in splits:
                state = _ridge(data[train], gain[train], p)
                oof[valid] = _positive(state, data[valid])
            grid[name].append(dict(penalty=p, **_score(gain, oof)))
        best = max(grid[name], key=lambda row: (*_rank(row), row["penalty"]))
        penalties[name] = best["penalty"]
        cv[name] = dict(gain=best["gain"], calls=best["calls"])
        states[name] = _ridge(data, gain, penalties[name])

    chosen = max(CONDITIONAL, key=lambda k: _rank(cv[k]))
    fixed = max(FIXED, key=lambda k: _rank(cv[k]))
    model = dict(
        chosen=chosen,
        fixed=fixed,
        cv=cv,
        grid=grid,
        thresholds=thresholds,
        penalties=penalties,
        **states,
    )
    masks = predict(model, x)
    model["diagnostics"] = dict(
        rows=n,
        groups=len(ids),
        fold_rows=np.bincount(fold).tolist(),
        refit={k: _score(gain, masks[k]) for k in cv},
    )
    return model
