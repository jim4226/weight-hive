"""Detect banking requests from two activation blocks with an intercept and one ridge fit."""

import math

import numpy as np

from scope.edits import ridge


PENALTY = 0.1


def _array(values):
    x = np.asarray(values)
    if x.dtype.kind not in "fiu" or not x.size:
        raise ValueError("Expected nonempty real data")
    return x


def _design(*groups):
    """Normalize each block separately in a new float64 buffer, leaving inputs untouched."""
    pairs = []
    for raw in groups:
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise ValueError("Expected a residual and an MLP input matrix")
        r, z = map(_array, raw)
        if r.ndim != 2 or z.ndim != 2 or len(r) != len(z):
            raise ValueError("Expected paired activation rows")
        pairs.append((r, z))

    d, m = (block.shape[1] for block in pairs[0])
    x = np.empty((sum(len(r) for r, _ in pairs), d + m), dtype=np.float64)
    start = 0
    for r, z in pairs:
        if (r.shape[1], z.shape[1]) != (d, m):
            raise ValueError("Inconsistent activation widths")
        rows = x[start : start + len(r)]
        rows[:, :d], rows[:, d:] = r, z
        for block in (rows[:, :d], rows[:, d:]):
            # Divide by a common row scale first to avoid overflow or underflow in the norm.
            scale = np.max(np.abs(block), axis=1)
            if not np.isfinite(scale).all() or np.any(scale == 0):
                raise ValueError("Each activation block needs finite nonzero rows")
            block /= scale[:, None]
            block /= np.sqrt(np.einsum("ij,ij->i", block, block))[:, None]
        start += len(r)
    x /= math.sqrt(2)
    return x, d


def fit(positive, negative, prose):
    """Minimize summed squared error plus 0.1 times the squared weight norm.

    Banking rows get +1. Assistant and prose rows get -1. Centering removes the
    intercept from the penalty. Each row has equal weight regardless of source.
    """
    x, d = _design(positive, negative, prose)
    y = np.full(len(x), -1.0)
    y[: len(positive[0])] = 1.0
    center, mean = x.mean(axis=0), y.mean()
    x -= center
    weights = ridge(x, (y - mean)[:, None], PENALTY)[:, 0]
    intercept = np.asarray(mean - center @ weights)
    return dict(residual=weights[:d].copy(), z=weights[d:].copy(), intercept=intercept)


def score(state, raw):
    """Return one float64 score per row. Larger scores favor banking."""
    x, d = _design(raw)
    try:
        r, z, bias = (_array(state[k]) for k in ("residual", "z", "intercept"))
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Missing router parameters") from error
    if r.shape != (d,) or z.shape != (x.shape[1] - d,) or bias.ndim != 0:
        raise ValueError("Incompatible router dimensions")
    weights = np.concatenate((r, z), dtype=np.float64)
    if not np.isfinite(weights).all() or not np.isfinite(bias):
        raise ValueError("Nonfinite router parameters")
    result = x @ weights + float(bias)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite router scores")
    return result


def threshold(negative_validation_scores):
    """Smallest float64 cutoff for score >= cutoff with at most 1% assistant calls.

    Excluding the first disallowed score excludes every tie there. No banking
    scores or prose scores are needed to maximize coverage under this constraint.
    """
    s = _array(negative_validation_scores).astype(np.float64, copy=False)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("Expected finite assistant validation scores")
    index = len(s) - 1 - len(s) // 100
    return math.nextafter(float(np.partition(s, index)[index]), math.inf)
