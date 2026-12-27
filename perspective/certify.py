"""Certify the winning label before applying a reader's probability-weighted update.

For leader j and rival k the change in their score difference, in k's favor,
is a convex combination of the differences M[i,k] - M[i,j]. Its maximum
is B[j,k]. A strict lead larger than B for each rival preserves the winner.

Optionally, the runner-up gap d gives p[j] >= L = 1/(1 + (K-1)*exp(-d)).
Reserve weight L on row j, then bound the remaining mass by B as before.
This costs one scalar exponential and a row lookup per unresolved query.
Only a specialist call forms the probability vector and matrix product.
"""

from __future__ import annotations

import numpy as np

CHUNK = 2048
FLOAT = np.finfo(np.float64)


def _finite(values, ndim):
    x = np.asarray(values)
    if x.ndim != ndim or min(x.shape) < 1 or x.dtype.kind not in "fiu":
        raise ValueError("Expected nonempty numeric arrays")
    with np.errstate(over="ignore", under="ignore"):
        x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Expected finite values")
    return x


def _bank(bank):
    bank = _finite(bank, 3)
    if bank.shape[1] != bank.shape[2] or bank.shape[1] < 2:
        raise ValueError("Need a square matrix per reader and at least two classes")
    return bank


def make_bounds(bank) -> np.ndarray:
    """Return B[g,j,k] = max_i (M[g,i,k] - M[g,i,j]) for the frozen bank."""
    bank = _bank(bank)
    bounds = np.empty_like(bank)
    with np.errstate(over="ignore"):
        for g, matrix in enumerate(bank):
            for j in range(len(matrix)):
                bounds[g, j] = (matrix - matrix[:, j : j + 1]).max(axis=0)
    if not np.isfinite(bounds).all():
        raise ValueError("Pairwise difference exceeds the float64 range")
    return bounds


def _inputs(biased, readers, bank):
    a, r, m = _finite(biased, 2), np.asarray(readers), _bank(bank)
    if (
        a.shape[1] != m.shape[1]
        or r.shape != (len(a),)
        or r.dtype.kind not in "iu"
        or r.min() < 0
        or r.max() >= len(m)
    ):
        raise ValueError("Misaligned scores, reader indices or specialist matrices")
    return a, r, m


def _batches(readers):
    for g in np.unique(readers):
        rows = np.flatnonzero(readers == g)
        for start in range(0, len(rows), CHUNK):
            yield g, rows[start : start + CHUNK]


def _apply(a, matrix):
    """Use the same vector-matrix reduction for any subset, including one row."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        p = np.exp(a - a.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        # Broadcast one reader matrix. Batch size cannot switch a GEMV into a GEMM.
        result = a + (p[:, None, :] @ matrix)[:, 0]
    if not np.isfinite(result).all():
        raise ValueError("Updated scores exceed the float64 range")
    return result


def always(biased, readers, bank) -> np.ndarray:
    """Return the full score matrix a + softmax(a) @ M for every query."""
    a, readers, bank = _inputs(biased, readers, bank)
    scores = np.empty_like(a)
    for g, rows in _batches(readers):
        scores[rows] = _apply(a[rows], bank[g])
    return scores


def _needed(a, leader, matrix, bound, tighten):
    k = a.shape[1]
    row = np.arange(len(a))
    scale = np.maximum(np.abs(a).max(axis=1), max(1.0, np.abs(matrix).max()))
    # Under normal round-to-nearest float64 arithmetic, the error scale of each
    # length-K reduction is O(K * eps) times the largest operand here (p sums
    # to one). Pad for normalization, both dot products, the final additions
    # and the bound itself. Large common offsets matter even if B is zero.
    guard = (64 * (k + 2) * FLOAT.eps) * scale[:, None]
    extreme = scale > FLOAT.max / 8
    with np.errstate(over="ignore"):
        margin = a[row, leader, None] - a
        margin[row, leader] = np.inf
        upper = bound[leader]
        need = extreme | (margin <= upper + guard).any(axis=1)
    if tighten:
        ix = np.flatnonzero(need & ~extreme)
        if len(ix):
            j = leader[ix]
            gap = margin[ix].min(axis=1, keepdims=True)
            with np.errstate(under="ignore"):
                mass = 1 / (1 + (k - 1) * np.exp(-gap))
                own = matrix[j] - matrix[j, j, None]
                better = upper[ix] + mass * (own - upper[ix])
            need[ix] = (margin[ix] <= better + guard[ix]).any(axis=1)
    return need


def route(biased, readers, bank, bounds, *, tighten=False) -> tuple[np.ndarray, np.ndarray]:
    """Return winning labels and call flags. Supply make_bounds for the same frozen bank.

    The check certifies the top class only. A tie or insufficient numerical
    separation triggers direct scoring unless the bound itself resolves it.
    """
    a, readers, bank = _inputs(biased, readers, bank)
    bounds = _finite(bounds, 3)
    if bounds.shape != bank.shape or not isinstance(tighten, (bool, np.bool_)):
        raise ValueError("Invalid bounds or tightening flag")
    labels = a.argmax(axis=1)
    calls = np.zeros(len(a), dtype=bool)
    for g, rows in _batches(readers):
        required = _needed(a[rows], labels[rows], bank[g], bounds[g], tighten)
        chosen = rows[required]
        if len(chosen):
            calls[chosen] = True
            labels[chosen] = _apply(a[chosen], bank[g]).argmax(axis=1)
    return labels, calls
