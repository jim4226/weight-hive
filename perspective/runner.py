"""Certify top labels after the gap and leader tests, using the three highest scores.

See runner.md for the relaxed probability box and the division-free comparison.
"""

from __future__ import annotations

import numpy as np

from .certify import CHUNK, FLOAT, _batches, _finite
from .margins import Gate


def compile_bank(bank) -> Gate:
    """Take the same read-only float64 snapshot and tables as the existing cascade."""
    return Gate.compile(bank)


def _upper(matrix, j, r, t, k, c, u, tau):
    """Upper bound on the unnormalized excess over tau, one entry per rival.

    The first three weights relative to the leader are exactly 1, c and u.
    Every remaining coefficient maximizes its own term by choosing 0 or u.
    """
    fixed = (matrix[j, k] - matrix[j, j] - tau) + c * (matrix[r, k] - matrix[r, j] - tau)
    if len(matrix) == 2:
        return fixed
    fixed += u * (matrix[t, k] - matrix[t, j] - tau)
    if len(matrix) == 3:
        return fixed

    # Avoid any extra table per reader. The NumPy reference scans the
    # remaining rows in blocks of at most CHUNK rival pairs.
    for start in range(0, len(j), CHUNK):
        sl = slice(start, start + CHUNK)
        idx = np.arange(len(j[sl]))
        tail = matrix.T[k[sl]] - matrix.T[j[sl]] - tau[sl, None]
        tail[idx, j[sl]] = tail[idx, r[sl]] = tail[idx, t[sl]] = 0
        np.maximum(tail, 0, out=tail)
        fixed[sl] += u[sl] * tail.sum(axis=1)
    return fixed


def _needed(gate, a, g):
    """Process enabled rows of a single reader. Input scores include the offsets."""
    n, width = a.shape
    row = np.arange(n)
    j = a.argmax(axis=1)
    scale = np.maximum(np.abs(a).max(axis=1), gate.scale[g])
    guard = (64 * (width + 2) * FLOAT.eps) * scale
    need = scale > FLOAT.max / 8
    with np.errstate(over="ignore"):
        margin = a[row, j, None] - a
        margin[row, j] = np.inf
        rivals = margin <= gate.leader[g, j] + guard[:, None]
        hard = np.flatnonzero(~need & rivals.any(axis=1) & (margin.min(1) <= gate.gap[g, j] + guard))
    if not len(hard):
        return need

    # Successive maxima use the first index in a tie. Advanced indexing
    # copies the unresolved scores, so the caller's input is unchanged.
    remaining = a[hard]
    local = np.arange(len(hard))
    remaining[local, j[hard]] = -np.inf
    r = remaining.argmax(axis=1)
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        c = np.exp(-margin[hard, r])
        if width > 2:
            remaining[local, r] = -np.inf
            t = remaining.argmax(axis=1)
            u = np.exp(-margin[hard, t])
        else:
            t, u = r, np.zeros_like(c)
        q, k = np.nonzero(rivals[hard])
        i = hard[q]
        excess = _upper(gate.bank[g], j[i], r[q], t[q], k, c[q], u[q], margin[i, k] - guard[i])
    # Only a strictly negative upper bound is a certificate.
    need[i[(excess >= 0) | ~np.isfinite(excess)]] = True
    return need


def calls(compiled: Gate, scores, readers, enabled) -> np.ndarray:
    """Return a bool per query indicating whether its specialist must run.

    Scores already contain any table offset. Readers is an integer vector
    per query and enabled is a bool vector per reader. Skipping certifies
    the winning label only. Use full predictions for probability metrics.
    """
    a = _finite(scores, 2)
    ids, active = np.asarray(readers), np.asarray(enabled)
    if (
        not isinstance(compiled, Gate)
        or a.shape[1] != compiled.bank.shape[1]
        or ids.shape != (len(a),)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(compiled.bank)
        or active.shape != (len(compiled.bank),)
        or active.dtype.kind != "b"
    ):
        raise ValueError("Invalid compiled bank, scores, reader assignments or permissions")
    need = np.zeros(len(a), dtype=bool)
    for g, rows in _batches(ids):
        if active[g]:
            need[rows] = _needed(compiled, a[rows], g)
    return need
