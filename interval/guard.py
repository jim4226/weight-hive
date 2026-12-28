"""Skip a full specialist product only if every challenger is ruled out."""

from __future__ import annotations

import numpy as np
from perspective.margins import Gate

STEPS = 32
TAIL = 24
TABLE = np.exp(-np.arange(STEPS * TAIL + 1, dtype=np.float64) / STEPS)
TABLE.flags.writeable = False
SLACK = 1e-10
LIMIT = 1e100


def weights(gaps, *, tight):
    """Enclose exp(-gap) for nonnegative scores relative to the leading class."""
    gaps = np.asarray(gaps, dtype=float)
    if not np.isfinite(gaps).all() or (gaps < 0).any():
        raise ValueError("Expected finite nonnegative gaps")
    valid = gaps < TAIL
    bins = (np.minimum(gaps, TAIL) * STEPS).astype(np.int64)
    left = TABLE[bins]
    if tight:
        r = np.where(valid, gaps - bins / STEPS, 0.0)
        cubic = left * (1 - r + 0.5 * r * r - r * r * r / 6)
        floor = TABLE[np.minimum(bins + 1, len(TABLE) - 1)]
        lo = np.where(valid, np.maximum(cubic, floor), 0.0)
        hi = cubic + left * r * r * r * r / 24
    else:
        lo = np.where(valid, TABLE[np.minimum(bins + 1, len(TABLE) - 1)], 0.0)
        hi = left
    return np.where(gaps == 0, 1.0, lo), hi


def _needed(gate, g, a, tight):
    n, k = a.shape
    j = a.argmax(1)
    scale = np.maximum(np.max(np.abs(a), axis=1), gate.scale[g])
    bad = scale > LIMIT
    safe = np.flatnonzero(~bad)
    counts = np.zeros(n, dtype=np.int64)
    needed = bad.copy()
    if not len(safe):
        return needed, counts
    delta = a[safe, j[safe], None] - a[safe]
    slack = SLACK * scale[safe]
    possible = delta <= gate.leader[g, j[safe]] + slack[:, None]
    possible[np.arange(len(safe)), j[safe]] = False
    # The scalar gap screen and the leader table are identical to the native path.
    second = np.partition(delta, 1, axis=1)[:, 1]
    hard = np.flatnonzero(possible.any(1) & (second <= gate.gap[g, j[safe]] + slack))
    if not len(hard):
        return needed, counts
    lo, hi = weights(delta[hard], tight=tight)
    p, rivals = np.nonzero(possible[hard])
    rows = hard[p]
    owners = safe[rows]
    matrix = gate.bank[g].T
    # Evaluate every pair, including later rivals that the native loop could skip.
    # Count only the prefix through the first unresolved challenger in native order.
    upper = np.empty(len(p))
    for start in range(0, len(p), 2048):
        sl = slice(start, start + 2048)
        b = matrix[rivals[sl]] - matrix[j[owners[sl]]]
        b -= (delta[rows[sl], rivals[sl]] - slack[rows[sl]])[:, None]
        upper[sl] = (b * np.where(b > 0, hi[p[sl]], lo[p[sl]])).sum(1)
    fail = ~(upper < 0)
    needed[owners[fail]] = True
    starts = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1]])
    ends = np.r_[starts[1:], len(owners)]
    stops = np.minimum.reduceat(np.where(fail, np.arange(1, len(owners) + 1), len(owners)), starts)
    counts[owners[starts]] = np.minimum(stops, ends) - starts
    return needed, counts


def calls(gate, scores, keys, enabled, *, tight=True):
    """Return full-call flags and counts of preceding partial column comparisons.

    Scores already include the offset. Compile once with Gate.compile(bank).
    The result certifies only the top class, never the returned probabilities.
    """
    a, ids, enabled = np.asarray(scores), np.asarray(keys), np.asarray(enabled)
    if (
        not isinstance(gate, Gate)
        or a.ndim != 2
        or len(a) == 0
        or a.dtype.kind not in "fiu"
        or a.shape[1] != gate.bank.shape[1]
        or ids.shape != (len(a),)
        or ids.dtype.kind not in "iu"
        or (ids < 0).any()
        or (ids >= len(gate.bank)).any()
        or enabled.shape != (len(gate.bank),)
        or enabled.dtype.kind != "b"
        or type(tight) is not bool
    ):
        raise ValueError("Invalid scores, specialist assignments or permissions")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite scores")
    full = np.zeros(len(a), bool)
    pairs = np.zeros(len(a), dtype=np.int64)
    for g in np.flatnonzero(enabled):
        rows = np.flatnonzero(ids == g)
        if len(rows):
            full[rows], pairs[rows] = _needed(gate, g, a[rows], tight)
    return full, pairs


def predict(gate, scores, keys, enabled, *, tight=True):
    """Execute the selective route on the requested subset only."""
    full, pairs = calls(gate, scores, keys, enabled, tight=tight)
    a = np.asarray(scores, dtype=np.float64)
    labels = a.argmax(1)
    if full.any():
        from perspective.certify import always

        labels[full] = always(a[full], np.asarray(keys)[full], gate.bank).argmax(1)
    return labels, full, pairs
