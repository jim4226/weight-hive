"""Choose a placement of four equal-strength updates using enrollment losses only."""

from __future__ import annotations

import numpy as np

N = 4
FULL = (1 << N) - 1
BITS = (1, 2, 4, 8)
MASKS = tuple(range(-1, FULL + 1))


def _integer(value, low, high):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not low <= int(value) <= high
    ):
        raise ValueError(f"Expected an integer from {low} through {high}")
    return int(value)


def masks_of_size(size):
    """Return every placement with this many writes, excluding the unchanged control."""
    size = _integer(size, 0, N)
    return tuple(m for m in range(FULL + 1) if m.bit_count() == size)


def _finite(values):
    a = np.asarray(values)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Expected finite real values")
    return a.astype(np.float64, copy=False)


def routes(similarity, cutoff, hide=None):
    """Pick one available update per prefix, or zero. A tie favors the lowest ID.

    Pass one hidden ID per validation request to simulate an unfamiliar document.
    Anonymous evaluation requests need no document IDs.
    """
    scores = _finite(similarity)
    threshold = _finite(cutoff)
    if scores.ndim != 2 or scores.shape[1] != N or not len(scores) or threshold.ndim:
        raise ValueError("Expected a nonempty four-column similarity matrix and a scalar cutoff")
    rows = np.arange(len(scores))
    if hide is not None:
        ids = np.asarray(hide)
        if (
            ids.shape != rows.shape
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= N)
        ):
            raise ValueError("Expected one hidden update ID per request")
        scores = scores.copy()
        scores[rows, ids] = -np.inf
    winner = scores.argmax(axis=1)
    return np.where(scores[rows, winner] >= threshold, 1 << winner, 0).astype(np.int64)


def _bits(routed):
    r = np.asarray(routed)
    if r.ndim != 1 or r.dtype.kind not in "iu" or not np.isin(r, (0, *BITS)).all():
        raise ValueError("Expected one routed bit or zero per request")
    return r.astype(np.int64, copy=False)


def effective(mask, routed):
    """Union the shared writes and selected bit. Mask -1 disables both paths."""
    mask = _integer(mask, -1, FULL)
    r = _bits(routed)
    return np.zeros_like(r) if mask == -1 else mask | r


def true_calls(mask, routed):
    """A hit on an already shared update makes no additional specialist call."""
    mask = _integer(mask, -1, FULL)
    r = _bits(routed)
    return (r != 0) & ((r & mask) == 0)


def validation(loss, similarity, cutoff):
    """Choose by a 2:1 mixture of known and simulated-unfamiliar request losses.

    loss[j, t] is the suffix loss for enrollment request j with exactly the
    update bits in t applied. Each list of scores is indexed by mask + 1.
    """
    loss = _finite(loss)
    if loss.shape != (N, FULL + 1) or (loss < 0).any():
        raise ValueError("Expected four nonnegative losses for each of 16 update subsets")
    rows = np.arange(N)
    known = routes(similarity, cutoff)
    hidden = routes(similarity, cutoff, hide=rows)
    available = FULL ^ (1 << rows)
    known_scores, hidden_scores, scores = [], [], []
    for mask in MASKS:
        seen = effective(mask, known)
        # Hiding a source must remove it even when its proposed placement is shared.
        unseen = effective(mask, hidden) & available
        a = float(loss[rows, seen].mean())
        b = float(loss[rows, unseen].mean())
        known_scores.append(a)
        hidden_scores.append(b)
        scores.append((2 * a + b) / 3)
    if not np.isfinite(scores).all():
        raise ValueError("Validation mean exceeded the float64 range")

    def rank(mask):
        return scores[mask + 1], max(mask, 0).bit_count(), mask

    return dict(
        scores=scores,
        known_scores=known_scores,
        hidden_scores=hidden_scores,
        chosen=min(MASKS, key=rank),
        simple=min((-1, 0, FULL), key=rank),
        known_routes=known.tolist(),
        hidden_routes=hidden.tolist(),
    )
