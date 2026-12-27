"""Compute leader-aware bounds for a probability-weighted score update.

The score of class k is a[k] + softmax(a) @ M[:,k]. A certificate reuses
the original winner. It does not reproduce the full probability vector.
See margins.md for the two cheap tests, proof and numerical assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .certify import FLOAT, _apply, _bank, _batches, _finite

STRATEGIES = ("leader", "gap", "cascade")


def prefixes(matrix, j):
    """v[j,k] and sorted prefix sums of v[i,k] over i != j, with v[i,k]=M[i,k]-M[i,j]."""
    matrix = _finite(matrix, 2)
    k = len(matrix)
    if (
        k != matrix.shape[1]
        or k < 2
        or not 0 <= j < k
        or np.abs(matrix).max() > FLOAT.max / (8 * k)
    ):
        raise ValueError("Invalid class index, shape or scale for safe precomputation")
    v = matrix - matrix[:, j, None]
    sorted_rows = np.sort(np.delete(v, j, axis=0), axis=0)[::-1]
    sums = np.zeros_like(matrix)
    np.cumsum(sorted_rows, axis=0, out=sums[1:])
    return v[j], sums


def envelope(leading, sums, gap):
    """Worst rival gain when all nonleading scores trail by at least gap."""
    if not np.isfinite(gap) or gap < 0:
        raise ValueError("Invalid gap")
    with np.errstate(under="ignore"):
        limit = np.exp(-gap)
        weight = 1 + limit * np.arange(len(sums))[:, None]
        return ((leading + limit * sums) / weight).max(axis=0)


def compile_matrix(matrix):
    """Build one K by K table and a separate K-vector. Either works on its own."""
    matrix = _bank(np.asarray(matrix)[None])[0]
    k = len(matrix)
    leader, gap = np.empty_like(matrix), np.empty(k)
    for j in range(k):
        self_row, sums = prefixes(matrix, j)
        leader[j] = envelope(self_row, sums, 0)
        # The j-versus-j entry is identically zero. All gains decrease (weakly)
        # as the separation grows. Keep the safe upper endpoint of the crossing.
        lo, hi = 0.0, float(leader[j].max())
        for _ in range(48):
            mid = lo + (hi - lo) * 0.5
            if envelope(self_row, sums, mid).max() > mid:
                lo = mid
            else:
                hi = mid
        gap[j] = hi
    return leader, gap


@dataclass(frozen=True)
class Gate:
    """Immutable snapshot of a specialist bank, with a bound for each candidate winner."""

    bank: np.ndarray
    leader: np.ndarray
    gap: np.ndarray
    scale: np.ndarray

    @classmethod
    def compile(cls, bank):
        snapshot = _bank(bank).copy()
        tables, gaps = zip(*(compile_matrix(m) for m in snapshot))
        result = cls(
            snapshot,
            np.stack(tables),
            np.stack(gaps),
            np.maximum(1.0, np.abs(snapshot).max(axis=(1, 2))),
        )
        for value in vars(result).values():
            value.flags.writeable = False
        return result

    def needed(self, a, j, g, mode):
        """One reader's K-vectors and leaders, already validated."""
        k = a.shape[1]
        scale = np.maximum(np.abs(a).max(axis=1), self.scale[g])
        factor = 64 * (k + 2) * FLOAT.eps
        guard = factor * scale
        extreme = scale > FLOAT.max / 8
        with np.errstate(over="ignore"):
            diff = a[np.arange(len(j)), j, None] - a
            diff[np.arange(len(j)), j] = np.inf
            if mode == "gap":
                need = diff.min(1) <= self.gap[g, j] + guard
            else:
                need = np.any(diff <= self.leader[g, j] + guard[:, None], axis=1)
                if mode == "cascade":
                    need &= diff.min(1) <= self.gap[g, j] + guard
        return need | extreme

    def predict(self, a, readers, *, mode="leader"):
        """Return top labels and a mask of actual full products. Use after any offsets."""
        a = _finite(a, 2)
        r = np.asarray(readers)
        if (
            mode not in STRATEGIES
            or a.shape[1] != self.bank.shape[1]
            or r.shape != (len(a),)
            or r.dtype.kind not in "iu"
            or r.min() < 0
            or r.max() >= len(self.bank)
        ):
            raise ValueError("Invalid strategy, reader assignments or classes")
        pick = a.argmax(axis=1)
        called = np.zeros(len(pick), bool)
        for g, rows in _batches(r):
            chosen = rows[self.needed(a[rows], pick[rows], g, mode)]
            if len(chosen):
                pick[chosen] = _apply(a[chosen], self.bank[g]).argmax(axis=1)
                called[chosen] = True
        return pick, called
