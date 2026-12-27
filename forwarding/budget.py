"""Find the largest observed disagreement, then call from shared scores alone."""

from __future__ import annotations

import numpy as np

from scope.edits import Head, finite_2d
from scope.gate import ask_tools, combine
from scope.selection import top_margin


def calibrate(gaps, primary, alternative):
    """No gold labels enter the decision. A future disagreement can still exceed the maximum."""
    gap = np.asarray(gaps, dtype=float)
    a, b = np.asarray(primary), np.asarray(alternative)
    if (
        gap.ndim != 1
        or not len(gap)
        or a.shape != gap.shape
        or b.shape != gap.shape
        or a.dtype.kind not in "iu"
        or b.dtype.kind not in "iu"
        or np.any(gap < 0)
        or not np.all(np.isfinite(gap))
    ):
        raise ValueError("Expected nonnegative margins and two predictions per request")
    changed = a != b
    threshold = float(np.max(gap[changed])) if changed.any() else None
    return dict(
        rows=len(gap),
        changes=int(changed.sum()),
        threshold=threshold,
        calls=int((gap <= threshold).sum()) if threshold is not None else 0,
    )


def ask_at(gaps, cutoff):
    gaps = np.asarray(gaps, dtype=float)
    if gaps.ndim != 1 or not len(gaps) or not np.isfinite(gaps).all() or (gaps < 0).any():
        raise ValueError("Invalid margin")
    if cutoff is None:
        return np.zeros(len(gaps), dtype=bool)
    if cutoff < 0 or not np.isfinite(cutoff):
        raise ValueError("Invalid cutoff")
    return gaps <= cutoff


def fold(shared, experts, weight):
    """An all-call linear blend can be precomputed for a known language."""
    if not 0 <= weight <= 1 or not experts:
        raise ValueError("Expected a blend coefficient and at least one expert")
    combined = []
    for tool in experts:
        if tool.w.shape != shared.w.shape or tool.bias.shape != shared.bias.shape:
            raise ValueError("Incompatible weight shapes")
        combined.append(
            Head(
                (1 - weight) * shared.w + weight * tool.w,
                (1 - weight) * shared.bias + weight * tool.bias,
            )
        )
    return tuple(combined)


def selective(shared, features, region, tools, weight, cutoff):
    """The only call to a tool happens after the mask is final."""
    shared = finite_2d(shared)
    ask = ask_at(top_margin(shared), cutoff)
    return combine(shared, ask_tools(tools, features, region, ask), weight, ask), ask


def shuffle_within(mask, source, seed):
    """Match the number called in every locale."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(mask)
    for k in np.unique(source):
        region = source == k
        out[region] = rng.permutation(mask[region])
    return out


def comparison(pred, truth, group, pairs, seed=27801, draws=10000):
    """Paired percentile intervals by family. All families must have the same number of rows."""
    ids, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    if (
        len(ids) < 2
        or np.ptp(counts)
        or len(truth) != len(group)
        or np.ndim(truth) != 1
        or not pairs
        or draws < 1
    ):
        raise ValueError("Expected balanced data and at least two independent units")
    truth = np.asarray(truth)
    labels = {}
    for k, arr in pred.items():
        if np.shape(arr) != truth.shape:
            raise ValueError("Unpaired predictions")
        labels[k] = (arr == truth).astype(np.int8)
    change = np.array([labels[a] - labels[b] for a, b in pairs]).T
    by_id = np.zeros((len(ids), len(pairs)), dtype=float)
    np.add.at(by_id, inverse, change)
    by_id /= counts[:, None]
    rng = np.random.default_rng(seed)
    stats = np.empty((draws, len(pairs)))
    n = len(ids)
    for j in range(0, draws, 96):
        part = stats[j : j + 96]
        index = rng.integers(n, size=(len(part), n))
        hits = np.bincount(
            (index + n * np.arange(len(part))[:, None]).ravel(), minlength=len(part) * n
        )
        part[:] = hits.reshape(len(part), n) @ by_id / n
    ci = np.quantile(stats, [0.025, 0.975], axis=0).T
    result = {}
    for (a, b), d, (lo, hi) in zip(pairs, change.T, ci, strict=True):
        result[a + "_minus_" + b] = dict(
            fixed=int((d > 0).sum()),
            broken=int((d < 0).sum()),
            net=int(d.sum()),
            change=float(d.mean()),
            low=float(lo),
            high=float(hi),
            disagree=int((pred[a] != pred[b]).sum()),
        )
    return result
