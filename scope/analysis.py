"""Paired evaluation. The unit of resampling is one family of four translations."""

from __future__ import annotations

import numpy as np

from .data import LOCALES
from .selection import N_CONTEXTS

DRAWS = 10_000
SEED = 25477


def tally(reference, consider, y, source):
    old, new = reference == y, consider == y
    touched = reference != consider
    return dict(
        correct=int(new.sum()),
        fixed=int((new & ~old).sum()),
        broken=int((old & ~new).sum()),
        wrong_to_wrong=int((touched & ~(old | new)).sum()),
        changed=int(touched.sum()),
        by_language={k: int(new[source == j].sum()) for j, k in enumerate(LOCALES)},
    )


def grouped(family, source):
    ids = np.unique(family)
    if len(ids) * N_CONTEXTS != len(source):
        raise ValueError("Need exactly one observation per language and family")
    order = np.lexsort((source, family)).reshape(len(ids), N_CONTEXTS)
    if not (
        np.array_equal(family[order], np.broadcast_to(ids[:, None], order.shape))
        and np.all(source[order] == np.arange(N_CONTEXTS))
    ):
        raise ValueError("Unbalanced or duplicate language in family")
    return order


def intervals(deltas, draws=DRAWS):
    """Resample paired accuracy differences. A family contributes its mean to every contrast."""
    rows = len(deltas)
    rng = np.random.default_rng(SEED)
    values = np.empty((draws, deltas.shape[1]))
    for first in range(0, draws, 128):
        batch = values[first : first + 128]
        idx = rng.integers(rows, size=(len(batch), rows))
        offsets = rows * np.arange(len(batch))[:, None]
        counts = np.bincount((idx + offsets).ravel(), minlength=rows * len(batch))
        batch[:] = counts.reshape(len(batch), rows) @ deltas / rows
    return np.quantile(values, (0.025, 0.975), axis=0).T


def compare_predictions(pred, y, family, source, flags, draws=DRAWS):
    metrics = {k: tally(pred["start"], v, y, source) for k, v in pred.items()}
    pairs = [
        ("adaptive", m)
        for m in (
            "reuse",
            "start",
            "permanent",
            "always_same",
            "always_blend",
            "specialist",
            "matched_calls",
            "linear_pooled",
            "pooled",
            "adaptive_permanent",
        )
    ] + [
        ("reuse", "map_only"),
        ("reuse", "permanent"),
        ("edit_learned", "edit_base"),
        ("edit_learned", "edit_merge"),
        ("edit_learned", "edit_call"),
        ("edit_learned", "edit_blend"),
        ("edit_learned", "edit_shuffled"),
        ("edit_learned", "edit_no_tools"),
    ]
    diffs = np.stack([(pred[a] == y).astype(float) - (pred[b] == y) for a, b in pairs], axis=1)
    order = grouped(family, source)
    ci = intervals(diffs[order].mean(axis=1), draws)
    comparisons = {}
    for (a, b), (low, high), diff in zip(pairs, ci, diffs.T, strict=True):
        comparisons[f"{a}_minus_{b}"] = dict(
            net=int(diff.sum()),
            fixed=int((diff > 0).sum()),
            broken=int((diff < 0).sum()),
            change=float(diff.mean()),
            low=float(low),
            high=float(high),
        )
    n = len(y)
    accuracy = comparisons["adaptive_minus_reuse"]
    vs_full = comparisons["adaptive_minus_always_blend"]
    count = int(flags["ask"].sum())
    better = accuracy["change"] >= 0.01 and accuracy["low"] > 0
    saving = count <= n / 2 and vs_full["low"] >= -0.005
    return dict(
        cases=n,
        families=len(order),
        draws=draws,
        seed=SEED,
        methods=metrics,
        comparisons=comparisons,
        calls={k: int(v.sum()) for k, v in flags.items()},
        accuracy_goal=bool(better),
        economy_goal=bool(saving),
    )
