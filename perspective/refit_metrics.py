"""Aggregate paired outcomes. No individual scores, identities or labels leave this module."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.special import softmax

from . import model, outcomes

CONTRASTS = (
    ("enabled", "table"),
    ("enabled", "hard"),
    ("all", "hard_all"),
    ("all", "table"),
    ("hard", "table"),
    ("hard_all", "table"),
    ("enabled", "all"),
    ("enabled", "common"),
    ("enabled", "gated_common"),
    ("enabled", "constant"),
    ("enabled", "wrong_reader"),
    ("enabled", "original"),
    ("enabled", "previous"),
    ("table", "original"),
    ("table", "blind"),
    ("direct", "original"),
    ("direct_all", "original"),
    ("enabled", "direct"),
)
ASSIGN = ("blind", "table", "hard", "enabled")


def calibration(scores, y):
    p = softmax(scores, axis=1)
    confidence = p.max(axis=1)
    bucket = np.minimum((10 * confidence).astype(int), 9)
    n = np.bincount(bucket, minlength=10)
    hits = np.bincount(bucket[scores.argmax(1) == y], minlength=10)
    total = np.bincount(bucket, weights=confidence, minlength=10)
    p[np.arange(len(y)), y] -= 1
    return dict(
        brier=float(np.square(p).sum(axis=1).mean()),
        ece=float(np.abs(hits - total).sum() / len(y)),
        bins=[[int(n[i]), int(hits[i]), float(total[i])] for i in range(10)],
    )


def discordant(ratings, sizes):
    """Return the two judgment indices for each unordered disagreement."""
    if not np.array_equal(ratings.row, np.repeat(np.arange(len(sizes)), sizes)):
        raise ValueError("Expected contiguous judgments per comment")
    pairs = []
    start = 0
    for size in sizes:
        pairs.extend(
            (i, j)
            for i, j in combinations(range(start, start + size), 2)
            if ratings.y[i] != ratings.y[j]
        )
        start += size
    if not pairs:
        raise ValueError("No disagreeing judgments")
    return np.asarray(pairs).T


def credit(scores, y, i, j):
    """Twice assignment credit. Each reader's log normalizer cancels."""
    margin = (scores[i, y[i]] - scores[j, y[i]]) - (scores[i, y[j]] - scores[j, y[j]])
    return np.where(margin > 1e-10, 2, np.where(margin < -1e-10, 0, 1))


def intervals(sums, denominators, draws):
    """Resample whole comments once for all metrics, including comments with no pairs."""
    n = len(sums)
    if n == 0 or draws < 2 or sums.shape != denominators.shape:
        raise ValueError("Invalid bootstrap inputs")
    rng = np.random.default_rng(outcomes.SEED)
    samples = np.empty((draws, sums.shape[1]))
    for start in range(0, draws, 96):
        m = min(draws - start, 96)
        ids = rng.integers(n, size=(m, n)) + n * np.arange(m)[:, None]
        freq = np.bincount(ids.ravel(), minlength=m * n).reshape(m, n).astype(float)
        denom = freq @ denominators
        if np.any(denom <= 0):
            raise ValueError("Sample contains no eligible comparisons")
        samples[start : start + m] = (freq @ sums) / denom
    return np.quantile(samples, [0.025, 0.975], axis=0)


def summarize(scores, target, *, draws=outcomes.DRAWS):
    n, y = len(target), target.y
    sizes = np.bincount(target.row, minlength=len(target.votes))
    if (
        set(scores) != {name for pair in CONTRASTS for name in pair}
        or (sizes < 2).any()
        or any(
            v.shape != (n, target.votes.shape[1]) or not np.isfinite(v).all()
            for v in scores.values()
        )
    ):
        raise ValueError("Expected complete paired predictions")
    methods, correct, losses = {}, {}, {}
    for name, s in scores.items():
        valid = s.argmax(1) == y
        correct[name] = valid.astype(int)
        losses[name] = model.row_loss(s, y)
        methods[name] = dict(
            correct=int(valid.sum()),
            accuracy=float(valid.mean()),
            loss=float(losses[name].mean()),
            **calibration(s, y),
        )

    totals, weights, records = [], [], []

    def contrast(value, size):
        result = dict(change=float(value.sum() / size.sum()))
        totals.append(value)
        weights.append(size)
        records.append(result)
        return result

    comparisons = {}
    for a, b in CONTRASTS:
        diff = correct[a] - correct[b]
        net = outcomes.count_by(diff, target.row, len(sizes))
        groups = Counter(zip(sizes.tolist(), net.tolist()))
        loss = np.bincount(target.row, weights=losses[a] - losses[b])
        comparisons[a + "_minus_" + b] = dict(
            fixed=int((diff > 0).sum()),
            broken=int((diff < 0).sum()),
            groups=[[s, d, count] for (s, d), count in sorted(groups.items())],
            accuracy=contrast(net, sizes),
            loss=contrast(loss, sizes),
        )

    i, j = discordant(target, sizes)
    pair_sizes = np.bincount(target.row[i], minlength=len(sizes))
    assignment = dict(
        pairs=len(i), comments=int((pair_sizes > 0).sum()), methods={}, comparisons={}
    )
    units = {}
    for name in ASSIGN:
        value = units[name] = credit(scores[name], y, i, j)
        assignment["methods"][name] = dict(
            correct=int((value == 2).sum()),
            ties=int((value == 1).sum()),
            accuracy=float(value.mean() / 2),
        )
    for other in ("table", "hard"):
        delta = (units["enabled"] - units[other]) / 2
        net = np.bincount(target.row[i], weights=delta, minlength=len(sizes))
        assignment["comparisons"]["enabled_minus_" + other] = contrast(net, pair_sizes)

    bounds = intervals(np.column_stack(totals), np.column_stack(weights), draws)
    for rec, (low, high) in zip(records, bounds.T):
        rec.update(low=float(low), high=float(high))
    primary = comparisons["enabled_minus_table"]["accuracy"]
    passed = primary["change"] >= 0.0025 and primary["low"] > 0
    return dict(
        reused_test=True,
        comments=len(sizes),
        rows=n,
        draws=draws,
        seed=outcomes.SEED,
        methods=methods,
        comparisons=comparisons,
        assignment=assignment,
        goals=dict(
            over_offsets=passed,
            over_both=passed and comparisons["enabled_minus_hard"]["accuracy"]["low"] > 0,
        ),
    )
