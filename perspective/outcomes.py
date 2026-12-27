"""Count changes per judgment and resample distinct comments with all votes kept together."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .model import row_loss

DRAWS = 10_000
SEED = 943_715
CONTRASTS = (
    ("enabled", "blind"),
    ("enabled", "table"),
    ("enabled", "common"),
    ("enabled", "gated_common"),
    ("enabled", "constant"),
    ("all", "common"),
    ("local", "local_table"),
    ("enabled", "local"),
    ("enabled", "base"),
    ("enabled", "refit"),
    ("enabled", "refit_table"),
    ("enabled", "all"),
    ("table", "blind"),
    ("all", "table"),
    ("enabled", "wrong_reader"),
    ("write", "base"),
    ("blind", "base"),
    ("local", "base"),
    ("refit", "base"),
    ("refit_table", "refit"),
    ("refit_table", "table"),
)


def slices(r):
    unanimous = (np.count_nonzero(r.votes, axis=1) == 1)[r.row]
    return {"unanimous": unanimous, "split": ~unanimous}


def clustered(deltas, sizes, *, draws=DRAWS, seed=SEED):
    """Each bootstrap draw first samples whole comments. Keep every rating in the ratio."""
    sizes = np.asarray(sizes, dtype=np.int64)
    deltas = np.asarray(deltas, dtype=np.int64)
    n = len(sizes)
    if (
        deltas.ndim != 2
        or len(deltas) != n
        or n < 1
        or draws < 2
        or sizes.ndim != 1
        or (sizes <= 0).any()
        or (np.abs(deltas) > sizes[:, None]).any()
    ):
        raise ValueError("Invalid paired differences")
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, deltas.shape[1]))
    # Resample multiplicities once for all contrasts to keep comparisons paired.
    for start in range(0, draws, 96):
        length = min(draws - start, 96)
        ids = rng.integers(n, size=(length, n))
        ids += np.arange(length)[:, None] * n
        freq = np.bincount(ids.ravel(), minlength=length * n).reshape(length, n).astype(float)
        samples[start : start + length] = (freq @ deltas) / (freq @ sizes[:, None])
    return np.quantile(samples, [0.025, 0.975], axis=0)


def count_by(x, key, n):
    return np.bincount(key, weights=x, minlength=n).astype(np.int64)


def summarize(scores, calls, ratings, *, draws=DRAWS):
    n = len(ratings)
    n_read = int(ratings.reader.max()) + 1
    size = np.bincount(ratings.row)
    rsize = np.bincount(ratings.reader)
    if (rsize == 0).any() or len(rsize) < 2 or len(size) != len(ratings.votes) or np.any(size < 2):
        raise ValueError("Every reader and comment must contribute")
    if any(
        x.shape != (n, ratings.votes.shape[1]) or not np.isfinite(x).all() for x in scores.values()
    ):
        raise ValueError("Invalid predictions")
    if any(x.shape != (n,) or x.dtype.kind != "b" for x in calls.values()):
        raise ValueError("Invalid calls")
    masks = slices(ratings)
    if any(not m.any() for m in masks.values()):
        raise ValueError("Missing agreement stratum")
    picks = {k: v.argmax(1) for k, v in scores.items()}
    ok = {k: v == ratings.y for k, v in picks.items()}
    result = dict(
        rows=n,
        readers=n_read,
        comments=len(size),
        draws=draws,
        seed=SEED,
        blind_ceiling=int(ratings.votes.max(axis=1).sum()),
        methods={},
        comparisons={},
        calls={},
    )
    for k, m in masks.items():
        result[k] = dict(rows=int(m.sum()), comments=int(np.unique(ratings.row[m]).size))
    for key, v in scores.items():
        right = ok[key]
        per = count_by(right, ratings.reader, n_read)
        result["methods"][key] = dict(
            correct=int(right.sum()),
            loss=float(row_loss(v, ratings.y).mean()),
            macro=float((per / rsize).mean()),
            **{k: int(right[m].sum()) for k, m in masks.items()},
        )
    for key, v in calls.items():
        result["calls"][key] = dict(
            total=int(v.sum()), **{k: int(v[m].sum()) for k, m in masks.items()}
        )
    diff = np.column_stack([ok[a].astype(int) - ok[b] for a, b in CONTRASTS])
    delta = np.column_stack([count_by(v, ratings.row, len(size)) for v in diff.T])
    intervals = clustered(delta, size, draws=draws)
    for idx, (a, b) in enumerate(CONTRASTS):
        v = diff[:, idx]
        d = count_by(v, ratings.reader, n_read)
        loo = (v.sum() - d) / (n - rsize)
        by_size = Counter(zip(size.tolist(), delta[:, idx].tolist()))
        result["comparisons"][a + "_minus_" + b] = dict(
            groups=[[s, net, count] for (s, net), count in sorted(by_size.items())],
            fixed=int((v == 1).sum()),
            broken=int((v == -1).sum()),
            different=int((picks[a] != picks[b]).sum()),
            change=float(v.mean()),
            low=float(intervals[0, idx]),
            high=float(intervals[1, idx]),
            readers_up=int((d > 0).sum()),
            readers_down=int((d < 0).sum()),
            omit_one_low=float(loo.min()),
            omit_one_high=float(loo.max()),
        )
    pairs = result["comparisons"]

    def win(pair, target):
        row = pairs[pair]
        return row["change"] >= target and row["low"] > 0

    def total(what):
        return result["calls"][what]["total"]

    eligible = total("eligible")
    result["goals"] = dict(
        personalize=win("enabled_minus_blind", 0.01),
        added_value=win("enabled_minus_table", 0.0025),
        shared_edit=bool(pairs["enabled_minus_local"]["low"] > 0),
        half_calls=bool(eligible and total("tight") * 2 <= eligible),
    )
    return result
