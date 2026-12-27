"""Pair by recording prefix. Only anonymous count tables leave the experiment."""

from collections import Counter

import numpy as np

DRAWS = 10000
SEED = 629911

PAIRS = (
    ("self", "write"),
    ("self", "call"),
    ("self", "initial"),
    ("self", "count"),
    ("self", "squared"),
    ("write", "call"),
    ("write", "initial"),
    ("count", "write"),
    ("count", "call"),
    ("squared", "write"),
    ("squared", "call"),
    ("selective", "always"),
    ("selective", "shared"),
    ("always", "shared"),
    ("selective", "random"),
    ("joint", "pooled_tuned"),
    ("joint", "joint_always"),
    ("joint", "selective"),
    ("pooled_tuned", "self"),
    ("pooled_tuned", "write"),
)


def interval(table, draws=DRAWS):
    """Resampling the histogram is equivalent in law to drawing clusters by ID."""
    size, net, count = np.array(table, dtype=int).T
    if min(size) < 1 or min(count) < 1 or any(np.abs(net) > size):
        raise ValueError("Invalid aggregate")
    n = count.sum()
    draws = np.random.default_rng(SEED).multinomial(n, count / n, size=draws)
    ratios = (draws @ net) / (draws @ size)
    return [float(v) for v in np.quantile(ratios, [0.025, 0.975])]


def paired(a, b, y, keys):
    if len(y) != len(keys) or np.shape(a) != np.shape(b) or np.shape(a) != np.shape(y):
        raise ValueError("Need matched outcomes")
    d = (a == y).astype(int) - (b == y).astype(int)
    _, ix, counts = np.unique(keys, return_inverse=True, return_counts=True)
    totals = np.bincount(ix, weights=d).astype(int)
    hist = Counter(zip(counts.tolist(), totals.tolist(), strict=True))
    table = [[q, r, c] for (q, r), c in sorted(hist.items())]
    low, high = interval(table)
    return dict(
        fixed=int((d == 1).sum()),
        broken=int((d == -1).sum()),
        disagree=int((a != b).sum()),
        change=float(d.mean()),
        low=low,
        high=high,
        clusters=table,
    )


def goals(pairs, calls, n):
    def beats(key):
        return bool(pairs[key]["change"] >= 0.01 and pairs[key]["low"] > 0)

    return dict(
        self_placement=beats("self_minus_write") and beats("self_minus_call"),
        economy=bool(
            calls["selective"] * 2 <= n and pairs["selective_minus_always"]["low"] >= -0.005
        ),
        accuracy=beats("selective_minus_shared"),
    )


def summarize(predictions, asks, labels, keys, regions, codes):
    if any(p.shape != labels.shape or p.dtype.kind not in "iu" for p in predictions.values()):
        raise ValueError("Invalid prediction vector")
    if any(a.dtype != bool or a.shape != labels.shape for a in asks.values()):
        raise ValueError("Invalid call mask")
    counts = {k: int((v == labels).sum()) for k, v in predictions.items()}
    calls = {k: int(v.sum()) for k, v in asks.items()}
    details = {}
    for i, c in enumerate(codes):
        s = regions == i
        details[c] = dict(
            rows=int(s.sum()),
            correct={k: int((v[s] == labels[s]).sum()) for k, v in predictions.items()},
            calls={k: int(v[s].sum()) for k, v in asks.items()},
        )
    pairs = {
        a + "_minus_" + b: paired(predictions[a], predictions[b], labels, keys) for a, b in PAIRS
    }
    return dict(
        draws=DRAWS,
        seed=SEED,
        rows=len(labels),
        group_count=len(np.unique(keys)),
        correct=counts,
        calls=calls,
        by_locale=details,
        comparisons=pairs,
        goals=goals(pairs, calls, len(labels)),
    )
