"""Summaries for interrupted reading. Uses only the small grouped records."""

import numpy as np

DRAWS, SEED = 10_000, 239107

CONTRASTS = (
    ("local", "shared"),
    ("local", "leave"),
    ("local", "neighbor"),
    ("local", "shared_loud"),
    ("shared", "leave"),
    ("race", "local"),
    ("signal", "local"),
    ("signal", "race"),
    ("memory", "leave"),
    ("memory", "local"),
    ("mixed", "memory"),
    ("mixed", "local"),
    ("tuned_memory", "memory"),
    ("tuned_mixed", "tuned_memory"),
    ("tuned_mixed", "mixed"),
    ("retain", "leave"),
    ("retain", "tuned_mixed"),
    ("retain_edit", "retain"),
    ("retain_memory", "retain"),
)
WIDTH = 4 * 96


def estimate(sample, point):
    lo, hi = np.quantile(sample, [0.025, 0.975])
    return dict(gain=float(point), low=float(lo), high=float(hi))


def report(records, *, draws=DRAWS, seed=SEED):
    n = len(records)
    if n < 2 or draws < 2:
        raise ValueError("At least two groups and draws required")
    rows = 2 * WIDTH * n
    methods = list(records[0]["turns"][0]["methods"])
    cube = np.array([[[rep["methods"][k] for k in methods] for rep in s["turns"]] for s in records])
    if cube.shape != (n, 2, len(methods), 4) or not np.isfinite(cube).all():
        raise ValueError("Invalid group summary")
    full = cube.sum(axis=(0, 1))
    race = np.array([s["counts"]["race"] for row in records for s in row["turns"]])
    signal = np.array([s["counts"]["signal"] for row in records for s in row["turns"]])
    calls = dict(
        race_blocks=np.bincount(race, minlength=3).tolist(),
        signal_tokens=signal.sum(axis=0).tolist(),
        mean_memory_mass=sum(s["counts"]["mass"] for row in records for s in row["turns"]) / rows,
    )
    results = {}
    for i, k in enumerate(methods):
        loss, correct, fix, spoil = full[i]
        results[k] = dict(
            nats=float(loss / rows),
            correct=int(correct),
            accuracy=float(correct / rows),
            repaired=int(fix),
            broken=int(spoil),
        )
    metric = cube.sum(axis=1)[:, :, :2] / (WIDTH * 2)
    rng = np.random.default_rng(seed)
    sel = rng.integers(0, n, size=(draws, n)) + n * np.arange(draws)[:, None]
    counts = np.bincount(sel.ravel(), minlength=draws * n).reshape(draws, n)
    sample = ((counts / n) @ metric.reshape(n, -1)).reshape(draws, len(methods), 2)
    contrasts = {}
    for first, second in CONTRASTS:
        a, b = methods.index(first), methods.index(second)
        direction = np.array([-1.0, 1.0])
        boot = (sample[:, a] - sample[:, b]) * direction
        diff = (metric[:, a] - metric[:, b]) * direction
        gains = diff.mean(0)
        contrasts[first + "_over_" + second] = dict(
            nats=estimate(boot[:, 0], gains[0]),
            accuracy=estimate(boot[:, 1], gains[1]),
            groups_lower=int((diff[:, 0] > 0).sum()),
            groups_higher=int((diff[:, 0] < 0).sum()),
        )
    return dict(
        groups=n,
        targets=rows,
        methods=results,
        choices=calls,
        comparisons=contrasts,
        draws=draws,
        seed=seed,
    )
