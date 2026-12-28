"""Totals and paired estimates using only aggregate group records."""

from math import fsum
from random import Random

METHODS = (
    "shared",
    "call",
    "static",
    "fresh",
    "guard_two",
    "three",
    "guard",
    "fresh_diagonal",
    "fresh_dense",
    "guard_dense",
    "guard_diagonal",
)
PAIRS = (
    ("guard_dense", "static"),
    ("guard_dense", "shared"),
    ("guard_dense", "guard"),
    ("guard_dense", "fresh_dense"),
    ("guard_dense", "call"),
    ("fresh_dense", "fresh"),
    ("fresh_dense", "shared"),
    ("guard_dense", "guard_diagonal"),
    ("guard", "static"),
    ("fresh_dense", "fresh_diagonal"),
)
SEED = 90712
DRAWS = 10000


def condition(x, key, arm):
    good, bad = x[key]
    if arm == "right":
        return good
    if arm == "wrong":
        return [b / 66 for b in bad]
    return [(g + b / 66) / 2 for g, b in zip(good, bad, strict=True)]


def report(rows):
    n = sum(x["n"] for x in rows)
    rng = Random(SEED)
    draws = [[rng.randrange(len(rows)) for _ in rows] for _ in range(DRAWS)]
    sizes = [sum(rows[j]["n"] for j in ids) for ids in draws]

    def bounds(vals):
        d = sorted(
            fsum(map(vals.__getitem__, ix)) / size for ix, size in zip(draws, sizes, strict=True)
        )
        return [fsum(vals) / n, d[DRAWS // 40], d[-1 - DRAWS // 40]]

    tables = {}
    for arm in ("right", "wrong", "half"):
        table = {}
        for key in METHODS:
            loss, correct, calls = zip(*(condition(x, key, arm) for x in rows), strict=True)
            table[key] = dict(
                nats=fsum(loss) / n,
                accuracy=fsum(correct) / n,
                correct=fsum(correct),
                call_rate=fsum(calls) / n,
            )
        tables[arm] = table
    effects = {}
    for a, b in PAIRS:
        differences = [
            (y[0] - x[0], 100 * (x[1] - y[1]), 100 * (y[2] - x[2]))
            for x, y in ((condition(r, a, "half"), condition(r, b, "half")) for r in rows)
        ]
        effects[f"{a}_over_{b}"] = [bounds(list(d)) for d in zip(*differences, strict=True)]
    return dict(tables=tables, effects=effects, n=n, episodes=sum(x["sessions"] for x in rows))
